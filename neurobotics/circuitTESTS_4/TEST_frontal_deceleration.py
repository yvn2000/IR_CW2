
import csv
import sys

from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#paths
root = Path(__file__).resolve().parent

sys.path.insert(0, str(root.parent))

from LIF_neuron import LIFNeuron
from SlidingWindowDecoder import SlidingWindowDecoder

graph_dir = root / f"GRAPHS_{Path(__file__).stem}"

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)


#simulation parameters
dt = 0.032

tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0

proximity_min = 67.19
proximity_max = 800.0

drive_current = 3.25
drive_weight = 2.0

max_velocity = 6.28
baseline_velocity = 3.14

window_steps = 10
reference_frequency = 31.25

velocity_tolerance = 0.314

baseline_steps = 100
settling_steps = 160
measurement_steps = 320
recovery_steps = 100

active_steps = (
    settling_steps + measurement_steps
)

total_steps = (
    baseline_steps
    + active_steps
    + recovery_steps
)


#experimental parameters
sensory_weights = [
    1.0, 1.5, 2.0, 2.25, 2.5,
    3.0, 3.25, 4.0, 5.0, 6.0
]

inhibition_weights = [
    0.0, 0.125, 0.25, 0.375,
    0.5, 0.75, 1.0, 1.25,
    1.5, 2.0
]

sensor_values = [
    0.0, 0.025, 0.05, 0.075,
    0.1, 0.15, 0.2, 0.25,
    0.3, 0.4, 0.5, 0.75, 1.0
]

phases = [
    (0.0, 0.0),
    (0.0, 0.5),
    (0.5, 0.0),
    (0.5, 0.5)
]


#neuron indices
DRIVE = 0
DECEL = 1
LF = 2
RF = 3


#csv utility
def write_csv(filename, rows):

    with (root / filename).open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#deterministic sensory encoding
def encode_sensors(ps0, ps7, phase):

    values = np.zeros(
        (total_steps, 2)
    )

    active_end = (
        baseline_steps + active_steps
    )

    values[
        baseline_steps:active_end
    ] = [ps0, ps7]

    accumulator = np.array(
        phase,
        dtype=float
    )

    initial_phase = accumulator.copy()

    spikes = np.zeros(
        values.shape,
        dtype=np.int8
    )

    for t in range(total_steps):

        accumulator += (
            values[t] * max_frequency * dt
        )

        fired = accumulator >= (
            1.0 - 1e-12
        )

        spikes[t] = fired

        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator,
            0.0
        )

    expected_counts = (
        values.sum(axis=0)
        * max_frequency
        * dt
        + initial_phase
        - accumulator
    )

    error = float(
        np.max(
            np.abs(
                spikes.sum(axis=0)
                - expected_counts
            )
        )
    )

    assert error < 1e-8

    return spikes, error


#cache identical sensory sequences
encoded_cache = {}

for ps0, ps7, phase_id in product(
    sensor_values,
    sensor_values,
    range(len(phases))
):

    encoded_cache[
        (ps0, ps7, phase_id)
    ] = encode_sensors(
        ps0,
        ps7,
        phases[phase_id]
    )


#simulate the four neuron circuit
def simulate(
    sensory_spikes,
    sensory_weight,
    inhibition_weight
):

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(4)
    ]

    left_decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    right_decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    spikes = np.zeros(
        (total_steps, 4),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, 4)
    )

    velocities = np.zeros(
        (total_steps, 2)
    )

    previous_spikes = np.zeros(
        4,
        dtype=np.int8
    )

    previous_sensory = np.zeros(
        2,
        dtype=np.int8
    )

    reference_v = np.zeros(4)

    maximum_potential_error = 0.0
    maximum_decoder_error = 0.0
    spike_mismatches = 0

    for t in range(total_steps):

        motor_current = (
            drive_weight
            * previous_spikes[DRIVE]
            - inhibition_weight
            * previous_spikes[DECEL]
        )

        currents = [
            drive_current,

            sensory_weight
            * previous_sensory.sum(),

            motor_current,
            motor_current
        ]

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                float(currents[i]),
                dt
            )

            expected_v = (
                reference_v[i]
                + (dt / tau)
                * (
                    -reference_v[i]
                    + resistance * currents[i]
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            maximum_potential_error = max(
                maximum_potential_error,
                abs(potential - expected_v)
            )

            spike_mismatches += int(
                spike != expected_spike
            )

            reference_v[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

            spikes[t, i] = spike
            potentials[t, i] = potential

        left_velocity, _, _ = (
            left_decoder.step(
                int(spikes[t, LF])
            )
        )

        right_velocity, _, _ = (
            right_decoder.step(
                int(spikes[t, RF])
            )
        )

        velocities[t] = [
            left_velocity,
            right_velocity
        ]

        window_start = max(
            0,
            t - window_steps + 1
        )

        expected_velocity = (
            spikes[
                window_start:t + 1,
                [LF, RF]
            ].sum(axis=0)
            / (
                window_steps
                * dt
                * reference_frequency
            )
            * max_velocity
        )

        maximum_decoder_error = max(
            maximum_decoder_error,
            float(
                np.max(
                    np.abs(
                        velocities[t]
                        - expected_velocity
                    )
                )
            )
        )

        previous_spikes = spikes[t].copy()

        previous_sensory = (
            sensory_spikes[t].copy()
        )

    assert maximum_potential_error < 1e-9
    assert maximum_decoder_error < 1e-9
    assert spike_mismatches == 0

    assert np.array_equal(
        spikes[:, LF],
        spikes[:, RF]
    )

    assert np.allclose(
        velocities[:, 0],
        velocities[:, 1],
        atol=1e-10
    )

    assert velocities.min() >= 0.0
    assert velocities.max() <= max_velocity + 1e-9

    return {
        "spikes": spikes,
        "potentials": potentials,
        "velocities": velocities,
        "potential_error":
            maximum_potential_error,
        "decoder_error":
            maximum_decoder_error,
        "spike_mismatches":
            spike_mismatches
    }


#evaluate the response
def evaluate(
    sensory_weight,
    inhibition_weight,
    ps0,
    ps7,
    phase_id,
    result,
    encoder_error
):

    spikes = result["spikes"]

    velocity = result[
        "velocities"
    ].mean(axis=1)

    active_end = (
        baseline_steps + active_steps
    )

    measurement_start = (
        baseline_steps + settling_steps
    )

    baseline = velocity[
        baseline_steps - 50:
        baseline_steps
    ]

    active = velocity[
        baseline_steps:active_end
    ]

    steady = velocity[
        measurement_start:active_end
    ]

    recovery = velocity[
        active_end:
    ]

    baseline_mean = float(
        baseline.mean()
    )

    steady_mean = float(
        steady.mean()
    )

    reduction = (
        baseline_mean - steady_mean
    )

    assert abs(
        baseline_mean - baseline_velocity
    ) < 1e-9

    assert spikes[
        :baseline_steps,
        DECEL
    ].sum() == 0

    assert steady_mean <= (
        baseline_mean + 1e-9
    )

    deceleration_hits = np.flatnonzero(
        active
        <= baseline_mean
        - velocity_tolerance
        + 1e-9
    )

    deceleration_latency = (
        (deceleration_hits[0] + 1) * dt
        if len(deceleration_hits)
        else float("nan")
    )

    decel_spikes = np.flatnonzero(
        spikes[
            baseline_steps:active_end,
            DECEL
        ]
    )

    neural_latency = (
        (decel_spikes[0] + 1) * dt
        if len(decel_spikes)
        else float("nan")
    )

    recovery_latency = float("nan")

    for i in range(
        len(recovery) - window_steps + 1
    ):

        if np.all(
            np.abs(
                recovery[i:]
                - baseline_mean
            ) <= velocity_tolerance
        ):

            recovery_latency = (
                (i + 1) * dt
            )

            break

    zero_velocity_fraction = float(
        np.mean(steady <= 1e-9)
    )

    maximum_zero_run = 0
    current_zero_run = 0

    for value in active:

        if value <= 1e-9:

            current_zero_run += 1

            maximum_zero_run = max(
                maximum_zero_run,
                current_zero_run
            )

        else:

            current_zero_run = 0

    decel_rate = (
        spikes[
            measurement_start:active_end,
            DECEL
        ].sum()
        / (measurement_steps * dt)
    )

    motor_rate = (
        spikes[
            measurement_start:active_end,
            LF
        ].sum()
        / (measurement_steps * dt)
    )

    return {
        "sensory_weight": sensory_weight,
        "inhibition_weight": inhibition_weight,

        "ps0": ps0,
        "ps7": ps7,

        "mean_sensor": (ps0 + ps7) / 2,

        "phase": phase_id,

        "baseline_velocity": baseline_mean,

        "mean_velocity": steady_mean,

        "minimum_velocity":
            float(steady.min()),

        "maximum_velocity":
            float(steady.max()),

        "velocity_std":
            float(steady.std()),

        "velocity_reduction": reduction,

        "reduction_pct":
            100 * reduction / baseline_mean,

        "decel_rate": decel_rate,

        "motor_rate": motor_rate,

        "neural_latency": neural_latency,

        "deceleration_latency":
            deceleration_latency,

        "recovery_latency":
            recovery_latency,

        "zero_velocity_fraction":
            zero_velocity_fraction,

        "maximum_zero_run_seconds":
            maximum_zero_run * dt,

        "complete_stop":
            int(steady_mean <= 1e-9),

        "recovered":
            int(np.isfinite(recovery_latency)),

        "maximum_wheel_difference":
            float(
                np.abs(
                    result["velocities"][:, 0]
                    - result["velocities"][:, 1]
                ).max()
            ),

        "encoder_error": encoder_error,

        "potential_error":
            result["potential_error"],

        "decoder_error":
            result["decoder_error"],

        "spike_mismatches":
            result["spike_mismatches"]
    }


#safe statistics for unavailable latencies
def finite_stat(values, function):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    return (
        float(function(values))
        if len(values)
        else float("nan")
    )


#run all trials
planned_trials = (
    len(sensory_weights)
    * len(inhibition_weights)
    * len(sensor_values) ** 2
    * len(phases)
)

print("=" * 100)
print("STATIC FRONTAL DECELERATION")
print("=" * 100)

print("Planned trials:", planned_trials)
print("Timesteps per trial:", total_steps)

trial_rows = []

for config_id, (sw, iw) in enumerate(
    product(
        sensory_weights,
        inhibition_weights
    ),
    start=1
):

    print(
        f"Configuration {config_id}/100 | "
        f"Sensory={sw:.3f} | "
        f"Inhibition={iw:.3f}",
        flush=True
    )

    for ps0, ps7, phase_id in product(
        sensor_values,
        sensor_values,
        range(len(phases))
    ):

        encoded, encoder_error = (
            encoded_cache[
                (ps0, ps7, phase_id)
            ]
        )

        result = simulate(
            encoded,
            sw,
            iw
        )

        row = evaluate(
            sw,
            iw,
            ps0,
            ps7,
            phase_id,
            result,
            encoder_error
        )

        trial_rows.append(row)

assert len(trial_rows) == planned_trials


#validate control conditions
controls = [
    row for row in trial_rows
    if (
        row["ps0"] == 0
        and row["ps7"] == 0
    )
    or row["inhibition_weight"] == 0
]

for row in controls:

    assert abs(
        row["mean_velocity"]
        - baseline_velocity
    ) < 1e-9

    assert row["complete_stop"] == 0

    assert row[
        "maximum_wheel_difference"
    ] < 1e-9


#aggregate encoder phase repetitions
groups = defaultdict(list)

for row in trial_rows:

    key = (
        row["sensory_weight"],
        row["inhibition_weight"],
        row["ps0"],
        row["ps7"]
    )

    groups[key].append(row)

summary_rows = []

for key, rows in groups.items():

    assert len(rows) == len(phases)

    velocities = np.array([
        row["mean_velocity"]
        for row in rows
    ])

    summary_rows.append({
        "sensory_weight": key[0],
        "inhibition_weight": key[1],
        "ps0": key[2],
        "ps7": key[3],

        "mean_velocity":
            float(velocities.mean()),

        "minimum_mean_velocity":
            float(velocities.min()),

        "maximum_mean_velocity":
            float(velocities.max()),

        "phase_spread":
            float(np.ptp(velocities)),

        "mean_velocity_std":
            float(np.mean([
                row["velocity_std"]
                for row in rows
            ])),

        "mean_decel_rate":
            float(np.mean([
                row["decel_rate"]
                for row in rows
            ])),

        "mean_reduction_pct":
            float(np.mean([
                row["reduction_pct"]
                for row in rows
            ])),

        "mean_neural_latency":
            finite_stat([
                row["neural_latency"]
                for row in rows
            ], np.mean),

        "worst_deceleration_latency":
            finite_stat([
                row["deceleration_latency"]
                for row in rows
            ], np.max),

        "worst_recovery_latency":
            finite_stat([
                row["recovery_latency"]
                for row in rows
            ], np.max),

        "recovery_pct":
            100 * np.mean([
                row["recovered"]
                for row in rows
            ]),

        "stop_pct":
            100 * np.mean([
                row["complete_stop"]
                for row in rows
            ]),

        "maximum_zero_velocity_fraction":
            max(
                row["zero_velocity_fraction"]
                for row in rows
            ),

        "maximum_zero_run_seconds":
            max(
                row["maximum_zero_run_seconds"]
                for row in rows
            ),

        "phase_sensitive":
            int(
                np.ptp(velocities)
                > velocity_tolerance
            )
    })


#candidate screening
performance_rows = []

for sw, iw in product(
    sensory_weights,
    inhibition_weights
):

    rows = [
        row for row in summary_rows
        if row["sensory_weight"] == sw
        and row["inhibition_weight"] == iw
    ]

    weak = [
        row for row in rows
        if max(row["ps0"], row["ps7"])
        <= 0.075
    ]

    moderate = [
        row for row in rows
        if row["ps0"] == row["ps7"]
        and row["ps0"] in [0.2, 0.25, 0.3]
    ]

    strong = [
        row for row in rows
        if row["ps0"] == row["ps7"]
        and row["ps0"] in [0.4, 0.5, 0.75, 1.0]
    ]

    symmetric = sorted(
        [
            row for row in rows
            if row["ps0"] == row["ps7"]
        ],
        key=lambda row: row["ps0"]
    )

    symmetric_velocities = np.array([
        row["mean_velocity"]
        for row in symmetric
    ])

    increases = np.diff(
        symmetric_velocities
    )

    weak_maximum_reduction = max(
        baseline_velocity
        - row["minimum_mean_velocity"]
        for row in weak
    )

    moderate_minimum_reduction = min(
        baseline_velocity
        - row["maximum_mean_velocity"]
        for row in moderate
    )

    strong_minimum_velocity = min(
        row["minimum_mean_velocity"]
        for row in strong
    )

    all_minimum_velocity = min(
        row["minimum_mean_velocity"]
        for row in rows
    )

    weak_preserved = int(
        weak_maximum_reduction
        <= velocity_tolerance + 1e-9
    )

    moderate_deceleration = int(
        moderate_minimum_reduction
        >= velocity_tolerance - 1e-9
    )

    forward_preserved = int(
        all_minimum_velocity
        >= 0.628 - 1e-9
    )

    monotonic = int(
        np.all(
            increases
            <= velocity_tolerance + 1e-9
        )
    )

    full_recovery = int(
        all(
            row["recovery_pct"] == 100
            for row in rows
        )
    )

    shortlisted = int(
        weak_preserved
        and moderate_deceleration
        and forward_preserved
        and monotonic
        and full_recovery
    )

    performance_rows.append({
        "sensory_weight": sw,
        "inhibition_weight": iw,

        "weak_maximum_reduction":
            weak_maximum_reduction,

        "moderate_minimum_reduction":
            moderate_minimum_reduction,

        "strong_minimum_velocity":
            strong_minimum_velocity,

        "all_minimum_velocity":
            all_minimum_velocity,

        "mean_moderate_velocity":
            float(np.mean([
                row["mean_velocity"]
                for row in moderate
            ])),

        "mean_strong_velocity":
            float(np.mean([
                row["mean_velocity"]
                for row in strong
            ])),

        "maximum_phase_spread":
            max(
                row["phase_spread"]
                for row in rows
            ),

        "phase_sensitive_profiles":
            sum(
                row["phase_sensitive"]
                for row in rows
            ),

        "maximum_zero_run_seconds":
            max(
                row["maximum_zero_run_seconds"]
                for row in rows
            ),

        "maximum_velocity_increase":
            float(
                max(0.0, increases.max())
            ),

        "worst_recovery_latency":
            finite_stat([
                row["worst_recovery_latency"]
                for row in rows
            ], np.max),

        "weak_preserved": weak_preserved,

        "moderate_deceleration":
            moderate_deceleration,

        "forward_preserved":
            forward_preserved,

        "approximately_monotonic":
            monotonic,

        "full_recovery": full_recovery,

        "shortlisted": shortlisted
    })


#rank configurations for inspection
performance_rows.sort(
    key=lambda row: (
        -row["shortlisted"],
        -row["weak_preserved"],
        -row["forward_preserved"],
        -row["moderate_deceleration"],
        -row["approximately_monotonic"],
        -row["full_recovery"],
        row["maximum_phase_spread"],
        row["mean_moderate_velocity"]
    )
)

shortlisted = [
    row for row in performance_rows
    if row["shortlisted"]
]


#save results
write_csv(
    "frontal_deceleration_trials.csv",
    trial_rows
)

write_csv(
    "frontal_deceleration_summary.csv",
    summary_rows
)

write_csv(
    "frontal_deceleration_performance.csv",
    performance_rows
)


#print validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Completed trials:", len(trial_rows))

print(
    "Summary rows:",
    len(summary_rows)
)

print(
    "Performance rows:",
    len(performance_rows)
)

print("Control trials:", len(controls))

print(
    "Simulation timesteps:",
    len(trial_rows) * total_steps
)

for key in [
    "encoder_error",
    "potential_error",
    "decoder_error",
    "maximum_wheel_difference"
]:

    print(
        f"Maximum {key}:",
        max(
            row[key]
            for row in trial_rows
        )
    )

print(
    "Spike mismatches:",
    sum(
        row["spike_mismatches"]
        for row in trial_rows
    )
)

print(
    "Recovery failures:",
    sum(
        not row["recovered"]
        for row in trial_rows
    )
)

print(
    "Complete stop trials:",
    sum(
        row["complete_stop"]
        for row in trial_rows
    )
)

print("All numerical validation checks passed")


#print screening results
print("\n" + "=" * 100)
print("CANDIDATE SCREENING")
print("=" * 100)

for key in [
    "weak_preserved",
    "moderate_deceleration",
    "forward_preserved",
    "approximately_monotonic",
    "full_recovery",
    "shortlisted"
]:

    print(
        f"{key}:",
        sum(
            row[key]
            for row in performance_rows
        ),
        "/ 100"
    )

print("\nShortlisted configurations:")

for row in shortlisted:

    print(
        f"Sensory={row['sensory_weight']:.3f} | "
        f"Inhibition={row['inhibition_weight']:.3f} | "
        f"Weak reduction="
        f"{row['weak_maximum_reduction']:.3f} | "
        f"Moderate velocity="
        f"{row['mean_moderate_velocity']:.3f} | "
        f"Strong velocity="
        f"{row['mean_strong_velocity']:.3f} | "
        f"Min velocity="
        f"{row['all_minimum_velocity']:.3f} | "
        f"Phase spread="
        f"{row['maximum_phase_spread']:.4f}"
    )


#select representative configurations
representatives = (
    shortlisted[:6]
    if shortlisted
    else performance_rows[:6]
)

print("\nRepresentative response curves:")

for row in representatives:

    sw = row["sensory_weight"]
    iw = row["inhibition_weight"]

    print(
        f"\nSensory={sw:.3f} | "
        f"Inhibition={iw:.3f}"
    )

    for intensity in sensor_values:

        profile = next(
            item for item in summary_rows
            if item["sensory_weight"] == sw
            and item["inhibition_weight"] == iw
            and item["ps0"] == intensity
            and item["ps7"] == intensity
        )

        raw = (
            proximity_min
            + intensity
            * (proximity_max - proximity_min)
        )

        print(
            f"Intensity={intensity:.3f} | "
            f"Raw={raw:.2f} | "
            f"Decel rate="
            f"{profile['mean_decel_rate']:.3f}Hz | "
            f"Velocity="
            f"{profile['mean_velocity']:.3f}rad/s | "
            f"Reduction="
            f"{profile['mean_reduction_pct']:.2f}%"
        )


#graph utilities
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


summary_lookup = {
    (
        row["sensory_weight"],
        row["inhibition_weight"],
        row["ps0"],
        row["ps7"]
    ): row
    for row in summary_rows
}

performance_lookup = {
    (
        row["sensory_weight"],
        row["inhibition_weight"]
    ): row
    for row in performance_rows
}


#graph 1 deceleration neuron sensitivity
fig, ax = plt.subplots(
    figsize=(10, 6)
)

for sw in sensory_weights:

    rates = [
        summary_lookup[
            (sw, 0.0, intensity, intensity)
        ]["mean_decel_rate"]
        for intensity in sensor_values
    ]

    ax.plot(
        sensor_values,
        rates,
        marker="o",
        label=f"w={sw}"
    )

ax.set_xlabel("Frontal sensor intensity")
ax.set_ylabel("DECEL firing rate (Hz)")
ax.set_title("Frontal sensory sensitivity")
ax.grid(alpha=0.3)
ax.legend(ncol=2)

save_figure(
    fig,
    "01_deceleration_neuron_sensitivity.png"
)


#graph 2 moderate proximity velocity
matrix = np.array([
    [
        performance_lookup[
            (sw, iw)
        ]["mean_moderate_velocity"]
        for iw in inhibition_weights
    ]
    for sw in sensory_weights
])

fig, ax = plt.subplots(
    figsize=(12, 7)
)

image = ax.imshow(
    matrix,
    aspect="auto",
    vmin=0,
    vmax=baseline_velocity
)

ax.set_xticks(
    range(len(inhibition_weights))
)

ax.set_xticklabels(
    inhibition_weights
)

ax.set_yticks(
    range(len(sensory_weights))
)

ax.set_yticklabels(
    sensory_weights
)

ax.set_xlabel("Motor inhibition magnitude")
ax.set_ylabel("Sensory excitation weight")
ax.set_title("Mean velocity at moderate frontal proximity")

for i, j in product(
    range(matrix.shape[0]),
    range(matrix.shape[1])
):

    ax.text(
        j,
        i,
        f"{matrix[i, j]:.2f}",
        ha="center",
        va="center",
        fontsize=8
    )

fig.colorbar(
    image,
    ax=ax,
    label="Wheel velocity (rad/s)"
)

save_figure(
    fig,
    "02_moderate_proximity_velocity.png"
)


#graph 3 candidate response curves
fig, ax = plt.subplots(
    figsize=(10, 6)
)

for row in representatives:

    sw = row["sensory_weight"]
    iw = row["inhibition_weight"]

    velocities = [
        summary_lookup[
            (sw, iw, value, value)
        ]["mean_velocity"]
        for value in sensor_values
    ]

    ax.plot(
        sensor_values,
        velocities,
        marker="o",
        label=f"ws={sw}, wi={iw}"
    )

ax.axhline(
    baseline_velocity,
    linestyle="--",
    label="Baseline"
)

ax.axhline(
    0.628,
    linestyle=":",
    label="Provisional minimum"
)

ax.set_xlabel("Frontal sensor intensity")
ax.set_ylabel("Wheel velocity (rad/s)")
ax.set_title("Representative deceleration curves")
ax.set_ylim(-0.1, 3.5)
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "03_candidate_response_curves.png"
)


#graph 4 asymmetric sensor response
primary = representatives[0]

sw = primary["sensory_weight"]
iw = primary["inhibition_weight"]

matrix = np.array([
    [
        summary_lookup[
            (sw, iw, ps0, ps7)
        ]["mean_velocity"]
        for ps7 in sensor_values
    ]
    for ps0 in sensor_values
])

fig, ax = plt.subplots(
    figsize=(10, 8)
)

image = ax.imshow(
    matrix,
    aspect="auto",
    vmin=0,
    vmax=baseline_velocity
)

ax.set_xticks(
    range(len(sensor_values))
)

ax.set_xticklabels(
    sensor_values,
    rotation=45
)

ax.set_yticks(
    range(len(sensor_values))
)

ax.set_yticklabels(
    sensor_values
)

ax.set_xlabel("PS7 normalized intensity")
ax.set_ylabel("PS0 normalized intensity")

ax.set_title(
    f"Asymmetric response: ws={sw}, wi={iw}"
)

fig.colorbar(
    image,
    ax=ax,
    label="Wheel velocity (rad/s)"
)

save_figure(
    fig,
    "04_asymmetric_sensor_response.png"
)


#graph 5 screening criteria
criteria = [
    "weak_preserved",
    "moderate_deceleration",
    "forward_preserved",
    "approximately_monotonic",
    "full_recovery",
    "shortlisted"
]

counts = [
    sum(
        row[key]
        for row in performance_rows
    )
    for key in criteria
]

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(
    [
        key.replace("_", " ")
        for key in criteria
    ],
    counts
)

ax.set_xlim(0, 105)
ax.set_xlabel("Configurations")
ax.set_title("Deceleration screening criteria")

for i, count in enumerate(counts):

    ax.text(
        count + 1,
        i,
        str(count),
        va="center"
    )

save_figure(
    fig,
    "05_screening_criteria.png"
)


#graph 6 representative neural traces
for intensity in [0.075, 0.25, 0.5, 1.0]:

    encoded, _ = encoded_cache[
        (intensity, intensity, 0)
    ]

    result = simulate(
        encoded,
        sw,
        iw
    )

    times = (
        np.arange(total_steps) + 1
    ) * dt

    active_start = baseline_steps * dt

    active_end = (
        baseline_steps + active_steps
    ) * dt

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True
    )

    for i, name in enumerate(
        ["DRIVE", "DECEL", "LF", "RF"]
    ):

        hits = np.flatnonzero(
            result["spikes"][:, i]
        )

        axes[0].scatter(
            times[hits],
            np.full(len(hits), i),
            marker="|",
            s=15
        )

    axes[0].set_yticks(range(4))

    axes[0].set_yticklabels([
        "DRIVE", "DECEL", "LF", "RF"
    ])

    axes[0].set_ylabel("Neuron spikes")

    axes[1].plot(
        times,
        result["potentials"][:, DECEL]
    )

    axes[1].axhline(
        threshold,
        linestyle=":"
    )

    axes[1].set_ylabel("DECEL potential")

    axes[2].plot(
        times,
        result["velocities"][:, 0],
        label="Left wheel"
    )

    axes[2].plot(
        times,
        result["velocities"][:, 1],
        linestyle="--",
        label="Right wheel"
    )

    axes[2].axhline(
        baseline_velocity,
        linestyle=":"
    )

    axes[2].set_ylabel("Velocity (rad/s)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()

    for ax in axes:

        ax.axvspan(
            active_start,
            active_end,
            alpha=0.1
        )

        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Frontal intensity={intensity}, "
        f"ws={sw}, wi={iw}"
    )

    save_figure(
        fig,
        f"06_neural_trace_{intensity:.3f}.png"
    )


print("\nCSV files saved to:", root)
print("Graphs saved to:", graph_dir)

plt.show()
