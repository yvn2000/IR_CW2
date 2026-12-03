
import sys
import csv
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib.pyplot as plt


#paths
script_path = Path(__file__).resolve()

sys.path.insert(
    0,
    str(script_path.parent.parent)
)

from LIF_neuron import LIFNeuron


graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)


#neuron parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
max_neural_frequency = 1 / dt

tolerance = 1e-9


#experimental parameters
sensor_values = [
    0.0, 0.1, 0.25,
    0.5, 0.75, 1.0
]

synaptic_weights = [
    0.5, 0.75, 1.0,
    1.25, 1.5, 1.75,
    2.0, 2.25, 2.5,
    2.75, 3.0, 3.125
]

phase_arrangements = {
    "synchronous": (0.0, 0.0, 0.0),
    "staggered_a": (0.0, 1/3, 2/3),
    "staggered_b": (2/3, 0.0, 1/3),
    "staggered_c": (1/3, 2/3, 0.0)
}

settling_steps = 320
measurement_steps = 640

total_steps = (
    settling_steps
    + measurement_steps
)

measurement_duration = (
    measurement_steps * dt
)


#generate deterministic sensory spike trains
def generate_sensory_spikes(
    sensor_inputs,
    initial_phases
):

    sensor_inputs = np.asarray(
        sensor_inputs,
        dtype=float
    )

    phases = np.array(
        initial_phases,
        dtype=float
    )

    increments = (
        sensor_inputs
        * max_frequency
        * dt
    )

    spikes = np.zeros(
        (total_steps, 3),
        dtype=int
    )

    for t in range(total_steps):

        phases += increments

        fired = phases >= 1.0 - 1e-12

        spikes[t] = fired.astype(int)

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    return spikes


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def finite_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        return np.nan

    return np.mean(valid)


def finite_max(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        return np.nan

    return np.max(valid)


def write_csv(path, rows):

    with open(
        path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#simulate sensory convergence
def run_trial(
    sensor_inputs,
    weight,
    phase_name,
    sensory_spikes
):

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    output_spikes = np.zeros(
        total_steps,
        dtype=int
    )

    potentials = np.zeros(total_steps)
    currents = np.zeros(total_steps)

    incoming_counts = np.zeros(
        total_steps,
        dtype=int
    )

    previous_spikes = np.zeros(
        3,
        dtype=int
    )

    #synchronous one-step synaptic propagation
    for t in range(total_steps):

        incoming_count = int(
            np.sum(previous_spikes)
        )

        current = (
            weight * incoming_count
        )

        spike, potential = neuron.step(
            current,
            dt
        )

        output_spikes[t] = int(spike)
        potentials[t] = potential
        currents[t] = current

        incoming_counts[t] = (
            incoming_count
        )

        previous_spikes = (
            sensory_spikes[t].copy()
        )

    steady = slice(
        settling_steps,
        total_steps
    )

    steady_sensory = sensory_spikes[steady]

    steady_output = output_spikes[steady]
    steady_potentials = potentials[steady]
    steady_currents = currents[steady]
    steady_incoming = incoming_counts[steady]

    sensory_counts = np.sum(
        steady_sensory,
        axis=0
    )

    sensory_rates = (
        sensory_counts
        / measurement_duration
    )

    expected_rates = (
        np.asarray(sensor_inputs)
        * max_frequency
    )

    output_count = int(
        np.sum(steady_output)
    )

    output_rate = (
        output_count
        / measurement_duration
    )

    total_incoming = int(
        np.sum(steady_incoming)
    )

    if total_incoming > 0:

        transmission_ratio = (
            output_count
            / total_incoming
        )

    else:

        transmission_ratio = np.nan

    active_sensors = np.count_nonzero(
        np.asarray(sensor_inputs) > 0
    )

    #measure output firing regularity
    spike_indices = np.flatnonzero(
        steady_output
    )

    intervals = (
        np.diff(spike_indices) * dt
    )

    if len(intervals) > 0:

        mean_isi = np.mean(intervals)
        std_isi = np.std(intervals)

        isi_cv = (
            std_isi / mean_isi
        )

    else:

        mean_isi = np.nan
        std_isi = np.nan
        isi_cv = np.nan

    #measure spatial summation
    coincident_input = (
        steady_incoming >= 2
    )

    coincident_output = (
        coincident_input
        & (steady_output == 1)
    )

    if output_count > 0:

        coincidence_output_percentage = (
            100
            * np.sum(coincident_output)
            / output_count
        )

    else:

        coincidence_output_percentage = (
            np.nan
        )

    #validate membrane dynamics independently
    previous_potential = 0.0
    maximum_potential_error = 0.0
    spike_mismatches = 0

    for t in range(total_steps):

        expected_potential = (
            previous_potential
            + (dt / tau)
            * (
                resistance * currents[t]
                - previous_potential
            )
        )

        expected_spike = int(
            expected_potential >= threshold
        )

        maximum_potential_error = max(
            maximum_potential_error,
            abs(
                potentials[t]
                - expected_potential
            )
        )

        spike_mismatches += int(
            output_spikes[t]
            != expected_spike
        )

        previous_potential = (
            reset_potential
            if expected_spike
            else expected_potential
        )

    row = {
        "front": sensor_inputs[0],
        "diagonal": sensor_inputs[1],
        "side": sensor_inputs[2],

        "weight": weight,
        "phase": phase_name,

        "active_sensors": active_sensors,

        "total_sensor_intensity":
            sum(sensor_inputs),

        "front_rate": sensory_rates[0],
        "diagonal_rate": sensory_rates[1],
        "side_rate": sensory_rates[2],

        "total_sensory_rate":
            np.sum(sensory_rates),

        "output_spike_count":
            output_count,

        "output_rate":
            output_rate,

        "output_activation":
            output_rate / max_neural_frequency,

        "activated":
            int(output_count > 0),

        "saturated":
            int(
                output_rate
                >= 0.9 * max_neural_frequency
            ),

        "first_spike_latency":
            first_latency(output_spikes == 1),

        "transmission_ratio":
            transmission_ratio,

        "mean_current":
            np.mean(steady_currents),

        "maximum_current":
            np.max(steady_currents),

        "mean_potential":
            np.mean(steady_potentials),

        "maximum_potential":
            np.max(steady_potentials),

        "mean_isi":
            mean_isi,

        "std_isi":
            std_isi,

        "isi_cv":
            isi_cv,

        "zero_input_percentage":
            100 * np.mean(
                steady_incoming == 0
            ),

        "single_input_percentage":
            100 * np.mean(
                steady_incoming == 1
            ),

        "double_input_percentage":
            100 * np.mean(
                steady_incoming == 2
            ),

        "triple_input_percentage":
            100 * np.mean(
                steady_incoming == 3
            ),

        "coincident_input_percentage":
            100 * np.mean(coincident_input),

        "coincident_output_percentage":
            coincidence_output_percentage,

        "maximum_encoding_error":
            np.max(
                np.abs(
                    sensory_rates
                    - expected_rates
                )
            ),

        "maximum_potential_error":
            maximum_potential_error,

        "spike_mismatches":
            spike_mismatches,

        "current_error":
            np.max(
                np.abs(
                    currents
                    - weight * incoming_counts
                )
            ),

        "output_without_input":
            int(
                np.sum(
                    (steady_output == 1)
                    & (steady_incoming == 0)
                )
            )
    }

    trace = {
        "sensory_spikes": sensory_spikes,
        "output_spikes": output_spikes,
        "potentials": potentials,
        "currents": currents,
        "incoming_counts": incoming_counts
    }

    return row, trace


#run experiments
rows = []
lookup = {}

expected_trials = (
    len(sensor_values) ** 3
    * len(synaptic_weights)
    * len(phase_arrangements)
)

print("=" * 100)
print("SENSORY CONVERGENCE")
print("=" * 100)

print(f"Expected trials: {expected_trials}")

print(
    f"Measurement duration: "
    f"{measurement_duration:.3f}s"
)


for phase_name, initial_phases in (
    phase_arrangements.items()
):

    print(f"\nRunning {phase_name}")

    for sensor_inputs in product(
        sensor_values,
        repeat=3
    ):

        sensory_spikes = (
            generate_sensory_spikes(
                sensor_inputs,
                initial_phases
            )
        )

        for weight in synaptic_weights:

            row, _ = run_trial(
                sensor_inputs,
                weight,
                phase_name,
                sensory_spikes
            )

            key = (
                *sensor_inputs,
                weight,
                phase_name
            )

            rows.append(row)
            lookup[key] = row

    print(
        f"Completed: "
        f"{len(rows)}/{expected_trials}"
    )


#compare convergent responses against isolated inputs
for row in rows:

    inputs = (
        row["front"],
        row["diagonal"],
        row["side"]
    )

    weight = row["weight"]
    phase = row["phase"]

    isolated_rates = []

    for i in range(3):

        isolated = [0.0, 0.0, 0.0]
        isolated[i] = inputs[i]

        reference = lookup[
            (
                *isolated,
                weight,
                phase
            )
        ]

        isolated_rates.append(
            reference["output_rate"]
        )

    maximum_isolated_rate = max(
        isolated_rates
    )

    summed_isolated_rate = sum(
        isolated_rates
    )

    row["maximum_isolated_rate"] = (
        maximum_isolated_rate
    )

    row["summed_isolated_rate"] = (
        summed_isolated_rate
    )

    row["convergence_gain"] = (
        row["output_rate"]
        - maximum_isolated_rate
    )

    row["nonlinear_rate_difference"] = (
        row["output_rate"]
        - summed_isolated_rate
    )

    row["emergent_activation"] = int(
        row["active_sensors"] >= 2
        and maximum_isolated_rate == 0
        and row["output_rate"] > 0
    )

    row["convergence_reduction"] = int(
        row["output_rate"]
        < maximum_isolated_rate - tolerance
    )


#aggregate phase arrangements
groups = {}

for row in rows:

    key = (
        row["front"],
        row["diagonal"],
        row["side"],
        row["weight"]
    )

    groups.setdefault(key, []).append(row)

summaries = []

excluded = {
    "front",
    "diagonal",
    "side",
    "weight",
    "phase"
}

for key, group in groups.items():

    front, diagonal, side, weight = key

    summary = {
        "front": front,
        "diagonal": diagonal,
        "side": side,
        "weight": weight,
        "trial_count": len(group)
    }

    for metric in group[0]:

        if metric in excluded:
            continue

        values = np.asarray(
            [
                row[metric]
                for row in group
            ],
            dtype=float
        )

        valid = values[
            np.isfinite(values)
        ]

        if len(valid) > 0:

            summary[f"mean_{metric}"] = (
                np.mean(valid)
            )

            summary[f"std_{metric}"] = (
                np.std(valid)
            )

            summary[f"min_{metric}"] = (
                np.min(valid)
            )

            summary[f"max_{metric}"] = (
                np.max(valid)
            )

        else:

            summary[f"mean_{metric}"] = np.nan
            summary[f"std_{metric}"] = np.nan
            summary[f"min_{metric}"] = np.nan
            summary[f"max_{metric}"] = np.nan

    summary["phase_rate_spread"] = (
        summary["max_output_rate"]
        - summary["min_output_rate"]
    )

    summary["activation_percentage"] = (
        100 * summary["mean_activated"]
    )

    summary["emergent_activation_percentage"] = (
        100
        * summary["mean_emergent_activation"]
    )

    summaries.append(summary)


summary_lookup = {
    (
        row["front"],
        row["diagonal"],
        row["side"],
        row["weight"]
    ): row

    for row in summaries
}


#measure response monotonicity
monotonicity = []

for weight in synaptic_weights:

    comparisons = 0
    violations = 0
    maximum_drop = 0.0

    for phase_name in phase_arrangements:

        for inputs in product(
            sensor_values,
            repeat=3
        ):

            current_rate = lookup[
                (
                    *inputs,
                    weight,
                    phase_name
                )
            ]["output_rate"]

            for i in range(3):

                index = sensor_values.index(
                    inputs[i]
                )

                if index == len(sensor_values) - 1:
                    continue

                increased = list(inputs)

                increased[i] = (
                    sensor_values[index + 1]
                )

                increased_rate = lookup[
                    (
                        *increased,
                        weight,
                        phase_name
                    )
                ]["output_rate"]

                comparisons += 1

                drop = (
                    current_rate
                    - increased_rate
                )

                if drop > tolerance:

                    violations += 1

                    maximum_drop = max(
                        maximum_drop,
                        drop
                    )

    monotonicity.append({
        "weight": weight,
        "comparisons": comparisons,
        "violations": violations,
        "violation_percentage":
            100 * violations / comparisons,
        "maximum_rate_drop": maximum_drop
    })


#aggregate performance by synaptic weight
performance = []

for weight in synaptic_weights:

    selected = [
        row for row in rows
        if row["weight"] == weight
    ]

    nonzero = [
        row for row in selected
        if row["active_sensors"] > 0
    ]

    multiple = [
        row for row in selected
        if row["active_sensors"] >= 2
    ]

    selected_summaries = [
        row for row in summaries
        if row["weight"] == weight
    ]

    low_background = [
        row for row in selected
        if max(
            row["front"],
            row["diagonal"],
            row["side"]
        ) <= 0.1
    ]

    single_moderate = [
        row for row in selected
        if row["active_sensors"] == 1
        and max(
            row["front"],
            row["diagonal"],
            row["side"]
        ) == 0.5
    ]

    single_maximum = [
        row for row in selected
        if row["active_sensors"] == 1
        and max(
            row["front"],
            row["diagonal"],
            row["side"]
        ) == 1.0
    ]

    dual_moderate = [
        row for row in selected
        if sorted([
            row["front"],
            row["diagonal"],
            row["side"]
        ]) == [0.0, 0.5, 0.5]
    ]

    triple_moderate = [
        row for row in selected
        if (
            row["front"]
            == row["diagonal"]
            == row["side"]
            == 0.5
        )
    ]

    triple_maximum = [
        row for row in selected
        if (
            row["front"]
            == row["diagonal"]
            == row["side"]
            == 1.0
        )
    ]

    mono = next(
        row for row in monotonicity
        if row["weight"] == weight
    )

    result = {
        "weight": weight,

        "nonzero_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in nonzero
            ]),

        "low_background_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in low_background
            ]),

        "single_moderate_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in single_moderate
            ]),

        "single_maximum_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in single_maximum
            ]),

        "dual_moderate_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in dual_moderate
            ]),

        "triple_moderate_activation_percentage":
            100 * finite_mean([
                row["activated"]
                for row in triple_moderate
            ]),

        "single_moderate_rate":
            finite_mean([
                row["output_rate"]
                for row in single_moderate
            ]),

        "single_maximum_rate":
            finite_mean([
                row["output_rate"]
                for row in single_maximum
            ]),

        "dual_moderate_rate":
            finite_mean([
                row["output_rate"]
                for row in dual_moderate
            ]),

        "triple_moderate_rate":
            finite_mean([
                row["output_rate"]
                for row in triple_moderate
            ]),

        "triple_maximum_rate":
            finite_mean([
                row["output_rate"]
                for row in triple_maximum
            ]),

        "triple_maximum_saturation_percentage":
            100 * finite_mean([
                row["saturated"]
                for row in triple_maximum
            ]),

        "emergent_activation_percentage":
            100 * finite_mean([
                row["emergent_activation"]
                for row in multiple
            ]),

        "convergence_reduction_percentage":
            100 * finite_mean([
                row["convergence_reduction"]
                for row in multiple
            ]),

        "mean_phase_rate_spread":
            finite_mean([
                row["phase_rate_spread"]
                for row in selected_summaries
            ]),

        "maximum_phase_rate_spread":
            finite_max([
                row["phase_rate_spread"]
                for row in selected_summaries
            ]),

        "monotonicity_violation_percentage":
            mono["violation_percentage"],

        "maximum_monotonicity_drop":
            mono["maximum_rate_drop"]
    }

    performance.append(result)


#validate sensor permutation symmetry
permutation_errors = []

for row in rows:

    if row["phase"] != "synchronous":
        continue

    mirror = lookup[
        (
            row["side"],
            row["diagonal"],
            row["front"],
            row["weight"],
            "synchronous"
        )
    ]

    permutation_errors.append(
        abs(
            row["output_rate"]
            - mirror["output_rate"]
        )
    )


#save results
trials_path = (
    script_path.parent
    / "sensory_convergence_trials.csv"
)

summary_path = (
    script_path.parent
    / "sensory_convergence_summary.csv"
)

performance_path = (
    script_path.parent
    / "sensory_convergence_performance.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Total trials:", len(rows))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))

controls = [
    row for row in rows
    if row["active_sensors"] == 0
]

print("Control trials:", len(controls))

print(
    "Control output spikes:",
    sum(
        row["output_spike_count"]
        for row in controls
    )
)

print(
    "Maximum encoding error:",
    max(
        row["maximum_encoding_error"]
        for row in rows
    )
)

print(
    "Theoretical encoding error bound:",
    1 / measurement_duration
)

print(
    "Maximum potential error:",
    max(
        row["maximum_potential_error"]
        for row in rows
    )
)

print(
    "Total spike mismatches:",
    sum(
        row["spike_mismatches"]
        for row in rows
    )
)

print(
    "Maximum current error:",
    max(
        row["current_error"]
        for row in rows
    )
)

print(
    "Maximum permutation error:",
    max(permutation_errors)
)

print(
    "Output spikes without incoming spikes:",
    sum(
        row["output_without_input"]
        for row in rows
    )
)

print(
    "Minimum output rate:",
    min(
        row["output_rate"]
        for row in rows
    )
)

print(
    "Maximum output rate:",
    max(
        row["output_rate"]
        for row in rows
    )
)


#report response strength
print("\n" + "=" * 100)
print("SENSORY RESPONSE STRENGTH")
print("=" * 100)

for row in performance:

    print(
        f"W={row['weight']:5.3f} | "
        f"Single 0.5={row['single_moderate_rate']:6.2f}Hz | "
        f"Single 1.0={row['single_maximum_rate']:6.2f}Hz | "
        f"Dual 0.5={row['dual_moderate_rate']:6.2f}Hz | "
        f"Triple 0.5={row['triple_moderate_rate']:6.2f}Hz | "
        f"Triple 1.0={row['triple_maximum_rate']:6.2f}Hz"
    )


#report activation reliability
print("\n" + "=" * 100)
print("ACTIVATION AND SATURATION")
print("=" * 100)

for row in performance:

    print(
        f"W={row['weight']:5.3f} | "
        f"Background={row['low_background_activation_percentage']:6.1f}% | "
        f"Single moderate={row['single_moderate_activation_percentage']:6.1f}% | "
        f"Single maximum={row['single_maximum_activation_percentage']:6.1f}% | "
        f"Dual moderate={row['dual_moderate_activation_percentage']:6.1f}% | "
        f"Triple moderate={row['triple_moderate_activation_percentage']:6.1f}% | "
        f"Triple saturation={row['triple_maximum_saturation_percentage']:6.1f}%"
    )


#report nonlinear effects
print("\n" + "=" * 100)
print("CONVERGENCE AND PHASE SENSITIVITY")
print("=" * 100)

for row in performance:

    print(
        f"W={row['weight']:5.3f} | "
        f"Emergent={row['emergent_activation_percentage']:6.2f}% | "
        f"Reduction={row['convergence_reduction_percentage']:6.2f}% | "
        f"Mean spread={row['mean_phase_rate_spread']:6.3f}Hz | "
        f"Max spread={row['maximum_phase_rate_spread']:6.3f}Hz | "
        f"Monotonicity violations={row['monotonicity_violation_percentage']:6.2f}% | "
        f"Max drop={row['maximum_monotonicity_drop']:6.3f}Hz"
    )


#report representative spatial summation
print("\n" + "=" * 100)
print("REPRESENTATIVE CONVERGENCE")
print("=" * 100)

representative_weights = [
    1.0, 1.5, 2.0, 2.5, 3.125
]

representative_inputs = [
    (0.1, 0.1, 0.1),
    (0.5, 0.0, 0.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.5, 0.5),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 1.0)
]

for inputs in representative_inputs:

    print(f"\nSensors: {inputs}")

    for weight in representative_weights:

        synchronous = lookup[
            (
                *inputs,
                weight,
                "synchronous"
            )
        ]

        staggered = lookup[
            (
                *inputs,
                weight,
                "staggered_a"
            )
        ]

        print(
            f"W={weight:5.3f} | "
            f"Sync={synchronous['output_rate']:6.2f}Hz | "
            f"Staggered={staggered['output_rate']:6.2f}Hz | "
            f"Sync coincidence={synchronous['coincident_input_percentage']:6.2f}% | "
            f"Staggered coincidence={staggered['coincident_input_percentage']:6.2f}%"
        )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_metric(
    ax,
    metric,
    label
):

    ax.plot(
        [
            row["weight"]
            for row in performance
        ],
        [
            row[metric]
            for row in performance
        ],
        marker="o",
        label=label
    )

    ax.set_xlabel("Sensory synaptic weight")
    ax.grid(alpha=0.3)
    ax.legend()


#graph 1 response strength
fig, ax = plt.subplots(
    figsize=(11, 6)
)

for metric, label in [
    ("single_moderate_rate", "Single moderate"),
    ("single_maximum_rate", "Single maximum"),
    ("dual_moderate_rate", "Dual moderate"),
    ("triple_moderate_rate", "Triple moderate"),
    ("triple_maximum_rate", "Triple maximum")
]:

    plot_metric(ax, metric, label)

ax.set_ylabel("Directional firing rate (Hz)")
ax.set_title("Sensory convergence strength")

save_figure(
    fig,
    "01_response_strength.png"
)


#graph 2 activation and saturation
fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 9)
)

for metric, label in [
    (
        "low_background_activation_percentage",
        "Low background"
    ),
    (
        "single_moderate_activation_percentage",
        "Single moderate"
    ),
    (
        "single_maximum_activation_percentage",
        "Single maximum"
    ),
    (
        "dual_moderate_activation_percentage",
        "Dual moderate"
    ),
    (
        "triple_moderate_activation_percentage",
        "Triple moderate"
    )
]:

    plot_metric(
        axes[0],
        metric,
        label
    )

plot_metric(
    axes[1],
    "triple_maximum_saturation_percentage",
    "Triple maximum saturation"
)

axes[0].set_ylabel("Activation (%)")
axes[1].set_ylabel("Saturation (%)")

save_figure(
    fig,
    "02_activation_and_saturation.png"
)


#graph 3 equal intensity response curves
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for ax, count in zip(
    axes,
    [1, 2, 3]
):

    for weight in representative_weights:

        rates = []

        for intensity in sensor_values:

            inputs = tuple(
                [intensity] * count
                + [0.0] * (3 - count)
            )

            rates.append(
                summary_lookup[
                    (*inputs, weight)
                ]["mean_output_rate"]
            )

        ax.plot(
            sensor_values,
            rates,
            marker="o",
            label=f"W={weight}"
        )

    ax.set_title(
        f"{count} stimulated sensor(s)"
    )

    ax.set_xlabel("Sensor intensity")
    ax.set_ylabel("Output firing rate (Hz)")
    ax.grid(alpha=0.3)
    ax.legend()

save_figure(
    fig,
    "03_intensity_response.png"
)


#graph 4 phase sensitivity
fig, ax = plt.subplots(
    figsize=(10, 6)
)

plot_metric(
    ax,
    "mean_phase_rate_spread",
    "Mean phase spread"
)

plot_metric(
    ax,
    "maximum_phase_rate_spread",
    "Maximum phase spread"
)

ax.set_ylabel("Firing rate spread (Hz)")

save_figure(
    fig,
    "04_phase_sensitivity.png"
)


#graph 5 nonlinear convergence
fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8)
)

plot_metric(
    axes[0],
    "emergent_activation_percentage",
    "Emergent activation"
)

plot_metric(
    axes[0],
    "convergence_reduction_percentage",
    "Convergence reduction"
)

plot_metric(
    axes[1],
    "monotonicity_violation_percentage",
    "Monotonicity violations"
)

axes[0].set_ylabel("Multiple-input trials (%)")
axes[1].set_ylabel("Adjacent comparisons (%)")

save_figure(
    fig,
    "05_nonlinear_convergence.png"
)


#graph 6 representative spike trains
conditions = [
    ((0.5, 0.5, 0.0), 1.5, "synchronous"),
    ((0.5, 0.5, 0.0), 1.5, "staggered_a"),
    ((0.5, 0.5, 0.5), 2.5, "synchronous"),
    ((0.5, 0.5, 0.5), 2.5, "staggered_a")
]

fig, axes = plt.subplots(
    4, 3,
    figsize=(16, 13)
)

display_steps = 64

time = (
    np.arange(display_steps) + 1
) * dt

for i, condition in enumerate(conditions):

    inputs, weight, phase_name = condition

    sensory_spikes = (
        generate_sensory_spikes(
            inputs,
            phase_arrangements[phase_name]
        )
    )

    _, trace = run_trial(
        inputs,
        weight,
        phase_name,
        sensory_spikes
    )

    spike_trains = [
        time[
            sensory_spikes[
                :display_steps, j
            ] == 1
        ]
        for j in range(3)
    ]

    spike_trains.append(
        time[
            trace["output_spikes"][
                :display_steps
            ] == 1
        ]
    )

    axes[i, 0].eventplot(
        spike_trains,
        lineoffsets=[3, 2, 1, 0],
        colors=[
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red"
        ]
    )

    axes[i, 0].set_yticks([0, 1, 2, 3])

    axes[i, 0].set_yticklabels([
        "TURN",
        "Side",
        "Diagonal",
        "Front"
    ])

    axes[i, 1].step(
        time,
        trace["currents"][:display_steps],
        where="post"
    )

    axes[i, 2].plot(
        time,
        trace["potentials"][:display_steps]
    )

    axes[i, 2].axhline(
        threshold,
        color="black",
        linestyle="--"
    )

    axes[i, 0].set_title(
        f"{inputs}, W={weight}, {phase_name}"
    )

    axes[i, 1].set_title("Synaptic current")
    axes[i, 2].set_title("Membrane potential")

    for ax in axes[i]:

        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)

save_figure(
    fig,
    "06_representative_spike_trains.png"
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
