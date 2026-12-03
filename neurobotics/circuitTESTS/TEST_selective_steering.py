
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import product

#configure import path
script_path = Path(__file__).resolve()
sys.path.insert(0, str(script_path.parents[1]))

from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder

#create graph directory
graph_dir = script_path.parent / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)

#simulation parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

#locomotion parameters
drive_current = 3.25
drive_weight = 2.0
baseline_velocity = 3.14

#decoder parameters
window_steps = 10
reference_frequency = 1.0 / dt
max_velocity = 6.28

#experimental durations
baseline_steps = 200
turn_steps = 200
recovery_steps = 200
measurement_steps = 100

tolerance = 1e-10

#experimental parameters
mechanisms = ["inhibition", "excitation"]
directions = ["left", "right"]

turn_currents = [
    0.0, 1.22, 1.35, 1.65, 2.0, 3.25
]

turn_weights = [
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 1.75,
    2.0, 2.25, 2.5, 2.75,
    3.0, 3.25, 3.5, 4.0,
    5.0, 6.0, 8.0
]

phase_offsets = list(range(10))

#neuron indices
DRIVE = 0
TURN = 1
LF = 2
RF = 3


#save numerical results
def save_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#calculate first matching sample latency
def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


#calculate sustained condition latency
def sustained_latency(condition):

    if not condition[-1]:
        return np.nan

    failures = np.flatnonzero(~condition)

    if len(failures) == 0:
        return dt

    return (failures[-1] + 2) * dt


#calculate statistics excluding undefined values
def finite_stat(values, operation):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(operation(values))


#simulate one steering trial
def run_trial(
    mechanism,
    direction,
    turn_current,
    turn_weight,
    phase_offset
):

    turn_start = baseline_steps + phase_offset
    turn_end = turn_start + turn_steps
    total_steps = turn_end + recovery_steps

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(4)
    ]

    #construct the baseline locomotion circuit
    weights = np.zeros((4, 4))

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    #construct the experimental steering connection
    if mechanism == "inhibition":

        target = LF if direction == "left" else RF

        weights[target, TURN] = -turn_weight

    else:

        target = RF if direction == "left" else LF

        weights[target, TURN] = turn_weight

    #initialise motor decoder
    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    previous_spikes = np.zeros(4)

    external_currents = np.zeros(4)
    external_currents[DRIVE] = drive_current

    #allocate recording arrays
    spikes = np.zeros((total_steps, 4))
    potentials = np.zeros((total_steps, 4))
    currents = np.zeros((total_steps, 4))
    velocities = np.zeros((total_steps, 2))

    for t in range(total_steps):

        #apply the controlled turning stimulus
        if turn_start <= t < turn_end:

            external_currents[TURN] = turn_current

        else:

            external_currents[TURN] = 0.0

        #calculate synchronous synaptic input
        total_currents = (
            external_currents
            + weights @ previous_spikes
        )

        current_spikes = np.zeros(4)

        #update all neurons
        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                total_currents[i],
                dt
            )

            current_spikes[i] = spike
            potentials[t, i] = potential

        #decode neural motor activity
        left_velocity, right_velocity, _ = decoder.step(
            int(current_spikes[LF]),
            0,
            int(current_spikes[RF]),
            0
        )

        spikes[t] = current_spikes
        currents[t] = total_currents

        velocities[t] = [
            left_velocity,
            right_velocity
        ]

        previous_spikes = current_spikes.copy()

    #define measurement intervals
    baseline_slice = slice(
        turn_start - measurement_steps,
        turn_start
    )

    steady_slice = slice(
        turn_end - measurement_steps,
        turn_end
    )

    recovered_slice = slice(
        total_steps - measurement_steps,
        total_steps
    )

    turn_slice = slice(turn_start, turn_end)
    recovery_slice = slice(turn_end, total_steps)

    #calculate differential wheel activity
    differential = (
        velocities[:, 1] - velocities[:, 0]
    )

    #normalise the sign to the requested direction
    direction_sign = 1 if direction == "left" else -1

    directed_differential = (
        direction_sign * differential
    )

    mean_left = np.mean(
        velocities[steady_slice, 0]
    )

    mean_right = np.mean(
        velocities[steady_slice, 1]
    )

    mean_difference = np.mean(
        differential[steady_slice]
    )

    mean_directed_difference = np.mean(
        directed_differential[steady_slice]
    )

    steering_active = (
        mean_directed_difference > tolerance
    )

    #measure turning onset
    first_turn = first_latency(
        directed_differential[turn_slice]
        > tolerance
    )

    #measure rise to steady turning strength
    if steering_active:

        rise_90 = first_latency(
            directed_differential[turn_slice]
            >= 0.9 * mean_directed_difference
            - tolerance
        )

    else:

        rise_90 = np.nan

    #measure correct and incorrect steering samples
    steady_directed = directed_differential[
        steady_slice
    ]

    correct_percentage = (
        100.0 * np.mean(
            steady_directed > tolerance
        )
    )

    wrong_percentage = (
        100.0 * np.mean(
            steady_directed < -tolerance
        )
    )

    neutral_percentage = (
        100.0 * np.mean(
            np.abs(steady_directed) <= tolerance
        )
    )

    #measure recovery of both forward wheel commands
    recovered_condition = np.all(
        np.abs(
            velocities[recovery_slice]
            - baseline_velocity
        ) <= 0.1 * baseline_velocity + tolerance,
        axis=1
    )

    first_recovery = first_latency(
        recovered_condition
    )

    sustained_recovery = sustained_latency(
        recovered_condition
    )

    #measure residual steering
    residual_signed = (
        np.sum(differential[recovery_slice]) * dt
    )

    residual_absolute = (
        np.sum(
            np.abs(differential[recovery_slice])
        ) * dt
    )

    #identify the motor that should remain unaffected
    unaffected_motor = RF if target == LF else LF

    unaffected_column = (
        0 if unaffected_motor == LF else 1
    )

    unaffected_velocity_error = np.max(
        np.abs(
            velocities[turn_start:, unaffected_column]
            - baseline_velocity
        )
    )

    #validate the control conditions
    is_control = (
        turn_current == 0.0
        or turn_weight == 0.0
    )

    control_error = np.nan

    if is_control:

        control_error = np.max(
            np.abs(
                velocities[turn_start:]
                - baseline_velocity
            )
        )

    measurement_duration = measurement_steps * dt

    result = {
        "mechanism": mechanism,
        "direction": direction,
        "turn_current": turn_current,
        "turn_weight_magnitude": turn_weight,
        "signed_turn_weight": weights[target, TURN],
        "phase_offset": phase_offset,
        "turn_start_time": turn_start * dt,
        "turn_end_time": turn_end * dt,
        "drive_rate": (
            np.sum(spikes[steady_slice, DRIVE])
            / measurement_duration
        ),
        "turn_rate": (
            np.sum(spikes[steady_slice, TURN])
            / measurement_duration
        ),
        "lf_rate": (
            np.sum(spikes[steady_slice, LF])
            / measurement_duration
        ),
        "rf_rate": (
            np.sum(spikes[steady_slice, RF])
            / measurement_duration
        ),
        "mean_left_velocity": mean_left,
        "mean_right_velocity": mean_right,
        "left_velocity_std": np.std(
            velocities[steady_slice, 0]
        ),
        "right_velocity_std": np.std(
            velocities[steady_slice, 1]
        ),
        "mean_differential": mean_difference,
        "mean_directed_differential": (
            mean_directed_difference
        ),
        "differential_std": np.std(
            differential[steady_slice]
        ),
        "minimum_directed_differential": np.min(
            steady_directed
        ),
        "maximum_directed_differential": np.max(
            steady_directed
        ),
        "normalised_steering": (
            mean_difference / max_velocity
        ),
        "forward_velocity_retention": (
            100.0 * (mean_left + mean_right)
            / (2.0 * baseline_velocity)
        ),
        "steering_active": steering_active,
        "correct_direction_percentage": (
            correct_percentage
        ),
        "wrong_direction_percentage": (
            wrong_percentage
        ),
        "neutral_percentage": neutral_percentage,
        "first_turn_latency": first_turn,
        "rise_90_latency": rise_90,
        "first_recovery_latency": first_recovery,
        "sustained_recovery_latency": (
            sustained_recovery
        ),
        "residual_signed_wheel_difference": (
            residual_signed
        ),
        "residual_absolute_wheel_difference": (
            residual_absolute
        ),
        "target_minimum_potential": np.min(
            potentials[turn_slice, target]
        ),
        "target_maximum_potential": np.max(
            potentials[turn_slice, target]
        ),
        "baseline_velocity_error": np.max(
            np.abs(
                velocities[baseline_slice]
                - baseline_velocity
            )
        ),
        "recovery_velocity_error": np.max(
            np.abs(
                velocities[recovered_slice]
                - baseline_velocity
            )
        ),
        "unaffected_velocity_error": (
            unaffected_velocity_error
        ),
        "drive_spike_mismatches": np.count_nonzero(
            spikes[:, DRIVE] != 1
        ),
        "minimum_wheel_velocity": np.min(
            velocities
        ),
        "maximum_wheel_velocity": np.max(
            velocities
        ),
        "is_control": is_control,
        "control_velocity_error": control_error
    }

    traces = {
        "time": np.arange(1, total_steps + 1) * dt,
        "spikes": spikes,
        "potentials": potentials,
        "currents": currents,
        "velocities": velocities,
        "differential": differential,
        "turn_start": turn_start,
        "turn_end": turn_end
    }

    return result, traces


#aggregate results across onset offsets
def summarise_trials(trials):

    first = trials[0]

    summary = {
        "mechanism": first["mechanism"],
        "direction": first["direction"],
        "turn_current": first["turn_current"],
        "turn_weight_magnitude": (
            first["turn_weight_magnitude"]
        ),
        "phase_trials": len(trials),
        "steering_probability": (
            100.0 * np.mean([
                r["steering_active"]
                for r in trials
            ])
        ),
        "wrong_direction_free_probability": (
            100.0 * np.mean([
                r["wrong_direction_percentage"]
                <= tolerance
                for r in trials
            ])
        ),
        "recovery_probability": (
            100.0 * np.mean([
                np.isfinite(
                    r["sustained_recovery_latency"]
                )
                for r in trials
            ])
        )
    }

    metrics = [
        "turn_rate",
        "lf_rate",
        "rf_rate",
        "mean_left_velocity",
        "mean_right_velocity",
        "mean_directed_differential",
        "differential_std",
        "minimum_directed_differential",
        "maximum_directed_differential",
        "normalised_steering",
        "forward_velocity_retention",
        "correct_direction_percentage",
        "wrong_direction_percentage",
        "neutral_percentage",
        "first_turn_latency",
        "rise_90_latency",
        "first_recovery_latency",
        "sustained_recovery_latency",
        "residual_signed_wheel_difference",
        "residual_absolute_wheel_difference",
        "target_minimum_potential",
        "target_maximum_potential",
        "recovery_velocity_error"
    ]

    for metric in metrics:

        values = [r[metric] for r in trials]

        for name, operation in [
            ("mean", np.mean),
            ("std", np.std),
            ("min", np.min),
            ("max", np.max)
        ]:

            summary[f"{name}_{metric}"] = finite_stat(
                values,
                operation
            )

    return summary


#execute parameter sweep
all_results = []
summary_results = []

print("=" * 110)
print("SELECTIVE NEURAL STEERING PARAMETER SWEEP")
print("=" * 110)

for mechanism, direction in product(
    mechanisms,
    directions
):

    print(f"\nRunning {mechanism} | {direction}")

    for current, weight in product(
        turn_currents,
        turn_weights
    ):

        phase_results = []

        for offset in phase_offsets:

            result, _ = run_trial(
                mechanism,
                direction,
                current,
                weight,
                offset
            )

            all_results.append(result)
            phase_results.append(result)

        summary_results.append(
            summarise_trials(phase_results)
        )

    print("Completed 1140 trials")

#save results
trial_csv = (
    script_path.parent
    / "selective_steering_trials.csv"
)

summary_csv = (
    script_path.parent
    / "selective_steering_summary.csv"
)

save_csv(trial_csv, all_results)
save_csv(summary_csv, summary_results)

#construct trial lookup
trial_lookup = {
    (
        r["mechanism"],
        r["direction"],
        r["turn_current"],
        r["turn_weight_magnitude"],
        r["phase_offset"]
    ): r
    for r in all_results
}

#validate mirrored steering responses
mirror_error = 0.0
mirror_latency_error = 0.0
mirror_nan_mismatches = 0

for mechanism, current, weight, offset in product(
    mechanisms,
    turn_currents,
    turn_weights,
    phase_offsets
):

    left = trial_lookup[
        (mechanism, "left", current, weight, offset)
    ]

    right = trial_lookup[
        (mechanism, "right", current, weight, offset)
    ]

    mirror_error = max(
        mirror_error,
        abs(
            left["mean_left_velocity"]
            - right["mean_right_velocity"]
        ),
        abs(
            left["mean_right_velocity"]
            - right["mean_left_velocity"]
        )
    )

    for metric in [
        "first_turn_latency",
        "rise_90_latency",
        "sustained_recovery_latency"
    ]:

        a = left[metric]
        b = right[metric]

        if np.isfinite(a) and np.isfinite(b):

            mirror_latency_error = max(
                mirror_latency_error,
                abs(a - b)
            )

        elif np.isfinite(a) != np.isfinite(b):

            mirror_nan_mismatches += 1


#construct summary lookup
lookup = {
    (
        r["mechanism"],
        r["direction"],
        r["turn_current"],
        r["turn_weight_magnitude"]
    ): r
    for r in summary_results
}


#graph one representative steering responses
representative_cases = [
    ("inhibition", "left", 3.25, 0.5, 0),
    ("inhibition", "left", 3.25, 1.25, 0),
    ("excitation", "left", 3.25, 1.25, 0),
    ("excitation", "left", 1.65, 2.5, 0)
]

fig, axes = plt.subplots(
    len(representative_cases),
    3,
    figsize=(17, 13)
)

for row, case in enumerate(representative_cases):

    result, traces = run_trial(*case)

    time = traces["time"]
    onset = traces["turn_start"] * dt
    release = traces["turn_end"] * dt

    for i, name in enumerate(
        ["DRIVE", "TURN", "LF", "RF"]
    ):

        spike_times = time[
            traces["spikes"][:, i] == 1
        ]

        axes[row, 0].eventplot(
            spike_times,
            lineoffsets=i,
            linelengths=0.7,
            colors=f"C{i}"
        )

    axes[row, 0].set_yticks(
        range(4),
        ["DRIVE", "TURN", "LF", "RF"]
    )

    axes[row, 0].set_title(
        f"{case[0]} | I={case[2]} | w={case[3]}"
    )

    axes[row, 1].plot(
        time,
        traces["potentials"][:, LF],
        label="LF"
    )

    axes[row, 1].plot(
        time,
        traces["potentials"][:, RF],
        label="RF",
        alpha=0.7
    )

    axes[row, 1].axhline(
        threshold,
        linestyle="--"
    )

    axes[row, 1].set_title("Membrane potentials")
    axes[row, 1].legend()

    axes[row, 2].step(
        time,
        traces["velocities"][:, 0],
        where="post",
        label="Left"
    )

    axes[row, 2].step(
        time,
        traces["velocities"][:, 1],
        where="post",
        label="Right"
    )

    axes[row, 2].set_title("Wheel velocities")
    axes[row, 2].set_ylabel("Velocity (rad/s)")
    axes[row, 2].legend()

    for ax in axes[row]:

        ax.axvspan(
            onset,
            release,
            color="orange",
            alpha=0.1
        )

        ax.set_xlim(onset - 0.5, release + 1.0)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    graph_dir / "01_representative_responses.png",
    dpi=300,
    bbox_inches="tight"
)


#generate heatmaps
def plot_heatmaps(metrics, filename):

    fig, axes = plt.subplots(
        len(mechanisms),
        len(metrics),
        figsize=(6 * len(metrics), 9),
        squeeze=False
    )

    for col, (metric, title) in enumerate(metrics):

        finite_values = [
            r[metric]
            for r in summary_results
            if np.isfinite(r[metric])
        ]

        vmin = min(finite_values, default=0.0)
        vmax = max(finite_values, default=1.0)

        if vmin == vmax:
            vmax = vmin + 1.0

        for row, mechanism in enumerate(mechanisms):

            matrix = np.array([
                [
                    lookup[
                        (
                            mechanism,
                            "left",
                            current,
                            weight
                        )
                    ][metric]
                    for weight in turn_weights
                ]
                for current in turn_currents
            ])

            ax = axes[row, col]

            image = ax.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax
            )

            ax.set_xticks(
                range(len(turn_weights)),
                turn_weights,
                rotation=90,
                fontsize=8
            )

            ax.set_yticks(
                range(len(turn_currents)),
                turn_currents
            )

            ax.set_xlabel("Weight magnitude")
            ax.set_ylabel("Stimulus current")

            ax.set_title(
                f"{mechanism}: {title}"
            )

            fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph two steering strength and consistency
plot_heatmaps(
    [
        (
            "mean_mean_directed_differential",
            "Steering strength (rad/s)"
        ),
        (
            "mean_differential_std",
            "Steering variability (rad/s)"
        ),
        (
            "steering_probability",
            "Active phases (%)"
        )
    ],
    "02_steering_strength_heatmaps.png"
)


#graph three movement characteristics
plot_heatmaps(
    [
        (
            "mean_forward_velocity_retention",
            "Forward velocity retention (%)"
        ),
        (
            "mean_correct_direction_percentage",
            "Correct direction samples (%)"
        ),
        (
            "mean_wrong_direction_percentage",
            "Wrong direction samples (%)"
        )
    ],
    "03_movement_characteristics.png"
)


#graph four response and recovery
plot_heatmaps(
    [
        (
            "max_first_turn_latency",
            "Worst successful onset (s)"
        ),
        (
            "max_sustained_recovery_latency",
            "Worst successful recovery (s)"
        ),
        (
            "max_residual_absolute_wheel_difference",
            "Residual wheel difference (rad)"
        )
    ],
    "04_response_and_recovery.png"
)


#graph five continuous stimulus comparison
fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for mechanism in mechanisms:

    subset = [
        lookup[(mechanism, "left", 3.25, weight)]
        for weight in turn_weights
    ]

    for ax, metric, title in [
        (
            axes[0, 0],
            "mean_mean_directed_differential",
            "Steering strength"
        ),
        (
            axes[0, 1],
            "mean_forward_velocity_retention",
            "Forward velocity retention"
        ),
        (
            axes[1, 0],
            "mean_differential_std",
            "Steering variability"
        ),
        (
            axes[1, 1],
            "max_sustained_recovery_latency",
            "Worst recovery latency"
        )
    ]:

        ax.plot(
            turn_weights,
            [r[metric] for r in subset],
            marker="o",
            label=mechanism
        )

        ax.set_title(title)
        ax.set_xlabel("Weight magnitude")
        ax.grid(alpha=0.25)
        ax.legend()

axes[0, 0].set_ylabel("rad/s")
axes[0, 1].set_ylabel("%")
axes[1, 0].set_ylabel("rad/s")
axes[1, 1].set_ylabel("s")

fig.tight_layout()

fig.savefig(
    graph_dir / "05_continuous_stimulus_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


#graph six phase sensitivity
phase_sensitive = [
    r for r in summary_results
    if r["direction"] == "left"
    and (
        r["max_mean_directed_differential"]
        - r["min_mean_directed_differential"]
    ) > tolerance
]

phase_sensitive.sort(
    key=lambda r: (
        r["max_mean_directed_differential"]
        - r["min_mean_directed_differential"]
    ),
    reverse=True
)

selected = phase_sensitive[:6]

fig, axes = plt.subplots(
    max(1, len(selected)),
    1,
    figsize=(11, 3 * max(1, len(selected))),
    squeeze=False
)

for row, summary in enumerate(selected):

    subset = [
        trial_lookup[
            (
                summary["mechanism"],
                "left",
                summary["turn_current"],
                summary["turn_weight_magnitude"],
                offset
            )
        ]
        for offset in phase_offsets
    ]

    ax = axes[row, 0]

    ax.plot(
        phase_offsets,
        [
            r["mean_directed_differential"]
            for r in subset
        ],
        marker="o"
    )

    ax.set_title(
        f"{summary['mechanism']} | "
        f"I={summary['turn_current']} | "
        f"w={summary['turn_weight_magnitude']}"
    )

    ax.set_xlabel("Onset offset")
    ax.set_ylabel("Steering strength (rad/s)")
    ax.set_xticks(phase_offsets)
    ax.grid(alpha=0.25)

if not selected:

    axes[0, 0].text(
        0.5, 0.5,
        "No phase-sensitive configurations",
        ha="center",
        va="center",
        transform=axes[0, 0].transAxes
    )

fig.tight_layout()

fig.savefig(
    graph_dir / "06_phase_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)


#print validation results
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

controls = [
    r for r in all_results
    if r["is_control"]
]

print("Total trials:", len(all_results))
print("Parameter combinations:", len(summary_results))
print("Control trials:", len(controls))

print(
    "Maximum control velocity error:",
    max(r["control_velocity_error"] for r in controls)
)

print(
    "Maximum baseline velocity error:",
    max(r["baseline_velocity_error"] for r in all_results)
)

print(
    "Maximum unaffected wheel error:",
    max(r["unaffected_velocity_error"] for r in all_results)
)

print(
    "Maximum recovery velocity error:",
    max(r["recovery_velocity_error"] for r in all_results)
)

print(
    "Total drive spike mismatches:",
    sum(r["drive_spike_mismatches"] for r in all_results)
)

print("Maximum mirrored velocity error:", mirror_error)
print("Maximum mirrored latency error:", mirror_latency_error)
print("Mirrored undefined latency mismatches:", mirror_nan_mismatches)

print(
    "Minimum wheel velocity:",
    min(r["minimum_wheel_velocity"] for r in all_results)
)

print(
    "Maximum wheel velocity:",
    max(r["maximum_wheel_velocity"] for r in all_results)
)

print(
    "Trials with incorrect steady steering samples:",
    sum(
        r["wrong_direction_percentage"] > tolerance
        for r in all_results
    )
)

print(
    "Phase-sensitive leftward configurations:",
    len(phase_sensitive)
)


#print continuous stimulus results
print("\n" + "=" * 110)
print("CONTINUOUS STIMULUS COMPARISON")
print("=" * 110)

for mechanism in mechanisms:

    print(f"\nMechanism: {mechanism}")

    for weight in turn_weights:

        r = lookup[
            (mechanism, "left", 3.25, weight)
        ]

        print(
            f"Weight: {weight:5.2f} | "
            f"LF: {r['mean_mean_left_velocity']:6.3f} | "
            f"RF: {r['mean_mean_right_velocity']:6.3f} | "
            f"Steering: "
            f"{r['mean_mean_directed_differential']:6.3f} | "
            f"Std: {r['mean_differential_std']:6.3f} | "
            f"Forward: "
            f"{r['mean_forward_velocity_retention']:6.2f}% | "
            f"Recovery: "
            f"{r['max_sustained_recovery_latency']:6.3f}"
        )


#print robust steering configurations
for mechanism in mechanisms:

    robust = [
        r for r in summary_results
        if r["mechanism"] == mechanism
        and r["direction"] == "left"
        and r["steering_probability"] == 100.0
        and r["wrong_direction_free_probability"] == 100.0
        and r["recovery_probability"] == 100.0
        and r["max_recovery_velocity_error"] <= tolerance
    ]

    print("\n" + "=" * 110)
    print(f"ROBUST CONFIGURATIONS: {mechanism}")
    print("=" * 110)

    print("Total robust configurations:", len(robust))

    #identify representative weak moderate and strong responses
    for target_strength in [0.628, 1.256, 1.884, 3.14]:

        ranked = sorted(
            robust,
            key=lambda r: (
                abs(
                    r["mean_mean_directed_differential"]
                    - target_strength
                ),
                r["max_differential_std"],
                r["max_first_turn_latency"],
                r["max_sustained_recovery_latency"],
                r["turn_weight_magnitude"]
            )
        )

        print(f"\nTarget steering strength: {target_strength:.3f}")

        for r in ranked[:3]:

            print(
                f"Current: {r['turn_current']:5.2f} | "
                f"Weight: {r['turn_weight_magnitude']:5.2f} | "
                f"Steering: "
                f"{r['mean_mean_directed_differential']:6.3f} | "
                f"Std: {r['max_differential_std']:6.3f} | "
                f"Forward: "
                f"{r['mean_forward_velocity_retention']:6.2f}% | "
                f"Onset: {r['max_first_turn_latency']:6.3f} | "
                f"Recovery: "
                f"{r['max_sustained_recovery_latency']:6.3f}"
            )

print(f"\nSaved: {trial_csv}")
print(f"Saved: {summary_csv}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
