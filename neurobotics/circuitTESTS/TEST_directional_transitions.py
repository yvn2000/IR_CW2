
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
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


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

max_velocity = 6.28
reference_frequency = 1 / dt
window_steps = 10

drive_current = 3.25
drive_weight = 2.0
baseline_velocity = 3.14

tolerance = 1e-9


#neuron indices
DRIVE = 0
TURN_L = 1
TURN_R = 2
LF = 3
LR = 4
RF = 5
RR = 6

neuron_count = 7


#motor architectures
architectures = {
    "FI": {
        "inhibition": 1.25,
        "forward_excitation": 0.0,
        "reverse_excitation": 0.0
    },
    "FE": {
        "inhibition": 0.0,
        "forward_excitation": 1.25,
        "reverse_excitation": 0.0
    },
    "RE": {
        "inhibition": 0.0,
        "forward_excitation": 0.0,
        "reverse_excitation": 3.25
    },
    "CT": {
        "inhibition": 1.25,
        "forward_excitation": 0.0,
        "reverse_excitation": 2.5
    }
}


#experimental parameters
competition_weights = [
    0.0, 1.0, 1.5, 2.0,
    2.5, 4.0, 8.0
]

phase_offsets = list(range(10))

directions = ["left", "right"]

baseline_steps = 200
initial_steps = 200
transition_steps = 200
recovery_steps = 200

measurement_steps = 100


#transition scenarios
scenarios = {
    "A": {
        "name": "complete reversal",
        "initial": (3.25, 0.0),
        "changed": (0.0, 3.25)
    },
    "B": {
        "name": "stronger competitor",
        "initial": (1.65, 0.0),
        "changed": (1.65, 3.25)
    },
    "C": {
        "name": "strength reversal",
        "initial": (2.0, 1.65),
        "changed": (1.65, 2.0)
    },
    "D": {
        "name": "equal competitor",
        "initial": (2.0, 0.0),
        "changed": (2.0, 2.0)
    },
    "E": {
        "name": "winner removal",
        "initial": (3.25, 1.65),
        "changed": (0.0, 1.65)
    },
    "F": {
        "name": "slightly stronger competitor",
        "initial": (1.65, 0.0),
        "changed": (1.65, 2.0)
    }
}


def create_weights(
    architecture,
    competition_weight
):

    parameters = architectures[architecture]

    weights = np.zeros(
        (neuron_count, neuron_count)
    )

    #tonic drive
    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    #forward inhibition
    weights[LF, TURN_L] = (
        -parameters["inhibition"]
    )

    weights[RF, TURN_R] = (
        -parameters["inhibition"]
    )

    #forward excitation
    weights[RF, TURN_L] = (
        parameters["forward_excitation"]
    )

    weights[LF, TURN_R] = (
        parameters["forward_excitation"]
    )

    #reverse excitation
    weights[LR, TURN_L] = (
        parameters["reverse_excitation"]
    )

    weights[RR, TURN_R] = (
        parameters["reverse_excitation"]
    )

    #mutual inhibition
    weights[TURN_L, TURN_R] = (
        -competition_weight
    )

    weights[TURN_R, TURN_L] = (
        -competition_weight
    )

    return weights


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def sustained_latency(condition):

    if not condition[-1]:
        return np.nan

    failures = np.flatnonzero(~condition)

    if len(failures) == 0:
        return dt

    return (failures[-1] + 2) * dt


def finite_mean(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return np.mean(values)


def finite_max(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return np.max(values)


def classify_direction(value):

    if value > tolerance:
        return 1

    if value < -tolerance:
        return -1

    return 0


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


def run_trial(
    architecture,
    competition_weight,
    scenario,
    direction,
    offset,
    simultaneous_reference=False
):

    weights = create_weights(
        architecture,
        competition_weight
    )

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(neuron_count)
    ]

    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    initial = scenarios[scenario]["initial"]
    changed = scenarios[scenario]["changed"]

    if direction == "right":

        initial = initial[::-1]
        changed = changed[::-1]

    #remove initial directional history for reference trials
    if simultaneous_reference:
        initial = (0.0, 0.0)

    baseline_end = baseline_steps + offset

    transition_start = (
        baseline_end + initial_steps
    )

    transition_end = (
        transition_start + transition_steps
    )

    total_steps = (
        transition_end + recovery_steps
    )

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=int
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros(
        (total_steps, 2)
    )

    external_currents = np.zeros(
        (total_steps, 2)
    )

    motor_overlap = np.zeros(total_steps)

    previous_spikes = np.zeros(
        neuron_count,
        dtype=int
    )

    decoder_error = 0.0

    #simulate synchronous neural dynamics
    for t in range(total_steps):

        external = np.zeros(neuron_count)

        external[DRIVE] = drive_current

        if baseline_end <= t < transition_start:

            external[TURN_L] = initial[0]
            external[TURN_R] = initial[1]

        elif transition_start <= t < transition_end:

            external[TURN_L] = changed[0]
            external[TURN_R] = changed[1]

        external_currents[t] = [
            external[TURN_L],
            external[TURN_R]
        ]

        currents = (
            external
            + weights @ previous_spikes
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                currents[i],
                dt
            )

            spikes[t, i] = int(spike)
            potentials[t, i] = potential

        previous_spikes = spikes[t].copy()

        left, right, diagnostics = decoder.step(
            int(spikes[t, LF]),
            int(spikes[t, LR]),
            int(spikes[t, RF]),
            int(spikes[t, RR])
        )

        velocities[t] = [left, right]

        expected_left = max_velocity * (
            diagnostics["lf_activation"]
            - diagnostics["lr_activation"]
        )

        expected_right = max_velocity * (
            diagnostics["rf_activation"]
            - diagnostics["rr_activation"]
        )

        decoder_error = max(
            decoder_error,
            abs(left - expected_left),
            abs(right - expected_right)
        )

        motor_overlap[t] = (
            min(
                diagnostics["lf_activation"],
                diagnostics["lr_activation"]
            )
            + min(
                diagnostics["rf_activation"],
                diagnostics["rr_activation"]
            )
        )

    steering = (
        velocities[:, 1]
        - velocities[:, 0]
    )

    forward = np.mean(
        velocities,
        axis=1
    )

    initial_slice = slice(
        transition_start - measurement_steps,
        transition_start
    )

    final_slice = slice(
        transition_end - measurement_steps,
        transition_end
    )

    transition_slice = slice(
        transition_start,
        transition_end
    )

    recovery_slice = slice(
        transition_end,
        total_steps
    )

    initial_direction = (
        1 if direction == "left" else -1
    )

    expected_direction = classify_direction(
        changed[0] - changed[1]
    )

    old_neuron = (
        TURN_L
        if initial_direction == 1
        else TURN_R
    )

    new_neuron = (
        TURN_R
        if initial_direction == 1
        else TURN_L
    )

    #measure initial and final neural activity
    initial_rates = (
        np.mean(
            spikes[initial_slice],
            axis=0
        ) / dt
    )

    final_rates = (
        np.mean(
            spikes[final_slice],
            axis=0
        ) / dt
    )

    old_rate = final_rates[old_neuron]
    new_rate = final_rates[new_neuron]

    initial_steering = np.mean(
        steering[initial_slice]
    )

    final_steering = np.mean(
        steering[final_slice]
    )

    final_forward = np.mean(
        forward[final_slice]
    )

    actual_direction = classify_direction(
        final_steering
    )

    neural_direction = classify_direction(
        final_rates[TURN_L]
        - final_rates[TURN_R]
    )

    transition_steering = steering[
        transition_slice
    ]

    transition_forward = forward[
        transition_slice
    ]

    #measure direction reversal
    directed_steering = (
        -initial_direction
        * transition_steering
    )

    first_new_spike = first_latency(
        spikes[
            transition_slice,
            new_neuron
        ] == 1
    )

    first_reversal = first_latency(
        directed_steering > tolerance
    )

    sustained_reversal = sustained_latency(
        directed_steering > tolerance
    )

    #measure old direction persistence
    old_direction_area = np.sum(
        np.maximum(
            -directed_steering,
            0
        )
    ) * dt

    new_direction_area = np.sum(
        np.maximum(
            directed_steering,
            0
        )
    ) * dt

    #measure recovery
    recovery_velocities = velocities[
        recovery_slice
    ]

    exact_recovery = sustained_latency(
        np.all(
            np.abs(
                recovery_velocities
                - baseline_velocity
            ) <= tolerance,
            axis=1
        )
    )

    final_recovery_error = np.max(
        np.abs(
            velocities[-measurement_steps:]
            - baseline_velocity
        )
    )

    baseline_error = np.max(
        np.abs(
            velocities[
                baseline_end - measurement_steps:
                baseline_end
            ] - baseline_velocity
        )
    )

    #validate tonic drive
    drive_mismatches = np.count_nonzero(
        spikes[:, DRIVE] != 1
    )

    #validate unused reverse neurons
    inactive_reverse_spikes = 0

    if architectures[architecture][
        "reverse_excitation"
    ] == 0:

        inactive_reverse_spikes = int(
            np.sum(spikes[:, [LR, RR]])
        )

    #classify final competition
    correct_wta = int(
        expected_direction != 0
        and neural_direction == expected_direction
        and min(
            final_rates[TURN_L],
            final_rates[TURN_R]
        ) <= tolerance
    )

    wrong_wta = int(
        expected_direction != 0
        and neural_direction == -expected_direction
        and min(
            final_rates[TURN_L],
            final_rates[TURN_R]
        ) <= tolerance
    )

    row = {
        "architecture": architecture,
        "competition_weight": competition_weight,
        "scenario": scenario,
        "direction": direction,
        "phase_offset": offset,
        "expected_direction": expected_direction,
        "actual_direction": actual_direction,
        "neural_direction": neural_direction,

        "initial_left_rate":
            initial_rates[TURN_L],

        "initial_right_rate":
            initial_rates[TURN_R],

        "final_left_rate":
            final_rates[TURN_L],

        "final_right_rate":
            final_rates[TURN_R],

        "old_neuron_rate": old_rate,
        "new_neuron_rate": new_rate,

        "initial_steering": initial_steering,
        "final_steering": final_steering,
        "final_forward": final_forward,

        "initial_direction_correct": int(
            classify_direction(
                initial_steering
            ) == initial_direction
        ),

        "correct_motor_direction": int(
            actual_direction == expected_direction
        ),

        "correct_neural_direction": int(
            neural_direction == expected_direction
        ),

        "correct_wta": correct_wta,
        "wrong_wta": wrong_wta,

        "old_winner_retained": int(
            neural_direction == initial_direction
        ),

        "old_motor_direction_retained": int(
            actual_direction == initial_direction
        ),

        "first_new_spike_latency":
            first_new_spike,

        "first_reversal_latency":
            first_reversal,

        "sustained_reversal_latency":
            sustained_reversal,

        "old_direction_area":
            old_direction_area,

        "new_direction_area":
            new_direction_area,

        "final_steering_std": np.std(
            steering[final_slice]
        ),

        "final_forward_std": np.std(
            forward[final_slice]
        ),

        "final_stationary_percentage":
            100 * np.mean(
                np.all(
                    np.abs(
                        velocities[final_slice]
                    ) <= tolerance,
                    axis=1
                )
            ),

        "final_backward_percentage":
            100 * np.mean(
                forward[final_slice]
                < -tolerance
            ),

        "transition_backward_area":
            np.sum(
                np.maximum(
                    -transition_forward,
                    0
                )
            ) * dt,

        "mean_transition_overlap":
            np.mean(
                motor_overlap[transition_slice]
            ),

        "minimum_new_neuron_potential":
            np.min(
                potentials[
                    transition_slice,
                    new_neuron
                ]
            ),

        "exact_recovery_latency":
            exact_recovery,

        "baseline_error": baseline_error,

        "final_recovery_error":
            final_recovery_error,

        "decoder_error": decoder_error,

        "drive_mismatches":
            drive_mismatches,

        "inactive_reverse_spikes":
            inactive_reverse_spikes,

        "minimum_velocity":
            np.min(velocities),

        "maximum_velocity":
            np.max(velocities)
    }

    trace = {
        "time": (
            np.arange(total_steps)
            - transition_start
        ) * dt,

        "spikes": spikes,
        "potentials": potentials,
        "velocities": velocities,
        "steering": steering,
        "forward": forward,
        "external_currents": external_currents
    }

    return row, trace


#run main experiments and simultaneous references
rows = []
references = {}
reference_rows = []

expected_trials = (
    len(architectures)
    * len(competition_weights)
    * len(scenarios)
    * len(directions)
    * len(phase_offsets)
)

print("=" * 100)
print("DIRECTIONAL TRANSITIONS")
print("=" * 100)

print(f"Expected transition trials: {expected_trials}")
print(f"Expected reference trials: {expected_trials}")


for architecture in architectures:

    print(f"\nRunning {architecture}")

    for weight in competition_weights:

        for scenario, direction, offset in product(
            scenarios,
            directions,
            phase_offsets
        ):

            row, trace = run_trial(
                architecture,
                weight,
                scenario,
                direction,
                offset
            )

            #compare against identical final inputs without prior stimulation
            reference, _ = run_trial(
                architecture,
                weight,
                scenario,
                direction,
                offset,
                simultaneous_reference=True
            )

            key = (
                architecture,
                weight,
                scenario,
                direction,
                offset
            )

            references[key] = reference
            reference_rows.append(reference)

            row["reference_steering"] = (
                reference["final_steering"]
            )

            row["reference_forward"] = (
                reference["final_forward"]
            )

            row["reference_neural_direction"] = (
                reference["neural_direction"]
            )

            row["reference_motor_direction"] = (
                reference["actual_direction"]
            )

            row["reference_correct_motor"] = (
                reference["correct_motor_direction"]
            )

            row["reference_correct_neural"] = (
                reference["correct_neural_direction"]
            )

            row["history_motor_direction_change"] = int(
                row["actual_direction"]
                != reference["actual_direction"]
            )

            row["history_neural_direction_change"] = int(
                row["neural_direction"]
                != reference["neural_direction"]
            )

            row["history_steering_difference"] = (
                row["final_steering"]
                - reference["final_steering"]
            )

            row["history_forward_difference"] = (
                row["final_forward"]
                - reference["final_forward"]
            )

            row["history_induced_motor_failure"] = int(
                row["correct_motor_direction"] == 0
                and reference["correct_motor_direction"] == 1
            )

            row["history_induced_neural_failure"] = int(
                row["correct_neural_direction"] == 0
                and reference["correct_neural_direction"] == 1
            )

            rows.append(row)

        print(
            f"  W={weight:4.1f} | "
            f"Completed={len(rows)}/{expected_trials}"
        )


#validate mirrored configurations
lookup = {
    (
        row["architecture"],
        row["competition_weight"],
        row["scenario"],
        row["direction"],
        row["phase_offset"]
    ): row
    for row in rows
}

mirror_errors = []

for row in rows:

    opposite = (
        "right"
        if row["direction"] == "left"
        else "left"
    )

    mirror = lookup[
        (
            row["architecture"],
            row["competition_weight"],
            row["scenario"],
            opposite,
            row["phase_offset"]
        )
    ]

    error = max(
        abs(
            row["final_steering"]
            + mirror["final_steering"]
        ),

        abs(
            row["final_forward"]
            - mirror["final_forward"]
        ),

        abs(
            row["final_left_rate"]
            - mirror["final_right_rate"]
        ),

        abs(
            row["final_right_rate"]
            - mirror["final_left_rate"]
        ),

        abs(
            row["initial_steering"]
            + mirror["initial_steering"]
        )
    )

    row["mirror_error"] = error
    mirror_errors.append(error)


#aggregate scenario performance
groups = {}

for row in rows:

    key = (
        row["architecture"],
        row["competition_weight"],
        row["scenario"]
    )

    groups.setdefault(key, []).append(row)

summaries = []

for key, group in groups.items():

    architecture, weight, scenario = key

    summary = {
        "architecture": architecture,
        "competition_weight": weight,
        "scenario": scenario,
        "trial_count": len(group)
    }

    percentage_metrics = [
        "initial_direction_correct",
        "correct_motor_direction",
        "correct_neural_direction",
        "correct_wta",
        "wrong_wta",
        "old_winner_retained",
        "old_motor_direction_retained",
        "reference_correct_motor",
        "reference_correct_neural",
        "history_motor_direction_change",
        "history_neural_direction_change",
        "history_induced_motor_failure",
        "history_induced_neural_failure"
    ]

    for metric in percentage_metrics:

        summary[f"{metric}_percentage"] = (
            100 * np.mean([
                row[metric]
                for row in group
            ])
        )

    continuous_metrics = [
        "old_neuron_rate",
        "new_neuron_rate",
        "first_new_spike_latency",
        "first_reversal_latency",
        "sustained_reversal_latency",
        "old_direction_area",
        "new_direction_area",
        "final_forward",
        "final_forward_std",
        "final_steering_std",
        "final_stationary_percentage",
        "final_backward_percentage",
        "transition_backward_area",
        "mean_transition_overlap",
        "minimum_new_neuron_potential",
        "exact_recovery_latency"
    ]

    for metric in continuous_metrics:

        values = [
            row[metric]
            for row in group
        ]

        summary[f"mean_{metric}"] = (
            finite_mean(values)
        )

        summary[f"max_{metric}"] = (
            finite_max(values)
        )

    summary["mean_directed_final_steering"] = (
        np.mean([
            (
                -1
                if row["direction"] == "left"
                else 1
            ) * row["final_steering"]

            for row in group
        ])
    )

    summary["first_reversal_success_percentage"] = (
        100 * np.mean([
            np.isfinite(
                row["first_reversal_latency"]
            )
            for row in group
        ])
    )

    summary["sustained_reversal_success_percentage"] = (
        100 * np.mean([
            np.isfinite(
                row["sustained_reversal_latency"]
            )
            for row in group
        ])
    )

    summary["recovery_success_percentage"] = (
        100 * np.mean([
            np.isfinite(
                row["exact_recovery_latency"]
            )
            for row in group
        ])
    )

    summaries.append(summary)


#aggregate across scenarios requiring reversal
performance = []

for architecture in architectures:

    for weight in competition_weights:

        selected = [
            row for row in rows

            if row["architecture"] == architecture
            and row["competition_weight"] == weight
            and row["scenario"] != "D"
        ]

        equal = [
            row for row in rows

            if row["architecture"] == architecture
            and row["competition_weight"] == weight
            and row["scenario"] == "D"
        ]

        result = {
            "architecture": architecture,
            "competition_weight": weight,
            "reversal_trials": len(selected),

            "motor_success_percentage":
                100 * np.mean([
                    row["correct_motor_direction"]
                    for row in selected
                ]),

            "neural_success_percentage":
                100 * np.mean([
                    row["correct_neural_direction"]
                    for row in selected
                ]),

            "correct_wta_percentage":
                100 * np.mean([
                    row["correct_wta"]
                    for row in selected
                ]),

            "wrong_wta_percentage":
                100 * np.mean([
                    row["wrong_wta"]
                    for row in selected
                ]),

            "reference_motor_success":
                100 * np.mean([
                    row["reference_correct_motor"]
                    for row in selected
                ]),

            "reference_neural_success":
                100 * np.mean([
                    row["reference_correct_neural"]
                    for row in selected
                ]),

            "history_motor_failure_percentage":
                100 * np.mean([
                    row["history_induced_motor_failure"]
                    for row in selected
                ]),

            "history_neural_failure_percentage":
                100 * np.mean([
                    row["history_induced_neural_failure"]
                    for row in selected
                ]),

            "sustained_reversal_success":
                100 * np.mean([
                    np.isfinite(
                        row["sustained_reversal_latency"]
                    )
                    for row in selected
                ]),

            "mean_first_reversal":
                finite_mean([
                    row["first_reversal_latency"]
                    for row in selected
                ]),

            "worst_sustained_reversal":
                finite_max([
                    row["sustained_reversal_latency"]
                    for row in selected
                ]),

            "mean_old_direction_area":
                finite_mean([
                    row["old_direction_area"]
                    for row in selected
                ]),

            "mean_new_direction_area":
                finite_mean([
                    row["new_direction_area"]
                    for row in selected
                ]),

            "equal_input_old_winner_retention":
                100 * np.mean([
                    row["old_winner_retained"]
                    for row in equal
                ]),

            "equal_input_old_motor_retention":
                100 * np.mean([
                    row["old_motor_direction_retained"]
                    for row in equal
                ]),

            "equal_input_mean_forward":
                finite_mean([
                    row["final_forward"]
                    for row in equal
                ]),

            "worst_recovery":
                finite_max([
                    row["exact_recovery_latency"]
                    for row in selected + equal
                ]),

            "failed_recoveries":
                sum(
                    not np.isfinite(
                        row["exact_recovery_latency"]
                    )
                    for row in selected + equal
                )
        }

        performance.append(result)


#save numerical results
trials_path = (
    script_path.parent
    / "directional_transition_trials.csv"
)

reference_path = (
    script_path.parent
    / "directional_transition_references.csv"
)

summary_path = (
    script_path.parent
    / "directional_transition_summary.csv"
)

performance_path = (
    script_path.parent
    / "directional_transition_performance.csv"
)

write_csv(trials_path, rows)
write_csv(reference_path, reference_rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Transition trials:", len(rows))
print("Reference trials:", len(reference_rows))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))

all_rows = rows + reference_rows

for metric in [
    "baseline_error",
    "final_recovery_error",
    "decoder_error"
]:

    print(
        f"Maximum {metric}:",
        max(row[metric] for row in all_rows)
    )

print(
    "Maximum mirror error:",
    max(mirror_errors)
)

print(
    "Total drive mismatches:",
    sum(
        row["drive_mismatches"]
        for row in all_rows
    )
)

print(
    "Total inactive reverse spikes:",
    sum(
        row["inactive_reverse_spikes"]
        for row in all_rows
    )
)

print(
    "Minimum velocity:",
    min(
        row["minimum_velocity"]
        for row in all_rows
    )
)

print(
    "Maximum velocity:",
    max(
        row["maximum_velocity"]
        for row in all_rows
    )
)

print(
    "Failed recoveries:",
    sum(
        not np.isfinite(
            row["exact_recovery_latency"]
        )
        for row in all_rows
    )
)


#overall performance report
print("\n" + "=" * 100)
print("DIRECTION REVERSAL PERFORMANCE")
print("=" * 100)

for architecture in architectures:

    print(f"\n{architecture}")

    for row in performance:

        if row["architecture"] != architecture:
            continue

        print(
            f"W={row['competition_weight']:4.1f} | "
            f"Motor={row['motor_success_percentage']:6.1f}% | "
            f"Neural={row['neural_success_percentage']:6.1f}% | "
            f"WTA={row['correct_wta_percentage']:6.1f}% | "
            f"Wrong WTA={row['wrong_wta_percentage']:6.1f}% | "
            f"History failure={row['history_neural_failure_percentage']:6.1f}% | "
            f"Sustained={row['sustained_reversal_success']:6.1f}% | "
            f"Latency={row['worst_sustained_reversal']:.3f}s"
        )


#individual scenario results for primary architectures
print("\n" + "=" * 100)
print("SCENARIO SPECIFIC PERFORMANCE")
print("=" * 100)

for architecture in ["FI", "CT"]:

    print(f"\n{architecture}")

    for scenario in scenarios:

        print(
            f"\nScenario {scenario}: "
            f"{scenarios[scenario]['name']}"
        )

        for row in summaries:

            if (
                row["architecture"] != architecture
                or row["scenario"] != scenario
            ):
                continue

            print(
                f"W={row['competition_weight']:4.1f} | "
                f"Motor={row['correct_motor_direction_percentage']:6.1f}% | "
                f"Neural={row['correct_neural_direction_percentage']:6.1f}% | "
                f"Old retained={row['old_winner_retained_percentage']:6.1f}% | "
                f"Old rate={row['mean_old_neuron_rate']:6.2f}Hz | "
                f"New rate={row['mean_new_neuron_rate']:6.2f}Hz | "
                f"Steering={row['mean_directed_final_steering']:7.3f} | "
                f"Sustained={row['sustained_reversal_success_percentage']:6.1f}% | "
                f"Latency={row['max_sustained_reversal_latency']:.3f}s"
            )


#equal input history report
print("\n" + "=" * 100)
print("EQUAL INPUT HISTORY DEPENDENCE")
print("=" * 100)

for architecture in architectures:

    print(f"\n{architecture}")

    for row in performance:

        if row["architecture"] != architecture:
            continue

        print(
            f"W={row['competition_weight']:4.1f} | "
            f"Old neural winner={row['equal_input_old_winner_retention']:6.1f}% | "
            f"Old motor direction={row['equal_input_old_motor_retention']:6.1f}% | "
            f"Forward={row['equal_input_mean_forward']:7.3f}"
        )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_performance(
    ax,
    metric,
    ylabel
):

    for architecture in architectures:

        selected = [
            row for row in performance
            if row["architecture"] == architecture
        ]

        ax.plot(
            [
                row["competition_weight"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=architecture
        )

    ax.set_xlabel("Mutual inhibitory magnitude")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


#graph 1 transition success
fig, axes = plt.subplots(
    3, 1,
    figsize=(10, 11)
)

plot_performance(
    axes[0],
    "motor_success_percentage",
    "Motor reversal success (%)"
)

plot_performance(
    axes[1],
    "neural_success_percentage",
    "Neural reversal success (%)"
)

plot_performance(
    axes[2],
    "sustained_reversal_success",
    "Sustained reversal success (%)"
)

save_figure(
    fig,
    "01_transition_success.png"
)


#graph 2 switching latency
fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8)
)

plot_performance(
    axes[0],
    "mean_first_reversal",
    "Mean first reversal latency (s)"
)

plot_performance(
    axes[1],
    "worst_sustained_reversal",
    "Worst sustained reversal latency (s)"
)

save_figure(
    fig,
    "02_switching_latency.png"
)


#graph 3 history induced failures
fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8)
)

plot_performance(
    axes[0],
    "history_neural_failure_percentage",
    "History induced neural failure (%)"
)

plot_performance(
    axes[1],
    "history_motor_failure_percentage",
    "History induced motor failure (%)"
)

save_figure(
    fig,
    "03_history_induced_failures.png"
)


#graph 4 equal input persistence
fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8)
)

plot_performance(
    axes[0],
    "equal_input_old_winner_retention",
    "Previous neural winner retained (%)"
)

plot_performance(
    axes[1],
    "equal_input_old_motor_retention",
    "Previous motor direction retained (%)"
)

save_figure(
    fig,
    "04_equal_input_persistence.png"
)


#graph 5 unwanted continued steering
fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8)
)

plot_performance(
    axes[0],
    "mean_old_direction_area",
    "Old direction steering area (rad)"
)

plot_performance(
    axes[1],
    "mean_new_direction_area",
    "New direction steering area (rad)"
)

save_figure(
    fig,
    "05_steering_area.png"
)


#graph 6 scenario success heatmaps
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10),
    constrained_layout=True
)

for ax, architecture in zip(
    axes.flat,
    architectures
):

    matrix = np.array([
        [
            next(
                row[
                    "correct_motor_direction_percentage"
                ]

                for row in summaries

                if row["architecture"] == architecture
                and row["scenario"] == scenario
                and row["competition_weight"] == weight
            )

            for weight in competition_weights
        ]

        for scenario in scenarios
        if scenario != "D"
    ])

    image = ax.imshow(
        matrix,
        vmin=0,
        vmax=100,
        aspect="auto",
        cmap="viridis"
    )

    ax.set_title(architecture)

    ax.set_xticks(
        range(len(competition_weights))
    )

    ax.set_xticklabels(
        competition_weights
    )

    ax.set_yticks(range(5))
    ax.set_yticklabels(
        ["A", "B", "C", "E", "F"]
    )

    ax.set_xlabel("Mutual inhibitory magnitude")
    ax.set_ylabel("Transition scenario")

    for r in range(matrix.shape[0]):

        for c in range(matrix.shape[1]):

            ax.text(
                c,
                r,
                f"{matrix[r, c]:.0f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[r, c] < 50
                    else "black"
                )
            )

fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    label="Motor reversal success (%)"
)

fig.savefig(
    graph_dir / "06_scenario_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 7 representative neural transitions
conditions = [
    ("A", 2.0),
    ("B", 2.0),
    ("C", 2.0),
    ("D", 2.0),
    ("F", 2.0),
    ("F", 8.0)
]

fig, axes = plt.subplots(
    len(conditions),
    3,
    figsize=(16, 18)
)

for i, (scenario, weight) in enumerate(
    conditions
):

    _, trace = run_trial(
        "CT",
        weight,
        scenario,
        "left",
        0
    )

    time = trace["time"]

    axes[i, 0].plot(
        time,
        trace["potentials"][:, TURN_L],
        label="TURN_L"
    )

    axes[i, 0].plot(
        time,
        trace["potentials"][:, TURN_R],
        label="TURN_R"
    )

    axes[i, 0].axhline(
        threshold,
        linestyle="--",
        color="black"
    )

    axes[i, 1].eventplot(
        [
            time[
                trace["spikes"][:, TURN_L] == 1
            ],

            time[
                trace["spikes"][:, TURN_R] == 1
            ]
        ],
        lineoffsets=[1, 0],
        colors=["tab:blue", "tab:orange"]
    )

    axes[i, 1].set_yticks([0, 1])

    axes[i, 1].set_yticklabels(
        ["TURN_R", "TURN_L"]
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][:, 0],
        label="Left wheel"
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][:, 1],
        label="Right wheel"
    )

    axes[i, 0].set_title(
        f"Scenario {scenario}, W={weight}"
    )

    axes[i, 1].set_title("Directional spikes")
    axes[i, 2].set_title("Wheel velocities")

    for ax in axes[i]:

        ax.axvline(
            0,
            linestyle="--",
            color="black"
        )

        ax.set_xlim(-0.5, 2.0)
        ax.set_xlabel("Time from transition (s)")
        ax.grid(alpha=0.3)

    axes[i, 0].legend()
    axes[i, 2].legend()

save_figure(
    fig,
    "07_representative_transitions.png"
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)

print(f"Saved: {trials_path}")
print(f"Saved: {reference_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
