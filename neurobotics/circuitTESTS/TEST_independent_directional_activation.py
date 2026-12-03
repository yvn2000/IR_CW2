import sys
import numpy as np
import matplotlib.pyplot as plt
import csv

from pathlib import Path
from itertools import product


script_path = Path(__file__).resolve()
sys.path.insert(0, str(script_path.parent.parent))

from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


#simulation parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

window_steps = 10
reference_frequency = 1 / dt
max_velocity = 6.28

drive_current = 3.25
drive_weight = 2.0

baseline_steps = 200
competition_steps = 200
recovery_steps = 200
measurement_steps = 100

tolerance = 1e-10
baseline_velocity = 3.14

currents = [0.0, 1.22, 1.35, 1.65, 2.0, 3.25]
phase_offsets = list(range(10))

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

#neuron indices
DRIVE = 0
TURN_L = 1
TURN_R = 2
LF = 3
LR = 4
RF = 5
RR = 6

neuron_names = [
    "drive",
    "turn_l",
    "turn_r",
    "lf",
    "lr",
    "rf",
    "rr"
]

neuron_count = len(neuron_names)

graph_dir = script_path.parent / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


def create_weights(architecture):

    parameters = architectures[architecture]

    weights = np.zeros(
        (neuron_count, neuron_count),
        dtype=float
    )

    #tonic forward excitation
    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    #selective forward inhibition
    weights[LF, TURN_L] = -parameters["inhibition"]
    weights[RF, TURN_R] = -parameters["inhibition"]

    #contralateral forward excitation
    weights[RF, TURN_L] = parameters["forward_excitation"]
    weights[LF, TURN_R] = parameters["forward_excitation"]

    #ipsilateral reverse excitation
    weights[LR, TURN_L] = parameters["reverse_excitation"]
    weights[RR, TURN_R] = parameters["reverse_excitation"]

    return weights


def expected_turn_spikes(current, steps):

    potential = reset_potential
    spike_count = 0

    for _ in range(steps):

        potential += (
            dt / tau
        ) * (
            resistance * current - potential
        )

        if potential >= threshold:
            spike_count += 1
            potential = reset_potential

    return spike_count


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def sustained_latency(condition):

    if len(condition) == 0 or not condition[-1]:
        return np.nan

    false_indices = np.flatnonzero(~condition)

    if len(false_indices) == 0:
        return dt

    return (false_indices[-1] + 2) * dt


def safe_ratio(numerator, denominator):

    if abs(denominator) <= tolerance:
        return np.nan

    return numerator / denominator


def run_trial(architecture, current_l, current_r, offset):

    weights = create_weights(architecture)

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

    baseline_end = baseline_steps + offset
    competition_end = baseline_end + competition_steps
    total_steps = competition_end + recovery_steps

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=int
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    total_currents = np.zeros(
        (total_steps, neuron_count)
    )

    external_currents = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros((total_steps, 2))
    activations = np.zeros((total_steps, 4))

    previous_spikes = np.zeros(neuron_count)

    #continuous simulation without phase resets
    for t in range(total_steps):

        external = np.zeros(neuron_count)
        external[DRIVE] = drive_current

        if baseline_end <= t < competition_end:

            external[TURN_L] = current_l
            external[TURN_R] = current_r

        synaptic_currents = weights @ previous_spikes

        current = external + synaptic_currents

        new_spikes = np.zeros(
            neuron_count,
            dtype=int
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                current[i],
                dt
            )

            new_spikes[i] = int(spike)
            potentials[t, i] = potential

        left_velocity, right_velocity, diagnostics = (
            decoder.step(
                int(new_spikes[LF]),
                int(new_spikes[LR]),
                int(new_spikes[RF]),
                int(new_spikes[RR])
            )
        )

        spikes[t] = new_spikes
        total_currents[t] = current
        external_currents[t] = external

        velocities[t] = [
            left_velocity,
            right_velocity
        ]

        activations[t] = [
            diagnostics["lf_activation"],
            diagnostics["lr_activation"],
            diagnostics["rf_activation"],
            diagnostics["rr_activation"]
        ]

        previous_spikes = new_spikes.copy()

    steering = velocities[:, 1] - velocities[:, 0]

    forward = (
        velocities[:, 0] + velocities[:, 1]
    ) / 2

    baseline_slice = slice(
        baseline_end - measurement_steps,
        baseline_end
    )

    competition_slice = slice(
        competition_end - measurement_steps,
        competition_end
    )

    recovery_slice = slice(
        total_steps - measurement_steps,
        total_steps
    )

    full_competition_slice = slice(
        baseline_end,
        competition_end
    )

    full_recovery_slice = slice(
        competition_end,
        total_steps
    )

    full_response_slice = slice(
        baseline_end,
        total_steps
    )

    steady_velocity = velocities[competition_slice]
    steady_steering = steering[competition_slice]
    steady_forward = forward[competition_slice]

    steady_spikes = spikes[competition_slice]
    steady_activations = activations[competition_slice]

    firing_rates = (
        np.mean(steady_spikes, axis=0) / dt
    )

    turn_l_rate = firing_rates[TURN_L]
    turn_r_rate = firing_rates[TURN_R]

    neural_dominance = safe_ratio(
        turn_l_rate - turn_r_rate,
        turn_l_rate + turn_r_rate
    )

    mean_steering = np.mean(steady_steering)
    mean_forward = np.mean(steady_forward)

    expected_direction = int(
        np.sign(current_l - current_r)
    )

    actual_direction = (
        0
        if abs(mean_steering) <= tolerance
        else int(np.sign(mean_steering))
    )

    if expected_direction == 0:

        correct_direction = np.nan
        wrong_direction = np.nan
        equal_input_symmetry = int(
            actual_direction == 0
        )

    else:

        correct_direction = int(
            actual_direction == expected_direction
        )

        wrong_direction = int(
            actual_direction == -expected_direction
        )

        equal_input_symmetry = np.nan

    #instantaneous movement classifications
    forward_percentage = 100 * np.mean(
        steady_forward > tolerance
    )

    backward_percentage = 100 * np.mean(
        steady_forward < -tolerance
    )

    zero_longitudinal_percentage = 100 * np.mean(
        np.abs(steady_forward) <= tolerance
    )

    stationary_percentage = 100 * np.mean(
        np.all(
            np.abs(steady_velocity) <= tolerance,
            axis=1
        )
    )

    rotation_percentage = 100 * np.mean(
        (np.abs(steady_forward) <= tolerance)
        & (np.abs(steady_steering) > tolerance)
    )

    left_steering_percentage = 100 * np.mean(
        steady_steering > tolerance
    )

    right_steering_percentage = 100 * np.mean(
        steady_steering < -tolerance
    )

    neutral_steering_percentage = 100 * np.mean(
        np.abs(steady_steering) <= tolerance
    )

    #motor activation overlap
    left_overlap = np.minimum(
        activations[:, 0],
        activations[:, 1]
    )

    right_overlap = np.minimum(
        activations[:, 2],
        activations[:, 3]
    )

    steady_overlap = (
        left_overlap[competition_slice]
        + right_overlap[competition_slice]
    )

    left_activity = (
        steady_activations[:, 0]
        + steady_activations[:, 1]
    )

    right_activity = (
        steady_activations[:, 2]
        + steady_activations[:, 3]
    )

    motor_utilisation = 100 * safe_ratio(
        np.sum(
            np.abs(
                steady_activations[:, 0]
                - steady_activations[:, 1]
            )
            + np.abs(
                steady_activations[:, 2]
                - steady_activations[:, 3]
            )
        ),
        np.sum(left_activity + right_activity)
    )

    #recovery measurements
    recovery_velocity = velocities[
        full_recovery_slice
    ]

    practical_recovery_condition = np.all(
        np.abs(
            recovery_velocity - baseline_velocity
        ) <= 0.1 * baseline_velocity,
        axis=1
    )

    exact_recovery_condition = np.all(
        np.abs(
            recovery_velocity - baseline_velocity
        ) <= tolerance,
        axis=1
    )

    practical_recovery = sustained_latency(
        practical_recovery_condition
    )

    exact_recovery = sustained_latency(
        exact_recovery_condition
    )

    response_steering = steering[
        full_response_slice
    ]

    response_forward = forward[
        full_response_slice
    ]

    competition_steering = steering[
        full_competition_slice
    ]

    recovery_steering = steering[
        full_recovery_slice
    ]

    #validation measurements
    reconstructed_velocities = max_velocity * np.column_stack(
        (
            activations[:, 0] - activations[:, 1],
            activations[:, 2] - activations[:, 3]
        )
    )

    decoder_error = np.max(
        np.abs(
            reconstructed_velocities - velocities
        )
    )

    baseline_error = np.max(
        np.abs(
            velocities[baseline_slice]
            - baseline_velocity
        )
    )

    final_recovery_error = np.max(
        np.abs(
            velocities[recovery_slice]
            - baseline_velocity
        )
    )

    turn_l_spike_count = int(
        np.sum(
            spikes[full_competition_slice, TURN_L]
        )
    )

    turn_r_spike_count = int(
        np.sum(
            spikes[full_competition_slice, TURN_R]
        )
    )

    expected_l_count = expected_turn_spikes(
        current_l,
        competition_steps
    )

    expected_r_count = expected_turn_spikes(
        current_r,
        competition_steps
    )

    reverse_inactive = (
        architectures[architecture][
            "reverse_excitation"
        ] == 0
    )

    inactive_reverse_spikes = (
        int(np.sum(spikes[:, [LR, RR]]))
        if reverse_inactive
        else 0
    )

    row = {
        "architecture": architecture,
        "current_l": current_l,
        "current_r": current_r,
        "phase_offset": offset,

        "expected_direction": expected_direction,
        "actual_direction": actual_direction,
        "correct_direction": correct_direction,
        "wrong_direction": wrong_direction,
        "equal_input_symmetry": equal_input_symmetry,

        "turn_l_spike_count": turn_l_spike_count,
        "turn_r_spike_count": turn_r_spike_count,

        "neural_dominance": neural_dominance,

        "simultaneous_turn_spike_percentage":
            100 * np.mean(
                (steady_spikes[:, TURN_L] == 1)
                & (steady_spikes[:, TURN_R] == 1)
            ),

        "mean_left_velocity":
            np.mean(steady_velocity[:, 0]),

        "mean_right_velocity":
            np.mean(steady_velocity[:, 1]),

        "left_velocity_std":
            np.std(steady_velocity[:, 0]),

        "right_velocity_std":
            np.std(steady_velocity[:, 1]),

        "mean_steering": mean_steering,
        "steering_std": np.std(steady_steering),

        "mean_forward": mean_forward,
        "forward_std": np.std(steady_forward),

        "forward_percentage": forward_percentage,
        "backward_percentage": backward_percentage,

        "zero_longitudinal_percentage":
            zero_longitudinal_percentage,

        "stationary_percentage":
            stationary_percentage,

        "rotation_percentage":
            rotation_percentage,

        "left_steering_percentage":
            left_steering_percentage,

        "right_steering_percentage":
            right_steering_percentage,

        "neutral_steering_percentage":
            neutral_steering_percentage,

        "mean_motor_overlap":
            np.mean(steady_overlap),

        "motor_utilisation":
            motor_utilisation,

        "response_overlap_integral":
            np.sum(
                left_overlap[full_response_slice]
                + right_overlap[full_response_slice]
            ) * dt,

        "first_steering_latency":
            first_latency(
                np.abs(response_steering) > tolerance
            ),

        "first_forward_change_latency":
            first_latency(
                np.abs(
                    response_forward - baseline_velocity
                ) > tolerance
            ),

        "practical_recovery_latency":
            practical_recovery,

        "exact_recovery_latency":
            exact_recovery,

        "competition_signed_steering_area":
            np.sum(competition_steering) * dt,

        "competition_absolute_steering_area":
            np.sum(np.abs(competition_steering)) * dt,

        "recovery_signed_steering_area":
            np.sum(recovery_steering) * dt,

        "recovery_absolute_steering_area":
            np.sum(np.abs(recovery_steering)) * dt,

        "total_signed_steering_area":
            np.sum(response_steering) * dt,

        "total_absolute_steering_area":
            np.sum(np.abs(response_steering)) * dt,

        "total_forward_deficit":
            np.sum(
                baseline_velocity - response_forward
            ) * dt,

        "baseline_error": baseline_error,

        "final_recovery_error":
            final_recovery_error,

        "decoder_error": decoder_error,

        "turn_l_spike_count_error":
            abs(turn_l_spike_count - expected_l_count),

        "turn_r_spike_count_error":
            abs(turn_r_spike_count - expected_r_count),

        "drive_mismatches":
            int(np.sum(spikes[:, DRIVE] != 1)),

        "inactive_reverse_spikes":
            inactive_reverse_spikes,

        "minimum_velocity":
            np.min(velocities),

        "maximum_velocity":
            np.max(velocities)
    }

    #record firing rates of every neuron
    for i, name in enumerate(neuron_names):

        row[f"{name}_rate"] = firing_rates[i]

    trace = {
        "time": (
            np.arange(total_steps) - baseline_end
        ) * dt,

        "spikes": spikes,
        "potentials": potentials,
        "currents": total_currents,
        "external_currents": external_currents,
        "velocities": velocities,
        "activations": activations,
        "steering": steering,
        "forward": forward,
        "baseline_end": baseline_end,
        "competition_end": competition_end
    }

    return row, trace


def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows):

    groups = {}

    for row in rows:

        key = (
            row["architecture"],
            row["current_l"],
            row["current_r"]
        )

        groups.setdefault(key, []).append(row)

    summaries = []

    excluded = {
        "architecture",
        "current_l",
        "current_r",
        "phase_offset"
    }

    for key, group in groups.items():

        architecture, current_l, current_r = key

        summary = {
            "architecture": architecture,
            "current_l": current_l,
            "current_r": current_r,
            "trial_count": len(group)
        }

        for metric in group[0]:

            if metric in excluded:
                continue

            values = np.array(
                [row[metric] for row in group],
                dtype=float
            )

            valid = values[np.isfinite(values)]

            if len(valid) == 0:

                mean = std = minimum = maximum = np.nan

            else:

                mean = np.mean(valid)
                std = np.std(valid)
                minimum = np.min(valid)
                maximum = np.max(valid)

            summary[f"mean_{metric}"] = mean
            summary[f"std_{metric}"] = std
            summary[f"min_{metric}"] = minimum
            summary[f"max_{metric}"] = maximum

        summary["steering_phase_spread"] = (
            summary["max_mean_steering"]
            - summary["min_mean_steering"]
        )

        summary["forward_phase_spread"] = (
            summary["max_mean_forward"]
            - summary["min_mean_forward"]
        )

        summaries.append(summary)

    return summaries


#run all independent directional experiments
rows = []
trace_lookup = {}
row_lookup = {}

expected_trials = (
    len(architectures)
    * len(currents) ** 2
    * len(phase_offsets)
)

print("=" * 110)
print("INDEPENDENT DIRECTIONAL ACTIVATION")
print("=" * 110)
print(f"Expected trials: {expected_trials}")

for architecture in architectures:

    print(f"\nRunning {architecture}")

    for current_l, current_r, offset in product(
        currents,
        currents,
        phase_offsets
    ):

        row, trace = run_trial(
            architecture,
            current_l,
            current_r,
            offset
        )

        key = (
            architecture,
            current_l,
            current_r,
            offset
        )

        rows.append(row)
        row_lookup[key] = row

        trace_lookup[key] = {
            "velocities": trace["velocities"],
            "spikes": trace["spikes"]
        }

    print(f"Cumulative trials: {len(rows)}")


#compare simultaneous responses with isolated responses
for row in rows:

    architecture = row["architecture"]
    current_l = row["current_l"]
    current_r = row["current_r"]
    offset = row["phase_offset"]

    left_only = row_lookup[
        (architecture, current_l, 0.0, offset)
    ]

    right_only = row_lookup[
        (architecture, 0.0, current_r, offset)
    ]

    control = row_lookup[
        (architecture, 0.0, 0.0, offset)
    ]

    isolated_l = left_only["mean_steering"]
    isolated_r = right_only["mean_steering"]

    predicted_steering = (
        isolated_l
        + isolated_r
        - control["mean_steering"]
    )

    predicted_forward = (
        left_only["mean_forward"]
        + right_only["mean_forward"]
        - control["mean_forward"]
    )

    row["isolated_left_steering"] = isolated_l
    row["isolated_right_steering"] = isolated_r

    row["predicted_steering"] = predicted_steering
    row["predicted_forward"] = predicted_forward

    row["steering_superposition_error"] = abs(
        row["mean_steering"] - predicted_steering
    )

    row["forward_superposition_error"] = abs(
        row["mean_forward"] - predicted_forward
    )

    isolated_total = (
        abs(isolated_l) + abs(isolated_r)
    )

    cancellation_ratio = safe_ratio(
        abs(isolated_l + isolated_r),
        isolated_total
    )

    row["directional_cancellation_percentage"] = (
        100 * (1 - cancellation_ratio)
        if np.isfinite(cancellation_ratio)
        else np.nan
    )

    row["left_neural_independence_error"] = abs(
        row["turn_l_rate"]
        - left_only["turn_l_rate"]
    )

    row["right_neural_independence_error"] = abs(
        row["turn_r_rate"]
        - right_only["turn_r_rate"]
    )

    key = (
        architecture,
        current_l,
        current_r,
        offset
    )

    mirror_key = (
        architecture,
        current_r,
        current_l,
        offset
    )

    original = trace_lookup[key]
    mirrored = trace_lookup[mirror_key]

    row["mirrored_velocity_trace_error"] = np.max(
        np.abs(
            original["velocities"]
            - mirrored["velocities"][:, ::-1]
        )
    )

    mirror_indices = [
        DRIVE,
        TURN_R,
        TURN_L,
        RF,
        RR,
        LF,
        LR
    ]

    row["mirrored_spike_trace_error"] = np.max(
        np.abs(
            original["spikes"]
            - mirrored["spikes"][:, mirror_indices]
        )
    )

    left_trace = trace_lookup[
        (architecture, current_l, 0.0, offset)
    ]

    right_trace = trace_lookup[
        (architecture, 0.0, current_r, offset)
    ]

    control_trace = trace_lookup[
        (architecture, 0.0, 0.0, offset)
    ]

    predicted_velocity_trace = (
        left_trace["velocities"]
        + right_trace["velocities"]
        - control_trace["velocities"]
    )

    row["velocity_trace_superposition_error"] = np.max(
        np.abs(
            original["velocities"]
            - predicted_velocity_trace
        )
    )

    row["control_error"] = (
        np.max(
            np.abs(
                original["velocities"][
                    baseline_steps + offset:
                ] - baseline_velocity
            )
        )
        if current_l == 0 and current_r == 0
        else np.nan
    )


summaries = aggregate_rows(rows)

summary_lookup = {
    (
        row["architecture"],
        row["current_l"],
        row["current_r"]
    ): row
    for row in summaries
}


#save numerical results
trials_path = (
    script_path.parent
    / "independent_directional_trials.csv"
)

summary_path = (
    script_path.parent
    / "independent_directional_summary.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)


#validation report
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print(f"Total trials: {len(rows)}")
print(f"Summary configurations: {len(summaries)}")

control_rows = [
    row for row in rows
    if row["current_l"] == 0
    and row["current_r"] == 0
]

print(f"Control trials: {len(control_rows)}")

validation_metrics = [
    "control_error",
    "baseline_error",
    "final_recovery_error",
    "decoder_error",
    "turn_l_spike_count_error",
    "turn_r_spike_count_error",
    "steering_superposition_error",
    "forward_superposition_error",
    "left_neural_independence_error",
    "right_neural_independence_error",
    "mirrored_velocity_trace_error",
    "mirrored_spike_trace_error",
    "velocity_trace_superposition_error"
]

for metric in validation_metrics:

    values = np.array(
        [row[metric] for row in rows],
        dtype=float
    )

    valid = values[np.isfinite(values)]

    maximum = (
        np.max(valid)
        if len(valid)
        else np.nan
    )

    print(f"Maximum {metric}: {maximum}")

print(
    "Total drive mismatches:",
    sum(row["drive_mismatches"] for row in rows)
)

print(
    "Total inactive reverse spikes:",
    sum(
        row["inactive_reverse_spikes"]
        for row in rows
    )
)

print(
    "Minimum velocity:",
    min(row["minimum_velocity"] for row in rows)
)

print(
    "Maximum velocity:",
    max(row["maximum_velocity"] for row in rows)
)

print(
    "Failed practical recoveries:",
    sum(
        not np.isfinite(
            row["practical_recovery_latency"]
        )
        for row in rows
    )
)

print(
    "Failed exact recoveries:",
    sum(
        not np.isfinite(
            row["exact_recovery_latency"]
        )
        for row in rows
    )
)


#equal input results
print("\n" + "=" * 110)
print("EQUAL INPUT CONDITIONS")
print("=" * 110)

for architecture in architectures:

    print(f"\n{architecture}")

    for current in currents:

        row = summary_lookup[
            (architecture, current, current)
        ]

        print(
            f"Current: {current:5.2f} | "
            f"L: {row['mean_mean_left_velocity']:7.3f} | "
            f"R: {row['mean_mean_right_velocity']:7.3f} | "
            f"Steering: {row['mean_mean_steering']:7.3f} | "
            f"Forward: {row['mean_mean_forward']:7.3f} | "
            f"Stationary: {row['mean_stationary_percentage']:6.2f}% | "
            f"Backward: {row['mean_backward_percentage']:6.2f}% | "
            f"Overlap: {row['mean_mean_motor_overlap']:.3f}"
        )


#directional agreement report
print("\n" + "=" * 110)
print("UNEQUAL INPUT DIRECTIONAL AGREEMENT")
print("=" * 110)

for architecture in architectures:

    selected = [
        row for row in rows
        if row["architecture"] == architecture
        and row["current_l"] != row["current_r"]
    ]

    correct = sum(
        row["correct_direction"] == 1
        for row in selected
    )

    wrong = sum(
        row["wrong_direction"] == 1
        for row in selected
    )

    neutral = sum(
        row["actual_direction"] == 0
        for row in selected
    )

    robust_correct = [
        row for row in summaries
        if row["architecture"] == architecture
        and row["current_l"] != row["current_r"]
        and row["mean_correct_direction"] == 1
    ]

    phase_sensitive = [
        row for row in summaries
        if row["architecture"] == architecture
        and row["steering_phase_spread"] > tolerance
    ]

    print(f"\n{architecture}")
    print(f"Unequal input trials: {len(selected)}")
    print(f"Correct direction: {correct}")
    print(f"Wrong direction: {wrong}")
    print(f"Neutral direction: {neutral}")

    print(
        "Robust correct configurations:",
        len(robust_correct),
        "/ 30"
    )

    print(
        "Phase sensitive configurations:",
        len(phase_sensitive)
    )

    print(
        "Maximum steering phase spread:",
        max(
            row["steering_phase_spread"]
            for row in summaries
            if row["architecture"] == architecture
        )
    )

    print("Non-robust unequal input configurations:")

    for row in summaries:

        if (
            row["architecture"] != architecture
            or row["current_l"] == row["current_r"]
            or row["mean_correct_direction"] == 1
        ):
            continue

        print(
            f"  L={row['current_l']:.2f}, "
            f"R={row['current_r']:.2f} | "
            f"Steering={row['mean_mean_steering']:.4f} | "
            f"Correct={100 * row['mean_correct_direction']:.1f}% | "
            f"Wrong={100 * row['mean_wrong_direction']:.1f}%"
        )


#strong conflict comparison
print("\n" + "=" * 110)
print("MAXIMUM EQUAL STIMULATION")
print("=" * 110)

for architecture in architectures:

    row = summary_lookup[
        (architecture, 3.25, 3.25)
    ]

    print(
        f"{architecture} | "
        f"L={row['mean_mean_left_velocity']:.3f} | "
        f"R={row['mean_mean_right_velocity']:.3f} | "
        f"Steering={row['mean_mean_steering']:.3f} | "
        f"Forward={row['mean_mean_forward']:.3f} | "
        f"Utilisation={row['mean_motor_utilisation']:.2f}% | "
        f"Cancellation={row['mean_directional_cancellation_percentage']:.2f}% | "
        f"Recovery={row['max_exact_recovery_latency']:.3f}s"
    )


#graph helper functions
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def get_matrix(architecture, metric):

    return np.array([
        [
            summary_lookup[
                (architecture, current_l, current_r)
            ][metric]

            for current_r in currents
        ]

        for current_l in currents
    ])


def plot_heatmaps(
    metric,
    title,
    filename,
    vmin=None,
    vmax=None,
    cmap="viridis"
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 11),
        constrained_layout=True
    )

    for ax, architecture in zip(
        axes.flat,
        architectures
    ):

        matrix = get_matrix(
            architecture,
            metric
        )

        image = ax.imshow(
            matrix,
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="equal"
        )

        ax.set_title(architecture)

        ax.set_xticks(range(len(currents)))
        ax.set_yticks(range(len(currents)))

        ax.set_xticklabels(currents)
        ax.set_yticklabels(currents)

        ax.set_xlabel("TURN_R current")
        ax.set_ylabel("TURN_L current")

        for i in range(len(currents)):

            for j in range(len(currents)):

                value = matrix[i, j]

                label = (
                    f"{value:.2f}"
                    if np.isfinite(value)
                    else "-"
                )

                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.7,
                        "edgecolor": "none",
                        "pad": 1
                    }
                )

        fig.colorbar(image, ax=ax)

    fig.suptitle(title)

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 mean directional steering
plot_heatmaps(
    "mean_mean_steering",
    "Mean directional steering (rad/s)",
    "01_directional_steering.png",
    vmin=-6.28,
    vmax=6.28,
    cmap="coolwarm"
)


#graph 2 mean longitudinal wheel velocity
plot_heatmaps(
    "mean_mean_forward",
    "Mean longitudinal wheel velocity (rad/s)",
    "02_forward_velocity.png",
    vmin=-3.14,
    vmax=6.28,
    cmap="coolwarm"
)


#graph 3 directional cancellation
plot_heatmaps(
    "mean_directional_cancellation_percentage",
    "Directional cancellation (%)",
    "03_directional_cancellation.png",
    vmin=0,
    vmax=100
)


#graph 4 neural dominance
plot_heatmaps(
    "mean_neural_dominance",
    "TURN neuron directional dominance",
    "04_neural_dominance.png",
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)


#graph 5 equal input movement
fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 9)
)

for architecture in architectures:

    selected = [
        summary_lookup[
            (architecture, current, current)
        ]
        for current in currents
    ]

    axes[0].plot(
        currents,
        [
            row["mean_mean_forward"]
            for row in selected
        ],
        marker="o",
        label=architecture
    )

    axes[1].plot(
        currents,
        [
            row["mean_mean_motor_overlap"]
            for row in selected
        ],
        marker="o",
        label=architecture
    )

axes[0].axhline(0, linestyle="--", color="black")

axes[0].set_ylabel(
    "Mean forward velocity (rad/s)"
)

axes[1].set_ylabel(
    "Summed motor activation overlap"
)

for ax in axes:

    ax.set_xlabel("Equal TURN current")
    ax.grid(alpha=0.3)
    ax.legend()

save_figure(
    fig,
    "05_equal_input_movement.png"
)


#graph 6 representative strong conflict responses
fig, axes = plt.subplots(
    4,
    3,
    figsize=(17, 14)
)

representative_conditions = [
    (3.25, 0.0),
    (3.25, 1.65),
    (3.25, 3.25)
]

for i, architecture in enumerate(architectures):

    for j, condition in enumerate(
        representative_conditions
    ):

        current_l, current_r = condition

        _, trace = run_trial(
            architecture,
            current_l,
            current_r,
            0
        )

        ax = axes[i, j]

        ax.plot(
            trace["time"],
            trace["velocities"][:, 0],
            label="Left wheel"
        )

        ax.plot(
            trace["time"],
            trace["velocities"][:, 1],
            label="Right wheel"
        )

        ax.axvspan(
            0,
            competition_steps * dt,
            alpha=0.1
        )

        ax.set_xlim(-0.5, 7.0)
        ax.set_ylim(-6.5, 6.5)

        ax.set_title(
            f"{architecture}: "
            f"L={current_l}, R={current_r}"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Velocity (rad/s)")
        ax.grid(alpha=0.3)

        if i == 0 and j == 0:
            ax.legend()

save_figure(
    fig,
    "06_representative_responses.png"
)


#graph 7 recovery latency
plot_heatmaps(
    "max_exact_recovery_latency",
    "Worst exact recovery latency (s)",
    "07_recovery_latency.png"
)


#graph 8 steering phase sensitivity
plot_heatmaps(
    "steering_phase_spread",
    "Steering variation across onset phases (rad/s)",
    "08_phase_sensitivity.png"
)


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()