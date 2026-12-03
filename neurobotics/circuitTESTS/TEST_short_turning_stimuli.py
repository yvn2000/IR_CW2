
import sys
import csv
import math
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict

#locate reusable neural components
script_path = Path(__file__).resolve()
script_dir = script_path.parent
sys.path.insert(0, str(script_dir.parent))

from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


#simulation parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

window_steps = 10
reference_frequency = 1.0 / dt
max_velocity = 6.28

drive_current = 3.25
drive_weight = 2.0
baseline_velocity = 3.14

wheel_radius = 0.0205
wheel_separation = 0.052

baseline_steps = 200
recovery_steps = 200
minimum_recovery_steps = 10

tolerance = 1e-10
recovery_tolerance = 0.1 * baseline_velocity


#neuron indices
DRIVE = 0
TURN = 1
LF = 2
LR = 3
RF = 4
RR = 5

neuron_count = 6


#experimental configurations
configurations = [
    ("FI_weak", "forward_inhibition", 1.22, 0.50, 0.0, 0.628),
    ("FI_mild", "forward_inhibition", 1.22, 3.00, 0.0, 1.256),
    ("FI_moderate", "forward_inhibition", 3.25, 0.75, 0.0, 1.884),
    ("FI_pivot", "forward_inhibition", 3.25, 1.25, 0.0, 3.140),
    ("FE_weak", "forward_excitation", 1.22, 0.0, 1.25, 0.628),
    ("FE_strong", "forward_excitation", 3.25, 0.0, 1.25, 3.140),
    ("RE_weak", "reverse_excitation", 1.22, 0.0, 3.00, 0.628),
    ("RE_rotation", "reverse_excitation", 3.25, 0.0, 3.25, 6.280),
    ("CT_continuous", "combined_turning", 3.25, 1.25, 2.50, 6.280),
    ("CT_periodic", "combined_turning", 2.00, 3.00, 3.25, 6.280)
]

stimulus_durations = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 12,
    15, 20, 25, 30, 40, 50, 75, 100, 200
]

phase_offsets = range(10)
directions = ["left", "right"]


#create graph directory
graph_dir = script_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


def create_network(architecture, direction, wi, we):

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(neuron_count)
    ]

    weights = np.zeros((neuron_count, neuron_count))

    #tonic forward drive
    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    if direction == "left":
        inner_forward = LF
        inner_reverse = LR
        outer_forward = RF
        outer_reverse = RR
    else:
        inner_forward = RF
        inner_reverse = RR
        outer_forward = LF
        outer_reverse = LR

    #configure neural turning pathways
    if architecture == "forward_inhibition":
        weights[inner_forward, TURN] = -wi

    elif architecture == "forward_excitation":
        weights[outer_forward, TURN] = we

    elif architecture == "reverse_excitation":
        weights[inner_reverse, TURN] = we

    elif architecture == "combined_turning":
        weights[inner_forward, TURN] = -wi
        weights[inner_reverse, TURN] = we

    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    return (
        neurons,
        weights,
        inner_forward,
        inner_reverse,
        outer_forward,
        outer_reverse
    )


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def sustained_latency(condition, minimum_steps):

    condition = np.asarray(condition, dtype=bool)

    if len(condition) < minimum_steps:
        return np.nan

    if not condition[-1]:
        return np.nan

    failures = np.flatnonzero(~condition)

    if len(failures) == 0:
        start = 0
    else:
        start = failures[-1] + 1

    if len(condition) - start < minimum_steps:
        return np.nan

    return (start + 1) * dt


def run_trial(config, direction, stimulus_steps, phase_offset):

    name, architecture, turn_current, wi, we, target = config

    (
        neurons,
        weights,
        inner_forward,
        inner_reverse,
        outer_forward,
        outer_reverse
    ) = create_network(architecture, direction, wi, we)

    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    stimulus_start = baseline_steps + phase_offset
    stimulus_end = stimulus_start + stimulus_steps

    total_steps = stimulus_end + recovery_steps

    spikes = np.zeros((total_steps, neuron_count), dtype=int)
    potentials = np.zeros((total_steps, neuron_count))
    currents = np.zeros((total_steps, neuron_count))

    wheel_velocities = np.zeros((total_steps, 2))
    activations = np.zeros((total_steps, 4))

    stimulus = np.zeros(total_steps)

    previous_spikes = np.zeros(neuron_count, dtype=int)

    #run synchronous neural simulation
    for t in range(total_steps):

        external_currents = np.zeros(neuron_count)
        external_currents[DRIVE] = drive_current

        if stimulus_start <= t < stimulus_end:
            external_currents[TURN] = turn_current
            stimulus[t] = turn_current

        synaptic_currents = weights @ previous_spikes
        total_currents = external_currents + synaptic_currents

        current_spikes = np.zeros(neuron_count, dtype=int)

        for i in range(neuron_count):

            spike, potential = neurons[i].step(
                total_currents[i],
                dt
            )

            current_spikes[i] = int(spike)
            potentials[t, i] = potential

        spikes[t] = current_spikes
        currents[t] = total_currents

        left_velocity, right_velocity, diagnostics = decoder.step(
            int(current_spikes[LF]),
            int(current_spikes[LR]),
            int(current_spikes[RF]),
            int(current_spikes[RR])
        )

        wheel_velocities[t] = [left_velocity, right_velocity]

        activations[t] = [
            diagnostics["lf_activation"],
            diagnostics["lr_activation"],
            diagnostics["rf_activation"],
            diagnostics["rr_activation"]
        ]

        previous_spikes = current_spikes.copy()

    #calculate directed steering
    direction_sign = 1.0 if direction == "left" else -1.0

    steering = direction_sign * (
        wheel_velocities[:, 1] - wheel_velocities[:, 0]
    )

    mean_wheel_velocity = np.mean(wheel_velocities, axis=1)

    active_slice = slice(stimulus_start, stimulus_end)
    recovery_slice = slice(stimulus_end, total_steps)
    response_slice = slice(stimulus_start, total_steps)

    active_steering = steering[active_slice]
    recovery_steering = steering[recovery_slice]
    response_steering = steering[response_slice]

    response_spikes = spikes[response_slice]

    #measure neural activation
    turn_spike_count = int(np.sum(response_spikes[:, TURN]))

    reverse_spike_count = int(
        np.sum(response_spikes[:, LR]) +
        np.sum(response_spikes[:, RR])
    )

    first_turn_spike_latency = first_latency(
        response_spikes[:, TURN] == 1
    )

    first_reverse_spike_latency = first_latency(
        response_spikes[:, inner_reverse] == 1
    )

    #measure steering response
    first_steering_latency = first_latency(
        response_steering > tolerance
    )

    first_target_latency = first_latency(
        response_steering >= 0.9 * target - tolerance
    )

    peak_steering = max(0.0, float(np.max(response_steering)))

    if stimulus_steps > 0:
        peak_during_stimulus = max(
            0.0,
            float(np.max(active_steering))
        )
    else:
        peak_during_stimulus = 0.0

    peak_after_stimulus = max(
        0.0,
        float(np.max(recovery_steering))
    )

    steering_activated = bool(
        np.any(response_steering > tolerance)
    )

    target_attained = bool(
        np.any(response_steering >= 0.9 * target - tolerance)
    )

    target_attained_during = bool(
        np.any(active_steering >= 0.9 * target - tolerance)
    )

    #integrate steering commands
    during_area = float(np.sum(active_steering) * dt)
    post_area = float(np.sum(recovery_steering) * dt)
    total_area = float(np.sum(response_steering) * dt)

    positive_during_area = float(
        np.sum(np.maximum(active_steering, 0.0)) * dt
    )

    positive_post_area = float(
        np.sum(np.maximum(recovery_steering, 0.0)) * dt
    )

    positive_total_area = (
        positive_during_area + positive_post_area
    )

    wrong_direction_area = float(
        np.sum(np.maximum(-response_steering, 0.0)) * dt
    )

    if positive_total_area > tolerance:
        post_contribution = (
            100.0 * positive_post_area / positive_total_area
        )
    else:
        post_contribution = np.nan

    #calculate ideal kinematic estimates
    predicted_heading = (
        wheel_radius / wheel_separation * total_area
    )

    predicted_heading_degrees = math.degrees(predicted_heading)

    predicted_forward_distance = float(
        np.sum(mean_wheel_velocity[response_slice]) *
        wheel_radius * dt
    )

    forward_distance_deviation = float(
        np.sum(
            mean_wheel_velocity[response_slice] -
            baseline_velocity
        ) * wheel_radius * dt
    )

    ideal_area = target * stimulus_steps * dt

    if ideal_area > tolerance:
        area_ratio = 100.0 * total_area / ideal_area
    else:
        area_ratio = np.nan

    #measure practical and exact recovery
    recovery_velocities = wheel_velocities[recovery_slice]

    recovery_errors = np.max(
        np.abs(recovery_velocities - baseline_velocity),
        axis=1
    )

    practical_recovery = sustained_latency(
        recovery_errors <= recovery_tolerance + tolerance,
        minimum_recovery_steps
    )

    exact_recovery = sustained_latency(
        recovery_errors <= tolerance,
        minimum_recovery_steps
    )

    #measure opposing motor activation
    left_overlap = np.minimum(
        activations[response_slice, 0],
        activations[response_slice, 1]
    )

    right_overlap = np.minimum(
        activations[response_slice, 2],
        activations[response_slice, 3]
    )

    overlap_integral = float(
        np.sum(left_overlap + right_overlap) * dt
    )

    #validate decoder output
    reconstructed_left = max_velocity * (
        activations[:, 0] - activations[:, 1]
    )

    reconstructed_right = max_velocity * (
        activations[:, 2] - activations[:, 3]
    )

    decoder_error = max(
        float(np.max(np.abs(
            reconstructed_left - wheel_velocities[:, 0]
        ))),
        float(np.max(np.abs(
            reconstructed_right - wheel_velocities[:, 1]
        )))
    )

    baseline_error = float(np.max(np.abs(
        wheel_velocities[stimulus_start - 100:stimulus_start] -
        baseline_velocity
    )))

    final_recovery_error = float(np.max(np.abs(
        wheel_velocities[-100:] - baseline_velocity
    )))

    if architecture == "forward_excitation":
        unaffected_index = 0 if direction == "left" else 1
    else:
        unaffected_index = 1 if direction == "left" else 0

    unaffected_error = float(np.max(np.abs(
        wheel_velocities[response_slice, unaffected_index] -
        baseline_velocity
    )))

    drive_mismatches = int(np.sum(
        spikes[:, DRIVE] != 1
    ))

    if architecture in [
        "forward_inhibition",
        "forward_excitation"
    ]:
        inactive_reverse_spikes = int(
            np.sum(spikes[:, LR]) + np.sum(spikes[:, RR])
        )
    else:
        inactive_reverse_spikes = int(
            np.sum(spikes[:, outer_reverse])
        )

    if stimulus_steps == 0:
        control_error = float(np.max(np.abs(
            wheel_velocities[response_slice] -
            baseline_velocity
        )))
    else:
        control_error = np.nan

    #compare long stimuli with steady reference
    if stimulus_steps == 200:
        reference_steering_error = abs(
            float(np.mean(active_steering[-100:])) - target
        )
    else:
        reference_steering_error = np.nan

    minimum_turn_steps = math.ceil(
        math.log(1.0 - threshold / (resistance * turn_current)) /
        math.log(1.0 - dt / tau)
    )

    predicted_turn_spikes = (
        stimulus_steps // minimum_turn_steps
    )

    result = {
        "configuration": name,
        "architecture": architecture,
        "direction": direction,
        "turn_current": turn_current,
        "inhibitory_magnitude": wi,
        "excitatory_weight": we,
        "target_steering": target,
        "stimulus_steps": stimulus_steps,
        "stimulus_duration": stimulus_steps * dt,
        "phase_offset": phase_offset,
        "minimum_turn_steps": minimum_turn_steps,
        "predicted_turn_spikes": predicted_turn_spikes,
        "turn_spike_count": turn_spike_count,
        "turn_spike_count_error": abs(
            predicted_turn_spikes - turn_spike_count
        ),
        "reverse_spike_count": reverse_spike_count,
        "first_turn_spike_latency": first_turn_spike_latency,
        "first_reverse_spike_latency": first_reverse_spike_latency,
        "steering_activated": int(steering_activated),
        "target_attained": int(target_attained),
        "target_attained_during": int(target_attained_during),
        "first_steering_latency": first_steering_latency,
        "first_target_latency": first_target_latency,
        "peak_steering": peak_steering,
        "peak_during_stimulus": peak_during_stimulus,
        "peak_after_stimulus": peak_after_stimulus,
        "peak_target_percentage": 100.0 * peak_steering / target,
        "during_steering_area": during_area,
        "post_steering_area": post_area,
        "total_steering_area": total_area,
        "positive_during_area": positive_during_area,
        "positive_post_area": positive_post_area,
        "positive_total_area": positive_total_area,
        "wrong_direction_area": wrong_direction_area,
        "post_contribution_percentage": post_contribution,
        "ideal_steering_area": ideal_area,
        "area_ratio_percentage": area_ratio,
        "predicted_heading_degrees": predicted_heading_degrees,
        "predicted_forward_distance": predicted_forward_distance,
        "forward_distance_deviation": forward_distance_deviation,
        "practical_recovery_latency": practical_recovery,
        "exact_recovery_latency": exact_recovery,
        "overlap_integral": overlap_integral,
        "motor_spike_count": int(np.sum(
            response_spikes[:, LF:]
        )),
        "network_spike_count": int(np.sum(response_spikes)),
        "baseline_error": baseline_error,
        "final_recovery_error": final_recovery_error,
        "unaffected_error": unaffected_error,
        "decoder_error": decoder_error,
        "control_error": control_error,
        "drive_mismatches": drive_mismatches,
        "inactive_reverse_spikes": inactive_reverse_spikes,
        "reference_steering_error": reference_steering_error,
        "minimum_velocity": float(np.min(wheel_velocities)),
        "maximum_velocity": float(np.max(wheel_velocities))
    }

    trace = {
        "time": (
            np.arange(total_steps) - stimulus_start + 1
        ) * dt,
        "stimulus": stimulus,
        "spikes": spikes,
        "potentials": potentials,
        "currents": currents,
        "wheel_velocities": wheel_velocities,
        "steering": steering,
        "stimulus_duration": stimulus_steps * dt,
        "target": target
    }

    return result, trace


def finite_values(values):

    values = np.asarray(values, dtype=float)

    return values[np.isfinite(values)]


def finite_mean(values):

    values = finite_values(values)

    return float(np.mean(values)) if len(values) else np.nan


def finite_max(values):

    values = finite_values(values)

    return float(np.max(values)) if len(values) else np.nan


def finite_min(values):

    values = finite_values(values)

    return float(np.min(values)) if len(values) else np.nan


def finite_std(values):

    values = finite_values(values)

    return float(np.std(values)) if len(values) else np.nan


def save_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#run parameter sweep
print("=" * 110)
print("SHORT TURNING STIMULUS EXPERIMENT")
print("=" * 110)

expected_trials = (
    len(configurations) *
    len(stimulus_durations) *
    len(phase_offsets) *
    len(directions)
)

print(f"Expected trials: {expected_trials}")

trial_results = []
grouped_results = defaultdict(list)
representative_traces = {}
left_results = {}

maximum_mirror_error = 0.0
maximum_mirror_trace_error = 0.0
mirrored_undefined_mismatches = 0

mirror_metrics = [
    "turn_spike_count",
    "reverse_spike_count",
    "first_steering_latency",
    "first_target_latency",
    "peak_steering",
    "during_steering_area",
    "post_steering_area",
    "total_steering_area",
    "wrong_direction_area",
    "predicted_heading_degrees",
    "practical_recovery_latency",
    "exact_recovery_latency",
    "overlap_integral"
]

for config in configurations:

    name = config[0]

    print(f"\nRunning {name}")

    for stimulus_steps in stimulus_durations:

        for phase_offset in phase_offsets:

            for direction in directions:

                result, trace = run_trial(
                    config,
                    direction,
                    stimulus_steps,
                    phase_offset
                )

                trial_results.append(result)

                group_key = (
                    name,
                    direction,
                    stimulus_steps
                )

                grouped_results[group_key].append(result)

                mirror_key = (
                    name,
                    stimulus_steps,
                    phase_offset
                )

                if direction == "left":

                    left_results[mirror_key] = (
                        result,
                        trace["wheel_velocities"].copy()
                    )

                else:

                    left_result, left_velocities = (
                        left_results.pop(mirror_key)
                    )

                    mirror_trace_error = float(np.max(np.abs(
                        left_velocities -
                        trace["wheel_velocities"][:, ::-1]
                    )))

                    maximum_mirror_trace_error = max(
                        maximum_mirror_trace_error,
                        mirror_trace_error
                    )

                    for metric in mirror_metrics:

                        a = left_result[metric]
                        b = result[metric]

                        if np.isnan(a) != np.isnan(b):
                            mirrored_undefined_mismatches += 1

                        elif np.isfinite(a) and np.isfinite(b):

                            maximum_mirror_error = max(
                                maximum_mirror_error,
                                abs(a - b)
                            )

                if (
                    direction == "left" and
                    phase_offset == 0 and
                    stimulus_steps in [2, 5, 10, 20, 50, 200]
                ):
                    representative_traces[
                        (name, stimulus_steps)
                    ] = trace

    print(f"Cumulative trials: {len(trial_results)}")


#aggregate phase-offset measurements
summary_results = []

aggregate_metrics = [
    "turn_spike_count",
    "reverse_spike_count",
    "first_turn_spike_latency",
    "first_reverse_spike_latency",
    "first_steering_latency",
    "first_target_latency",
    "peak_steering",
    "peak_during_stimulus",
    "peak_after_stimulus",
    "peak_target_percentage",
    "during_steering_area",
    "post_steering_area",
    "total_steering_area",
    "positive_during_area",
    "positive_post_area",
    "positive_total_area",
    "wrong_direction_area",
    "post_contribution_percentage",
    "area_ratio_percentage",
    "predicted_heading_degrees",
    "predicted_forward_distance",
    "forward_distance_deviation",
    "practical_recovery_latency",
    "exact_recovery_latency",
    "overlap_integral",
    "motor_spike_count",
    "network_spike_count"
]

for key, rows in grouped_results.items():

    name, direction, stimulus_steps = key
    first = rows[0]

    summary = {
        "configuration": name,
        "architecture": first["architecture"],
        "direction": direction,
        "turn_current": first["turn_current"],
        "inhibitory_magnitude": first["inhibitory_magnitude"],
        "excitatory_weight": first["excitatory_weight"],
        "target_steering": first["target_steering"],
        "stimulus_steps": stimulus_steps,
        "stimulus_duration": stimulus_steps * dt,
        "phase_trials": len(rows),
        "turn_activation_probability": 100.0 * np.mean([
            r["turn_spike_count"] > 0 for r in rows
        ]),
        "reverse_activation_probability": 100.0 * np.mean([
            r["reverse_spike_count"] > 0 for r in rows
        ]),
        "steering_activation_probability": 100.0 * np.mean([
            r["steering_activated"] for r in rows
        ]),
        "target_attainment_probability": 100.0 * np.mean([
            r["target_attained"] for r in rows
        ]),
        "during_target_attainment_probability": 100.0 * np.mean([
            r["target_attained_during"] for r in rows
        ]),
        "practical_recovery_probability": 100.0 * np.mean([
            np.isfinite(r["practical_recovery_latency"])
            for r in rows
        ]),
        "exact_recovery_probability": 100.0 * np.mean([
            np.isfinite(r["exact_recovery_latency"])
            for r in rows
        ])
    }

    for metric in aggregate_metrics:

        values = [r[metric] for r in rows]

        summary[f"mean_{metric}"] = finite_mean(values)
        summary[f"std_{metric}"] = finite_std(values)
        summary[f"min_{metric}"] = finite_min(values)
        summary[f"max_{metric}"] = finite_max(values)

    summary_results.append(summary)


#calculate minimum robust stimulus durations
left_summary = [
    r for r in summary_results
    if r["direction"] == "left"
]

threshold_results = []

for config in configurations:

    name = config[0]

    rows = sorted(
        [
            r for r in left_summary
            if r["configuration"] == name
        ],
        key=lambda r: r["stimulus_steps"]
    )

    threshold_row = {
        "configuration": name,
        "target_steering": config[-1]
    }

    probability_metrics = [
        "turn_activation_probability",
        "reverse_activation_probability",
        "steering_activation_probability",
        "target_attainment_probability",
        "during_target_attainment_probability"
    ]

    for metric in probability_metrics:

        successful = [
            r for r in rows
            if r[metric] >= 100.0 - tolerance
        ]

        if successful:
            threshold_row[f"minimum_{metric}_duration"] = (
                successful[0]["stimulus_duration"]
            )
        else:
            threshold_row[f"minimum_{metric}_duration"] = np.nan

    threshold_results.append(threshold_row)


#validation
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print(f"Total trials: {len(trial_results)}")
print(f"Summary configurations: {len(summary_results)}")

control_trials = [
    r for r in trial_results
    if r["stimulus_steps"] == 0
]

print(f"Control trials: {len(control_trials)}")

error_metrics = [
    "control_error",
    "baseline_error",
    "final_recovery_error",
    "unaffected_error",
    "decoder_error",
    "reference_steering_error",
    "turn_spike_count_error"
]

for metric in error_metrics:

    print(
        f"Maximum {metric}: "
        f"{finite_max([r[metric] for r in trial_results])}"
    )

print(
    "Total drive mismatches:",
    sum(r["drive_mismatches"] for r in trial_results)
)

print(
    "Total inactive reverse spikes:",
    sum(r["inactive_reverse_spikes"] for r in trial_results)
)

print(
    "Maximum mirrored metric error:",
    maximum_mirror_error
)

print(
    "Maximum mirrored trace error:",
    maximum_mirror_trace_error
)

print(
    "Mirrored undefined mismatches:",
    mirrored_undefined_mismatches
)

print(
    "Minimum velocity:",
    min(r["minimum_velocity"] for r in trial_results)
)

print(
    "Maximum velocity:",
    max(r["maximum_velocity"] for r in trial_results)
)

print(
    "Trials with wrong-direction steering:",
    sum(
        r["wrong_direction_area"] > tolerance
        for r in trial_results
    )
)

print(
    "Maximum wrong-direction steering area:",
    max(r["wrong_direction_area"] for r in trial_results)
)

print(
    "Trials without practical recovery:",
    sum(
        not np.isfinite(r["practical_recovery_latency"])
        for r in trial_results
    )
)

print(
    "Trials without exact recovery:",
    sum(
        not np.isfinite(r["exact_recovery_latency"])
        for r in trial_results
    )
)


#print minimum stimulus durations
print("\n" + "=" * 110)
print("MINIMUM ROBUST STIMULUS DURATIONS")
print("=" * 110)

for row in threshold_results:

    print(f"\n{row['configuration']}")

    for metric, value in row.items():

        if metric.startswith("minimum_"):
            print(f"  {metric}: {value:.3f} s")


#print selected transient responses
print("\n" + "=" * 110)
print("SELECTED STIMULUS RESPONSES")
print("=" * 110)

selected_steps = [1, 5, 10, 20, 50, 200]

for config in configurations:

    name = config[0]

    print(f"\n{name}")

    rows = [
        r for r in left_summary
        if r["configuration"] == name
        and r["stimulus_steps"] in selected_steps
    ]

    for row in rows:

        print(
            f"Duration: {row['stimulus_duration']:5.3f} | "
            f"TURN spikes: {row['mean_turn_spike_count']:5.1f} | "
            f"Activation: {row['steering_activation_probability']:6.1f}% | "
            f"Peak: {row['mean_peak_steering']:6.3f} | "
            f"Target: {row['target_attainment_probability']:6.1f}% | "
            f"Area: {row['mean_total_steering_area']:7.4f} | "
            f"Post: {row['mean_post_contribution_percentage']:6.2f}% | "
            f"Heading: {row['mean_predicted_heading_degrees']:7.2f} | "
            f"Recovery: {row['max_exact_recovery_latency']:5.3f}"
        )


#print rotation candidates near ninety degrees
print("\n" + "=" * 110)
print("PREDICTED NINETY-DEGREE ROTATION COMPARISON")
print("=" * 110)

rotation_names = [
    "RE_rotation",
    "CT_continuous",
    "CT_periodic"
]

for name in rotation_names:

    rows = [
        r for r in left_summary
        if r["configuration"] == name
        and r["stimulus_steps"] > 0
    ]

    rows = sorted(
        rows,
        key=lambda r: abs(
            r["mean_predicted_heading_degrees"] - 90.0
        )
    )

    print(f"\n{name}")

    for row in rows[:3]:

        print(
            f"Duration: {row['stimulus_duration']:.3f} s | "
            f"Mean heading: {row['mean_predicted_heading_degrees']:.3f} deg | "
            f"Min: {row['min_predicted_heading_degrees']:.3f} | "
            f"Max: {row['max_predicted_heading_degrees']:.3f} | "
            f"Post contribution: "
            f"{row['mean_post_contribution_percentage']:.2f}% | "
            f"Exact recovery: "
            f"{row['max_exact_recovery_latency']:.3f} s"
        )


#save csv results
trials_path = script_dir / "short_turning_trials.csv"
summary_path = script_dir / "short_turning_summary.csv"
thresholds_path = script_dir / "short_turning_thresholds.csv"

save_csv(trials_path, trial_results)
save_csv(summary_path, summary_results)
save_csv(thresholds_path, threshold_results)


#graph helper functions
def configuration_rows(name):

    return sorted(
        [
            r for r in left_summary
            if r["configuration"] == name
        ],
        key=lambda r: r["stimulus_steps"]
    )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 activation probability
fig, ax = plt.subplots(figsize=(12, 7))

for config in configurations:

    name = config[0]
    rows = configuration_rows(name)

    ax.plot(
        [r["stimulus_duration"] for r in rows],
        [r["steering_activation_probability"] for r in rows],
        marker="o",
        label=name
    )

ax.set_xlim(-0.01, 0.7)
ax.set_xlabel("Stimulus duration (s)")
ax.set_ylabel("Steering activation probability (%)")
ax.set_title("Minimum stimulus duration for steering activation")
ax.grid(alpha=0.3)
ax.legend()

save_figure(fig, "01_activation_probability.png")


#graph 2 target attainment
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for config in configurations:

    name = config[0]
    rows = configuration_rows(name)
    durations = [r["stimulus_duration"] for r in rows]

    axes[0].plot(
        durations,
        [r["target_attainment_probability"] for r in rows],
        marker="o",
        label=name
    )

    axes[1].plot(
        durations,
        [r["during_target_attainment_probability"] for r in rows],
        marker="o",
        label=name
    )

axes[0].set_title("Target attainment over complete response")
axes[1].set_title("Target attainment during stimulus")

for ax in axes:

    ax.set_xlim(-0.01, 1.65)
    ax.set_xlabel("Stimulus duration (s)")
    ax.set_ylabel("Target attainment probability (%)")
    ax.grid(alpha=0.3)

axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")

save_figure(fig, "02_target_attainment.png")


#graph 3 representative transient traces
trace_names = [
    "FI_weak",
    "FI_moderate",
    "RE_rotation",
    "CT_continuous",
    "CT_periodic"
]

trace_durations = [5, 10, 20]

fig, axes = plt.subplots(
    len(trace_names),
    len(trace_durations),
    figsize=(16, 14),
    sharex=True
)

for i, name in enumerate(trace_names):

    for j, steps in enumerate(trace_durations):

        trace = representative_traces[(name, steps)]
        ax = axes[i, j]

        time = trace["time"]

        ax.plot(
            time,
            trace["steering"],
            label="Steering"
        )

        ax.axvspan(
            0.0,
            trace["stimulus_duration"],
            alpha=0.15,
            color="orange"
        )

        ax.axhline(
            trace["target"],
            linestyle="--",
            color="black",
            alpha=0.5
        )

        ax.set_xlim(-0.1, 1.3)
        ax.grid(alpha=0.3)

        ax.set_title(
            f"{name} | {steps * dt:.3f} s"
        )

        if j == 0:
            ax.set_ylabel("Steering (rad/s)")

        if i == len(trace_names) - 1:
            ax.set_xlabel("Time from stimulus onset (s)")

save_figure(fig, "03_transient_steering_traces.png")


#graph 4 accumulated steering
fig, ax = plt.subplots(figsize=(12, 7))

for config in configurations:

    name = config[0]
    rows = configuration_rows(name)

    ax.plot(
        [r["stimulus_duration"] for r in rows],
        [r["mean_total_steering_area"] for r in rows],
        marker="o",
        label=name
    )

ax.set_xlabel("Stimulus duration (s)")
ax.set_ylabel("Accumulated steering (rad)")
ax.set_title("Accumulated steering versus stimulus duration")
ax.grid(alpha=0.3)
ax.legend()

save_figure(fig, "04_accumulated_steering.png")


#graph 5 post-stimulus contribution
fig, ax = plt.subplots(figsize=(12, 7))

for config in configurations:

    name = config[0]
    rows = configuration_rows(name)

    ax.plot(
        [r["stimulus_duration"] for r in rows],
        [r["mean_post_contribution_percentage"] for r in rows],
        marker="o",
        label=name
    )

ax.set_xlim(0.0, 2.5)
ax.set_xlabel("Stimulus duration (s)")
ax.set_ylabel("Post-stimulus contribution (%)")
ax.set_title("Steering occurring after stimulus removal")
ax.grid(alpha=0.3)
ax.legend()

save_figure(fig, "05_post_stimulus_contribution.png")


#graph 6 predicted heading
fig, ax = plt.subplots(figsize=(12, 7))

for name in rotation_names:

    rows = configuration_rows(name)

    durations = np.array([
        r["stimulus_duration"] for r in rows
    ])

    mean_heading = np.array([
        r["mean_predicted_heading_degrees"] for r in rows
    ])

    min_heading = np.array([
        r["min_predicted_heading_degrees"] for r in rows
    ])

    max_heading = np.array([
        r["max_predicted_heading_degrees"] for r in rows
    ])

    line, = ax.plot(
        durations,
        mean_heading,
        marker="o",
        label=name
    )

    ax.fill_between(
        durations,
        min_heading,
        max_heading,
        color=line.get_color(),
        alpha=0.15
    )

ax.axhline(90.0, color="black", linestyle="--", label="90 degrees")
ax.set_xlim(0.0, 1.65)
ax.set_ylim(bottom=0.0)
ax.set_xlabel("Stimulus duration (s)")
ax.set_ylabel("Predicted heading change (degrees)")
ax.set_title("Ideal heading change for rotation candidates")
ax.grid(alpha=0.3)
ax.legend()

save_figure(fig, "06_predicted_heading.png")


#graph 7 recovery latency
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for config in configurations:

    name = config[0]
    rows = configuration_rows(name)
    durations = [r["stimulus_duration"] for r in rows]

    axes[0].plot(
        durations,
        [r["max_practical_recovery_latency"] for r in rows],
        marker="o",
        label=name
    )

    axes[1].plot(
        durations,
        [r["max_exact_recovery_latency"] for r in rows],
        marker="o",
        label=name
    )

axes[0].set_title("Practical recovery")
axes[1].set_title("Exact recovery")

for ax in axes:

    ax.set_xlim(0.0, 1.65)
    ax.set_xlabel("Stimulus duration (s)")
    ax.set_ylabel("Worst recovery latency (s)")
    ax.grid(alpha=0.3)

axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")

save_figure(fig, "07_recovery_latency.png")


#graph 8 neural motor activity during rotation
fig, axes = plt.subplots(
    len(rotation_names),
    1,
    figsize=(13, 10),
    sharex=True
)

for ax, name in zip(axes, rotation_names):

    trace = representative_traces[(name, 20)]
    time = trace["time"]

    for index, neuron_name in enumerate(
        ["DRIVE", "TURN", "LF", "LR", "RF", "RR"]
    ):

        spike_times = time[
            trace["spikes"][:, index] == 1
        ]

        ax.vlines(
            spike_times,
            index + 0.1,
            index + 0.8
        )

    ax.axvspan(
        0.0,
        trace["stimulus_duration"],
        alpha=0.15,
        color="orange"
    )

    ax.set_yticks(np.arange(6) + 0.45)
    ax.set_yticklabels(
        ["DRIVE", "TURN", "LF", "LR", "RF", "RR"]
    )

    ax.set_xlim(-0.15, 1.2)
    ax.set_title(name)
    ax.grid(axis="x", alpha=0.3)

axes[-1].set_xlabel("Time from stimulus onset (s)")

save_figure(fig, "08_rotation_spike_trains.png")


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {thresholds_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
