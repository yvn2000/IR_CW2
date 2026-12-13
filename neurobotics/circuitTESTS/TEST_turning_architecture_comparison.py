
import sys
import csv
from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#locate project files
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
baseline_velocity = 3.14

drive_current = 3.25
drive_weight = 2.0

baseline_steps = 200
stimulus_steps = 200
recovery_steps = 200
measurement_steps = 100

tolerance = 1e-9
settling_tolerance = 0.314
matching_tolerance = 0.314


#neuron indices
DRIVE = 0
TURN = 1
LF = 2
LR = 3
RF = 4
RR = 5

neuron_count = 6

architectures = [
    "forward_inhibition",
    "forward_excitation",
    "reverse_excitation",
    "combined_turning"
]

directions = ["left", "right"]
phase_offsets = list(range(10))

target_strengths = [
    0.628, 1.256, 1.884, 3.14, 6.28
]

turn_currents = [
    0.0, 1.22, 1.35, 1.65, 2.0, 3.25
]

single_weights = [
    0.0, 0.5, 0.75, 1.0, 1.25,
    1.5, 2.0, 2.5, 3.0, 3.25,
    4.0, 5.0, 6.0, 8.0
]

combined_weights = [
    (0.5, 1.25),
    (0.75, 1.25),
    (1.0, 1.25),
    (1.25, 1.25),
    (1.25, 1.5),
    (1.25, 2.0),
    (1.25, 2.5),
    (1.25, 3.25),
    (2.0, 3.25),
    (2.5, 3.25),
    (3.0, 3.25),
    (4.0, 3.25),
    (6.0, 2.0)
]


#output paths
graph_dir = script_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)

trials_path = script_dir / "turning_comparison_trials.csv"
summary_path = script_dir / "turning_comparison_summary.csv"
matched_path = script_dir / "turning_comparison_matched.csv"


def make_neurons():
    """creates identical lif neurons for the turning circuit"""
    return [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(neuron_count)
    ]


def make_decoder():
    """creates the bidirectional motor decoder using the configured parameters"""
    return BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )


def make_weights(architecture, direction, wi, we):
    """constructs the synaptic weight matrix for the selected turning architecture"""

    weights = np.zeros(
        (neuron_count, neuron_count),
        dtype=float
    )

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    if direction == "left":
        inner_forward = LF
        inner_reverse = LR
        outer_forward = RF
    else:
        inner_forward = RF
        inner_reverse = RR
        outer_forward = LF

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
        raise ValueError("unknown architecture")

    return weights


def make_configurations():
    """generates all parameter combinations for each turning architecture"""

    configurations = []

    for architecture in architectures:

        if architecture == "combined_turning":
            weight_pairs = [(0.0, 0.0)] + combined_weights

        elif architecture == "forward_inhibition":
            weight_pairs = [
                (weight, 0.0)
                for weight in single_weights
            ]

        else:
            weight_pairs = [
                (0.0, weight)
                for weight in single_weights
            ]

        for current, (wi, we) in product(
            turn_currents, weight_pairs
        ):

            configurations.append(
                (architecture, current, wi, we)
            )

    return configurations


def first_latency(condition):
    """calculates the time until a condition is first satisfied"""

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return float((indices[0] + 1) * dt)


def sustained_latency(condition):
    """calculates the time after which a condition remains continuously satisfied"""

    condition = np.asarray(condition, dtype=bool)

    if len(condition) == 0 or not condition[-1]:
        return np.nan

    failures = np.flatnonzero(~condition)

    if len(failures) == 0:
        return dt

    return float((failures[-1] + 2) * dt)


def finite_stat(values, function):
    """calculates a statistic using only finite numerical values"""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(function(values))


def safe_sort_value(value):
    """replaces nonfinite values with infinity for consistent ranking"""

    if np.isfinite(value):
        return value

    return np.inf


def run_trial(
    architecture,
    direction,
    turn_current,
    wi,
    we,
    phase_offset,
    return_history=False
):
    """simulates a turning circuit and measures its neural and motor performance"""

    neurons = make_neurons()
    decoder = make_decoder()

    weights = make_weights(
        architecture, direction, wi, we
    )

    stimulus_start = baseline_steps + phase_offset
    stimulus_end = stimulus_start + stimulus_steps
    total_steps = stimulus_end + recovery_steps

    baseline = slice(
        stimulus_start - measurement_steps,
        stimulus_start
    )

    stimulus = slice(
        stimulus_start,
        stimulus_end
    )

    steady = slice(
        stimulus_end - measurement_steps,
        stimulus_end
    )

    recovery = slice(
        stimulus_end,
        total_steps
    )

    final_recovery = slice(
        total_steps - measurement_steps,
        total_steps
    )

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros((total_steps, 2))
    activations = np.zeros((total_steps, 4))

    previous_spikes = np.zeros(neuron_count)
    external_currents = np.zeros(neuron_count)

    external_currents[DRIVE] = drive_current

    #simulate all neurons synchronously
    for t in range(total_steps):

        external_currents[TURN] = (
            turn_current
            if stimulus_start <= t < stimulus_end
            else 0.0
        )

        currents = (
            external_currents
            + weights @ previous_spikes
        )

        current_spikes = np.zeros(
            neuron_count,
            dtype=np.int8
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                currents[i], dt
            )

            current_spikes[i] = spike
            potentials[t, i] = potential

        left_velocity, right_velocity, diagnostics = (
            decoder.step(
                int(current_spikes[LF]),
                int(current_spikes[LR]),
                int(current_spikes[RF]),
                int(current_spikes[RR])
            )
        )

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

        spikes[t] = current_spikes
        previous_spikes = current_spikes.copy()

    #identify inner and outer wheel pathways
    if direction == "left":

        inner_wheel = 0
        outer_wheel = 1

        inner_forward = LF
        inner_reverse = LR

        outer_forward = RF
        outer_reverse = RR

        inner_f_index = 0
        inner_r_index = 1

    else:

        inner_wheel = 1
        outer_wheel = 0

        inner_forward = RF
        inner_reverse = RR

        outer_forward = LF
        outer_reverse = LR

        inner_f_index = 2
        inner_r_index = 3

    inner_velocity = velocities[:, inner_wheel]
    outer_velocity = velocities[:, outer_wheel]

    steering = outer_velocity - inner_velocity

    translation = (
        inner_velocity + outer_velocity
    ) / 2.0

    mean_inner = float(
        np.mean(inner_velocity[steady])
    )

    mean_outer = float(
        np.mean(outer_velocity[steady])
    )

    mean_steering = float(
        np.mean(steering[steady])
    )

    mean_translation = float(
        np.mean(translation[steady])
    )

    normalized_radius = (
        mean_translation / mean_steering
        if abs(mean_steering) > tolerance
        else np.nan
    )

    forward_retention = (
        100.0 * mean_translation
        / baseline_velocity
    )

    #measure opposing decoded motor activity
    forward_activation = activations[
        :, inner_f_index
    ]

    reverse_activation = activations[
        :, inner_r_index
    ]

    overlap = np.minimum(
        forward_activation,
        reverse_activation
    )

    total_activation = np.sum(
        forward_activation[steady]
        + reverse_activation[steady]
    )

    useful_activation = np.sum(
        np.abs(
            forward_activation[steady]
            - reverse_activation[steady]
        )
    )

    utilisation = (
        100.0 * useful_activation / total_activation
        if total_activation > tolerance
        else np.nan
    )

    #measure steering transitions
    first_steering = first_latency(
        steering[stimulus] > tolerance
    )

    if mean_steering > tolerance:

        steering_90_latency = first_latency(
            steering[stimulus]
            >= 0.9 * mean_steering
        )

        steering_settling = sustained_latency(
            np.abs(
                steering[stimulus] - mean_steering
            ) <= settling_tolerance + tolerance
        )

    else:

        steering_90_latency = np.nan
        steering_settling = np.nan

    recovery_latency = sustained_latency(
        np.all(
            np.abs(
                velocities[recovery]
                - baseline_velocity
            ) <= tolerance,
            axis=1
        )
    )

    residual_steering = float(
        np.sum(
            np.abs(steering[recovery])
        ) * dt
    )

    steering_rmse = float(
        np.sqrt(
            np.mean(
                (
                    steering[steady]
                    - mean_steering
                ) ** 2
            )
        )
    )

    translation_rmse = float(
        np.sqrt(
            np.mean(
                (
                    translation[steady]
                    - mean_translation
                ) ** 2
            )
        )
    )

    rotation_rmse = float(
        np.sqrt(
            np.mean(
                (
                    inner_velocity[steady]
                    + baseline_velocity
                ) ** 2
                +
                (
                    outer_velocity[steady]
                    - baseline_velocity
                ) ** 2
            )
        )
    )

    #measure neural firing frequencies
    duration = measurement_steps * dt

    firing_rates = (
        np.sum(spikes[steady], axis=0)
        / duration
    )

    total_motor_spikes = int(
        np.sum(spikes[steady, LF:RR + 1])
    )

    total_network_spikes = int(
        np.sum(spikes[steady])
    )

    #validate expected decoder outputs
    reconstructed_left = max_velocity * (
        activations[:, 0]
        - activations[:, 1]
    )

    reconstructed_right = max_velocity * (
        activations[:, 2]
        - activations[:, 3]
    )

    decoder_error = max(
        np.max(
            np.abs(
                velocities[:, 0]
                - reconstructed_left
            )
        ),
        np.max(
            np.abs(
                velocities[:, 1]
                - reconstructed_right
            )
        )
    )

    baseline_error = float(
        np.max(
            np.abs(
                velocities[baseline]
                - baseline_velocity
            )
        )
    )

    recovery_error = float(
        np.max(
            np.abs(
                velocities[final_recovery]
                - baseline_velocity
            )
        )
    )

    if architecture == "forward_excitation":

        unaffected_velocity = inner_velocity

    else:

        unaffected_velocity = outer_velocity

    unaffected_error = float(
        np.max(
            np.abs(
                unaffected_velocity[baseline_steps:]
                - baseline_velocity
            )
        )
    )

    is_control = (
        turn_current == 0.0
        or (wi == 0.0 and we == 0.0)
    )

    control_error = (
        float(
            np.max(
                np.abs(
                    velocities[baseline_steps:]
                    - baseline_velocity
                )
            )
        )
        if is_control
        else np.nan
    )

    #validate inactive reverse pathways
    inactive_reverse_spikes = int(
        np.sum(spikes[:, outer_reverse])
    )

    if architecture in [
        "forward_inhibition",
        "forward_excitation"
    ]:

        inactive_reverse_spikes += int(
            np.sum(spikes[:, inner_reverse])
        )

    else:

        inactive_reverse_spikes += int(
            np.sum(
                spikes[:stimulus_start, inner_reverse]
            )
        )

    result = {
        "architecture": architecture,
        "direction": direction,
        "turn_current": turn_current,
        "inhibitory_weight": wi,
        "excitatory_weight": we,
        "phase_offset": phase_offset,

        "turn_frequency": firing_rates[TURN],
        "inner_forward_frequency":
            firing_rates[inner_forward],
        "inner_reverse_frequency":
            firing_rates[inner_reverse],
        "outer_forward_frequency":
            firing_rates[outer_forward],
        "outer_reverse_frequency":
            firing_rates[outer_reverse],

        "mean_inner_velocity": mean_inner,
        "mean_outer_velocity": mean_outer,

        "mean_left_velocity": float(
            np.mean(velocities[steady, 0])
        ),

        "mean_right_velocity": float(
            np.mean(velocities[steady, 1])
        ),

        "mean_steering": mean_steering,
        "mean_translation": mean_translation,
        "forward_retention": forward_retention,
        "normalized_radius": normalized_radius,

        "steering_rmse": steering_rmse,
        "translation_rmse": translation_rmse,
        "rotation_rmse": rotation_rmse,

        "minimum_steering": float(
            np.min(steering[steady])
        ),

        "maximum_steering": float(
            np.max(steering[steady])
        ),

        "mean_overlap": float(
            np.mean(overlap[steady])
        ),

        "maximum_overlap": float(
            np.max(overlap[steady])
        ),

        "utilisation": utilisation,

        "total_motor_spikes": total_motor_spikes,
        "total_network_spikes": total_network_spikes,

        "first_steering_latency": first_steering,
        "steering_90_latency": steering_90_latency,
        "steering_settling_latency": steering_settling,
        "recovery_latency": recovery_latency,
        "residual_steering": residual_steering,

        "minimum_inner_forward_potential": float(
            np.min(
                potentials[stimulus, inner_forward]
            )
        ),

        "full_rotation": int(
            rotation_rmse <= tolerance
        ),

        "clean_rotation": int(
            rotation_rmse <= tolerance
            and np.max(overlap[steady]) <= tolerance
            and firing_rates[inner_forward] <= tolerance
        ),

        "is_control": int(is_control),
        "control_error": control_error,
        "baseline_error": baseline_error,
        "recovery_error": recovery_error,
        "unaffected_error": unaffected_error,
        "decoder_error": float(decoder_error),

        "inactive_reverse_spikes":
            inactive_reverse_spikes,

        "drive_spike_mismatches": int(
            np.sum(spikes[:, DRIVE] != 1)
        ),

        "incorrect_steady_steering_samples": int(
            np.sum(
                steering[steady] < -tolerance
            )
        ),

        "minimum_recorded_velocity": float(
            np.min(velocities)
        ),

        "maximum_recorded_velocity": float(
            np.max(velocities)
        )
    }

    #retain target tracking errors for matching
    for target in target_strengths:

        key = f"target_{target:.3f}_rmse"

        result[key] = float(
            np.sqrt(
                np.mean(
                    (
                        steering[steady] - target
                    ) ** 2
                )
            )
        )

    if return_history:

        history = {
            "time": (
                np.arange(total_steps)
                - stimulus_start + 1
            ) * dt,

            "spikes": spikes,
            "potentials": potentials,
            "velocities": velocities,
            "activations": activations,
            "steering": steering,
            "translation": translation,
            "overlap": overlap
        }

        return result, history

    return result


def save_csv(path, rows):
    """exports numerical experiment results to a csv file"""

    if not rows:
        return

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize_trials(results):
    """aggregates performance measurements across stimulus phase offsets"""

    groups = defaultdict(list)

    for row in results:

        key = (
            row["architecture"],
            row["direction"],
            row["turn_current"],
            row["inhibitory_weight"],
            row["excitatory_weight"]
        )

        groups[key].append(row)

    summary = []

    excluded = {
        "architecture",
        "direction",
        "turn_current",
        "inhibitory_weight",
        "excitatory_weight",
        "phase_offset"
    }

    for key, rows in groups.items():

        architecture, direction, current, wi, we = key

        output = {
            "architecture": architecture,
            "direction": direction,
            "turn_current": current,
            "inhibitory_weight": wi,
            "excitatory_weight": we,
            "trials": len(rows)
        }

        for metric in rows[0]:

            if metric in excluded:
                continue

            values = [
                row[metric]
                for row in rows
            ]

            output[f"{metric}_mean"] = finite_stat(
                values, np.mean
            )

            output[f"{metric}_min"] = finite_stat(
                values, np.min
            )

            output[f"{metric}_max"] = finite_stat(
                values, np.max
            )

        output["phase_steering_spread"] = (
            output["mean_steering_max"]
            - output["mean_steering_min"]
        )

        output["settling_success_percentage"] = (
            100.0 * np.mean([
                np.isfinite(
                    row["steering_settling_latency"]
                )
                for row in rows
            ])
        )

        output["recovery_success_percentage"] = (
            100.0 * np.mean([
                np.isfinite(row["recovery_latency"])
                and row["recovery_error"] <= tolerance
                for row in rows
            ])
        )

        output["robust_full_rotation"] = int(
            all(
                row["full_rotation"]
                for row in rows
            )
        )

        output["robust_clean_rotation"] = int(
            all(
                row["clean_rotation"]
                for row in rows
            )
        )

        summary.append(output)

    return summary


def select_matched_configurations(summary):
    """selects comparable configurations that achieve similar target steering strengths"""

    left_rows = [
        row for row in summary
        if row["direction"] == "left"
    ]

    matched = []

    for target in target_strengths:

        for architecture in architectures:

            candidates = [
                row for row in left_rows
                if row["architecture"] == architecture
                and row["mean_steering_min"] > tolerance
                and row["recovery_success_percentage"] == 100.0
            ]

            if not candidates:
                continue

            target_key = f"target_{target:.3f}_rmse_max"

            #prioritize target tracking and stability
            candidates.sort(
                key=lambda row: (
                    round(row[target_key], 10),
                    round(row["steering_rmse_max"], 10),
                    -row["settling_success_percentage"],
                    safe_sort_value(
                        row["steering_settling_latency_max"]
                    ),
                    row["recovery_latency_max"],
                    row["mean_overlap_mean"],
                    row["residual_steering_mean"],
                    row["inhibitory_weight"]
                    + row["excitatory_weight"]
                )
            )

            selected = candidates[0]

            worst_mean_error = max(
                abs(
                    selected["mean_steering_min"]
                    - target
                ),
                abs(
                    selected["mean_steering_max"]
                    - target
                )
            )

            target_rmse = selected[target_key]

            is_match = (
                worst_mean_error
                <= matching_tolerance + tolerance
                and target_rmse
                <= matching_tolerance + tolerance
            )

            output = {
                "target_steering": target,
                "matched": int(is_match),
                "worst_mean_target_error":
                    worst_mean_error,
                "worst_target_rmse": target_rmse
            }

            output.update(selected)
            matched.append(output)

    return matched


def validate_mirroring(results):
    """checks whether left and right turning configurations produce mirrored responses"""

    lookup = {}

    for row in results:

        key = (
            row["architecture"],
            row["direction"],
            row["turn_current"],
            row["inhibitory_weight"],
            row["excitatory_weight"],
            row["phase_offset"]
        )

        lookup[key] = row

    maximum_velocity_error = 0.0
    maximum_metric_error = 0.0
    undefined_mismatches = 0

    excluded = {
        "architecture",
        "direction",
        "mean_left_velocity",
        "mean_right_velocity"
    }

    for key, left in lookup.items():

        if key[1] != "left":
            continue

        right_key = (
            key[0],
            "right",
            *key[2:]
        )

        right = lookup[right_key]

        maximum_velocity_error = max(
            maximum_velocity_error,
            abs(
                left["mean_left_velocity"]
                - right["mean_right_velocity"]
            ),
            abs(
                left["mean_right_velocity"]
                - right["mean_left_velocity"]
            )
        )

        for metric in left:

            if metric in excluded:
                continue

            a = left[metric]
            b = right[metric]

            if np.isnan(a) and np.isnan(b):
                continue

            if np.isnan(a) or np.isnan(b):

                undefined_mismatches += 1
                continue

            maximum_metric_error = max(
                maximum_metric_error,
                abs(a - b)
            )

    return (
        maximum_velocity_error,
        maximum_metric_error,
        undefined_mismatches
    )


def save_figure(fig, filename):
    """saves an experiment figure to the generated graph directory"""

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_representative_responses():
    """plots neural activity and motor responses for representative turning configurations"""

    configurations = [
        ("forward_inhibition", 3.25, 1.25, 0.0),
        ("forward_excitation", 3.25, 0.0, 1.25),
        ("reverse_excitation", 3.25, 0.0, 3.25),
        ("combined_turning", 3.25, 1.25, 2.5)
    ]

    fig, axes = plt.subplots(
        4, 3,
        figsize=(17, 13),
        sharex=True
    )

    for i, config in enumerate(configurations):

        architecture, current, wi, we = config

        _, history = run_trial(
            architecture,
            "left",
            current,
            wi,
            we,
            0,
            return_history=True
        )

        time = history["time"]

        axes[i, 0].plot(
            time,
            history["velocities"][:, 0],
            label="left"
        )

        axes[i, 0].plot(
            time,
            history["velocities"][:, 1],
            label="right"
        )

        axes[i, 1].plot(
            time,
            history["steering"],
            label="steering"
        )

        axes[i, 1].plot(
            time,
            history["translation"],
            label="mean wheel velocity"
        )

        for j, neuron in enumerate(
            [TURN, LF, LR, RF, RR]
        ):

            spike_times = time[
                history["spikes"][:, neuron] == 1
            ]

            axes[i, 2].scatter(
                spike_times,
                np.full(len(spike_times), j),
                marker="|",
                s=15
            )

        axes[i, 2].set_yticks(
            range(5),
            ["TURN", "LF", "LR", "RF", "RR"]
        )

        axes[i, 0].set_ylabel(
            f"{architecture}\nvelocity (rad/s)"
        )

        axes[i, 0].legend()
        axes[i, 1].legend()

        for ax in axes[i]:

            ax.axvspan(
                0,
                stimulus_steps * dt,
                alpha=0.08
            )

            ax.set_xlim(-0.5, 7.4)
            ax.grid(alpha=0.2)

    axes[0, 0].set_title("wheel velocities")
    axes[0, 1].set_title("steering and translation")
    axes[0, 2].set_title("neural spike trains")

    for ax in axes[-1]:
        ax.set_xlabel("time relative to stimulus (s)")

    save_figure(
        fig, "01_representative_responses.png"
    )


def plot_movement_capabilities(summary):
    """compares achievable steering strengths and retained forward movement"""

    fig, ax = plt.subplots(figsize=(10, 7))

    for architecture in architectures:

        rows = [
            row for row in summary
            if row["architecture"] == architecture
            and row["direction"] == "left"
        ]

        ax.scatter(
            [
                row["mean_steering_mean"]
                for row in rows
            ],
            [
                row["forward_retention_mean"]
                for row in rows
            ],
            label=architecture,
            alpha=0.5
        )

    ax.axhline(0, linestyle="--", color="black")
    ax.axhline(100, linestyle=":", color="black")

    ax.set_xlabel("mean steering (rad/s)")
    ax.set_ylabel("forward retention (%)")
    ax.set_title("achievable movement capabilities")

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, "02_movement_capabilities.png"
    )


def plot_matched_metric(
    matched, metric, ylabel, filename
):
    """compares a selected performance metric across matched turning configurations"""

    fig, ax = plt.subplots(figsize=(11, 7))

    for architecture in architectures:

        rows = [
            row for row in matched
            if row["architecture"] == architecture
            and row["matched"] == 1
        ]

        rows.sort(
            key=lambda row: row["target_steering"]
        )

        ax.plot(
            [
                row["target_steering"]
                for row in rows
            ],
            [
                row[metric]
                for row in rows
            ],
            marker="o",
            label=architecture
        )

    ax.set_xticks(target_strengths)
    ax.set_xlabel("target steering (rad/s)")
    ax.set_ylabel(ylabel)

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(fig, filename)


def plot_latency_comparison(matched):
    """compares steering onset, settling and recovery latencies"""

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    metrics = [
        (
            "first_steering_latency_max",
            "first steering latency (s)"
        ),
        (
            "steering_settling_latency_max",
            "settling latency (s)"
        ),
        (
            "recovery_latency_max",
            "recovery latency (s)"
        )
    ]

    for ax, (metric, ylabel) in zip(
        axes, metrics
    ):

        for architecture in architectures:

            rows = [
                row for row in matched
                if row["architecture"] == architecture
                and row["matched"] == 1
            ]

            if metric == "steering_settling_latency_max":

                rows = [
                    row for row in rows
                    if row["settling_success_percentage"]
                    == 100.0
                ]

            rows.sort(
                key=lambda row: row["target_steering"]
            )

            ax.plot(
                [
                    row["target_steering"]
                    for row in rows
                ],
                [
                    row[metric]
                    for row in rows
                ],
                marker="o",
                label=architecture
            )

        ax.set_xlabel("target steering (rad/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    axes[-1].legend()

    save_figure(
        fig, "05_latency_comparison.png"
    )


def plot_neural_activity(matched):
    """compares motor activation overlap, utilisation and spike counts"""

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5)
    )

    metrics = [
        ("mean_overlap_mean", "activation overlap"),
        ("utilisation_mean", "inner utilisation (%)"),
        ("total_motor_spikes_mean", "motor spike count")
    ]

    for ax, (metric, ylabel) in zip(
        axes, metrics
    ):

        for architecture in architectures:

            rows = [
                row for row in matched
                if row["architecture"] == architecture
                and row["matched"] == 1
            ]

            rows.sort(
                key=lambda row: row["target_steering"]
            )

            ax.plot(
                [
                    row["target_steering"]
                    for row in rows
                ],
                [
                    row[metric]
                    for row in rows
                ],
                marker="o",
                label=architecture
            )

        ax.set_xlabel("target steering (rad/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    axes[-1].legend()

    save_figure(
        fig, "06_neural_activity_comparison.png"
    )


def print_results(results, summary, matched):
    """prints validation measurements, architecture limitations and matched comparisons"""

    print("\n" + "=" * 110)
    print("VALIDATION")
    print("=" * 110)

    print("Total trials:", len(results))
    print("Parameter combinations:", len(summary))

    print(
        "Control trials:",
        sum(row["is_control"] for row in results)
    )

    error_metrics = [
        "control_error",
        "baseline_error",
        "recovery_error",
        "unaffected_error",
        "decoder_error"
    ]

    for metric in error_metrics:

        print(
            f"Maximum {metric}:",
            finite_stat(
                [row[metric] for row in results],
                np.max
            )
        )

    count_metrics = [
        "inactive_reverse_spikes",
        "drive_spike_mismatches",
        "incorrect_steady_steering_samples"
    ]

    for metric in count_metrics:

        print(
            f"Total {metric}:",
            sum(row[metric] for row in results)
        )

    mirror_velocity, mirror_metric, undefined = (
        validate_mirroring(results)
    )

    print("Maximum mirrored velocity error:", mirror_velocity)
    print("Maximum mirrored metric error:", mirror_metric)
    print("Mirrored undefined mismatches:", undefined)

    print(
        "Minimum recorded velocity:",
        min(
            row["minimum_recorded_velocity"]
            for row in results
        )
    )

    print(
        "Maximum recorded velocity:",
        max(
            row["maximum_recorded_velocity"]
            for row in results
        )
    )

    print(
        "Maximum phase steering spread:",
        max(
            row["phase_steering_spread"]
            for row in summary
        )
    )

    print("\n" + "=" * 110)
    print("ARCHITECTURE MOVEMENT LIMITS")
    print("=" * 110)

    for architecture in architectures:

        rows = [
            row for row in summary
            if row["architecture"] == architecture
            and row["direction"] == "left"
        ]

        print(f"\nArchitecture: {architecture}")

        print(
            "Maximum mean steering:",
            max(
                row["mean_steering_mean"]
                for row in rows
            )
        )

        print(
            "Minimum forward retention:",
            min(
                row["forward_retention_mean"]
                for row in rows
            )
        )

        print(
            "Maximum forward retention:",
            max(
                row["forward_retention_mean"]
                for row in rows
            )
        )

        print(
            "Robust full rotation configurations:",
            sum(
                row["robust_full_rotation"]
                for row in rows
            )
        )

        print(
            "Robust clean rotation configurations:",
            sum(
                row["robust_clean_rotation"]
                for row in rows
            )
        )

    print("\n" + "=" * 110)
    print("MATCHED STEERING COMPARISON")
    print("=" * 110)

    for target in target_strengths:

        print(f"\nTarget steering: {target:.3f} rad/s")

        for row in matched:

            if row["target_steering"] != target:
                continue

            status = (
                "MATCH"
                if row["matched"]
                else "UNMATCHED"
            )

            print(
                f"{row['architecture']:20s} | "
                f"{status:9s} | "
                f"I: {row['turn_current']:5.2f} | "
                f"Wi: {row['inhibitory_weight']:5.2f} | "
                f"We: {row['excitatory_weight']:5.2f}"
            )

            print(
                f"  Steering: "
                f"{row['mean_steering_mean']:.4f} | "
                f"Target RMSE: "
                f"{row['worst_target_rmse']:.4f} | "
                f"Inner: "
                f"{row['mean_inner_velocity_mean']:.4f} | "
                f"Outer: "
                f"{row['mean_outer_velocity_mean']:.4f}"
            )

            print(
                f"  Forward: "
                f"{row['forward_retention_mean']:.2f}% | "
                f"Radius/L: "
                f"{row['normalized_radius_mean']:.4f} | "
                f"Overlap: "
                f"{row['mean_overlap_mean']:.4f} | "
                f"Utilisation: "
                f"{row['utilisation_mean']:.2f}%"
            )

            print(
                f"  First onset: "
                f"{row['first_steering_latency_max']:.3f} | "
                f"90% onset: "
                f"{row['steering_90_latency_max']:.3f} | "
                f"Settling: "
                f"{row['steering_settling_latency_max']:.3f} | "
                f"Settling success: "
                f"{row['settling_success_percentage']:.1f}%"
            )

            print(
                f"  Recovery: "
                f"{row['recovery_latency_max']:.3f} | "
                f"Residual: "
                f"{row['residual_steering_mean']:.4f} | "
                f"Motor spikes: "
                f"{row['total_motor_spikes_mean']:.1f} | "
                f"Network spikes: "
                f"{row['total_network_spikes_mean']:.1f}"
            )

    print("\n" + "=" * 110)
    print("PROVISIONAL ROTATION CANDIDATES")
    print("=" * 110)

    candidates = [
        ("reverse_excitation", 3.25, 0.0, 3.25),
        ("combined_turning", 3.25, 1.25, 2.5),
        ("combined_turning", 2.0, 3.0, 3.25)
    ]

    for architecture, current, wi, we in candidates:

        rows = [
            row for row in summary
            if row["direction"] == "left"
            and row["architecture"] == architecture
            and row["turn_current"] == current
            and row["inhibitory_weight"] == wi
            and row["excitatory_weight"] == we
        ]

        for row in rows:

            print(
                f"\n{architecture} | "
                f"I: {current} | Wi: {wi} | We: {we}"
            )

            print(
                "Steering:",
                row["mean_steering_mean"]
            )

            print(
                "Forward retention:",
                row["forward_retention_mean"]
            )

            print(
                "Rotation RMSE:",
                row["rotation_rmse_max"]
            )

            print(
                "Worst settling latency:",
                row["steering_settling_latency_max"]
            )

            print(
                "Settling success:",
                row["settling_success_percentage"]
            )

            print(
                "Worst recovery latency:",
                row["recovery_latency_max"]
            )

            print(
                "Mean residual steering:",
                row["residual_steering_mean"]
            )

            print(
                "Mean utilisation:",
                row["utilisation_mean"]
            )

            print(
                "Mean motor spikes:",
                row["total_motor_spikes_mean"]
            )

            print(
                "Mean network spikes:",
                row["total_network_spikes_mean"]
            )


def main():
    """executes the complete turning architecture experiment and generates its outputs"""

    configurations = make_configurations()

    print("=" * 110)
    print("TURNING ARCHITECTURE COMPARISON")
    print("=" * 110)

    print(
        "Configurations per direction:",
        len(configurations)
    )

    print(
        "Expected trials:",
        len(configurations)
        * len(directions)
        * len(phase_offsets)
    )

    results = []

    for architecture in architectures:

        selected = [
            config for config in configurations
            if config[0] == architecture
        ]

        print(f"\nRunning {architecture}")

        for config, direction, offset in product(
            selected,
            directions,
            phase_offsets
        ):

            name, current, wi, we = config

            results.append(
                run_trial(
                    name,
                    direction,
                    current,
                    wi,
                    we,
                    offset
                )
            )

        print(
            "Cumulative trials:",
            len(results)
        )

    summary = summarize_trials(results)

    matched = select_matched_configurations(
        summary
    )

    #save numerical results before plotting
    save_csv(trials_path, results)
    save_csv(summary_path, summary)
    save_csv(matched_path, matched)

    print_results(
        results, summary, matched
    )

    plot_representative_responses()
    plot_movement_capabilities(summary)

    plot_matched_metric(
        matched,
        "forward_retention_mean",
        "forward retention (%)",
        "03_forward_retention.png"
    )

    plot_matched_metric(
        matched,
        "normalized_radius_mean",
        "normalized turning radius",
        "04_turning_radius.png"
    )

    plot_latency_comparison(matched)
    plot_neural_activity(matched)

    plot_matched_metric(
        matched,
        "residual_steering_mean",
        "residual wheel difference (rad)",
        "07_residual_steering.png"
    )

    print("\nSaved:", trials_path)
    print("Saved:", summary_path)
    print("Saved:", matched_path)
    print("Graphs saved to:", graph_dir)

    plt.show()


if __name__ == "__main__":
    main()
