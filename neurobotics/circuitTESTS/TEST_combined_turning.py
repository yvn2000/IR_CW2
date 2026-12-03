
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
reference_frequency = 31.25
max_velocity = 6.28
baseline_velocity = 3.14

drive_current = 3.25
drive_weight = 2.0

baseline_steps = 200
stimulus_steps = 200
recovery_steps = 200
measurement_steps = 100

tolerance = 1e-9


#parameter sweep
turn_currents = [
    0.0, 1.22, 1.35, 1.65, 2.0, 3.25
]

inhibitory_weights = [
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 2.0,
    2.5, 3.0, 4.0, 6.0, 8.0
]

excitatory_weights = [
    0.0, 0.75, 1.0, 1.05,
    1.25, 1.5, 1.86, 1.87,
    2.0, 2.5, 3.0, 3.124,
    3.125, 3.25, 4.0, 6.0, 8.0
]

phase_offsets = list(range(10))
directions = ["left", "right"]


#neuron indices
DRIVE = 0
TURN = 1
LF = 2
LR = 3
RF = 4
RR = 5

neuron_names = [
    "DRIVE", "TURN", "LF", "LR", "RF", "RR"
]

neuron_count = len(neuron_names)


#output paths
graph_dir = script_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)

trials_path = script_dir / "combined_turning_trials.csv"
summary_path = script_dir / "combined_turning_summary.csv"


def make_neurons():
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
    return BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )


def make_weights(direction, inhibitory_weight,
                 excitatory_weight):

    weights = np.zeros(
        (neuron_count, neuron_count),
        dtype=float
    )

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    if direction == "left":
        weights[LF, TURN] = -inhibitory_weight
        weights[LR, TURN] = excitatory_weight
    else:
        weights[RF, TURN] = -inhibitory_weight
        weights[RR, TURN] = excitatory_weight

    return weights


def first_latency(condition):
    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def sustained_latency(condition):
    condition = np.asarray(condition, dtype=bool)

    if len(condition) == 0 or not condition[-1]:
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

    return float(np.mean(values))


def finite_max(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.max(values))


def finite_min(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.min(values))


def theoretical_frequency(current):
    if current <= threshold:
        return 0.0

    decay = 1.0 - dt / tau

    period = np.log(
        1.0 - threshold / (resistance * current)
    ) / np.log(decay)

    period = max(
        1, int(np.ceil(period - 1e-10))
    )

    return 1.0 / (period * dt)


def theoretical_velocity(inhibitory_weight,
                         excitatory_weight):

    forward_frequency = theoretical_frequency(
        drive_weight - inhibitory_weight
    )

    reverse_frequency = theoretical_frequency(
        excitatory_weight
    )

    velocity = max_velocity * (
        forward_frequency - reverse_frequency
    ) / reference_frequency

    return (
        forward_frequency,
        reverse_frequency,
        velocity
    )


def run_trial(direction, turn_current,
              inhibitory_weight, excitatory_weight,
              phase_offset, return_history=False):

    neurons = make_neurons()
    decoder = make_decoder()

    weights = make_weights(
        direction,
        inhibitory_weight,
        excitatory_weight
    )

    stimulus_start = baseline_steps + phase_offset
    stimulus_end = stimulus_start + stimulus_steps
    total_steps = stimulus_end + recovery_steps

    measurement_start = stimulus_end - measurement_steps

    steady = slice(measurement_start, stimulus_end)
    baseline = slice(stimulus_start - 50, stimulus_start)
    stimulus = slice(stimulus_start, stimulus_end)
    recovery = slice(stimulus_end, total_steps)
    final_recovery = slice(total_steps - 50, total_steps)

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    currents = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros((total_steps, 2))
    activations = np.zeros((total_steps, 4))

    previous_spikes = np.zeros(neuron_count)
    external_currents = np.zeros(neuron_count)

    external_currents[DRIVE] = drive_current

    #simulate the complete trial without intermediate resets
    for t in range(total_steps):

        external_currents[TURN] = (
            turn_current
            if stimulus_start <= t < stimulus_end
            else 0.0
        )

        synaptic_currents = weights @ previous_spikes

        total_currents = (
            external_currents + synaptic_currents
        )

        current_spikes = np.zeros(
            neuron_count,
            dtype=np.int8
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                total_currents[i], dt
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
        currents[t] = total_currents

        previous_spikes = current_spikes.copy()

    #identify targeted and unaffected motor pathways
    if direction == "left":
        target_wheel = 0
        unaffected_wheel = 1

        target_forward = LF
        target_reverse = LR

        forward_activation_index = 0
        reverse_activation_index = 1

        unaffected_reverse = RR

    else:
        target_wheel = 1
        unaffected_wheel = 0

        target_forward = RF
        target_reverse = RR

        forward_activation_index = 2
        reverse_activation_index = 3

        unaffected_reverse = LR

    target_velocity = velocities[:, target_wheel]
    unaffected_velocity = velocities[:, unaffected_wheel]

    forward_activation = activations[
        :, forward_activation_index
    ]

    reverse_activation = activations[
        :, reverse_activation_index
    ]

    steering = unaffected_velocity - target_velocity

    measurement_duration = measurement_steps * dt

    forward_frequency = (
        np.sum(spikes[steady, target_forward])
        / measurement_duration
    )

    reverse_frequency = (
        np.sum(spikes[steady, target_reverse])
        / measurement_duration
    )

    turn_frequency = (
        np.sum(spikes[steady, TURN])
        / measurement_duration
    )

    overlap = np.minimum(
        forward_activation,
        reverse_activation
    )

    total_activation = np.sum(
        forward_activation[steady]
        + reverse_activation[steady]
    )

    net_activation = np.sum(
        np.abs(
            forward_activation[steady]
            - reverse_activation[steady]
        )
    )

    utilisation = (
        100.0 * net_activation / total_activation
        if total_activation > tolerance
        else np.nan
    )

    forward_retention = (
        100.0
        * np.mean(
            target_velocity[steady]
            + unaffected_velocity[steady]
        )
        / (2.0 * baseline_velocity)
    )

    rotation_rmse = np.sqrt(
        np.mean(
            (target_velocity[steady]
             + baseline_velocity) ** 2
        )
    )

    #measure transition timing
    steering_onset = first_latency(
        steering[stimulus] > tolerance
    )

    reverse_onset = first_latency(
        target_velocity[stimulus] < -tolerance
    )

    pivot_onset = sustained_latency(
        np.isclose(
            target_velocity[stimulus],
            0.0,
            atol=tolerance,
            rtol=0.0
        )
    )

    full_rotation_onset = sustained_latency(
        np.isclose(
            target_velocity[stimulus],
            -baseline_velocity,
            atol=tolerance,
            rtol=0.0
        )
    )

    recovery_latency = sustained_latency(
        np.isclose(
            target_velocity[recovery],
            baseline_velocity,
            atol=tolerance,
            rtol=0.0
        )
        &
        np.isclose(
            unaffected_velocity[recovery],
            baseline_velocity,
            atol=tolerance,
            rtol=0.0
        )
    )

    residual = np.sum(
        np.abs(steering[recovery])
    ) * dt

    #independently reconstruct decoder outputs
    expected_left = max_velocity * (
        activations[:, 0] - activations[:, 1]
    )

    expected_right = max_velocity * (
        activations[:, 2] - activations[:, 3]
    )

    decoder_error = max(
        np.max(np.abs(
            velocities[:, 0] - expected_left
        )),
        np.max(np.abs(
            velocities[:, 1] - expected_right
        ))
    )

    baseline_error = np.max(
        np.abs(
            velocities[baseline] - baseline_velocity
        )
    )

    recovery_error = np.max(
        np.abs(
            velocities[final_recovery] - baseline_velocity
        )
    )

    unaffected_error = np.max(
        np.abs(
            unaffected_velocity[baseline_steps:]
            - baseline_velocity
        )
    )

    is_control = (
        turn_current == 0.0
        or (
            inhibitory_weight == 0.0
            and excitatory_weight == 0.0
        )
    )

    control_error = (
        np.max(np.abs(
            velocities[baseline_steps:]
            - baseline_velocity
        ))
        if is_control else np.nan
    )

    inactive_reverse_spikes = (
        np.sum(spikes[:, unaffected_reverse])
        + np.sum(
            spikes[:stimulus_start, target_reverse]
        )
    )

    #verify that reverse spikes have presynaptic support
    previous_turn_spikes = np.concatenate(
        ([0], spikes[:-1, TURN])
    )

    unsupported_reverse_spikes = np.sum(
        (spikes[:, target_reverse] == 1)
        & (previous_turn_spikes == 0)
    )

    transmission_excess = max(
        0,
        int(np.sum(spikes[:, target_reverse]))
        - int(np.sum(spikes[:, TURN]))
    )

    #continuous stimulus theoretical comparison
    if turn_current == 3.25:

        theory_forward, theory_reverse, theory_velocity = (
            theoretical_velocity(
                inhibitory_weight,
                excitatory_weight
            )
        )

        theory_error = abs(
            np.mean(target_velocity[steady])
            - theory_velocity
        )

    else:
        theory_forward = np.nan
        theory_reverse = np.nan
        theory_velocity = np.nan
        theory_error = np.nan

    #classify steady motor behaviour
    full_rotation = bool(
        rotation_rmse <= tolerance
    )

    pivot = bool(
        np.max(
            np.abs(target_velocity[steady])
        ) <= tolerance
    )

    forward_suppressed = bool(
        forward_frequency <= tolerance
    )

    zero_overlap = bool(
        np.max(overlap[steady]) <= tolerance
    )

    clean_rotation = bool(
        full_rotation
        and forward_suppressed
        and zero_overlap
    )

    result = {
        "direction": direction,
        "turn_current": turn_current,
        "inhibitory_weight": inhibitory_weight,
        "excitatory_weight": excitatory_weight,
        "phase_offset": phase_offset,

        "turn_frequency": turn_frequency,
        "forward_frequency": forward_frequency,
        "reverse_frequency": reverse_frequency,

        "mean_target_velocity": float(
            np.mean(target_velocity[steady])
        ),
        "mean_unaffected_velocity": float(
            np.mean(unaffected_velocity[steady])
        ),
        "mean_left_velocity": float(
            np.mean(velocities[steady, 0])
        ),
        "mean_right_velocity": float(
            np.mean(velocities[steady, 1])
        ),

        "target_velocity_std": float(
            np.std(target_velocity[steady])
        ),
        "minimum_target_velocity": float(
            np.min(target_velocity[steady])
        ),
        "maximum_target_velocity": float(
            np.max(target_velocity[steady])
        ),

        "mean_steering": float(
            np.mean(steering[steady])
        ),
        "steering_std": float(
            np.std(steering[steady])
        ),

        "forward_retention": forward_retention,
        "rotation_rmse": rotation_rmse,

        "mean_forward_activation": float(
            np.mean(forward_activation[steady])
        ),
        "mean_reverse_activation": float(
            np.mean(reverse_activation[steady])
        ),
        "mean_overlap": float(
            np.mean(overlap[steady])
        ),
        "maximum_overlap": float(
            np.max(overlap[steady])
        ),
        "utilisation": utilisation,

        "reverse_samples_percentage": float(
            100.0 * np.mean(
                target_velocity[steady] < -tolerance
            )
        ),

        "steering_onset": steering_onset,
        "reverse_onset": reverse_onset,
        "pivot_onset": pivot_onset,
        "full_rotation_onset": full_rotation_onset,
        "recovery_latency": recovery_latency,

        "residual_wheel_difference": residual,

        "minimum_forward_potential": float(
            np.min(
                potentials[stimulus, target_forward]
            )
        ),
        "maximum_reverse_potential": float(
            np.max(
                potentials[stimulus, target_reverse]
            )
        ),

        "full_rotation": int(full_rotation),
        "pivot": int(pivot),
        "forward_suppressed": int(forward_suppressed),
        "zero_overlap": int(zero_overlap),
        "clean_rotation": int(clean_rotation),

        "theoretical_forward_frequency": theory_forward,
        "theoretical_reverse_frequency": theory_reverse,
        "theoretical_target_velocity": theory_velocity,
        "theoretical_velocity_error": theory_error,

        "is_control": int(is_control),
        "control_error": control_error,
        "baseline_error": baseline_error,
        "recovery_error": recovery_error,
        "unaffected_error": unaffected_error,
        "decoder_error": decoder_error,

        "inactive_reverse_spikes": int(
            inactive_reverse_spikes
        ),
        "unsupported_reverse_spikes": int(
            unsupported_reverse_spikes
        ),
        "transmission_excess": transmission_excess,

        "drive_spike_mismatches": int(
            np.sum(spikes[:, DRIVE] != 1)
        ),

        "incorrect_steady_steering_samples": int(
            np.sum(steering[steady] < -tolerance)
        ),

        "minimum_recorded_velocity": float(
            np.min(velocities)
        ),
        "maximum_recorded_velocity": float(
            np.max(velocities)
        )
    }

    if return_history:
        history = {
            "time": (
                np.arange(total_steps)
                - stimulus_start + 1
            ) * dt,

            "spikes": spikes,
            "potentials": potentials,
            "currents": currents,
            "velocities": velocities,
            "activations": activations,
            "overlap": overlap,
            "steering": steering,
            "stimulus_duration": stimulus_steps * dt,
            "target_forward": target_forward,
            "target_reverse": target_reverse
        }

        return result, history

    return result


def save_csv(path, rows):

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

    groups = defaultdict(list)

    for row in results:

        key = (
            row["direction"],
            row["turn_current"],
            row["inhibitory_weight"],
            row["excitatory_weight"]
        )

        groups[key].append(row)

    summary = []

    excluded = {
        "direction",
        "turn_current",
        "inhibitory_weight",
        "excitatory_weight",
        "phase_offset"
    }

    for key, rows in groups.items():

        direction, current, wi, we = key

        output = {
            "direction": direction,
            "turn_current": current,
            "inhibitory_weight": wi,
            "excitatory_weight": we,
            "trials": len(rows)
        }

        #retain mean and range for every numerical metric
        for metric in rows[0]:

            if metric in excluded:
                continue

            values = [
                row[metric] for row in rows
            ]

            output[f"{metric}_mean"] = finite_mean(values)
            output[f"{metric}_min"] = finite_min(values)
            output[f"{metric}_max"] = finite_max(values)

        velocity_values = [
            row["mean_target_velocity"]
            for row in rows
        ]

        phase_spread = (
            max(velocity_values)
            - min(velocity_values)
        )

        output["phase_velocity_spread"] = phase_spread

        output["phase_sensitive"] = int(
            phase_spread > tolerance
        )

        output["robust_full_rotation"] = int(
            all(row["full_rotation"] for row in rows)
        )

        output["robust_clean_rotation"] = int(
            all(row["clean_rotation"] for row in rows)
        )

        output["robust_pivot"] = int(
            all(row["pivot"] for row in rows)
        )

        output["robust_forward_suppression"] = int(
            all(
                row["forward_suppressed"]
                for row in rows
            )
        )

        output["recovery_success_percentage"] = (
            100.0 * np.mean([
                np.isfinite(row["recovery_latency"])
                and row["recovery_error"] <= tolerance
                for row in rows
            ])
        )

        summary.append(output)

    return summary


def validate_independence(results):

    forward_groups = defaultdict(list)
    reverse_groups = defaultdict(list)

    for row in results:

        forward_key = (
            row["direction"],
            row["turn_current"],
            row["inhibitory_weight"],
            row["phase_offset"]
        )

        reverse_key = (
            row["direction"],
            row["turn_current"],
            row["excitatory_weight"],
            row["phase_offset"]
        )

        forward_groups[forward_key].append(
            row["forward_frequency"]
        )

        reverse_groups[reverse_key].append(
            row["reverse_frequency"]
        )

    forward_error = max(
        max(values) - min(values)
        for values in forward_groups.values()
    )

    reverse_error = max(
        max(values) - min(values)
        for values in reverse_groups.values()
    )

    return forward_error, reverse_error


def validate_mirroring(results):

    lookup = {}

    for row in results:

        key = (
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
        "direction",
        "mean_left_velocity",
        "mean_right_velocity"
    }

    for key, left in lookup.items():

        if key[0] != "left":
            continue

        right = lookup[
            ("right", *key[1:])
        ]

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

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_representative_responses():

    configurations = [
        ("inhibition only", 3.25, 1.25, 0.0),
        ("reverse only", 3.25, 0.0, 3.25),
        ("combined rotation", 3.25, 1.25, 2.0),
        ("excessive reversal", 3.25, 1.25, 3.25)
    ]

    fig, axes = plt.subplots(
        len(configurations), 3,
        figsize=(17, 12),
        sharex=True
    )

    for row, (name, current, wi, we) in enumerate(
        configurations
    ):

        _, history = run_trial(
            "left", current, wi, we, 0,
            return_history=True
        )

        time = history["time"]
        spikes = history["spikes"]
        potentials = history["potentials"]
        velocities = history["velocities"]

        axes[row, 0].plot(
            time, potentials[:, LF],
            label="LF"
        )

        axes[row, 0].plot(
            time, potentials[:, LR],
            label="LR"
        )

        axes[row, 0].axhline(
            threshold,
            linestyle="--",
            color="black",
            alpha=0.5
        )

        for index, neuron in enumerate(
            [DRIVE, TURN, LF, LR, RF]
        ):

            spike_times = time[
                spikes[:, neuron] == 1
            ]

            axes[row, 1].scatter(
                spike_times,
                np.full(len(spike_times), index),
                marker="|",
                s=20
            )

        axes[row, 1].set_yticks(
            range(5),
            ["DRIVE", "TURN", "LF", "LR", "RF"]
        )

        axes[row, 2].plot(
            time, velocities[:, 0],
            label="left"
        )

        axes[row, 2].plot(
            time, velocities[:, 1],
            label="right"
        )

        axes[row, 0].set_ylabel(
            f"{name}\nmembrane potential"
        )

        axes[row, 2].set_ylabel(
            "velocity (rad/s)"
        )

        for ax in axes[row]:

            ax.axvspan(
                0,
                history["stimulus_duration"],
                alpha=0.08
            )

            ax.set_xlim(
                -0.5,
                history["stimulus_duration"] + 1.0
            )

            ax.grid(alpha=0.2)

        axes[row, 0].legend()
        axes[row, 2].legend()

    axes[0, 0].set_title("membrane potentials")
    axes[0, 1].set_title("spike trains")
    axes[0, 2].set_title("wheel commands")

    for ax in axes[-1]:
        ax.set_xlabel("time relative to stimulus (s)")

    save_figure(
        fig, "01_representative_responses.png"
    )


def plot_heatmaps(summary, metric, title, filename,
                  cmap="viridis", vmin=None, vmax=None):

    currents_to_plot = [
        1.22, 1.35, 1.65, 2.0, 3.25
    ]

    lookup = {
        (
            row["turn_current"],
            row["inhibitory_weight"],
            row["excitatory_weight"]
        ): row
        for row in summary
        if row["direction"] == "left"
    }

    fig, axes = plt.subplots(
        2, 3,
        figsize=(21, 12)
    )

    axes = axes.ravel()

    for ax, current in zip(
        axes, currents_to_plot
    ):

        matrix = np.array([
            [
                lookup[(current, wi, we)][metric]
                for we in excitatory_weights
            ]
            for wi in inhibitory_weights
        ])

        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax
        )

        ax.set_xticks(
            range(len(excitatory_weights)),
            [str(w) for w in excitatory_weights],
            rotation=90
        )

        ax.set_yticks(
            range(len(inhibitory_weights)),
            [str(w) for w in inhibitory_weights]
        )

        ax.set_xlabel("excitatory weight")
        ax.set_ylabel("inhibitory magnitude")
        ax.set_title(f"turn current = {current}")

        fig.colorbar(image, ax=ax)

    axes[-1].axis("off")
    fig.suptitle(title)

    save_figure(fig, filename)


def plot_recovery(summary):

    selected = sorted(
        [
            row for row in summary
            if row["direction"] == "left"
            and row["turn_current"] == 3.25
            and row["excitatory_weight"] == 2.0
        ],
        key=lambda row: row["inhibitory_weight"]
    )

    weights = [
        row["inhibitory_weight"]
        for row in selected
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    metrics = [
        (
            "recovery_latency_max",
            "worst recovery latency (s)"
        ),
        (
            "minimum_forward_potential_min",
            "minimum forward potential"
        ),
        (
            "residual_wheel_difference_mean",
            "residual wheel difference (rad)"
        ),
        (
            "mean_target_velocity_mean",
            "steady target velocity (rad/s)"
        )
    ]

    for ax, (metric, label) in zip(
        axes.ravel(), metrics
    ):

        ax.plot(
            weights,
            [row[metric] for row in selected],
            marker="o"
        )

        ax.set_xlabel("inhibitory weight magnitude")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    fig.suptitle(
        "effect of inhibition at turn current 3.25 "
        "and excitatory weight 2.0"
    )

    save_figure(fig, "07_recovery_analysis.png")


def print_results(results, summary):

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
            finite_max([
                row[metric] for row in results
            ])
        )

    count_metrics = [
        "inactive_reverse_spikes",
        "unsupported_reverse_spikes",
        "transmission_excess",
        "drive_spike_mismatches",
        "incorrect_steady_steering_samples"
    ]

    for metric in count_metrics:

        print(
            f"Total {metric}:",
            sum(row[metric] for row in results)
        )

    forward_error, reverse_error = (
        validate_independence(results)
    )

    print(
        "Forward pathway independence error:",
        forward_error
    )

    print(
        "Reverse pathway independence error:",
        reverse_error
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
        "Maximum continuous theoretical velocity error:",
        finite_max([
            row["theoretical_velocity_error"]
            for row in results
        ])
    )

    left_summary = [
        row for row in summary
        if row["direction"] == "left"
    ]

    print("\n" + "=" * 110)
    print("CONTINUOUS STIMULUS: INHIBITION COMPARISON")
    print("=" * 110)

    for row in left_summary:

        if (
            row["turn_current"] == 3.25
            and row["excitatory_weight"] == 2.0
        ):

            print(
                f"Wi: {row['inhibitory_weight']:5.2f} | "
                f"Forward Hz: "
                f"{row['forward_frequency_mean']:7.3f} | "
                f"Reverse Hz: "
                f"{row['reverse_frequency_mean']:7.3f} | "
                f"Velocity: "
                f"{row['mean_target_velocity_mean']:7.3f} | "
                f"Overlap: "
                f"{row['mean_overlap_mean']:.3f} | "
                f"Recovery: "
                f"{row['recovery_latency_max']:.3f} | "
                f"Min V: "
                f"{row['minimum_forward_potential_min']:.4f}"
            )

    print("\n" + "=" * 110)
    print("CONTINUOUS STIMULUS: EXCITATION COMPARISON")
    print("=" * 110)

    for row in left_summary:

        if (
            row["turn_current"] == 3.25
            and row["inhibitory_weight"] == 1.25
        ):

            print(
                f"We: {row['excitatory_weight']:6.3f} | "
                f"Forward Hz: "
                f"{row['forward_frequency_mean']:7.3f} | "
                f"Reverse Hz: "
                f"{row['reverse_frequency_mean']:7.3f} | "
                f"Velocity: "
                f"{row['mean_target_velocity_mean']:7.3f} | "
                f"RMSE: "
                f"{row['rotation_rmse_mean']:.6f} | "
                f"Forward retention: "
                f"{row['forward_retention_mean']:.2f}%"
            )

    print("\n" + "=" * 110)
    print("ROBUST CONFIGURATIONS BY STIMULUS CURRENT")
    print("=" * 110)

    for current in turn_currents:

        rows = [
            row for row in left_summary
            if row["turn_current"] == current
        ]

        rotations = sum(
            row["robust_full_rotation"]
            for row in rows
        )

        clean = sum(
            row["robust_clean_rotation"]
            for row in rows
        )

        pivots = sum(
            row["robust_pivot"]
            for row in rows
        )

        phase_sensitive = sum(
            row["phase_sensitive"]
            for row in rows
        )

        print(
            f"Current: {current:5.2f} | "
            f"Full rotation: {rotations:3d} | "
            f"Clean rotation: {clean:3d} | "
            f"Pivot: {pivots:3d} | "
            f"Phase sensitive: {phase_sensitive:3d}"
        )

    print("\n" + "=" * 110)
    print("BEST ROBUST CLEAN ROTATION CONFIGURATIONS")
    print("=" * 110)

    clean_rows = [
        row for row in left_summary
        if row["robust_clean_rotation"]
        and row["recovery_success_percentage"] == 100.0
    ]

    clean_rows.sort(
        key=lambda row: (
            row["full_rotation_onset_max"],
            row["recovery_latency_max"],
            row["residual_wheel_difference_mean"],
            row["inhibitory_weight"]
            + row["excitatory_weight"]
        )
    )

    print("Total:", len(clean_rows))

    for row in clean_rows[:15]:

        print(
            f"Current: {row['turn_current']:5.2f} | "
            f"Wi: {row['inhibitory_weight']:5.2f} | "
            f"We: {row['excitatory_weight']:6.3f} | "
            f"Rotation onset: "
            f"{row['full_rotation_onset_max']:.3f} | "
            f"Recovery: "
            f"{row['recovery_latency_max']:.3f} | "
            f"Overlap: "
            f"{row['mean_overlap_mean']:.3f} | "
            f"Utilisation: "
            f"{row['utilisation_mean']:.2f}% | "
            f"Residual: "
            f"{row['residual_wheel_difference_mean']:.4f}"
        )

    print("\n" + "=" * 110)
    print("BEST CLEAN ROTATION PER STIMULUS CURRENT")
    print("=" * 110)

    for current in turn_currents:

        candidates = [
            row for row in clean_rows
            if row["turn_current"] == current
        ]

        if not candidates:

            print(
                f"Current: {current:.2f} | "
                "No robust clean rotation"
            )

            continue

        row = candidates[0]

        print(
            f"Current: {current:.2f} | "
            f"Wi: {row['inhibitory_weight']:.2f} | "
            f"We: {row['excitatory_weight']:.3f} | "
            f"Onset: {row['full_rotation_onset_max']:.3f} | "
            f"Recovery: {row['recovery_latency_max']:.3f} | "
            f"Residual: "
            f"{row['residual_wheel_difference_mean']:.4f}"
        )

    print("\n" + "=" * 110)
    print("PHASE SENSITIVITY")
    print("=" * 110)

    print(
        "Phase sensitive leftward configurations:",
        sum(
            row["phase_sensitive"]
            for row in left_summary
        )
    )

    print(
        "Maximum phase dependent velocity spread:",
        max(
            row["phase_velocity_spread"]
            for row in left_summary
        )
    )


def main():

    print("=" * 110)
    print("COMBINED TURNING PARAMETER SWEEP")
    print("=" * 110)

    results = []

    for direction in directions:

        print(f"\nRunning direction: {direction}")

        direction_count = 0

        for current in turn_currents:

            for wi, we, offset in product(
                inhibitory_weights,
                excitatory_weights,
                phase_offsets
            ):

                result = run_trial(
                    direction,
                    current,
                    wi,
                    we,
                    offset
                )

                results.append(result)
                direction_count += 1

            print(
                f"Completed current {current:.2f} | "
                f"Direction trials: {direction_count} | "
                f"Total trials: {len(results)}"
            )

    summary = summarize_trials(results)

    #save numerical results before plotting
    save_csv(trials_path, results)
    save_csv(summary_path, summary)

    print_results(results, summary)

    #generate representative traces
    plot_representative_responses()

    #generate parameter heatmaps
    plot_heatmaps(
        summary,
        "mean_target_velocity_mean",
        "mean targeted wheel velocity",
        "02_target_velocity_heatmaps.png",
        cmap="coolwarm",
        vmin=-max_velocity,
        vmax=max_velocity
    )

    plot_heatmaps(
        summary,
        "rotation_rmse_mean",
        "rotation root mean squared error",
        "03_rotation_rmse_heatmaps.png",
        vmin=0,
        vmax=2 * max_velocity
    )

    plot_heatmaps(
        summary,
        "mean_overlap_mean",
        "opposing motor activation overlap",
        "04_activation_overlap_heatmaps.png",
        vmin=0,
        vmax=1
    )

    plot_heatmaps(
        summary,
        "robust_clean_rotation",
        "robust clean rotation configurations",
        "05_clean_rotation_heatmaps.png",
        vmin=0,
        vmax=1
    )

    plot_heatmaps(
        summary,
        "phase_velocity_spread",
        "phase dependent velocity spread",
        "06_phase_sensitivity_heatmaps.png",
        vmin=0
    )

    plot_recovery(summary)

    print("\nSaved:", trials_path)
    print("Saved:", summary_path)
    print("Graphs saved to:", graph_dir)

    plt.show()


if __name__ == "__main__":
    main()
