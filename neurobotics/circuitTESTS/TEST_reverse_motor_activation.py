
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
leak_factor = 1.0 - dt / tau

#experimental parameters
directions = ["left", "right"]

turn_currents = [
    0.0, 1.22, 1.35, 1.65, 2.0, 3.25
]

reverse_weights = [
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.05, 1.1, 1.25,
    1.5, 1.75, 1.85, 1.86,
    1.87, 2.0, 2.25, 2.5,
    2.75, 3.0, 3.1, 3.124,
    3.125, 3.126, 3.25, 3.5,
    4.0, 5.0, 6.0, 8.0
]

phase_offsets = list(range(10))

#neuron indices
DRIVE = 0
TURN = 1
LF = 2
LR = 3
RF = 4
RR = 5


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


#calculate theoretical constant current firing period
def theoretical_period(current):

    equilibrium = resistance * current

    if equilibrium <= threshold:
        return np.inf

    ratio = (
        (equilibrium - threshold)
        / (equilibrium - reset_potential)
    )

    return max(
        1,
        int(
            np.ceil(
                np.log(ratio)
                / np.log(leak_factor)
                - 1e-12
            )
        )
    )


#calculate theoretical firing frequency
def theoretical_frequency(current):

    period = theoretical_period(current)

    if not np.isfinite(period):
        return 0.0

    return 1.0 / (period * dt)


#simulate one reverse motor activation trial
def run_trial(direction, turn_current, weight, offset):

    turn_start = baseline_steps + offset
    turn_end = turn_start + turn_steps
    total_steps = turn_end + recovery_steps

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(6)
    ]

    #construct tonic locomotion connections
    weights = np.zeros((6, 6))

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    #select the reverse motor pathway
    if direction == "left":

        target_reverse = LR
        target_forward = LF
        inactive_reverse = RR

        target_column = 0
        unaffected_column = 1
        direction_sign = 1

    else:

        target_reverse = RR
        target_forward = RF
        inactive_reverse = LR

        target_column = 1
        unaffected_column = 0
        direction_sign = -1

    weights[target_reverse, TURN] = weight

    #initialise bidirectional motor decoder
    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    previous_spikes = np.zeros(6)

    external_currents = np.zeros(6)
    external_currents[DRIVE] = drive_current

    #allocate recording arrays
    spikes = np.zeros((total_steps, 6))
    potentials = np.zeros((total_steps, 6))
    currents = np.zeros((total_steps, 6))
    velocities = np.zeros((total_steps, 2))

    activations = np.zeros((total_steps, 4))

    for t in range(total_steps):

        #apply controlled turning stimulus
        if turn_start <= t < turn_end:

            external_currents[TURN] = turn_current

        else:

            external_currents[TURN] = 0.0

        #calculate synchronous synaptic currents
        total_currents = (
            external_currents
            + weights @ previous_spikes
        )

        current_spikes = np.zeros(6)

        #update all lif neurons
        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                total_currents[i],
                dt
            )

            current_spikes[i] = spike
            potentials[t, i] = potential

        #decode all four motor channels
        left_velocity, right_velocity, diagnostics = (
            decoder.step(
                int(current_spikes[LF]),
                int(current_spikes[LR]),
                int(current_spikes[RF]),
                int(current_spikes[RR])
            )
        )

        spikes[t] = current_spikes
        currents[t] = total_currents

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

        previous_spikes = current_spikes.copy()

    #define measurement intervals
    baseline_slice = slice(
        turn_start - measurement_steps,
        turn_start
    )

    turn_slice = slice(turn_start, turn_end)

    steady_slice = slice(
        turn_end - measurement_steps,
        turn_end
    )

    recovery_slice = slice(turn_end, total_steps)

    recovered_slice = slice(
        total_steps - measurement_steps,
        total_steps
    )

    measurement_duration = measurement_steps * dt

    #calculate directional steering
    differential = (
        velocities[:, 1] - velocities[:, 0]
    )

    directed_differential = (
        direction_sign * differential
    )

    steady_directed = directed_differential[
        steady_slice
    ]

    mean_steering = np.mean(steady_directed)

    target_velocity = velocities[:, target_column]

    steady_target_velocity = target_velocity[
        steady_slice
    ]

    mean_left = np.mean(
        velocities[steady_slice, 0]
    )

    mean_right = np.mean(
        velocities[steady_slice, 1]
    )

    #calculate motor firing rates
    drive_rate = (
        np.sum(spikes[steady_slice, DRIVE])
        / measurement_duration
    )

    turn_rate = (
        np.sum(spikes[steady_slice, TURN])
        / measurement_duration
    )

    reverse_rate = (
        np.sum(spikes[steady_slice, target_reverse])
        / measurement_duration
    )

    forward_rate = (
        np.sum(spikes[steady_slice, target_forward])
        / measurement_duration
    )

    transmission_ratio = np.nan

    if turn_rate > tolerance:

        transmission_ratio = (
            100.0 * reverse_rate / turn_rate
        )

    #calculate opposing motor activation
    if direction == "left":

        forward_activation = activations[:, 0]
        reverse_activation = activations[:, 1]

    else:

        forward_activation = activations[:, 2]
        reverse_activation = activations[:, 3]

    overlap = np.minimum(
        forward_activation,
        reverse_activation
    )

    total_activation = (
        forward_activation + reverse_activation
    )

    net_activation = (
        forward_activation - reverse_activation
    )

    utilisation = np.full(total_steps, np.nan)

    active_samples = total_activation > tolerance

    utilisation[active_samples] = (
        100.0
        * np.abs(net_activation[active_samples])
        / total_activation[active_samples]
    )

    #calculate movement direction percentages
    forward_percentage = (
        100.0 * np.mean(
            steady_target_velocity > tolerance
        )
    )

    stationary_percentage = (
        100.0 * np.mean(
            np.abs(steady_target_velocity)
            <= tolerance
        )
    )

    reverse_percentage = (
        100.0 * np.mean(
            steady_target_velocity < -tolerance
        )
    )

    #calculate steering onset and rise latency
    first_steering = first_latency(
        directed_differential[turn_slice]
        > tolerance
    )

    if mean_steering > tolerance:

        rise_90 = first_latency(
            directed_differential[turn_slice]
            >= 0.9 * mean_steering - tolerance
        )

    else:

        rise_90 = np.nan

    #calculate pivot and reverse onset
    first_pivot = first_latency(
        np.abs(target_velocity[turn_slice])
        <= tolerance
    )

    first_reverse = first_latency(
        target_velocity[turn_slice]
        < -tolerance
    )

    #calculate ideal rotation target
    if direction == "left":

        rotation_target = np.array([
            -baseline_velocity,
            baseline_velocity
        ])

    else:

        rotation_target = np.array([
            baseline_velocity,
            -baseline_velocity
        ])

    rotation_errors = (
        velocities - rotation_target
    )

    rotation_rmse = np.sqrt(
        np.mean(
            rotation_errors[steady_slice] ** 2
        )
    )

    exact_rotation = np.all(
        np.abs(rotation_errors) <= tolerance,
        axis=1
    )

    rotation_percentage = (
        100.0 * np.mean(
            exact_rotation[steady_slice]
        )
    )

    first_full_rotation = first_latency(
        exact_rotation[turn_slice]
    )

    sustained_full_rotation = sustained_latency(
        exact_rotation[turn_slice]
    )

    #calculate recovery to baseline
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

    #calculate residual turning and reverse motion
    residual_signed = (
        np.sum(
            directed_differential[recovery_slice]
        ) * dt
    )

    residual_absolute = (
        np.sum(
            np.abs(
                differential[recovery_slice]
            )
        ) * dt
    )

    residual_reverse_rotation = (
        np.sum(
            np.maximum(
                -target_velocity[recovery_slice],
                0.0
            )
        ) * dt
    )

    #calculate reverse motor isi frequency
    steady_reverse_indices = np.flatnonzero(
        spikes[steady_slice, target_reverse]
    )

    reverse_isi_frequency = np.nan
    reverse_isi_std = np.nan

    if len(steady_reverse_indices) >= 2:

        intervals = (
            np.diff(steady_reverse_indices) * dt
        )

        reverse_isi_frequency = (
            1.0 / np.mean(intervals)
        )

        reverse_isi_std = np.std(intervals)

    #calculate theoretical continuous stimulus results
    predicted_reverse_frequency = np.nan
    predicted_target_velocity = np.nan
    theoretical_velocity_error = np.nan

    if turn_current == 3.25:

        predicted_reverse_frequency = (
            theoretical_frequency(weight)
        )

        predicted_target_velocity = (
            baseline_velocity
            - max_velocity
            * predicted_reverse_frequency
            / reference_frequency
        )

        theoretical_velocity_error = abs(
            np.mean(steady_target_velocity)
            - predicted_target_velocity
        )

    #validate forward motor spike symmetry
    forward_spike_mismatches = np.count_nonzero(
        spikes[:, LF] != spikes[:, RF]
    )

    #validate reverse motor transmission causality
    incoming_turn_spikes = np.concatenate([
        [0.0],
        spikes[:-1, TURN]
    ])

    unsupported_reverse_spikes = np.count_nonzero(
        (spikes[:, target_reverse] == 1)
        & (incoming_turn_spikes == 0)
    )

    #validate inactive reverse pathway
    inactive_reverse_spikes = int(
        np.sum(spikes[:, inactive_reverse])
    )

    #validate unaffected wheel
    unaffected_velocity_error = np.max(
        np.abs(
            velocities[
                turn_start:,
                unaffected_column
            ] - baseline_velocity
        )
    )

    #validate decoder arithmetic
    expected_left = max_velocity * (
        activations[:, 0] - activations[:, 1]
    )

    expected_right = max_velocity * (
        activations[:, 2] - activations[:, 3]
    )

    decoder_error = max(
        np.max(
            np.abs(
                expected_left - velocities[:, 0]
            )
        ),
        np.max(
            np.abs(
                expected_right - velocities[:, 1]
            )
        )
    )

    #validate control conditions
    is_control = (
        turn_current == 0.0 or weight == 0.0
    )

    control_error = np.nan

    if is_control:

        control_error = np.max(
            np.abs(
                velocities[turn_start:]
                - baseline_velocity
            )
        )

    #calculate finite duration transmission bound
    transmission_count_excess = max(
        0,
        int(np.sum(spikes[:, target_reverse]))
        - int(np.sum(spikes[:, TURN]))
    )

    result = {
        "direction": direction,
        "turn_current": turn_current,
        "reverse_weight": weight,
        "phase_offset": offset,
        "drive_rate": drive_rate,
        "turn_rate": turn_rate,
        "target_forward_rate": forward_rate,
        "target_reverse_rate": reverse_rate,
        "reverse_isi_frequency": (
            reverse_isi_frequency
        ),
        "reverse_isi_std": reverse_isi_std,
        "transmission_ratio": transmission_ratio,
        "mean_left_velocity": mean_left,
        "mean_right_velocity": mean_right,
        "mean_target_velocity": np.mean(
            steady_target_velocity
        ),
        "target_velocity_std": np.std(
            steady_target_velocity
        ),
        "minimum_target_velocity": np.min(
            steady_target_velocity
        ),
        "maximum_target_velocity": np.max(
            steady_target_velocity
        ),
        "mean_steering": mean_steering,
        "steering_std": np.std(steady_directed),
        "normalised_steering": (
            mean_steering / (2.0 * max_velocity)
        ),
        "forward_velocity_retention": (
            100.0 * (mean_left + mean_right)
            / (2.0 * baseline_velocity)
        ),
        "mean_forward_activation": np.mean(
            forward_activation[steady_slice]
        ),
        "mean_reverse_activation": np.mean(
            reverse_activation[steady_slice]
        ),
        "mean_activation_overlap": np.mean(
            overlap[steady_slice]
        ),
        "mean_activation_utilisation": finite_stat(
            utilisation[steady_slice],
            np.mean
        ),
        "aggregate_activation_utilisation": (
            100.0
            * np.sum(
                np.abs(net_activation[steady_slice])
            )
            / np.sum(total_activation[steady_slice])
        ),
        "opposing_spike_percentage": (
            100.0 * np.mean(
                (spikes[steady_slice, target_forward] == 1)
                & (spikes[steady_slice, target_reverse] == 1)
            )
        ),
        "forward_percentage": forward_percentage,
        "stationary_percentage": stationary_percentage,
        "reverse_percentage": reverse_percentage,
        "correct_steering_percentage": (
            100.0 * np.mean(
                steady_directed > tolerance
            )
        ),
        "wrong_steering_percentage": (
            100.0 * np.mean(
                steady_directed < -tolerance
            )
        ),
        "rotation_rmse": rotation_rmse,
        "rotation_percentage": rotation_percentage,
        "first_steering_latency": first_steering,
        "rise_90_latency": rise_90,
        "first_pivot_latency": first_pivot,
        "first_reverse_latency": first_reverse,
        "first_full_rotation_latency": (
            first_full_rotation
        ),
        "sustained_full_rotation_latency": (
            sustained_full_rotation
        ),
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
        "residual_reverse_rotation": (
            residual_reverse_rotation
        ),
        "reverse_maximum_potential": np.max(
            potentials[turn_slice, target_reverse]
        ),
        "reverse_total_spikes": int(
            np.sum(spikes[:, target_reverse])
        ),
        "turn_total_spikes": int(
            np.sum(spikes[:, TURN])
        ),
        "predicted_reverse_frequency": (
            predicted_reverse_frequency
        ),
        "predicted_target_velocity": (
            predicted_target_velocity
        ),
        "theoretical_velocity_error": (
            theoretical_velocity_error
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
        "forward_spike_mismatches": (
            forward_spike_mismatches
        ),
        "inactive_reverse_spikes": (
            inactive_reverse_spikes
        ),
        "unsupported_reverse_spikes": (
            unsupported_reverse_spikes
        ),
        "transmission_count_excess": (
            transmission_count_excess
        ),
        "drive_spike_mismatches": np.count_nonzero(
            spikes[:, DRIVE] != 1
        ),
        "decoder_error": decoder_error,
        "minimum_wheel_velocity": np.min(velocities),
        "maximum_wheel_velocity": np.max(velocities),
        "is_control": is_control,
        "control_velocity_error": control_error
    }

    traces = {
        "time": np.arange(1, total_steps + 1) * dt,
        "spikes": spikes,
        "potentials": potentials,
        "currents": currents,
        "velocities": velocities,
        "activations": activations,
        "overlap": overlap,
        "utilisation": utilisation,
        "differential": differential,
        "turn_start": turn_start,
        "turn_end": turn_end
    }

    return result, traces


#aggregate results across onset offsets
def summarise_trials(trials):

    first = trials[0]

    summary = {
        "direction": first["direction"],
        "turn_current": first["turn_current"],
        "reverse_weight": first["reverse_weight"],
        "phase_trials": len(trials),
        "steering_probability": (
            100.0 * np.mean([
                r["mean_steering"] > tolerance
                for r in trials
            ])
        ),
        "pivot_probability": (
            100.0 * np.mean([
                r["stationary_percentage"]
                >= 100.0 - tolerance
                for r in trials
            ])
        ),
        "reverse_probability": (
            100.0 * np.mean([
                r["reverse_percentage"] > tolerance
                for r in trials
            ])
        ),
        "continuous_reverse_probability": (
            100.0 * np.mean([
                r["reverse_percentage"]
                >= 100.0 - tolerance
                for r in trials
            ])
        ),
        "full_rotation_probability": (
            100.0 * np.mean([
                r["rotation_percentage"]
                >= 100.0 - tolerance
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
        "target_forward_rate",
        "target_reverse_rate",
        "reverse_isi_frequency",
        "reverse_isi_std",
        "transmission_ratio",
        "mean_left_velocity",
        "mean_right_velocity",
        "mean_target_velocity",
        "target_velocity_std",
        "minimum_target_velocity",
        "maximum_target_velocity",
        "mean_steering",
        "steering_std",
        "normalised_steering",
        "forward_velocity_retention",
        "mean_forward_activation",
        "mean_reverse_activation",
        "mean_activation_overlap",
        "mean_activation_utilisation",
        "aggregate_activation_utilisation",
        "opposing_spike_percentage",
        "forward_percentage",
        "stationary_percentage",
        "reverse_percentage",
        "correct_steering_percentage",
        "wrong_steering_percentage",
        "rotation_rmse",
        "rotation_percentage",
        "first_steering_latency",
        "rise_90_latency",
        "first_pivot_latency",
        "first_reverse_latency",
        "first_full_rotation_latency",
        "sustained_full_rotation_latency",
        "first_recovery_latency",
        "sustained_recovery_latency",
        "residual_signed_wheel_difference",
        "residual_absolute_wheel_difference",
        "residual_reverse_rotation",
        "reverse_maximum_potential",
        "predicted_reverse_frequency",
        "predicted_target_velocity",
        "theoretical_velocity_error",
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

            summary[f"{name}_{metric}"] = (
                finite_stat(values, operation)
            )

    return summary


#execute parameter sweep
all_results = []
summary_results = []

print("=" * 110)
print("REVERSE MOTOR ACTIVATION PARAMETER SWEEP")
print("=" * 110)

for direction in directions:

    print(f"\nRunning direction: {direction}")

    for current, weight in product(
        turn_currents,
        reverse_weights
    ):

        phase_results = []

        for offset in phase_offsets:

            result, _ = run_trial(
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

    print(
        "Completed trials:",
        len(turn_currents)
        * len(reverse_weights)
        * len(phase_offsets)
    )


#save results
trial_csv = (
    script_path.parent
    / "reverse_motor_activation_trials.csv"
)

summary_csv = (
    script_path.parent
    / "reverse_motor_activation_summary.csv"
)

save_csv(trial_csv, all_results)
save_csv(summary_csv, summary_results)

#construct result lookups
trial_lookup = {
    (
        r["direction"],
        r["turn_current"],
        r["reverse_weight"],
        r["phase_offset"]
    ): r
    for r in all_results
}

lookup = {
    (
        r["direction"],
        r["turn_current"],
        r["reverse_weight"]
    ): r
    for r in summary_results
}


#validate mirrored responses
mirror_velocity_error = 0.0
mirror_metric_error = 0.0
mirror_nan_mismatches = 0

for current, weight, offset in product(
    turn_currents,
    reverse_weights,
    phase_offsets
):

    left = trial_lookup[
        ("left", current, weight, offset)
    ]

    right = trial_lookup[
        ("right", current, weight, offset)
    ]

    mirror_velocity_error = max(
        mirror_velocity_error,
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
        "mean_steering",
        "target_reverse_rate",
        "rotation_rmse",
        "first_steering_latency",
        "first_reverse_latency",
        "sustained_full_rotation_latency",
        "sustained_recovery_latency",
        "mean_activation_overlap",
        "mean_activation_utilisation"
    ]:

        a = left[metric]
        b = right[metric]

        if np.isfinite(a) and np.isfinite(b):

            mirror_metric_error = max(
                mirror_metric_error,
                abs(a - b)
            )

        elif np.isfinite(a) != np.isfinite(b):

            mirror_nan_mismatches += 1


#graph one representative neural responses
representative_cases = [
    ("left", 3.25, 1.25, 0),
    ("left", 3.25, 2.0, 0),
    ("left", 3.25, 3.25, 0),
    ("left", 1.65, 3.25, 0)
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
        ["DRIVE", "TURN", "LF", "LR", "RF", "RR"]
    ):

        axes[row, 0].eventplot(
            time[traces["spikes"][:, i] == 1],
            lineoffsets=i,
            linelengths=0.7,
            colors=f"C{i}"
        )

    axes[row, 0].set_yticks(
        range(6),
        ["DRIVE", "TURN", "LF", "LR", "RF", "RR"]
    )

    axes[row, 0].set_title(
        f"I={case[1]} | w={case[2]}"
    )

    axes[row, 1].plot(
        time,
        traces["potentials"][:, LF],
        label="LF"
    )

    axes[row, 1].plot(
        time,
        traces["potentials"][:, LR],
        label="LR",
        alpha=0.8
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

    axes[row, 2].axhline(
        0,
        linestyle="--",
        color="black",
        alpha=0.4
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

        ax.set_xlim(
            onset - 0.5,
            release + 1.0
        )

        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    graph_dir / "01_representative_responses.png",
    dpi=300,
    bbox_inches="tight"
)


#graph two theoretical continuous stimulus comparison
continuous = [
    lookup[("left", 3.25, weight)]
    for weight in reverse_weights
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

axes[0, 0].plot(
    reverse_weights,
    [
        r["mean_target_reverse_rate"]
        for r in continuous
    ],
    marker="o",
    label="Measured"
)

axes[0, 0].plot(
    reverse_weights,
    [
        theoretical_frequency(w)
        for w in reverse_weights
    ],
    linestyle="--",
    label="Theoretical"
)

axes[0, 0].set_title("Reverse firing frequency")
axes[0, 0].set_ylabel("Frequency (Hz)")
axes[0, 0].legend()

axes[0, 1].plot(
    reverse_weights,
    [
        r["mean_mean_target_velocity"]
        for r in continuous
    ],
    marker="o",
    label="Measured"
)

axes[0, 1].plot(
    reverse_weights,
    [
        baseline_velocity
        - max_velocity
        * theoretical_frequency(w)
        / reference_frequency
        for w in reverse_weights
    ],
    linestyle="--",
    label="Theoretical"
)

axes[0, 1].axhline(
    0,
    color="black",
    alpha=0.4
)

axes[0, 1].set_title("Net targeted wheel velocity")
axes[0, 1].set_ylabel("Velocity (rad/s)")
axes[0, 1].legend()

axes[1, 0].plot(
    reverse_weights,
    [
        r["mean_mean_activation_overlap"]
        for r in continuous
    ],
    marker="o"
)

axes[1, 0].set_title("Opposing activation overlap")

axes[1, 1].plot(
    reverse_weights,
    [
        r["mean_mean_activation_utilisation"]
        for r in continuous
    ],
    marker="o"
)

axes[1, 1].set_title("Activation utilisation")
axes[1, 1].set_ylabel("Utilisation (%)")

for ax in axes.flat:

    ax.set_xlabel("Reverse excitatory weight")
    ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    graph_dir / "02_continuous_stimulus.png",
    dpi=300,
    bbox_inches="tight"
)


#generate parameter heatmaps
def plot_heatmaps(metrics, filename):

    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(7 * len(metrics), 6),
        squeeze=False
    )

    for col, (metric, title) in enumerate(metrics):

        matrix = np.array([
            [
                lookup[
                    ("left", current, weight)
                ][metric]
                for weight in reverse_weights
            ]
            for current in turn_currents
        ])

        ax = axes[0, col]

        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            cmap="viridis"
        )

        ax.set_xticks(
            range(len(reverse_weights)),
            reverse_weights,
            rotation=90,
            fontsize=8
        )

        ax.set_yticks(
            range(len(turn_currents)),
            turn_currents
        )

        ax.set_xlabel("Reverse excitatory weight")
        ax.set_ylabel("Stimulus current")
        ax.set_title(title)

        fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph three motor activity and transmission
plot_heatmaps(
    [
        (
            "mean_target_reverse_rate",
            "Reverse motor frequency (Hz)"
        ),
        (
            "mean_transmission_ratio",
            "Transmission ratio (%)"
        ),
        (
            "mean_mean_target_velocity",
            "Target wheel velocity (rad/s)"
        )
    ],
    "03_reverse_motor_heatmaps.png"
)


#graph four movement classification
plot_heatmaps(
    [
        (
            "mean_forward_percentage",
            "Forward samples (%)"
        ),
        (
            "mean_stationary_percentage",
            "Stationary samples (%)"
        ),
        (
            "mean_reverse_percentage",
            "Reverse samples (%)"
        )
    ],
    "04_movement_classification.png"
)


#graph five opposing motor activity
plot_heatmaps(
    [
        (
            "mean_mean_activation_overlap",
            "Opposing activation overlap"
        ),
        (
            "mean_mean_activation_utilisation",
            "Activation utilisation (%)"
        ),
        (
            "mean_opposing_spike_percentage",
            "Simultaneous opposing spikes (%)"
        )
    ],
    "05_motor_competition.png"
)


#graph six rotation quality and recovery
plot_heatmaps(
    [
        (
            "mean_rotation_rmse",
            "Rotation target RMSE (rad/s)"
        ),
        (
            "full_rotation_probability",
            "Full rotation probability (%)"
        ),
        (
            "max_sustained_recovery_latency",
            "Worst recovery latency (s)"
        )
    ],
    "06_rotation_and_recovery.png"
)


#graph seven activation and velocity transitions
result, traces = run_trial(
    "left", 3.25, 3.25, 0
)

time = traces["time"]
onset = traces["turn_start"] * dt
release = traces["turn_end"] * dt

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 11),
    sharex=True
)

axes[0].step(
    time,
    traces["activations"][:, 0],
    where="post",
    label="LF activation"
)

axes[0].step(
    time,
    traces["activations"][:, 1],
    where="post",
    label="LR activation"
)

axes[0].set_ylabel("Activation")
axes[0].legend()

axes[1].step(
    time,
    traces["overlap"],
    where="post",
    label="Activation overlap"
)

axes[1].set_ylabel("Overlap")
axes[1].legend()

axes[2].step(
    time,
    traces["utilisation"],
    where="post",
    label="Activation utilisation"
)

axes[2].set_ylabel("Utilisation (%)")
axes[2].legend()

axes[3].step(
    time,
    traces["velocities"][:, 0],
    where="post",
    label="Left velocity"
)

axes[3].step(
    time,
    traces["velocities"][:, 1],
    where="post",
    label="Right velocity"
)

axes[3].set_ylabel("Velocity (rad/s)")
axes[3].set_xlabel("Time (s)")
axes[3].legend()

for ax in axes:

    ax.axvspan(
        onset,
        release,
        color="orange",
        alpha=0.1
    )

    ax.set_xlim(
        onset - 0.5,
        release + 1.0
    )

    ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    graph_dir / "07_activation_transitions.png",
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
    max(
        r["control_velocity_error"]
        for r in controls
    )
)

for metric in [
    "baseline_velocity_error",
    "recovery_velocity_error",
    "unaffected_velocity_error",
    "decoder_error"
]:

    print(
        f"Maximum {metric}:",
        max(r[metric] for r in all_results)
    )

for metric in [
    "forward_spike_mismatches",
    "inactive_reverse_spikes",
    "unsupported_reverse_spikes",
    "transmission_count_excess",
    "drive_spike_mismatches"
]:

    print(
        f"Total {metric}:",
        sum(r[metric] for r in all_results)
    )

print(
    "Maximum mirrored velocity error:",
    mirror_velocity_error
)

print(
    "Maximum mirrored metric error:",
    mirror_metric_error
)

print(
    "Mirrored undefined metric mismatches:",
    mirror_nan_mismatches
)

print(
    "Minimum recorded wheel velocity:",
    min(
        r["minimum_wheel_velocity"]
        for r in all_results
    )
)

print(
    "Maximum recorded wheel velocity:",
    max(
        r["maximum_wheel_velocity"]
        for r in all_results
    )
)

print(
    "Trials with incorrect steady steering:",
    sum(
        r["wrong_steering_percentage"] > tolerance
        for r in all_results
    )
)

print(
    "Maximum continuous stimulus theoretical velocity error:",
    finite_stat(
        [
            r["theoretical_velocity_error"]
            for r in all_results
        ],
        np.max
    )
)


#print continuous stimulus results
print("\n" + "=" * 110)
print("CONTINUOUS STIMULUS COMPARISON")
print("=" * 110)

for r in continuous:

    print(
        f"Weight: {r['reverse_weight']:6.3f} | "
        f"Theory Hz: "
        f"{r['mean_predicted_reverse_frequency']:7.3f} | "
        f"Motor Hz: "
        f"{r['mean_target_reverse_rate']:7.3f} | "
        f"Target velocity: "
        f"{r['mean_mean_target_velocity']:7.3f} | "
        f"Std: "
        f"{r['mean_target_velocity_std']:6.3f} | "
        f"Overlap: "
        f"{r['mean_mean_activation_overlap']:5.3f} | "
        f"Utilisation: "
        f"{r['mean_mean_activation_utilisation']:6.2f}%"
    )


#print maximum reverse activity at each stimulus frequency
print("\n" + "=" * 110)
print("MAXIMUM REVERSE RESPONSE BY STIMULUS CURRENT")
print("=" * 110)

for current in turn_currents:

    subset = [
        lookup[("left", current, weight)]
        for weight in reverse_weights
    ]

    best = min(
        subset,
        key=lambda r: (
            r["mean_mean_target_velocity"],
            r["reverse_weight"]
        )
    )

    print(
        f"Current: {current:5.2f} | "
        f"Turn Hz: {best['mean_turn_rate']:7.3f} | "
        f"Weight: {best['reverse_weight']:6.3f} | "
        f"Reverse Hz: "
        f"{best['mean_target_reverse_rate']:7.3f} | "
        f"Min mean velocity: "
        f"{best['mean_mean_target_velocity']:7.3f} | "
        f"Reverse samples: "
        f"{best['mean_reverse_percentage']:6.2f}%"
    )


#print robust pivot configurations
left_summaries = [
    r for r in summary_results
    if r["direction"] == "left"
]

pivot_configs = [
    r for r in left_summaries
    if r["pivot_probability"] == 100.0
    and r["recovery_probability"] == 100.0
]

print("\n" + "=" * 110)
print("ROBUST PIVOT CONFIGURATIONS")
print("=" * 110)

print("Total:", len(pivot_configs))

for r in pivot_configs:

    print(
        f"Current: {r['turn_current']:5.2f} | "
        f"Weight: {r['reverse_weight']:6.3f} | "
        f"Overlap: "
        f"{r['mean_mean_activation_overlap']:5.3f} | "
        f"Pivot onset: "
        f"{r['max_first_pivot_latency']:6.3f} | "
        f"Recovery: "
        f"{r['max_sustained_recovery_latency']:6.3f}"
    )


#print robust on the spot rotation configurations
rotation_configs = [
    r for r in left_summaries
    if r["full_rotation_probability"] == 100.0
    and r["recovery_probability"] == 100.0
]

print("\n" + "=" * 110)
print("ROBUST ON THE SPOT ROTATION CONFIGURATIONS")
print("=" * 110)

print("Total:", len(rotation_configs))

for r in rotation_configs:

    print(
        f"Current: {r['turn_current']:5.2f} | "
        f"Weight: {r['reverse_weight']:6.3f} | "
        f"RMSE: {r['mean_rotation_rmse']:10.7f} | "
        f"Overlap: "
        f"{r['mean_mean_activation_overlap']:5.3f} | "
        f"Utilisation: "
        f"{r['mean_mean_activation_utilisation']:6.2f}% | "
        f"Reverse onset: "
        f"{r['max_first_reverse_latency']:6.3f} | "
        f"Full rotation: "
        f"{r['max_sustained_full_rotation_latency']:6.3f} | "
        f"Recovery: "
        f"{r['max_sustained_recovery_latency']:6.3f} | "
        f"Residual: "
        f"{r['max_residual_absolute_wheel_difference']:7.4f}"
    )


#print phase sensitivity
phase_sensitive = [
    r for r in left_summaries
    if (
        r["max_mean_target_velocity"]
        - r["min_mean_target_velocity"]
    ) > tolerance
]

print("\n" + "=" * 110)
print("PHASE SENSITIVITY")
print("=" * 110)

print(
    "Phase sensitive leftward configurations:",
    len(phase_sensitive)
)

print(
    "Maximum phase dependent velocity spread:",
    max(
        r["max_mean_target_velocity"]
        - r["min_mean_target_velocity"]
        for r in left_summaries
    )
)

print(f"\nSaved: {trial_csv}")
print(f"Saved: {summary_csv}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
