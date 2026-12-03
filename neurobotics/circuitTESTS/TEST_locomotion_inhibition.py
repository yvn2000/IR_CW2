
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

#decoder parameters
window_steps = 10
reference_frequency = 1.0 / dt
max_velocity = 6.28

#phase durations
baseline_steps = 200
inhibition_steps = 200
recovery_steps = 200
measurement_steps = 100

#numerical tolerance
tolerance = 1e-10

#baseline locomotion candidates
candidates = {
    "A": {
        "current": 1.22,
        "weight": 2.75,
        "velocity": 0.628
    },
    "B": {
        "current": 1.22,
        "weight": 3.25,
        "velocity": 1.256
    },
    "C": {
        "current": 2.0,
        "weight": 3.25,
        "velocity": 3.14
    },
    "D": {
        "current": 3.25,
        "weight": 2.0,
        "velocity": 3.14
    },
    "E": {
        "current": 3.25,
        "weight": 3.0,
        "velocity": 3.14
    }
}

#inhibitory parameter sweep
inhibitory_currents = [
    0.0, 1.22, 1.35, 1.65, 2.0, 3.25
]

inhibitory_weights = [
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 1.75,
    2.0, 2.25, 2.5, 2.75,
    3.0, 3.25, 3.5, 4.0,
    5.0, 6.0, 8.0
]

phase_offsets = list(range(10))

#neuron indices
DRIVE = 0
INHIB = 1
LF = 2
RF = 3


#calculate first matching sample latency
def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


#calculate latency of sustained condition
def sustained_latency(condition):

    if not condition[-1]:
        return np.nan

    failures = np.flatnonzero(~condition)

    if len(failures) == 0:
        return dt

    return (failures[-1] + 2) * dt


#calculate statistics while excluding undefined values
def finite_stat(values, operation):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(operation(values))


#save dictionaries as csv
def save_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#simulate one complete inhibition trial
def run_trial(
    candidate_name,
    inhibitory_current,
    inhibitory_weight,
    phase_offset
):

    candidate = candidates[candidate_name]

    tonic_current = candidate["current"]
    excitatory_weight = candidate["weight"]
    target_velocity = candidate["velocity"]

    #calculate phase boundaries
    inhibition_start = baseline_steps + phase_offset
    inhibition_end = inhibition_start + inhibition_steps

    total_steps = inhibition_end + recovery_steps

    #initialise four lif neurons
    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(4)
    ]

    #construct excitatory and inhibitory connections
    weights = np.zeros((4, 4))

    weights[LF, DRIVE] = excitatory_weight
    weights[RF, DRIVE] = excitatory_weight

    weights[LF, INHIB] = -inhibitory_weight
    weights[RF, INHIB] = -inhibitory_weight

    #initialise motor decoder
    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    #initialise network state
    previous_spikes = np.zeros(4)
    external_currents = np.zeros(4)

    external_currents[DRIVE] = tonic_current

    #allocate recording arrays
    spike_history = np.zeros((total_steps, 4))
    potential_history = np.zeros((total_steps, 4))
    current_history = np.zeros((total_steps, 4))
    velocity_history = np.zeros((total_steps, 2))
    stimulus_history = np.zeros(total_steps)

    for t in range(total_steps):

        #apply controlled experimental stimulus
        if inhibition_start <= t < inhibition_end:

            external_currents[INHIB] = inhibitory_current

        else:

            external_currents[INHIB] = 0.0

        #calculate synchronous synaptic currents
        synaptic_currents = weights @ previous_spikes

        total_currents = (
            external_currents + synaptic_currents
        )

        current_spikes = np.zeros(4)

        #update all neurons from the previous spike snapshot
        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                total_currents[i],
                dt
            )

            current_spikes[i] = spike
            potential_history[t, i] = potential

        #decode forward activity without reverse activity
        left_velocity, right_velocity, _ = decoder.step(
            int(current_spikes[LF]),
            0,
            int(current_spikes[RF]),
            0
        )

        #record network activity
        spike_history[t] = current_spikes
        current_history[t] = total_currents

        velocity_history[t] = [
            left_velocity,
            right_velocity
        ]

        stimulus_history[t] = external_currents[INHIB]

        #commit spikes for the next timestep
        previous_spikes = current_spikes.copy()

    #define measurement intervals
    baseline_slice = slice(
        inhibition_start - measurement_steps,
        inhibition_start
    )

    inhibited_slice = slice(
        inhibition_end - measurement_steps,
        inhibition_end
    )

    recovered_slice = slice(
        total_steps - measurement_steps,
        total_steps
    )

    inhibition_slice = slice(
        inhibition_start,
        inhibition_end
    )

    recovery_slice = slice(
        inhibition_end,
        total_steps
    )

    measurement_duration = measurement_steps * dt

    #extract baseline measurements
    baseline_velocity = np.mean(
        velocity_history[baseline_slice, 0]
    )

    baseline_motor_rate = (
        np.sum(spike_history[baseline_slice, LF])
        / measurement_duration
    )

    baseline_drive_rate = (
        np.sum(spike_history[baseline_slice, DRIVE])
        / measurement_duration
    )

    #extract steady inhibited measurements
    inhibited_velocity = np.mean(
        velocity_history[inhibited_slice, 0]
    )

    inhibited_motor_rate = (
        np.sum(spike_history[inhibited_slice, LF])
        / measurement_duration
    )

    inhibited_drive_rate = (
        np.sum(spike_history[inhibited_slice, DRIVE])
        / measurement_duration
    )

    measured_inhibitory_rate = (
        np.sum(spike_history[inhibited_slice, INHIB])
        / measurement_duration
    )

    #extract recovered measurements
    recovered_velocity = np.mean(
        velocity_history[recovered_slice, 0]
    )

    recovered_motor_rate = (
        np.sum(spike_history[recovered_slice, LF])
        / measurement_duration
    )

    #calculate suppression
    neural_suppression = 100.0 * (
        1.0 - inhibited_motor_rate / baseline_motor_rate
    )

    velocity_suppression = 100.0 * (
        1.0 - inhibited_velocity / baseline_velocity
    )

    #extract complete inhibition and recovery traces
    inhibition_velocities = velocity_history[
        inhibition_slice, 0
    ]

    recovery_velocities = velocity_history[
        recovery_slice, 0
    ]

    inhibition_motor_spikes = spike_history[
        inhibition_slice, LF
    ]

    recovery_motor_spikes = spike_history[
        recovery_slice, LF
    ]

    inhibition_neuron_spikes = spike_history[
        inhibition_slice, INHIB
    ]

    #measure inhibitory neuron activation latency
    inhibitor_first_spike = first_latency(
        inhibition_neuron_spikes == 1
    )

    #calculate first and sustained stopping latencies
    stopped_samples = (
        np.abs(inhibition_velocities) <= tolerance
    )

    first_stop = first_latency(stopped_samples)

    sustained_stop = sustained_latency(
        stopped_samples
    )

    #check whether the steady inhibited phase is stationary
    complete_suppression = bool(
        np.all(
            np.abs(
                velocity_history[inhibited_slice, 0]
            ) <= tolerance
        )
        and np.all(
            spike_history[inhibited_slice, LF] == 0
        )
    )

    #calculate motor silence latency
    motor_silence_latency = sustained_latency(
        inhibition_motor_spikes == 0
    )

    #measure recovery latencies
    first_recovery_spike = first_latency(
        recovery_motor_spikes == 1
    )

    if velocity_history[inhibition_end - 1, 0] > tolerance:

        first_movement = 0.0

    else:

        first_movement = first_latency(
            recovery_velocities > tolerance
        )

    recovery_90 = first_latency(
        recovery_velocities
        >= 0.9 * baseline_velocity - tolerance
    )

    recovered_samples = (
        np.abs(
            recovery_velocities - baseline_velocity
        )
        <= 0.1 * baseline_velocity + tolerance
    )

    sustained_recovery = sustained_latency(
        recovered_samples
    )

    #calculate residual commanded rotation
    if np.isfinite(sustained_stop):

        stop_index = int(
            round(sustained_stop / dt)
        )

        residual_rotation = (
            np.sum(
                inhibition_velocities[:stop_index]
            ) * dt
        )

    else:

        residual_rotation = np.nan

    #calculate total rotation during inhibition
    inhibition_rotation = (
        np.sum(inhibition_velocities) * dt
    )

    #calculate lost rotation during recovery
    recovery_rotation_deficit = (
        np.sum(
            baseline_velocity - recovery_velocities
        ) * dt
    )

    #measure membrane hyperpolarisation
    minimum_motor_potential = np.min(
        potential_history[inhibition_slice, LF]
    )

    mean_inhibited_potential = np.mean(
        potential_history[inhibited_slice, LF]
    )

    potential_at_release = potential_history[
        inhibition_end - 1, LF
    ]

    #measure phase sensitivity
    excitation_events = spike_history[
        inhibition_start - 1:inhibition_end - 1,
        DRIVE
    ]

    inhibition_events = spike_history[
        inhibition_start - 1:inhibition_end - 1,
        INHIB
    ]

    simultaneous_spikes = np.count_nonzero(
        (excitation_events == 1)
        & (inhibition_events == 1)
    )

    #validate drive independence
    expected_drive_period = {
        1.22: 5,
        2.0: 2,
        3.25: 1
    }[tonic_current]

    expected_drive_spikes = (
        np.arange(1, total_steps + 1)
        % expected_drive_period == 0
    )

    drive_spike_mismatches = np.count_nonzero(
        spike_history[:, DRIVE]
        != expected_drive_spikes
    )

    #validate control conditions
    is_control = (
        inhibitory_current == 0.0
        or inhibitory_weight == 0.0
    )

    control_velocity_error = np.nan

    if is_control:

        control_velocity_error = np.max(
            np.abs(
                velocity_history[inhibition_start:, 0]
                - target_velocity
            )
        )

    #collect complete trial results
    result = {
        "candidate": candidate_name,
        "tonic_current": tonic_current,
        "excitatory_weight": excitatory_weight,
        "inhibitory_current": inhibitory_current,
        "inhibitory_weight_magnitude": inhibitory_weight,
        "signed_inhibitory_weight": -inhibitory_weight,
        "phase_offset": phase_offset,
        "inhibition_start_time": inhibition_start * dt,
        "inhibition_end_time": inhibition_end * dt,
        "trial_duration": total_steps * dt,
        "target_velocity": target_velocity,
        "baseline_velocity": baseline_velocity,
        "baseline_motor_rate": baseline_motor_rate,
        "baseline_drive_rate": baseline_drive_rate,
        "inhibited_drive_rate": inhibited_drive_rate,
        "inhibitory_firing_rate": measured_inhibitory_rate,
        "inhibited_motor_rate": inhibited_motor_rate,
        "inhibited_velocity": inhibited_velocity,
        "inhibited_velocity_std": np.std(
            velocity_history[inhibited_slice, 0]
        ),
        "inhibited_minimum_velocity": np.min(
            velocity_history[inhibited_slice, 0]
        ),
        "inhibited_maximum_velocity": np.max(
            velocity_history[inhibited_slice, 0]
        ),
        "neural_suppression_percentage": neural_suppression,
        "velocity_suppression_percentage": velocity_suppression,
        "complete_suppression": complete_suppression,
        "inhibitor_first_spike_latency": inhibitor_first_spike,
        "first_stop_latency": first_stop,
        "sustained_stop_latency": sustained_stop,
        "motor_silence_latency": motor_silence_latency,
        "stationary_percentage": (
            100.0 * np.mean(stopped_samples)
        ),
        "residual_rotation": residual_rotation,
        "total_inhibition_rotation": inhibition_rotation,
        "minimum_motor_potential": minimum_motor_potential,
        "mean_inhibited_potential": mean_inhibited_potential,
        "potential_at_release": potential_at_release,
        "simultaneous_spike_count": simultaneous_spikes,
        "first_recovery_spike_latency": first_recovery_spike,
        "first_movement_latency": first_movement,
        "recovery_90_latency": recovery_90,
        "sustained_recovery_latency": sustained_recovery,
        "recovered_velocity": recovered_velocity,
        "recovered_motor_rate": recovered_motor_rate,
        "recovered_velocity_std": np.std(
            velocity_history[recovered_slice, 0]
        ),
        "recovery_velocity_error": abs(
            recovered_velocity - baseline_velocity
        ),
        "recovery_rotation_deficit": recovery_rotation_deficit,
        "baseline_velocity_error": abs(
            baseline_velocity - target_velocity
        ),
        "maximum_wheel_difference": np.max(
            np.abs(
                velocity_history[:, 0]
                - velocity_history[:, 1]
            )
        ),
        "motor_spike_mismatches": np.count_nonzero(
            spike_history[:, LF]
            != spike_history[:, RF]
        ),
        "drive_spike_mismatches": drive_spike_mismatches,
        "minimum_wheel_velocity": np.min(
            velocity_history
        ),
        "maximum_wheel_velocity": np.max(
            velocity_history
        ),
        "is_control": is_control,
        "control_velocity_error": control_velocity_error
    }

    traces = {
        "spikes": spike_history,
        "potentials": potential_history,
        "currents": current_history,
        "velocities": velocity_history,
        "stimulus": stimulus_history,
        "inhibition_start": inhibition_start,
        "inhibition_end": inhibition_end,
        "time": np.arange(1, total_steps + 1) * dt
    }

    return result, traces


#aggregate phase offset trials
def summarise_trials(trials):

    first = trials[0]

    complete_trials = [
        r for r in trials
        if r["complete_suppression"]
    ]

    sustained_trials = [
        r for r in trials
        if np.isfinite(r["sustained_stop_latency"])
    ]

    recovery_trials = [
        r for r in trials
        if np.isfinite(r["sustained_recovery_latency"])
    ]

    summary = {
        "candidate": first["candidate"],
        "tonic_current": first["tonic_current"],
        "excitatory_weight": first["excitatory_weight"],
        "baseline_velocity": first["baseline_velocity"],
        "inhibitory_current": first["inhibitory_current"],
        "inhibitory_weight_magnitude": (
            first["inhibitory_weight_magnitude"]
        ),
        "inhibitory_firing_rate": np.mean([
            r["inhibitory_firing_rate"]
            for r in trials
        ]),
        "phase_trials": len(trials),
        "complete_suppression_trials": len(
            complete_trials
        ),
        "complete_suppression_probability": (
            100.0 * len(complete_trials) / len(trials)
        ),
        "sustained_stop_probability": (
            100.0 * len(sustained_trials) / len(trials)
        ),
        "sustained_recovery_probability": (
            100.0 * len(recovery_trials) / len(trials)
        )
    }

    #aggregate important experimental metrics
    metrics = [
        "neural_suppression_percentage",
        "velocity_suppression_percentage",
        "inhibited_velocity",
        "inhibited_velocity_std",
        "inhibited_motor_rate",
        "inhibitor_first_spike_latency",
        "first_stop_latency",
        "sustained_stop_latency",
        "motor_silence_latency",
        "stationary_percentage",
        "residual_rotation",
        "total_inhibition_rotation",
        "minimum_motor_potential",
        "potential_at_release",
        "simultaneous_spike_count",
        "first_recovery_spike_latency",
        "first_movement_latency",
        "recovery_90_latency",
        "sustained_recovery_latency",
        "recovery_velocity_error",
        "recovery_rotation_deficit"
    ]

    for metric in metrics:

        values = [r[metric] for r in trials]

        summary[f"mean_{metric}"] = finite_stat(
            values, np.mean
        )

        summary[f"std_{metric}"] = finite_stat(
            values, np.std
        )

        summary[f"min_{metric}"] = finite_stat(
            values, np.min
        )

        summary[f"max_{metric}"] = finite_stat(
            values, np.max
        )

    return summary


#execute full parameter sweep
all_results = []
summary_results = []

print("=" * 120)
print("LOCOMOTION INHIBITION PARAMETER SWEEP")
print("=" * 120)

for candidate_name in candidates:

    candidate_results = []

    print(f"\nRunning candidate {candidate_name}")

    for inhibitory_current, inhibitory_weight in product(
        inhibitory_currents,
        inhibitory_weights
    ):

        phase_results = []

        for phase_offset in phase_offsets:

            result, _ = run_trial(
                candidate_name,
                inhibitory_current,
                inhibitory_weight,
                phase_offset
            )

            all_results.append(result)
            candidate_results.append(result)
            phase_results.append(result)

        summary_results.append(
            summarise_trials(phase_results)
        )

    print(
        f"Candidate {candidate_name} completed: "
        f"{len(candidate_results)} trials"
    )

print(f"\nTotal trials: {len(all_results)}")

print(
    f"Parameter combinations: "
    f"{len(summary_results)}"
)


#save numerical results
trial_csv = (
    script_path.parent
    / "locomotion_inhibition_trials.csv"
)

summary_csv = (
    script_path.parent
    / "locomotion_inhibition_summary.csv"
)

save_csv(trial_csv, all_results)
save_csv(summary_csv, summary_results)


#identify robust stopping configurations
robust_results = [
    r for r in summary_results
    if r["complete_suppression_probability"] == 100.0
    and r["sustained_stop_probability"] == 100.0
    and r["sustained_recovery_probability"] == 100.0
    and r["max_recovery_velocity_error"] <= tolerance
]

#rank by worst case stopping and recovery performance
def ranking_key(result):

    return (
        result["max_sustained_stop_latency"],
        result["max_residual_rotation"],
        result["max_sustained_recovery_latency"],
        result["inhibitory_weight_magnitude"]
    )


robust_results.sort(key=ranking_key)


#graph one representative inhibition responses
representative_cases = [
    ("C", 2.0, 0.0, 0),
    ("C", 2.0, 1.0, 0),
    ("C", 3.25, 3.0, 0),
    ("C", 3.25, 8.0, 0)
]

fig, axes = plt.subplots(
    len(representative_cases),
    3,
    figsize=(18, 14)
)

for row, case in enumerate(representative_cases):

    result, traces = run_trial(*case)

    time = traces["time"]

    onset = traces["inhibition_start"] * dt
    release = traces["inhibition_end"] * dt

    for index, name in enumerate(
        ["DRIVE", "INHIB", "LF", "RF"]
    ):

        spike_times = time[
            traces["spikes"][:, index] == 1
        ]

        axes[row, 0].eventplot(
            spike_times,
            lineoffsets=index,
            linelengths=0.7,
            colors=f"C{index}"
        )

    axes[row, 0].set_yticks(
        range(4),
        ["DRIVE", "INHIB", "LF", "RF"]
    )

    axes[row, 0].set_title(
        f"{case[0]}: current={case[1]}, "
        f"weight={case[2]}"
    )

    axes[row, 1].plot(
        time,
        traces["potentials"][:, LF],
        label="LF"
    )

    axes[row, 1].axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    axes[row, 1].set_title("Motor membrane potential")
    axes[row, 1].legend()

    axes[row, 2].step(
        time,
        traces["velocities"][:, 0],
        where="post",
        label="Left wheel"
    )

    axes[row, 2].step(
        time,
        traces["velocities"][:, 1],
        where="post",
        linestyle="--",
        label="Right wheel"
    )

    axes[row, 2].set_title("Wheel velocity")
    axes[row, 2].set_ylabel("Velocity (rad/s)")
    axes[row, 2].legend()

    for ax in axes[row]:

        ax.axvspan(
            onset,
            release,
            color="red",
            alpha=0.08
        )

        ax.set_xlim(
            onset - 0.5,
            release + 1.5
        )

        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    graph_dir / "01_representative_responses.png",
    dpi=300,
    bbox_inches="tight"
)


#construct parameter lookup
lookup = {
    (
        r["candidate"],
        r["inhibitory_current"],
        r["inhibitory_weight_magnitude"]
    ): r
    for r in summary_results
}


#generate comparable heatmaps for all candidates
def plot_heatmaps(metrics, filename):

    fig, axes = plt.subplots(
        len(candidates),
        len(metrics),
        figsize=(6 * len(metrics), 4 * len(candidates)),
        squeeze=False
    )

    for col, (metric, title) in enumerate(metrics):

        finite_values = [
            r[metric] for r in summary_results
            if np.isfinite(r[metric])
        ]

        vmin = min(finite_values, default=0.0)
        vmax = max(finite_values, default=1.0)

        if vmin == vmax:
            vmax = vmin + 1.0

        for row, candidate_name in enumerate(candidates):

            matrix = np.array([
                [
                    lookup[
                        (
                            candidate_name,
                            current,
                            weight
                        )
                    ][metric]
                    for weight in inhibitory_weights
                ]
                for current in inhibitory_currents
            ], dtype=float)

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
                range(len(inhibitory_weights)),
                inhibitory_weights,
                rotation=90,
                fontsize=8
            )

            ax.set_yticks(
                range(len(inhibitory_currents)),
                inhibitory_currents
            )

            ax.set_title(
                f"Candidate {candidate_name}: {title}"
            )

            ax.set_xlabel("Inhibitory weight magnitude")
            ax.set_ylabel("Inhibitory current")

            fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph two suppression effectiveness
plot_heatmaps(
    [
        (
            "mean_velocity_suppression_percentage",
            "Mean suppression (%)"
        ),
        (
            "min_velocity_suppression_percentage",
            "Worst phase suppression (%)"
        ),
        (
            "complete_suppression_probability",
            "Complete suppression probability (%)"
        )
    ],
    "02_suppression_heatmaps.png"
)


#graph three stopping and recovery latency
plot_heatmaps(
    [
        (
            "max_sustained_stop_latency",
            "Worst successful stop latency (s)"
        ),
        (
            "max_sustained_recovery_latency",
            "Worst successful recovery latency (s)"
        ),
        (
            "max_residual_rotation",
            "Worst successful residual rotation (rad)"
        )
    ],
    "03_response_latency_heatmaps.png"
)


#graph four membrane hyperpolarisation
plot_heatmaps(
    [
        (
            "min_minimum_motor_potential",
            "Minimum motor potential"
        ),
        (
            "mean_potential_at_release",
            "Mean potential at release"
        ),
        (
            "mean_recovery_rotation_deficit",
            "Recovery rotation deficit (rad)"
        )
    ],
    "04_membrane_and_recovery_heatmaps.png"
)


#graph five suppression versus inhibitory weight
fig, axes = plt.subplots(
    len(candidates),
    2,
    figsize=(14, 19)
)

for row, candidate_name in enumerate(candidates):

    for current in inhibitory_currents:

        subset = [
            lookup[(candidate_name, current, weight)]
            for weight in inhibitory_weights
        ]

        means = np.array([
            r["mean_velocity_suppression_percentage"]
            for r in subset
        ])

        minimums = np.array([
            r["min_velocity_suppression_percentage"]
            for r in subset
        ])

        maximums = np.array([
            r["max_velocity_suppression_percentage"]
            for r in subset
        ])

        line, = axes[row, 0].plot(
            inhibitory_weights,
            means,
            marker="o",
            label=f"I={current}"
        )

        axes[row, 0].fill_between(
            inhibitory_weights,
            minimums,
            maximums,
            color=line.get_color(),
            alpha=0.12
        )

        axes[row, 1].plot(
            inhibitory_weights,
            [
                r["complete_suppression_probability"]
                for r in subset
            ],
            marker="o",
            label=f"I={current}"
        )

    axes[row, 0].set_title(
        f"Candidate {candidate_name}: suppression"
    )

    axes[row, 1].set_title(
        f"Candidate {candidate_name}: robustness"
    )

    axes[row, 0].set_ylabel("Suppression (%)")
    axes[row, 1].set_ylabel("Successful phases (%)")

    for ax in axes[row]:

        ax.set_xlabel("Inhibitory weight magnitude")
        ax.grid(alpha=0.25)
        ax.legend()

fig.tight_layout()

fig.savefig(
    graph_dir / "05_suppression_and_phase_robustness.png",
    dpi=300,
    bbox_inches="tight"
)


#graph six stopping versus recovery tradeoff
fig, ax = plt.subplots(figsize=(10, 7))

for candidate_name in candidates:

    subset = [
        r for r in robust_results
        if r["candidate"] == candidate_name
    ]

    ax.scatter(
        [
            r["max_sustained_stop_latency"]
            for r in subset
        ],
        [
            r["max_sustained_recovery_latency"]
            for r in subset
        ],
        s=[
            25 + 15 * r["inhibitory_weight_magnitude"]
            for r in subset
        ],
        alpha=0.6,
        label=f"Candidate {candidate_name}"
    )

ax.set_xlabel("Worst case sustained stop latency (s)")
ax.set_ylabel("Worst case sustained recovery latency (s)")
ax.set_title("Stopping and recovery tradeoff")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    graph_dir / "06_stopping_recovery_tradeoff.png",
    dpi=300,
    bbox_inches="tight"
)


#graph seven phase sensitivity
phase_sensitive = [
    r for r in summary_results
    if (
        r["max_velocity_suppression_percentage"]
        - r["min_velocity_suppression_percentage"]
    ) > tolerance
]

phase_sensitive.sort(
    key=lambda r: (
        r["max_velocity_suppression_percentage"]
        - r["min_velocity_suppression_percentage"]
    ),
    reverse=True
)

selected = phase_sensitive[:5]

fig, axes = plt.subplots(
    max(1, len(selected)),
    1,
    figsize=(11, 3.5 * max(1, len(selected))),
    squeeze=False
)

for row, summary in enumerate(selected):

    subset = [
        r for r in all_results
        if r["candidate"] == summary["candidate"]
        and r["inhibitory_current"]
        == summary["inhibitory_current"]
        and r["inhibitory_weight_magnitude"]
        == summary["inhibitory_weight_magnitude"]
    ]

    ax = axes[row, 0]

    ax.plot(
        [r["phase_offset"] for r in subset],
        [
            r["velocity_suppression_percentage"]
            for r in subset
        ],
        marker="o"
    )

    ax.set_title(
        f"Candidate {summary['candidate']} | "
        f"I={summary['inhibitory_current']} | "
        f"w={summary['inhibitory_weight_magnitude']}"
    )

    ax.set_xlabel("Stimulus onset offset (steps)")
    ax.set_ylabel("Suppression (%)")
    ax.set_xticks(phase_offsets)
    ax.grid(alpha=0.25)

if not selected:

    axes[0, 0].text(
        0.5,
        0.5,
        "No phase-sensitive configurations detected",
        ha="center",
        va="center",
        transform=axes[0, 0].transAxes
    )

fig.tight_layout()

fig.savefig(
    graph_dir / "07_phase_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)


#print validation results
print("\n" + "=" * 120)
print("ADDITIONAL VALIDATION")
print("=" * 120)

control_trials = [
    r for r in all_results
    if r["is_control"]
]

print("Control trials:", len(control_trials))

print(
    "Maximum control velocity error:",
    max(
        r["control_velocity_error"]
        for r in control_trials
    )
)

print(
    "Maximum baseline velocity error:",
    max(
        r["baseline_velocity_error"]
        for r in all_results
    )
)

print(
    "Total drive spike mismatches:",
    sum(
        r["drive_spike_mismatches"]
        for r in all_results
    )
)

print(
    "Total left-right spike mismatches:",
    sum(
        r["motor_spike_mismatches"]
        for r in all_results
    )
)

print(
    "Maximum left-right velocity difference:",
    max(
        r["maximum_wheel_difference"]
        for r in all_results
    )
)

print(
    "Minimum wheel velocity:",
    min(
        r["minimum_wheel_velocity"]
        for r in all_results
    )
)

print(
    "Maximum wheel velocity:",
    max(
        r["maximum_wheel_velocity"]
        for r in all_results
    )
)

print(
    "Maximum final recovery velocity error:",
    max(
        r["recovery_velocity_error"]
        for r in all_results
    )
)

print(
    "Robust stopping configurations:",
    len(robust_results)
)

print(
    "Phase-sensitive configurations:",
    len(phase_sensitive)
)


#print candidate-specific results
for candidate_name in candidates:

    subset = [
        r for r in robust_results
        if r["candidate"] == candidate_name
    ]

    print("\n" + "=" * 120)

    print(
        f"CANDIDATE {candidate_name} | "
        f"BASELINE VELOCITY: "
        f"{candidates[candidate_name]['velocity']:.3f} rad/s"
    )

    print("=" * 120)

    print(
        f"Robust configurations: {len(subset)}"
    )

    print("\nTop 10 by stopping-first ranking:")

    for r in subset[:10]:

        print(
            f"Current: {r['inhibitory_current']:5.2f} | "
            f"Weight: {r['inhibitory_weight_magnitude']:5.2f} | "
            f"Stop: {r['max_sustained_stop_latency']:.3f} s | "
            f"Recovery: "
            f"{r['max_sustained_recovery_latency']:.3f} s | "
            f"Rotation: {r['max_residual_rotation']:.5f} rad | "
            f"Min V: {r['min_minimum_motor_potential']:.4f}"
        )

    #identify minimum robust weight for each current
    print("\nMinimum robust inhibitory weight per current:")

    for current in inhibitory_currents:

        current_subset = [
            r for r in subset
            if r["inhibitory_current"] == current
        ]

        if not current_subset:

            print(
                f"Current: {current:5.2f} | "
                f"No robust configuration"
            )

            continue

        best = min(
            current_subset,
            key=lambda r: r[
                "inhibitory_weight_magnitude"
            ]
        )

        print(
            f"Current: {current:5.2f} | "
            f"Weight: "
            f"{best['inhibitory_weight_magnitude']:5.2f} | "
            f"Stop: "
            f"{best['max_sustained_stop_latency']:.3f} s | "
            f"Recovery: "
            f"{best['max_sustained_recovery_latency']:.3f} s"
        )


#print strongest phase-dependent effects
print("\n" + "=" * 120)
print("MOST PHASE-SENSITIVE CONFIGURATIONS")
print("=" * 120)

for r in phase_sensitive[:10]:

    print(
        f"Candidate: {r['candidate']} | "
        f"Current: {r['inhibitory_current']:5.2f} | "
        f"Weight: {r['inhibitory_weight_magnitude']:5.2f} | "
        f"Minimum suppression: "
        f"{r['min_velocity_suppression_percentage']:.2f}% | "
        f"Maximum suppression: "
        f"{r['max_velocity_suppression_percentage']:.2f}% | "
        f"Complete suppression: "
        f"{r['complete_suppression_probability']:.1f}%"
    )

print(f"\nSaved: {trial_csv}")
print(f"Saved: {summary_csv}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
