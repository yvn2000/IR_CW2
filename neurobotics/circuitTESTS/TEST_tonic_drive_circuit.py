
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

steps = 1280
measurement_start = 640
measurement_duration = (steps - measurement_start) * dt

#decoder parameters
window_steps = 10
reference_frequency = 1.0 / dt
max_velocity = 6.28

#parameter sweep
tonic_currents = [1.22, 1.35, 1.65, 2.0, 3.25]

synaptic_weights = [
    1.0, 1.5, 2.0, 2.25, 2.5,
    2.75, 3.0, 3.25, 3.5, 4.0
]

#neuron indices
DRIVE = 0
LF = 1
RF = 2

#calculate discrete lif coefficients
beta = dt / tau
alpha = 1.0 - beta

time = np.arange(1, steps + 1) * dt


#calculate theoretical drive firing period
def calculate_drive_period(current):
    """calculates the theoretical number of timesteps between drive neuron spikes"""

    if resistance * current <= threshold:
        return None

    for period in range(1, 10001):

        potential = (
            resistance * current
            * (1.0 - alpha ** period)
        )

        if potential >= threshold:
            return period

    return None


#calculate theoretical motor firing properties
def calculate_theory(current, weight):
    """predicts motor neuron firing properties and decoded velocity using discrete lif dynamics"""

    drive_period = calculate_drive_period(current)

    if drive_period is None:
        raise ValueError("Drive neuron must generate spikes")

    drive_frequency = 1.0 / (drive_period * dt)

    critical_weight = (
        threshold * (1.0 - alpha ** drive_period)
        / (beta * resistance)
    )

    incoming_spikes = None
    motor_period = None
    motor_frequency = 0.0
    motor_latency = np.nan

    if weight > critical_weight:

        for k in range(1, 10001):

            potential = (
                beta * resistance * weight
                * (1.0 - alpha ** (drive_period * k))
                / (1.0 - alpha ** drive_period)
            )

            if potential >= threshold:

                incoming_spikes = k
                motor_period = drive_period * k

                motor_frequency = (
                    1.0 / (motor_period * dt)
                )

                motor_latency = (motor_period + 1) * dt

                break

    target_velocity = (
        motor_frequency / reference_frequency
        * max_velocity
    )

    theoretical_std = 0.0

    if motor_period is not None:

        expected_count = window_steps / motor_period

        fractional_count = (
            expected_count - np.floor(expected_count)
        )

        theoretical_std = (
            max_velocity / window_steps
            * np.sqrt(
                fractional_count
                * (1.0 - fractional_count)
            )
        )

    return {
        "drive_period": drive_period,
        "drive_frequency": drive_frequency,
        "critical_weight": critical_weight,
        "incoming_spikes": incoming_spikes,
        "motor_period": motor_period,
        "motor_frequency": motor_frequency,
        "motor_latency": motor_latency,
        "target_velocity": target_velocity,
        "velocity_std": theoretical_std
    }


#calculate first spike latency
def first_spike_latency(spikes):
    """calculates the elapsed time before the first recorded spike"""

    indices = np.flatnonzero(spikes)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


#calculate frequency using interspike intervals
def isi_frequency(spikes):
    """estimates firing frequency using the mean interval between consecutive spikes"""

    indices = np.flatnonzero(spikes)

    if len(indices) < 2:
        return np.nan

    intervals = np.diff(indices) * dt

    return 1.0 / np.mean(intervals)


#calculate first crossing of target velocity
def velocity_latency(velocities, target):
    """calculates the time required to reach ninety percent of the target velocity"""

    if target <= 0:
        return np.nan

    indices = np.flatnonzero(
        velocities >= 0.9 * target - 1e-12
    )

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


#simulate one tonic drive configuration
def run_experiment(tonic_current, synaptic_weight):
    """simulates a tonic drive configuration and compares measured responses against theoretical predictions"""

    theory = calculate_theory(
        tonic_current,
        synaptic_weight
    )

    #initialise three identical lif neurons
    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(3)
    ]

    #construct synaptic weight matrix
    weights = np.zeros((3, 3))

    weights[LF, DRIVE] = synaptic_weight
    weights[RF, DRIVE] = synaptic_weight

    #assign external current to drive neuron only
    external_currents = np.array([
        tonic_current,
        0.0,
        0.0
    ])

    #initialise motor decoder
    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    #initialise previous timestep spikes
    previous_spikes = np.zeros(3)

    #allocate recording arrays
    spike_history = np.zeros((steps, 3))
    potential_history = np.zeros((steps, 3))
    current_history = np.zeros((steps, 3))
    velocity_history = np.zeros((steps, 2))

    for t in range(steps):

        #calculate synaptic currents from previous spikes
        synaptic_currents = weights @ previous_spikes

        #combine external and synaptic currents
        total_currents = (
            external_currents + synaptic_currents
        )

        current_spikes = np.zeros(3)

        #update all neurons using the same spike snapshot
        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                total_currents[i],
                dt
            )

            current_spikes[i] = spike
            potential_history[t, i] = potential

        #decode forward spikes with reverse neurons inactive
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

        #commit current spikes for the next timestep
        previous_spikes = current_spikes.copy()

    #extract steady state measurements
    steady_spikes = spike_history[measurement_start:]
    steady_velocities = velocity_history[measurement_start:]

    drive_spikes = steady_spikes[:, DRIVE]
    left_spikes = steady_spikes[:, LF]
    right_spikes = steady_spikes[:, RF]

    left_velocities = steady_velocities[:, 0]
    right_velocities = steady_velocities[:, 1]

    drive_rate = np.sum(drive_spikes) / measurement_duration
    left_rate = np.sum(left_spikes) / measurement_duration
    right_rate = np.sum(right_spikes) / measurement_duration

    drive_isi_rate = isi_frequency(drive_spikes)
    motor_isi_rate = isi_frequency(left_spikes)

    transmission_ratio = (
        left_rate / drive_rate
        if drive_rate > 0 else np.nan
    )

    theoretical_motor_rate = theory["motor_frequency"]
    target_velocity = theory["target_velocity"]

    mean_velocity = np.mean(left_velocities)
    velocity_std = np.std(left_velocities)

    velocity_rmse = np.sqrt(
        np.mean((left_velocities - target_velocity) ** 2)
    )

    #handle inactive motor neurons separately
    if theoretical_motor_rate == 0:

        motor_frequency_error = (
            0.0 if np.sum(left_spikes) == 0
            else left_rate
        )

    elif np.isfinite(motor_isi_rate):

        motor_frequency_error = abs(
            motor_isi_rate - theoretical_motor_rate
        )

    else:

        motor_frequency_error = np.nan

    measured_latency = first_spike_latency(
        spike_history[:, LF]
    )

    theoretical_latency = theory["motor_latency"]

    latency_error = (
        abs(measured_latency - theoretical_latency)
        if np.isfinite(measured_latency)
        and np.isfinite(theoretical_latency)
        else np.nan
    )

    #collect numerical results
    result = {
        "tonic_current": tonic_current,
        "synaptic_weight": synaptic_weight,
        "critical_weight": theory["critical_weight"],
        "theoretical_drive_period": theory["drive_period"],
        "theoretical_drive_frequency": theory["drive_frequency"],
        "measured_drive_frequency": drive_rate,
        "drive_isi_frequency": drive_isi_rate,
        "theoretical_motor_period": theory["motor_period"],
        "incoming_spikes_per_motor_spike": theory["incoming_spikes"],
        "theoretical_motor_frequency": theoretical_motor_rate,
        "left_motor_frequency": left_rate,
        "right_motor_frequency": right_rate,
        "motor_isi_frequency": motor_isi_rate,
        "motor_frequency_error": motor_frequency_error,
        "transmission_ratio": transmission_ratio,
        "target_velocity": target_velocity,
        "mean_left_velocity": mean_velocity,
        "mean_right_velocity": np.mean(right_velocities),
        "absolute_velocity_error": abs(
            mean_velocity - target_velocity
        ),
        "velocity_std": velocity_std,
        "theoretical_velocity_std": theory["velocity_std"],
        "velocity_std_error": abs(
            velocity_std - theory["velocity_std"]
        ),
        "velocity_rmse": velocity_rmse,
        "minimum_velocity": np.min(left_velocities),
        "maximum_velocity": np.max(left_velocities),
        "peak_to_peak_velocity": np.ptp(left_velocities),
        "stationary_percentage": (
            100.0 * np.mean(left_velocities <= 1e-12)
        ),
        "drive_first_spike_latency": first_spike_latency(
            spike_history[:, DRIVE]
        ),
        "motor_first_spike_latency": measured_latency,
        "theoretical_motor_latency": theoretical_latency,
        "motor_latency_error": latency_error,
        "velocity_rise_latency": velocity_latency(
            velocity_history[:, 0],
            target_velocity
        ),
        "maximum_motor_potential": np.max(
            potential_history[:, LF]
        ),
        "maximum_wheel_difference": np.max(
            np.abs(
                velocity_history[:, 0]
                - velocity_history[:, 1]
            )
        ),
        "motor_spike_mismatches": np.count_nonzero(
            spike_history[:, LF] != spike_history[:, RF]
        ),
        "motor_active": bool(
            np.any(spike_history[:, LF])
        ),
        "theoretical_motor_active": (
            theoretical_motor_rate > 0
        )
    }

    traces = {
        "spikes": spike_history,
        "potentials": potential_history,
        "currents": current_history,
        "velocities": velocity_history
    }

    return result, traces


#execute parameter sweep
results = []
all_traces = {}

print("=" * 110)
print("TONIC DRIVE CIRCUIT PARAMETER SWEEP")
print("=" * 110)

for current, weight in product(
    tonic_currents,
    synaptic_weights
):

    result, traces = run_experiment(current, weight)

    results.append(result)
    all_traces[(current, weight)] = traces

    print(
        f"Current: {current:5.2f} | "
        f"Weight: {weight:5.2f} | "
        f"Drive: {result['measured_drive_frequency']:7.3f} Hz | "
        f"Motor: {result['left_motor_frequency']:7.3f} Hz | "
        f"Velocity: {result['mean_left_velocity']:6.3f} | "
        f"Std: {result['velocity_std']:6.3f} | "
        f"Latency: {result['motor_first_spike_latency']:6.3f}"
    )

print(f"\nConfigurations completed: {len(results)}")
print(f"Trial duration: {steps * dt:.3f} s")
print(f"Measurement duration: {measurement_duration:.3f} s")


#save complete numerical results
csv_path = script_path.parent / "tonic_drive_circuit_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


#graph one representative neural responses
representative_cases = [
    (1.22, 2.5),
    (2.0, 2.5),
    (1.22, 3.25),
    (2.0, 3.25)
]

display_steps = 100

fig, axes = plt.subplots(
    len(representative_cases),
    3,
    figsize=(17, 13)
)

for row, (current, weight) in enumerate(
    representative_cases
):

    traces = all_traces[(current, weight)]

    spikes = traces["spikes"][:display_steps]
    potentials = traces["potentials"][:display_steps]
    velocities = traces["velocities"][:display_steps]

    plot_time = time[:display_steps]

    for neuron_index, name in enumerate(
        ["DRIVE", "LF", "RF"]
    ):

        spike_times = plot_time[
            spikes[:, neuron_index] == 1
        ]

        axes[row, 0].eventplot(
            spike_times,
            lineoffsets=neuron_index,
            linelengths=0.7,
            colors=f"C{neuron_index}"
        )

        axes[row, 1].plot(
            plot_time,
            potentials[:, neuron_index],
            label=name
        )

    axes[row, 0].set_yticks(
        [0, 1, 2],
        ["DRIVE", "LF", "RF"]
    )

    axes[row, 0].set_title(
        f"I={current}, w={weight}: spikes"
    )

    axes[row, 1].axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    axes[row, 1].set_title("Membrane potentials")
    axes[row, 1].legend()

    axes[row, 2].step(
        plot_time,
        velocities[:, 0],
        where="post",
        label="Left wheel"
    )

    axes[row, 2].step(
        plot_time,
        velocities[:, 1],
        where="post",
        linestyle="--",
        label="Right wheel"
    )

    axes[row, 2].set_title("Decoded wheel velocities")
    axes[row, 2].set_ylabel("Velocity (rad/s)")
    axes[row, 2].set_ylim(-0.1, max_velocity + 0.2)
    axes[row, 2].legend()

    for ax in axes[row]:

        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, display_steps * dt)
        ax.grid(alpha=0.25)

fig.suptitle("Representative tonic drive circuit responses")
fig.tight_layout()

fig.savefig(
    graph_dir / "01_representative_responses.png",
    dpi=300,
    bbox_inches="tight"
)


#graph two motor firing frequency and transmission
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for current in tonic_currents:

    subset = [
        r for r in results
        if r["tonic_current"] == current
    ]

    axes[0].plot(
        synaptic_weights,
        [r["left_motor_frequency"] for r in subset],
        marker="o",
        label=f"I={current}"
    )

    axes[1].plot(
        synaptic_weights,
        [100 * r["transmission_ratio"] for r in subset],
        marker="o",
        label=f"I={current}"
    )

axes[0].set_ylabel("Motor firing frequency (Hz)")
axes[1].set_ylabel("Transmission ratio (%)")

axes[0].set_title("Motor firing frequency")
axes[1].set_title("Synaptic transmission")

for ax in axes:

    ax.set_xlabel("Drive-to-motor weight")
    ax.grid(alpha=0.25)
    ax.legend()

fig.tight_layout()

fig.savefig(
    graph_dir / "02_motor_firing_and_transmission.png",
    dpi=300,
    bbox_inches="tight"
)


#graph three motor velocity characteristics
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

velocity_metrics = [
    ("mean_left_velocity", "Mean velocity (rad/s)"),
    ("velocity_std", "Velocity standard deviation (rad/s)"),
    ("velocity_rmse", "Velocity RMSE (rad/s)"),
    ("stationary_percentage", "Stationary samples (%)")
]

for ax, (metric, label) in zip(
    axes.flat,
    velocity_metrics
):

    for current in tonic_currents:

        subset = [
            r for r in results
            if r["tonic_current"] == current
        ]

        ax.plot(
            synaptic_weights,
            [r[metric] for r in subset],
            marker="o",
            label=f"I={current}"
        )

    ax.set_xlabel("Drive-to-motor weight")
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(alpha=0.25)
    ax.legend()

fig.tight_layout()

fig.savefig(
    graph_dir / "03_velocity_characteristics.png",
    dpi=300,
    bbox_inches="tight"
)


#graph four parameter heatmaps
heatmap_metrics = [
    ("left_motor_frequency", "Motor frequency (Hz)"),
    ("mean_left_velocity", "Mean velocity (rad/s)"),
    ("velocity_std", "Velocity standard deviation"),
    ("motor_first_spike_latency", "First motor spike (s)"),
    ("velocity_rise_latency", "Velocity rise latency (s)"),
    ("stationary_percentage", "Stationary samples (%)")
]

fig, axes = plt.subplots(2, 3, figsize=(19, 10))

for ax, (metric, title) in zip(
    axes.flat,
    heatmap_metrics
):

    matrix = np.array([
        [
            next(
                r[metric] for r in results
                if r["tonic_current"] == current
                and r["synaptic_weight"] == weight
            )
            for weight in synaptic_weights
        ]
        for current in tonic_currents
    ], dtype=float)

    image = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        cmap="viridis"
    )

    ax.set_xticks(
        range(len(synaptic_weights)),
        synaptic_weights,
        rotation=45
    )

    ax.set_yticks(
        range(len(tonic_currents)),
        tonic_currents
    )

    ax.set_xlabel("Synaptic weight")
    ax.set_ylabel("Tonic current")
    ax.set_title(title)

    fig.colorbar(image, ax=ax)

fig.tight_layout()

fig.savefig(
    graph_dir / "04_parameter_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)


#graph five theoretical validation
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

validation_metrics = [
    (
        "theoretical_motor_frequency",
        "motor_isi_frequency",
        "Motor frequency (Hz)"
    ),
    (
        "target_velocity",
        "mean_left_velocity",
        "Mean velocity (rad/s)"
    ),
    (
        "theoretical_velocity_std",
        "velocity_std",
        "Velocity standard deviation"
    )
]

for ax, (theoretical_key, measured_key, label) in zip(
    axes,
    validation_metrics
):

    theoretical = np.array([
        r[theoretical_key] for r in results
    ], dtype=float)

    measured = np.array([
        r[measured_key] for r in results
    ], dtype=float)

    valid = (
        np.isfinite(theoretical)
        & np.isfinite(measured)
    )

    ax.scatter(
        theoretical[valid],
        measured[valid],
        alpha=0.7
    )

    upper = max(
        np.max(theoretical[valid]),
        np.max(measured[valid]),
        0.01
    )

    ax.plot(
        [0, upper],
        [0, upper],
        linestyle="--",
        label="Perfect agreement"
    )

    ax.set_xlabel(f"Theoretical {label}")
    ax.set_ylabel(f"Measured {label}")
    ax.grid(alpha=0.25)
    ax.legend()

fig.tight_layout()

fig.savefig(
    graph_dir / "05_theoretical_validation.png",
    dpi=300,
    bbox_inches="tight"
)


#identify active stable locomotion configurations
stable_candidates = [
    r for r in results
    if r["motor_active"]
    and r["velocity_std"] <= 1e-10
    and r["stationary_percentage"] <= 1e-10
]

stable_candidates.sort(
    key=lambda r: (
        r["mean_left_velocity"],
        r["motor_first_spike_latency"]
    )
)

print("\n" + "=" * 110)
print("STABLE NONZERO LOCOMOTION CONFIGURATIONS")
print("=" * 110)

for r in stable_candidates:

    print(
        f"Current: {r['tonic_current']:5.2f} | "
        f"Weight: {r['synaptic_weight']:5.2f} | "
        f"Motor: {r['left_motor_frequency']:7.3f} Hz | "
        f"Velocity: {r['mean_left_velocity']:6.3f} | "
        f"Std: {r['velocity_std']:.8f} | "
        f"Latency: {r['motor_first_spike_latency']:.3f} s"
    )

print(f"\nStable configurations: {len(stable_candidates)}")


#summarise validation results
activation_mismatches = [
    r for r in results
    if r["motor_active"] != r["theoretical_motor_active"]
]

finite_frequency_errors = [
    r["motor_frequency_error"]
    for r in results
    if np.isfinite(r["motor_frequency_error"])
]

finite_latency_errors = [
    r["motor_latency_error"]
    for r in results
    if np.isfinite(r["motor_latency_error"])
]

print("\n" + "=" * 110)
print("ADDITIONAL VALIDATION")
print("=" * 110)

print(
    "Active configurations:",
    sum(r["motor_active"] for r in results)
)

print(
    "Inactive configurations:",
    sum(not r["motor_active"] for r in results)
)

print(
    "Theoretical activation mismatches:",
    len(activation_mismatches)
)

print(
    "Maximum motor isi frequency error:",
    max(finite_frequency_errors, default=np.nan)
)

print(
    "Maximum motor latency error:",
    max(finite_latency_errors, default=np.nan)
)

print(
    "Maximum mean velocity error:",
    max(r["absolute_velocity_error"] for r in results)
)

print(
    "Maximum velocity std error:",
    max(r["velocity_std_error"] for r in results)
)

print(
    "Maximum left-right velocity difference:",
    max(r["maximum_wheel_difference"] for r in results)
)

print(
    "Total left-right spike mismatches:",
    sum(r["motor_spike_mismatches"] for r in results)
)

print(
    "Minimum recorded wheel velocity:",
    min(np.min(t["velocities"]) for t in all_traces.values())
)

print(
    "Maximum recorded wheel velocity:",
    max(np.max(t["velocities"]) for t in all_traces.values())
)

for r in activation_mismatches:

    print(
        f"Activation mismatch at "
        f"I={r['tonic_current']}, "
        f"w={r['synaptic_weight']}"
    )

print(f"\nSaved: {csv_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
