import sys
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from LIF_neuron import LIFNeuron
from SlidingWindowDecoder import SlidingWindowDecoder


#configure experiment parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

window_steps = 10
reference_frequency = 31.25
max_velocity = 6.28

steps = 640
settling_steps = 320
measurement_steps = steps - settling_steps

duration = steps * dt
measurement_duration = measurement_steps * dt

leak_factor = 1.0 - dt / tau

currents = np.round(
    np.arange(0.0, 4.0001, 0.005),
    6
)

representative_currents = [
    0.9,
    1.0,
    1.05,
    1.1,
    1.2,
    1.3,
    1.5,
    2.0,
    3.125,
    4.0
]

#prepare output directories
script_path = Path(__file__).resolve()

graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)

time = np.arange(1, steps + 1) * dt


def theoretical_period(current):
    #calculate the equilibrium membrane potential
    equilibrium = resistance * current

    #check whether threshold can be reached
    if equilibrium <= threshold:
        return np.inf

    #calculate the required integration steps
    ratio = (
        (equilibrium - threshold)
        / (equilibrium - reset_potential)
    )

    required_steps = (
        np.log(ratio)
        / np.log(leak_factor)
    )

    return max(
        1,
        int(np.ceil(required_steps - 1e-12))
    )


def run_experiment(current):
    #initialise independent neuron and decoder
    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    potentials = np.zeros(steps)
    spikes = np.zeros(steps, dtype=int)
    velocities = np.zeros(steps)

    #simulate constant current stimulation
    for step in range(steps):
        spike, potential = neuron.step(
            current,
            dt
        )

        velocity, firing_rate, activation = (
            decoder.step(spike)
        )

        potentials[step] = potential
        spikes[step] = spike
        velocities[step] = velocity

    #extract steady state measurements
    steady_spikes = spikes[settling_steps:]
    steady_velocities = velocities[settling_steps:]

    spike_count = int(np.sum(steady_spikes))

    measured_frequency = (
        spike_count / measurement_duration
    )

    #calculate theoretical firing behaviour
    period = theoretical_period(current)

    if np.isfinite(period):
        theoretical_frequency = 1.0 / (period * dt)
        theoretical_latency = period * dt
    else:
        theoretical_frequency = 0.0
        theoretical_latency = np.nan

    #calculate expected mean motor velocity
    theoretical_velocity = (
        theoretical_frequency
        / reference_frequency
        * max_velocity
    )

    #calculate velocity expected from measured firing
    measured_rate_velocity = (
        measured_frequency
        / reference_frequency
        * max_velocity
    )

    mean_velocity = np.mean(steady_velocities)

    velocity_std = np.std(steady_velocities)

    velocity_rmse = np.sqrt(
        np.mean(
            (steady_velocities - theoretical_velocity) ** 2
        )
    )

    #measure spike timing
    spike_indices = np.flatnonzero(spikes)

    if len(spike_indices) > 0:
        first_spike_latency = (
            spike_indices[0] + 1
        ) * dt
    else:
        first_spike_latency = np.nan

    #measure steady state interspike intervals
    steady_indices = np.flatnonzero(steady_spikes)

    if len(steady_indices) >= 2:
        intervals = np.diff(steady_indices) * dt

        mean_isi = np.mean(intervals)
        isi_std = np.std(intervals)

        interval_frequency = 1.0 / mean_isi
    else:
        mean_isi = np.nan
        isi_std = np.nan
        interval_frequency = np.nan

    result = {
        "current": current,
        "theoretical_period_steps": period,
        "theoretical_frequency": theoretical_frequency,
        "measured_frequency": measured_frequency,
        "interval_frequency": interval_frequency,
        "frequency_error": abs(
            measured_frequency - theoretical_frequency
        ),
        "steady_spike_count": spike_count,
        "total_spike_count": int(np.sum(spikes)),
        "theoretical_latency": theoretical_latency,
        "first_spike_latency": first_spike_latency,
        "mean_isi": mean_isi,
        "isi_std": isi_std,
        "maximum_potential": np.max(potentials),
        "theoretical_velocity": theoretical_velocity,
        "measured_rate_velocity": measured_rate_velocity,
        "mean_velocity": mean_velocity,
        "velocity_error": abs(
            mean_velocity - theoretical_velocity
        ),
        "velocity_std": velocity_std,
        "velocity_rmse": velocity_rmse,
        "minimum_velocity": np.min(steady_velocities),
        "maximum_velocity": np.max(steady_velocities),
        "peak_to_peak": np.ptp(steady_velocities),
        "stationary_fraction": np.mean(
            steady_velocities <= 1e-12
        )
    }

    return result, potentials, spikes, velocities


#run the constant current sweep
results = []

print("=" * 100)
print("TONIC FIRING CURRENT SWEEP")
print("=" * 100)

for current in currents:
    result, _, _, _ = run_experiment(current)

    results.append(result)

print(f"Configurations completed: {len(results)}")
print(f"Trial duration: {duration:.3f} s")
print(
    f"Measurement duration: "
    f"{measurement_duration:.3f} s"
)


#save complete sweep results
csv_path = (
    script_path.parent
    / "tonic_firing_results.csv"
)

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


#investigate theoretical firing boundaries
boundary_results = []

for period in range(1, 16):
    critical_current = (
        threshold
        - reset_potential * leak_factor ** period
    ) / (
        resistance * (1 - leak_factor ** period)
    )

    for offset in [-0.000001, 0.0, 0.000001]:
        test_current = critical_current + offset

        result, _, _, _ = run_experiment(
            test_current
        )

        result["boundary_period"] = period
        result["critical_current"] = critical_current
        result["current_offset"] = offset

        boundary_results.append(result)


#save boundary measurements
boundary_path = (
    script_path.parent
    / "tonic_firing_boundaries.csv"
)

with open(boundary_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=boundary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(boundary_results)


#calculate representative traces
representative_results = []
traces = {}

for current in representative_currents:
    result, potentials, spikes, velocities = (
        run_experiment(current)
    )

    representative_results.append(result)

    traces[current] = (
        potentials,
        spikes,
        velocities
    )


#convert measurements into plotting arrays
current_array = np.array([
    r["current"] for r in results
])

theoretical_rates = np.array([
    r["theoretical_frequency"] for r in results
])

measured_rates = np.array([
    r["measured_frequency"] for r in results
])

theoretical_velocities = np.array([
    r["theoretical_velocity"] for r in results
])

mean_velocities = np.array([
    r["mean_velocity"] for r in results
])

velocity_stds = np.array([
    r["velocity_std"] for r in results
])

velocity_rmse = np.array([
    r["velocity_rmse"] for r in results
])

velocity_minimums = np.array([
    r["minimum_velocity"] for r in results
])

velocity_maximums = np.array([
    r["maximum_velocity"] for r in results
])

stationary_fractions = np.array([
    r["stationary_fraction"] for r in results
])

first_spike_latencies = np.array([
    r["first_spike_latency"] for r in results
])


#graph one firing frequency response
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    current_array,
    theoretical_rates,
    label="Theoretical frequency",
    linewidth=2
)

ax.scatter(
    current_array,
    measured_rates,
    s=5,
    label="Measured frequency"
)

ax.axvline(
    1.0,
    linestyle="--",
    label="Equilibrium threshold"
)

ax.axvline(
    3.125,
    linestyle=":",
    label="Single-step firing boundary"
)

ax.set_xlabel("Constant input current")
ax.set_ylabel("Firing frequency (Hz)")
ax.set_title("Constant current versus firing frequency")
ax.grid(alpha=0.3)
ax.legend()

fig.savefig(
    graph_dir / "01_current_frequency.png",
    dpi=300,
    bbox_inches="tight"
)


#graph two membrane and spike traces
selected_currents = [
    0.9,
    1.1,
    1.5,
    2.0,
    3.125
]

fig, axes = plt.subplots(
    len(selected_currents),
    2,
    figsize=(14, 12),
    sharex=True
)

display_steps = 80

for row, current in enumerate(selected_currents):
    potentials, spikes, velocities = traces[current]

    axes[row, 0].plot(
        time[:display_steps],
        potentials[:display_steps]
    )

    axes[row, 0].axhline(
        threshold,
        linestyle="--"
    )

    axes[row, 0].set_ylabel(
        f"I = {current}\nPotential"
    )

    axes[row, 0].grid(alpha=0.3)

    axes[row, 1].stem(
        time[:display_steps],
        spikes[:display_steps],
        basefmt=" "
    )

    axes[row, 1].set_ylim(-0.1, 1.2)
    axes[row, 1].grid(alpha=0.3)

axes[0, 0].set_title("Membrane potential")
axes[0, 1].set_title("Output spikes")

axes[-1, 0].set_xlabel("Time (s)")
axes[-1, 1].set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    graph_dir / "02_tonic_neural_traces.png",
    dpi=300,
    bbox_inches="tight"
)


#graph three current versus motor velocity
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    current_array,
    theoretical_velocities,
    label="Theoretical mean velocity",
    linewidth=2
)

ax.plot(
    current_array,
    mean_velocities,
    linestyle="--",
    label="Measured mean velocity"
)

ax.fill_between(
    current_array,
    velocity_minimums,
    velocity_maximums,
    alpha=0.2,
    label="Instantaneous velocity range"
)

ax.set_xlabel("Constant input current")
ax.set_ylabel("Motor velocity (rad/s)")
ax.set_title("Tonic current and decoded motor velocity")
ax.grid(alpha=0.3)
ax.legend()

fig.savefig(
    graph_dir / "03_current_velocity.png",
    dpi=300,
    bbox_inches="tight"
)


#graph four motor velocity variability
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    current_array,
    velocity_stds,
    label="Velocity standard deviation"
)

ax.plot(
    current_array,
    velocity_rmse,
    linestyle="--",
    label="Velocity RMSE"
)

ax.set_xlabel("Constant input current")
ax.set_ylabel("Velocity error (rad/s)")
ax.set_title("Velocity variability during tonic firing")
ax.grid(alpha=0.3)
ax.legend()

fig.savefig(
    graph_dir / "04_velocity_variability.png",
    dpi=300,
    bbox_inches="tight"
)


#graph five first spike latency
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    current_array,
    first_spike_latencies
)

ax.set_xlabel("Constant input current")
ax.set_ylabel("First spike latency (s)")
ax.set_title("Constant current and neural response latency")
ax.grid(alpha=0.3)

fig.savefig(
    graph_dir / "05_first_spike_latency.png",
    dpi=300,
    bbox_inches="tight"
)


#graph six stationary fraction
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    current_array,
    stationary_fractions * 100
)

ax.set_xlabel("Constant input current")
ax.set_ylabel("Stationary samples (%)")
ax.set_title("Fraction of zero velocity during tonic firing")
ax.grid(alpha=0.3)

fig.savefig(
    graph_dir / "06_stationary_fraction.png",
    dpi=300,
    bbox_inches="tight"
)


#graph seven representative motor velocity traces
fig, axes = plt.subplots(
    len(selected_currents),
    1,
    figsize=(12, 12),
    sharex=True
)

for ax, current in zip(axes, selected_currents):
    _, _, velocities = traces[current]

    result = next(
        r for r in representative_results
        if r["current"] == current
    )

    ax.plot(
        time[:display_steps],
        velocities[:display_steps],
        label="Decoded velocity"
    )

    ax.axhline(
        result["theoretical_velocity"],
        linestyle="--",
        label="Expected mean velocity"
    )

    ax.set_ylabel(
        f"I = {current}\nrad/s"
    )

    ax.set_ylim(-0.2, max_velocity + 0.2)
    ax.grid(alpha=0.3)

axes[0].legend()
axes[-1].set_xlabel("Time (s)")

fig.suptitle("Motor response to sustained neural activity")
fig.tight_layout()

fig.savefig(
    graph_dir / "07_motor_velocity_traces.png",
    dpi=300,
    bbox_inches="tight"
)


#print representative current measurements
print("\n" + "=" * 160)
print("REPRESENTATIVE CURRENT RESULTS")
print("=" * 160)

for result in representative_results:
    print(
        f"I: {result['current']:6.3f}"
        f" | Theory Hz: "
        f"{result['theoretical_frequency']:8.4f}"
        f" | Measured Hz: "
        f"{result['measured_frequency']:8.4f}"
        f" | ISI Hz: "
        f"{result['interval_frequency']:8.4f}"
        f" | Mean velocity: "
        f"{result['mean_velocity']:7.4f}"
        f" | Std: "
        f"{result['velocity_std']:7.4f}"
        f" | RMSE: "
        f"{result['velocity_rmse']:7.4f}"
        f" | Latency: "
        f"{result['first_spike_latency']:7.4f}"
        f" | Stationary: "
        f"{result['stationary_fraction'] * 100:6.2f}%"
    )


#print firing frequency plateaus
print("\n" + "=" * 100)
print("OBSERVED THEORETICAL FREQUENCY PLATEAUS")
print("=" * 100)

unique_rates = np.unique(theoretical_rates)

for rate in unique_rates:
    mask = theoretical_rates == rate

    matching_currents = current_array[mask]

    print(
        f"Frequency: {rate:8.4f} Hz"
        f" | Current range: "
        f"{matching_currents.min():.3f}"
        f" to {matching_currents.max():.3f}"
        f" | Configurations: {np.sum(mask)}"
        f" | Mean velocity: "
        f"{np.mean(mean_velocities[mask]):.4f}"
        f" | Mean std: "
        f"{np.mean(velocity_stds[mask]):.4f}"
    )


#print theoretical boundary measurements
print("\n" + "=" * 120)
print("FIRING BOUNDARY VALIDATION")
print("=" * 120)

for result in boundary_results:
    print(
        f"Boundary period: "
        f"{result['boundary_period']:2d}"
        f" | Current: "
        f"{result['current']:.9f}"
        f" | Offset: "
        f"{result['current_offset']:+.6f}"
        f" | Expected Hz: "
        f"{result['theoretical_frequency']:8.4f}"
        f" | ISI Hz: "
        f"{result['interval_frequency']:8.4f}"
    )


#print additional validation measurements
print("\n" + "=" * 100)
print("ADDITIONAL VALIDATION")
print("=" * 100)

maximum_frequency_error = max(
    r["frequency_error"] for r in results
)

interval_errors = [
    abs(
        r["interval_frequency"]
        - r["theoretical_frequency"]
    )
    for r in results
    if np.isfinite(r["interval_frequency"])
]

inactive_results = [
    r for r in results
    if r["current"] <= 1.0
]

unexpected_inactive_spikes = sum(
    r["total_spike_count"]
    for r in inactive_results
)

print(
    f"Maximum finite-duration frequency error: "
    f"{maximum_frequency_error:.8f} Hz"
)

print(
    f"Maximum ISI frequency error: "
    f"{max(interval_errors):.12e} Hz"
)

print(
    f"Unexpected spikes at currents <= 1: "
    f"{unexpected_inactive_spikes}"
)

print(
    f"Minimum recorded velocity: "
    f"{velocity_minimums.min():.6f} rad/s"
)

print(
    f"Maximum recorded velocity: "
    f"{velocity_maximums.max():.6f} rad/s"
)

print(
    f"Boundary configurations: "
    f"{len(boundary_results)}"
)

print(f"\nSaved: {csv_path}")
print(f"Saved: {boundary_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()