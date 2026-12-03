import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt


class DeterministicRateEncoder:

    def __init__(self, max_frequency, dt):

        #validate parameters
        if dt <= 0:
            raise ValueError("dt must be positive")

        if not 0 <= max_frequency <= 1 / dt:
            raise ValueError(
                "maximum frequency must be between zero and 1/dt"
            )

        self.max_frequency = max_frequency
        self.dt = dt
        self.phase = 0.0

    def step(self, sensor_value):

        #ensure sensory input remains within valid range
        sensor_value = np.clip(sensor_value, 0.0, 1.0)

        #convert sensory input into desired firing frequency
        frequency = sensor_value * self.max_frequency

        #accumulate phase
        self.phase += frequency * self.dt

        #record phase before spike generation
        phase_before_reset = self.phase

        #generate spike when phase reaches threshold
        if self.phase >= 1.0 - 1e-12:
            spike = 1
            self.phase = max(0.0, self.phase - 1.0)
        else:
            spike = 0

        return spike, phase_before_reset

    def reset(self):

        #reset encoder state
        self.phase = 0.0


#define experimental parameters
dt = 0.032
num_steps = 320
duration = num_steps * dt

max_frequencies = [5, 10, 15, 20, 25, 31.25]
sensor_values = np.linspace(0.0, 1.0, 21)

time = np.arange(1, num_steps + 1) * dt

#store experimental results
results = {}

print("=" * 100)
print("Static deterministic rate encoding")
print(f"Simulation timestep: {dt:.3f} s")
print(f"Trial duration: {duration:.3f} s")
print("=" * 100)

#test each maximum frequency
for max_frequency in max_frequencies:

    encoder = DeterministicRateEncoder(
        max_frequency=max_frequency,
        dt=dt
    )

    results[max_frequency] = []

    print("=" * 100)
    print(f"Maximum frequency: {max_frequency:.2f} Hz")
    print("=" * 100)

    #test each constant sensory input
    for sensor_value in sensor_values:

        #reset before independent trial
        encoder.reset()

        spikes = []
        phases = []

        #simulate constant sensory input
        for _ in range(num_steps):

            spike, phase = encoder.step(sensor_value)

            spikes.append(spike)
            phases.append(phase)

        spikes = np.array(spikes)
        phases = np.array(phases)

        #calculate theoretical and measured frequencies
        target_frequency = sensor_value * max_frequency
        spike_count = int(np.sum(spikes))
        measured_frequency = spike_count / duration

        #calculate frequency error
        absolute_error = abs(
            target_frequency - measured_frequency
        )

        #calculate first spike latency
        spike_times = time[spikes == 1]

        first_spike_latency = (
            spike_times[0]
            if len(spike_times) > 0
            else np.nan
        )

        #calculate inter-spike intervals
        intervals = np.diff(spike_times)

        mean_interval = (
            np.mean(intervals)
            if len(intervals) > 0
            else np.nan
        )

        interval_std = (
            np.std(intervals)
            if len(intervals) > 0
            else np.nan
        )

        #store trial results
        results[max_frequency].append({
            "sensor": sensor_value,
            "target_frequency": target_frequency,
            "measured_frequency": measured_frequency,
            "spike_count": spike_count,
            "absolute_error": absolute_error,
            "first_spike_latency": first_spike_latency,
            "mean_interval": mean_interval,
            "interval_std": interval_std,
            "spikes": spikes,
            "phases": phases
        })

        print(
            f"Sensor: {sensor_value:.2f} | "
            f"Target: {target_frequency:7.4f} Hz | "
            f"Measured: {measured_frequency:7.4f} Hz | "
            f"Spikes: {spike_count:3d} | "
            f"Error: {absolute_error:.4f} Hz | "
            f"Latency: {first_spike_latency:.4f} s | "
            f"Interval std: {interval_std:.4f} s"
        )


#figure 1: target and measured firing frequencies
plt.figure(figsize=(12, 7))

for max_frequency in max_frequencies:

    trials = results[max_frequency]

    targets = [
        trial["target_frequency"]
        for trial in trials
    ]

    measured = [
        trial["measured_frequency"]
        for trial in trials
    ]

    line, = plt.plot(
        sensor_values,
        measured,
        marker="o",
        label=f"Max frequency: {max_frequency} Hz"
    )

    plt.plot(
        sensor_values,
        targets,
        linestyle="--",
        color=line.get_color(),
        alpha=0.6
    )

plt.xlabel("Normalised sensory input")
plt.ylabel("Firing frequency (Hz)")
plt.title("Deterministic sensory encoding response")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 2: absolute frequency error
plt.figure(figsize=(12, 7))

for max_frequency in max_frequencies:

    errors = [
        trial["absolute_error"]
        for trial in results[max_frequency]
    ]

    plt.plot(
        sensor_values,
        errors,
        marker="o",
        label=f"Max frequency: {max_frequency} Hz"
    )

plt.axhline(
    1 / duration,
    color="black",
    linestyle="--",
    label="Finite-duration error bound"
)

plt.xlabel("Normalised sensory input")
plt.ylabel("Absolute frequency error (Hz)")
plt.title("Deterministic encoding frequency accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 3: first spike latency
plt.figure(figsize=(12, 7))

for max_frequency in max_frequencies:

    latencies = [
        trial["first_spike_latency"]
        for trial in results[max_frequency]
    ]

    plt.plot(
        sensor_values,
        latencies,
        marker="o",
        label=f"Max frequency: {max_frequency} Hz"
    )

plt.xlabel("Normalised sensory input")
plt.ylabel("First spike latency (s)")
plt.title("Deterministic encoding response latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 4: phase accumulation and spike trains
selected_frequency = 20
selected_sensors = [0.0, 0.25, 0.5, 0.75, 1.0]

fig, axes = plt.subplots(
    len(selected_sensors),
    2,
    figsize=(15, 10),
    sharex=True
)

for row, sensor_value in enumerate(selected_sensors):

    trial = min(
        results[selected_frequency],
        key=lambda item: abs(
            item["sensor"] - sensor_value
        )
    )

    #plot phase accumulation
    axes[row, 0].plot(
        time,
        trial["phases"]
    )

    axes[row, 0].axhline(
        1.0,
        color="black",
        linestyle="--"
    )

    axes[row, 0].set_ylabel(
        f"Sensor: {sensor_value:.2f}"
    )

    axes[row, 0].set_ylim(-0.05, 2.05)
    axes[row, 0].grid(alpha=0.3)

    #plot spike train
    spike_times = time[trial["spikes"] == 1]

    axes[row, 1].eventplot(
        spike_times,
        lineoffsets=0.5,
        linelengths=0.8
    )

    axes[row, 1].set_ylim(0, 1)
    axes[row, 1].set_yticks([])
    axes[row, 1].grid(alpha=0.3)

axes[0, 0].set_title("Phase before spike reset")
axes[0, 1].set_title("Generated spike train")

axes[-1, 0].set_xlabel("Time (s)")
axes[-1, 1].set_xlabel("Time (s)")

axes[-1, 0].set_xlim(0, 2.048)

fig.suptitle(
    "Deterministic rate encoding at maximum frequency 20 Hz"
)

plt.tight_layout()


#figure 5: inter-spike interval variability
plt.figure(figsize=(12, 7))

for max_frequency in max_frequencies:

    interval_stds = [
        trial["interval_std"]
        for trial in results[max_frequency]
    ]

    plt.plot(
        sensor_values,
        interval_stds,
        marker="o",
        label=f"Max frequency: {max_frequency} Hz"
    )

plt.xlabel("Normalised sensory input")
plt.ylabel("Inter-spike interval standard deviation (s)")
plt.title("Spike timing variability due to discrete timesteps")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()