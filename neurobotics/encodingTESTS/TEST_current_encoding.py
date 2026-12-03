import sys
sys.path.insert(0, "../")

import os

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..")
)

from LIF_neuron import LIFNeuron


#define simulation parameters
dt = 0.032
num_steps = 320
duration = num_steps * dt

#define encoding parameters
gains = [1, 2, 3, 4, 5, 6, 8]
bias = 0.0

#define normalised sensor readings
sensor_values = np.linspace(0.0, 1.0, 101)

#define maximum possible firing rate
max_firing_rate = 1.0 / dt

#create sensory neuron
neuron = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#store experimental results
results = {}

#test each encoding gain
for gain in gains:

    firing_rates = []
    first_spike_times = []
    spike_counts = []

    #test each normalised sensor reading
    for sensor_value in sensor_values:

        #reset neuron before each trial
        neuron.reset()

        #convert sensor reading into current
        current = gain * sensor_value + bias

        total_spikes = 0
        first_spike_time = np.nan

        #simulate neural response
        for step in range(num_steps):

            spike, potential = neuron.step(
                current,
                dt
            )

            total_spikes += spike

            #record first spike latency
            if spike == 1 and np.isnan(first_spike_time):

                first_spike_time = (step + 1) * dt

        #calculate firing rate
        firing_rate = total_spikes / duration

        #store trial results
        firing_rates.append(firing_rate)
        first_spike_times.append(first_spike_time)
        spike_counts.append(total_spikes)

    #convert results into numpy arrays
    firing_rates = np.array(firing_rates)
    first_spike_times = np.array(first_spike_times)
    spike_counts = np.array(spike_counts)

    #store results for current gain
    results[gain] = {
        "firing_rates": firing_rates,
        "first_spike_times": first_spike_times,
        "spike_counts": spike_counts
    }

    #identify sensor readings that produce spikes
    active_inputs = sensor_values[
        spike_counts > 0
    ]

    #identify sensor readings that cause saturation
    saturated_inputs = sensor_values[
        spike_counts == num_steps
    ]

    #print summary
    print("=" * 90)
    print(f"Encoding gain: {gain}")
    print("=" * 90)

    if len(active_inputs) > 0:

        print(
            f"Minimum detectable sensor input: "
            f"{active_inputs[0]:.2f}"
        )

    else:

        print("Minimum detectable sensor input: None")

    if len(saturated_inputs) > 0:

        print(
            f"Saturation begins at sensor input: "
            f"{saturated_inputs[0]:.2f}"
        )

    else:

        print("Saturation begins at sensor input: None")

    print(
        f"Maximum observed firing rate: "
        f"{np.max(firing_rates):.4f} Hz"
    )

    print(
        f"Distinct observed firing rates: "
        f"{len(np.unique(firing_rates))}"
    )

    print("-" * 90)

    #print representative sensor readings
    for index in [0, 10, 25, 50, 75, 100]:

        print(
            f"Sensor: {sensor_values[index]:.2f} | "
            f"Current: "
            f"{gain * sensor_values[index] + bias:.2f} | "
            f"Spikes: {spike_counts[index]:3d} | "
            f"Rate: {firing_rates[index]:7.4f} Hz | "
            f"First spike: "
            f"{first_spike_times[index]:.4f} s"
        )

print("=" * 90)


#plot firing rate against sensor intensity
plt.figure(figsize=(12, 6))

for gain in gains:

    plt.plot(
        sensor_values,
        results[gain]["firing_rates"],
        label=f"Gain: {gain}"
    )

plt.axhline(
    max_firing_rate,
    linestyle="--",
    color="black",
    label="Maximum firing rate"
)

plt.xlabel("Normalised sensor reading")
plt.ylabel("Firing rate (Hz)")
plt.title("Effect of encoding gain on sensory firing rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot first spike latency against sensor intensity
plt.figure(figsize=(12, 6))

for gain in gains:

    plt.plot(
        sensor_values,
        results[gain]["first_spike_times"],
        label=f"Gain: {gain}"
    )

plt.xlabel("Normalised sensor reading")
plt.ylabel("First spike latency (s)")
plt.title("Effect of encoding gain on sensory response latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot theoretical encoding boundaries
gain_values = np.linspace(1.0, 8.0, 500)

detection_boundaries = 1.0 / gain_values

saturation_boundaries = (
    1.0 / (0.32 * gain_values)
)

plt.figure(figsize=(12, 6))

plt.plot(
    gain_values,
    detection_boundaries,
    label="Theoretical detection boundary"
)

plt.plot(
    gain_values,
    saturation_boundaries,
    label="Theoretical saturation boundary"
)

plt.axhline(
    1.0,
    linestyle="--",
    color="black",
    label="Maximum sensor reading"
)

plt.xlabel("Encoding gain")
plt.ylabel("Normalised sensor reading")
plt.title("Detection and saturation boundaries")
plt.ylim(0, 1.1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()