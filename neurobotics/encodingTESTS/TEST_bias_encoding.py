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
gain = 4.0

biases = [
    -1.0,
    -0.5,
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25
]

#define normalised sensor readings
sensor_values = np.linspace(0.0, 1.0, 101)

#define maximum firing rate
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

#test each bias current
for bias in biases:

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
    spike_counts = np.array(spike_counts, dtype=int)

    #store results for current bias
    results[bias] = {
        "firing_rates": firing_rates,
        "first_spike_times": first_spike_times,
        "spike_counts": spike_counts
    }

    #identify detectable sensor readings
    active_inputs = sensor_values[
        spike_counts > 0
    ]

    #identify saturated sensor readings
    saturated_inputs = sensor_values[
        spike_counts == num_steps
    ]

    #calculate spontaneous firing rate
    spontaneous_rate = firing_rates[0]

    #print summary
    print("=" * 90)
    print(f"Encoding gain: {gain}")
    print(f"Bias current: {bias}")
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
        f"Spontaneous firing rate: "
        f"{spontaneous_rate:.4f} Hz"
    )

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

for bias in biases:

    plt.plot(
        sensor_values,
        results[bias]["firing_rates"],
        label=f"Bias: {bias}"
    )

plt.axhline(
    max_firing_rate,
    linestyle="--",
    color="black",
    label="Maximum firing rate"
)

plt.xlabel("Normalised sensor reading")
plt.ylabel("Firing rate (Hz)")
plt.title("Effect of bias current on sensory firing rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot first spike latency against sensor intensity
plt.figure(figsize=(12, 6))

for bias in biases:

    plt.plot(
        sensor_values,
        results[bias]["first_spike_times"],
        label=f"Bias: {bias}"
    )

plt.xlabel("Normalised sensor reading")
plt.ylabel("First spike latency (s)")
plt.title("Effect of bias current on sensory response latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot theoretical encoding boundaries
bias_values = np.linspace(-1.0, 1.25, 500)

detection_boundaries = (
    (1.0 - bias_values) / gain
)

saturation_boundaries = (
    (3.125 - bias_values) / gain
)

plt.figure(figsize=(12, 6))

plt.plot(
    bias_values,
    detection_boundaries,
    label="Theoretical detection boundary"
)

plt.plot(
    bias_values,
    saturation_boundaries,
    label="Theoretical saturation boundary"
)

plt.axhline(
    1.0,
    linestyle="--",
    color="black",
    label="Maximum sensor reading"
)

plt.axhline(
    0.0,
    linestyle="--",
    color="grey",
    label="Minimum sensor reading"
)

plt.axvline(
    1.0,
    linestyle=":",
    color="red",
    label="Spontaneous firing boundary"
)

plt.xlabel("Bias current")
plt.ylabel("Normalised sensor reading")
plt.title("Effect of bias on detection and saturation boundaries")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot spontaneous firing rate
spontaneous_rates = [
    results[bias]["firing_rates"][0]
    for bias in biases
]

plt.figure(figsize=(12, 6))

plt.plot(
    biases,
    spontaneous_rates,
    marker="o"
)

plt.axvline(
    1.0,
    linestyle="--",
    color="red",
    label="Spontaneous firing boundary"
)

plt.xlabel("Bias current")
plt.ylabel("Spontaneous firing rate (Hz)")
plt.title("Neural activity without sensory stimulation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()