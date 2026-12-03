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
num_steps = 128

times = np.arange(1, num_steps + 1) * dt

#define encoding parameters
gain = 4.0

biases = [
    -0.5,
    0.0,
    0.5,
    0.75,
    1.25
]

#define sudden obstacle scenario
sudden = np.zeros(num_steps)
sudden[32:96] = 0.5

#define gradual obstacle scenario
gradual = np.zeros(num_steps)
gradual[32:64] = np.linspace(0.0, 1.0, 32)
gradual[64:96] = np.linspace(1.0, 0.0, 32)

#define brief stimulus scenario
brief = np.zeros(num_steps)
brief[32:34] = 0.5

#store experimental scenarios
scenarios = {
    "Sudden obstacle": sudden,
    "Gradual obstacle": gradual,
    "Brief stimulus": brief
}

#define stimulus phase boundaries
stimulus_ranges = {
    "Sudden obstacle": (32, 96),
    "Gradual obstacle": (32, 96),
    "Brief stimulus": (32, 34)
}

#create sensory neuron
neuron = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#store experimental results
results = {}

#test each sensory scenario
for scenario_name, sensor_values in scenarios.items():

    results[scenario_name] = {}

    stimulus_start, stimulus_end = (
        stimulus_ranges[scenario_name]
    )

    print("=" * 90)
    print(f"Scenario: {scenario_name}")
    print("=" * 90)

    #test each bias current
    for bias in biases:

        #reset neuron before each complete trial
        neuron.reset()

        #initialise recording arrays
        currents = np.zeros(num_steps)
        potentials = np.zeros(num_steps)
        spikes = np.zeros(num_steps, dtype=int)

        #simulate continuously changing sensory input
        for step in range(num_steps):

            sensor_value = sensor_values[step]

            #encode current sensory reading
            current = gain * sensor_value + bias

            #update neuron without resetting
            spike, potential = neuron.step(
                current,
                dt
            )

            #record neural activity
            currents[step] = current
            potentials[step] = potential
            spikes[step] = spike

        #extract spikes from each phase
        pre_spikes = spikes[:stimulus_start]

        stimulus_spikes = spikes[
            stimulus_start:stimulus_end
        ]

        post_spikes = spikes[stimulus_end:]

        #calculate baseline firing rate
        baseline_rate = (
            np.sum(pre_spikes)
            / (len(pre_spikes) * dt)
        )

        #calculate firing rate during stimulus
        stimulus_rate = (
            np.sum(stimulus_spikes)
            / (len(stimulus_spikes) * dt)
        )

        #calculate firing rate after stimulus
        post_rate = (
            np.sum(post_spikes)
            / (len(post_spikes) * dt)
        )

        #identify first spike during stimulus
        active_indices = np.flatnonzero(
            stimulus_spikes
        )

        if len(active_indices) > 0:

            first_spike_latency = (
                (active_indices[0] + 1) * dt
            )

            first_spike_sensor = sensor_values[
                stimulus_start + active_indices[0]
            ]

        else:

            first_spike_latency = np.nan
            first_spike_sensor = np.nan

        #store results
        results[scenario_name][bias] = {
            "currents": currents,
            "potentials": potentials,
            "spikes": spikes,
            "baseline_rate": baseline_rate,
            "stimulus_rate": stimulus_rate,
            "post_rate": post_rate,
            "first_spike_latency": first_spike_latency,
            "first_spike_sensor": first_spike_sensor
        }

        #print experimental measurements
        print(f"Bias: {bias:.2f}")

        print(
            f"Potential before stimulus: "
            f"{potentials[stimulus_start - 1]:.6f}"
        )

        print(
            f"Spikes before stimulus: "
            f"{np.sum(pre_spikes)}"
        )

        print(
            f"Spikes during stimulus: "
            f"{np.sum(stimulus_spikes)}"
        )

        print(
            f"Spikes after stimulus: "
            f"{np.sum(post_spikes)}"
        )

        print(
            f"Baseline firing rate: "
            f"{baseline_rate:.4f} Hz"
        )

        print(
            f"Stimulus firing rate: "
            f"{stimulus_rate:.4f} Hz"
        )

        print(
            f"Post-stimulus firing rate: "
            f"{post_rate:.4f} Hz"
        )

        print(
            f"First spike latency: "
            f"{first_spike_latency:.4f} s"
        )

        print(
            f"Sensor reading at first spike: "
            f"{first_spike_sensor:.4f}"
        )

        print("-" * 90)


#plot results for each sensory scenario
for scenario_name, sensor_values in scenarios.items():

    stimulus_start, stimulus_end = (
        stimulus_ranges[scenario_name]
    )

    start_time = stimulus_start * dt
    end_time = stimulus_end * dt

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 10),
        sharex=True
    )

    #plot normalised sensory input
    axes[0].step(
        times,
        sensor_values,
        where="pre",
        color="black"
    )

    axes[0].set_ylabel("Sensor")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("Normalised sensory input")

    #plot encoded currents and neural activity
    for index, bias in enumerate(biases):

        data = results[scenario_name][bias]

        axes[1].step(
            times,
            data["currents"],
            where="pre",
            label=f"Bias: {bias}"
        )

        axes[2].plot(
            times,
            data["potentials"],
            label=f"Bias: {bias}"
        )

        #identify spike times
        spike_times = times[
            data["spikes"] == 1
        ]

        #plot spike raster
        axes[3].eventplot(
            spike_times,
            lineoffsets=index,
            linelengths=0.75,
            colors=f"C{index}"
        )

    #plot encoded current
    axes[1].set_ylabel("Current")
    axes[1].set_title("Encoded sensory current")
    axes[1].legend(loc="upper right")

    #plot membrane threshold
    axes[2].axhline(
        1.0,
        linestyle="--",
        color="black",
        label="Threshold"
    )

    axes[2].set_ylabel("Potential")
    axes[2].set_title("Membrane potential")
    axes[2].legend(loc="upper right")

    #configure spike raster
    axes[3].set_yticks(
        np.arange(len(biases))
    )

    axes[3].set_yticklabels([
        f"Bias: {bias}"
        for bias in biases
    ])

    axes[3].set_ylim(
        -0.5,
        len(biases) - 0.5
    )

    axes[3].set_title("Sensory spike activity")
    axes[3].set_xlabel("Time (s)")

    #highlight stimulus period
    for ax in axes:

        ax.axvspan(
            start_time,
            end_time,
            color="grey",
            alpha=0.12
        )

        ax.grid(alpha=0.3)
        ax.set_xlim(0, num_steps * dt)

    fig.suptitle(
        f"Dynamic sensory encoding: {scenario_name}"
    )

    plt.tight_layout()


#plot first spike latency comparison
plt.figure(figsize=(12, 6))

for scenario_name in scenarios:

    latencies = [
        results[scenario_name][bias][
            "first_spike_latency"
        ]
        for bias in biases
    ]

    plt.plot(
        biases,
        latencies,
        marker="o",
        label=scenario_name
    )

plt.xlabel("Bias current")
plt.ylabel("First spike latency (s)")
plt.title("Dynamic sensory response latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()