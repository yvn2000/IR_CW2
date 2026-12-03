import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

from LIF_neuron import LIFNeuron
from neurobotics.archived_files.SNN import SpikingNeuralNetwork

#experiment configuration
dt = 0.032
num_steps = 32
duration = num_steps * dt

stimulus_start = 9
stimulus_end = 11
stimulus_current = 4.0

#define feedforward weight matrix
feedforward_weights = np.array([
    [0.0, 0.0, 0.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0]
])

#define recurrent weight matrix
recurrent_weights = np.array([
    [0.0, 0.0, 4.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0]
])


#create independent network
def create_network(weights):

    neurons = [
        LIFNeuron(
            tau=0.1,
            resistance=1.0,
            threshold=1.0,
            reset_potential=0.0
        )
        for _ in range(3)
    ]

    return SpikingNeuralNetwork(
        neurons=neurons,
        weights=weights
    )


#run network experiment
def run_experiment(name, weights):

    snn = create_network(weights)

    times = [0.0]
    spike_history = [np.zeros(3, dtype=int)]
    potential_history = [np.zeros(3)]
    current_history = [0.0]

    print("=" * 110)
    print(name)
    print("Weight matrix:")
    print(weights)
    print("=" * 110)

    for step in range(1, num_steps + 1):

        current_time = step * dt

        #determine experimental phase
        if step < stimulus_start:

            phase = "Rest"
            current_a = 0.0

        elif step <= stimulus_end:

            phase = "Stimulus"
            current_a = stimulus_current

        else:

            phase = "Observation"
            current_a = 0.0

        #define external currents
        external_currents = np.array([
            current_a,
            0.0,
            0.0
        ])

        #calculate synaptic currents for inspection
        synaptic_currents = (
            snn.weights @ snn.previous_spikes
        )

        #advance network
        spikes, potentials = snn.step(
            external_currents,
            dt
        )

        #record network activity
        times.append(current_time)
        spike_history.append(spikes.copy())
        potential_history.append(potentials.copy())
        current_history.append(current_a)

        print(
            f"Step: {step:02d} | "
            f"Time: {current_time:.3f} s | "
            f"Phase: {phase:11s} | "
            f"External A: {current_a:.1f} | "
            f"Synaptic: {synaptic_currents} | "
            f"Spikes: {spikes}"
        )

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)
    potential_history = np.array(potential_history)
    current_history = np.array(current_history)

    #calculate spike counts
    total_spikes = np.sum(
        spike_history,
        axis=0
    )

    #calculate activity after stimulus removal
    observation_spikes = np.sum(
        spike_history[stimulus_end + 1:],
        axis=0
    )

    print("=" * 110)
    print(f"Total spikes: {total_spikes}")
    print(
        f"Spikes after stimulus removal: "
        f"{observation_spikes}"
    )
    print("=" * 110)

    return (
        times,
        spike_history,
        potential_history,
        current_history
    )


#run both experiments
ff_times, ff_spikes, ff_potentials, ff_currents = (
    run_experiment(
        "Feedforward SNN",
        feedforward_weights
    )
)

rec_times, rec_spikes, rec_potentials, rec_currents = (
    run_experiment(
        "Recurrent SNN",
        recurrent_weights
    )
)

#calculate stimulus boundaries
start_time = (stimulus_start - 1) * dt
end_time = stimulus_end * dt

#plot spike raster comparison
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

#plot external stimulation
axes[0].stairs(
    ff_currents[1:],
    ff_times,
    label="External current A"
)

axes[0].set_ylabel("Current")
axes[0].set_title("External stimulation")
axes[0].legend()

#plot feedforward spike raster
axes[1].eventplot([
    ff_times[ff_spikes[:, i] == 1]
    for i in range(3)
], lineoffsets=[2, 1, 0], linelengths=0.7)

axes[1].set_yticks(
    [0, 1, 2],
    ["Neuron C", "Neuron B", "Neuron A"]
)

axes[1].set_title("Feedforward SNN")

#plot recurrent spike raster
axes[2].eventplot([
    rec_times[rec_spikes[:, i] == 1]
    for i in range(3)
], lineoffsets=[2, 1, 0], linelengths=0.7)

axes[2].set_yticks(
    [0, 1, 2],
    ["Neuron C", "Neuron B", "Neuron A"]
)

axes[2].set_title("Recurrent SNN")
axes[2].set_xlabel("Time (s)")

#highlight stimulation period
for ax in axes:

    ax.axvspan(
        start_time,
        end_time,
        color="orange",
        alpha=0.2
    )

    ax.set_xlim(0, duration)
    ax.grid(axis="x", alpha=0.3)

plt.tight_layout()

#plot membrane potentials
fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 8),
    sharex=True
)

for ax, times, potentials, name in [
    (
        axes[0],
        ff_times,
        ff_potentials,
        "Feedforward SNN"
    ),
    (
        axes[1],
        rec_times,
        rec_potentials,
        "Recurrent SNN"
    )
]:

    for i, neuron_name in enumerate(["A", "B", "C"]):

        ax.plot(
            times,
            potentials[:, i],
            marker="o",
            label=f"Neuron {neuron_name}"
        )

    ax.axhline(
        y=1.0,
        color="red",
        linestyle="--",
        label="Threshold"
    )

    ax.axvspan(
        start_time,
        end_time,
        color="orange",
        alpha=0.2
    )

    ax.set_title(name)
    ax.set_ylabel("Potential before reset")
    ax.legend()
    ax.grid(alpha=0.3)

axes[1].set_xlabel("Time (s)")

plt.tight_layout()
plt.show()