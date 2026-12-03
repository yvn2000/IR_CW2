import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

from LIF_neuron import LIFNeuron
from neurobotics.archived_files.SNN import SpikingNeuralNetwork

#experiment configuration
dt = 0.032
num_steps = 26
duration = num_steps * dt

#create network neurons
neurons = [
    LIFNeuron(
        tau=0.1,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    )
    for _ in range(3)
]

#define recurrent weight matrix
weights = np.array([
    [0.0, 0.0, 4.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0]
])

#create spiking neural network
snn = SpikingNeuralNetwork(
    neurons=neurons,
    weights=weights
)

#store original weights
original_weights = snn.weights.copy()

#initialise experiment history
times = [0.0]
spike_history = [np.zeros(3, dtype=int)]
potential_history = [np.zeros(3)]
current_history = [0.0]

#print experiment heading
print("=" * 110)
print("SNN state reset validation")
print("=" * 110)

#run experiment
for step in range(1, num_steps + 1):

    current_time = step * dt

    #perform incomplete reset
    if step == 9:

        print("-" * 110)
        print("Performing incomplete reset")

        for neuron in neurons:
            neuron.reset()

        print(
            f"Previous spikes after reset: "
            f"{snn.previous_spikes}"
        )
        print("-" * 110)

    #perform complete network reset
    if step == 14:

        print("-" * 110)
        print("Performing complete SNN reset")

        snn.reset()

        print(
            f"Previous spikes after reset: "
            f"{snn.previous_spikes}"
        )
        print("-" * 110)

    #determine experimental phase
    if step <= 3:

        phase = "Activation"
        current_a = 4.0

    elif step <= 8:

        phase = "Observation"
        current_a = 0.0

    elif step <= 13:

        phase = "Incomplete reset"
        current_a = 0.0

    elif step <= 18:

        phase = "Complete reset"
        current_a = 0.0

    else:

        phase = "Reactivation"

        #apply stimulus for three timesteps
        current_a = 4.0 if step <= 21 else 0.0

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

    #print experimental results
    print(
        f"Step: {step:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Phase: {phase:16s} | "
        f"External A: {current_a:.1f} | "
        f"Synaptic: {synaptic_currents} | "
        f"Spikes: {spikes}"
    )

#convert histories into arrays
times = np.array(times)
spike_history = np.array(spike_history)
potential_history = np.array(potential_history)
current_history = np.array(current_history)

#define experimental phase boundaries
phases = [
    ("Activation", 1, 3),
    ("Observation", 4, 8),
    ("Incomplete reset", 9, 13),
    ("Complete reset", 14, 18),
    ("Reactivation", 19, 26)
]

#print spike counts for each phase
print("=" * 110)

for name, start, end in phases:

    phase_spikes = np.sum(
        spike_history[start:end + 1],
        axis=0
    )

    print(
        f"{name:20s} | "
        f"Spikes: {phase_spikes} | "
        f"Total: {np.sum(phase_spikes)}"
    )

#verify network weights remain unchanged
weights_unchanged = np.array_equal(
    original_weights,
    snn.weights
)

print(f"Weights unchanged: {weights_unchanged}")
print("=" * 110)

#plot experimental results
fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 9),
    sharex=True
)

#plot external stimulation
axes[0].stairs(
    current_history[1:],
    times,
    label="External current A"
)

axes[0].set_ylabel("Current")
axes[0].set_title("External stimulation")
axes[0].legend()

#plot membrane potentials
for i, name in enumerate(["A", "B", "C"]):

    axes[1].plot(
        times,
        potential_history[:, i],
        marker="o",
        label=f"Neuron {name}"
    )

axes[1].axhline(
    y=1.0,
    color="red",
    linestyle="--",
    label="Threshold"
)

axes[1].set_ylabel("Potential before reset")
axes[1].set_title("Membrane potential dynamics")
axes[1].legend()

#plot spike raster
axes[2].eventplot([
    times[spike_history[:, i] == 1]
    for i in range(3)
], lineoffsets=[2, 1, 0], linelengths=0.7)

axes[2].set_yticks(
    [0, 1, 2],
    ["Neuron C", "Neuron B", "Neuron A"]
)

axes[2].set_title("Network spike activity")
axes[2].set_xlabel("Time (s)")

#define phase colours
phase_colours = [
    "blue",
    "green",
    "orange",
    "red",
    "purple"
]

#highlight experimental phases
for ax in axes:

    for (name, start, end), colour in zip(
        phases,
        phase_colours
    ):

        ax.axvspan(
            (start - 1) * dt,
            end * dt,
            color=colour,
            alpha=0.08
        )

    #mark reset events
    ax.axvline(
        x=8 * dt,
        color="orange",
        linestyle="--"
    )

    ax.axvline(
        x=13 * dt,
        color="red",
        linestyle="--"
    )

    ax.set_xlim(0, duration)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()