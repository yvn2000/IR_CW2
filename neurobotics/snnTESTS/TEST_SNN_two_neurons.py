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

#create network neurons
neurons = [
    LIFNeuron(
        tau=0.1,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    )
    for _ in range(2)
]

#define synaptic weight matrix
weights = np.array([
    [0.0, 0.0],
    [3.0, 0.0]
])

#create spiking neural network
snn = SpikingNeuralNetwork(
    neurons=neurons,
    weights=weights
)

#define external currents
external_currents = np.array([
    1.5,
    0.0
])

#initialise experiment history
times = [0.0]
potential_history = [np.zeros(2)]
spike_history = [np.zeros(2, dtype=int)]

#print experiment configuration
print("=" * 110)
print("Two-neuron SNN validation experiment")
print(f"Timestep: {dt} seconds")
print(f"Experiment duration: {duration:.3f} seconds")
print(f"External currents: {external_currents}")
print("Weight matrix:")
print(weights)
print("=" * 110)

#run simulation
for step in range(num_steps):

    #calculate current simulation time
    current_time = (step + 1) * dt

    #calculate synaptic currents for inspection
    synaptic_currents = (
        snn.weights @ snn.previous_spikes
    )

    #advance entire network by one timestep
    spikes, potentials = snn.step(
        external_currents,
        dt
    )

    #store experiment results
    times.append(current_time)
    potential_history.append(potentials.copy())
    spike_history.append(spikes.copy())

    #print network activity
    print(
        f"Step: {step + 1:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Potential A: {potentials[0]:.4f} | "
        f"Spike A: {int(spikes[0])} | "
        f"Current B: {synaptic_currents[1]:.2f} | "
        f"Potential B: {potentials[1]:.4f} | "
        f"Spike B: {int(spikes[1])}"
    )

#convert experiment history into arrays
times = np.array(times)
potential_history = np.array(potential_history)
spike_history = np.array(spike_history)

#calculate total spikes
total_spikes = np.sum(spike_history, axis=0)

#calculate firing rates
firing_rates = total_spikes / duration

#print experiment summary
print("=" * 110)

for i, name in enumerate(["A", "B"]):

    spike_times = times[spike_history[:, i] == 1]

    first_spike = (
        f"{spike_times[0]:.3f} s"
        if len(spike_times) > 0
        else "N/A"
    )

    print(f"Neuron {name}")
    print(f"  Total spikes: {total_spikes[i]}")
    print(f"  Firing rate: {firing_rates[i]:.4f} Hz")
    print(f"  First spike: {first_spike}")

print("=" * 110)

#plot membrane potentials
plt.figure(figsize=(12, 6))

plt.plot(
    times,
    potential_history[:, 0],
    marker="o",
    label="Neuron A"
)

plt.plot(
    times,
    potential_history[:, 1],
    marker="o",
    label="Neuron B"
)

#plot firing threshold
plt.axhline(
    y=1.0,
    color="red",
    linestyle="--",
    label="Firing threshold"
)

#highlight generated spikes
for i, name in enumerate(["A", "B"]):

    spike_mask = spike_history[:, i] == 1

    plt.scatter(
        times[spike_mask],
        potential_history[spike_mask, i],
        marker="x",
        s=100,
        label=f"Neuron {name} spikes"
    )

plt.xlabel("Time (s)")
plt.ylabel("Membrane potential before reset")
plt.title("Two-neuron SNN membrane potential dynamics")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

#plot spike raster
plt.figure(figsize=(12, 3))

plt.eventplot([
    times[spike_history[:, 0] == 1],
    times[spike_history[:, 1] == 1]
], lineoffsets=[1, 0], linelengths=0.7)

plt.yticks([0, 1], ["Neuron B", "Neuron A"])
plt.xlabel("Time (s)")
plt.title("Two-neuron SNN spike raster")
plt.xlim(0, duration)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.show()