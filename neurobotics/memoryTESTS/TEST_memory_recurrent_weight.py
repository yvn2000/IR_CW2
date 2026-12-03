import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

from LIF_neuron import LIFNeuron
from neurobotics.archived_files.SNN import SpikingNeuralNetwork

#experiment configuration
dt = 0.032
num_steps = 320
duration = num_steps * dt

stimulus_current = 4.0
stimulus_steps = 1

recurrent_weights = [
    0.0, 1.0, 2.0, 2.5,
    3.0, 3.1, 3.12, 3.124,
    3.125, 3.126, 3.13,
    3.15, 3.25, 3.5, 4.0, 5.0
]


#create network with specified recurrent weight
def create_network(weight):

    neurons = [
        LIFNeuron(
            tau=0.1,
            resistance=1.0,
            threshold=1.0,
            reset_potential=0.0
        )
        for _ in range(3)
    ]

    weights = np.array([
        [0.0, 0.0, weight],
        [weight, 0.0, 0.0],
        [0.0, weight, 0.0]
    ])

    return SpikingNeuralNetwork(
        neurons=neurons,
        weights=weights
    )


#run recurrent weight experiment
def run_experiment(weight):

    snn = create_network(weight)

    times = [0.0]
    spike_history = [np.zeros(3, dtype=int)]
    potential_history = [np.zeros(3)]

    for step in range(1, num_steps + 1):

        current_time = step * dt

        #stimulate neuron a for one timestep
        current_a = (
            stimulus_current
            if step <= stimulus_steps
            else 0.0
        )

        external_currents = np.array([
            current_a,
            0.0,
            0.0
        ])

        #advance network
        spikes, potentials = snn.step(
            external_currents,
            dt
        )

        #record neural activity
        times.append(current_time)
        spike_history.append(spikes.copy())
        potential_history.append(potentials.copy())

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)
    potential_history = np.array(potential_history)

    #calculate total spikes
    total_spikes = np.sum(
        spike_history,
        axis=0
    )

    #calculate active neurons per timestep
    active_neurons = np.sum(
        spike_history,
        axis=1
    )

    #extract post-stimulus activity
    observation_activity = (
        active_neurons[stimulus_steps + 1:]
    )

    #calculate active observation ratio
    retention_ratio = np.mean(
        observation_activity > 0
    )

    #identify final active timestep
    active_indices = np.flatnonzero(
        active_neurons > 0
    )

    last_active_step = (
        active_indices[-1]
        if len(active_indices) > 0
        else 0
    )

    #calculate observed retention duration
    retention_duration = max(
        0,
        (last_active_step - stimulus_steps) * dt
    )

    #check final network activity
    memory_retained = bool(
        active_neurons[-1] > 0
    )

    return {
        "weight": weight,
        "times": times,
        "spikes": spike_history,
        "potentials": potential_history,
        "total_spikes": total_spikes,
        "retention_ratio": retention_ratio,
        "retention_duration": retention_duration,
        "memory_retained": memory_retained
    }


#run all weight experiments
results = [
    run_experiment(weight)
    for weight in recurrent_weights
]

#print experiment results
print("=" * 120)
print("Recurrent weight and memory retention")
print("=" * 120)

for result in results:

    print(
        f"Weight: {result['weight']:6.3f} | "
        f"Spikes: {str(result['total_spikes']):16s} | "
        f"Retention: {result['retention_duration']:6.3f} s | "
        f"Active steps: {result['retention_ratio'] * 100:6.2f}% | "
        f"Memory retained: {result['memory_retained']}"
    )

print("=" * 120)

#identify successful recurrent weights
successful_weights = [
    result["weight"]
    for result in results
    if result["memory_retained"]
]

if successful_weights:

    print(
        f"Minimum successful tested weight: "
        f"{min(successful_weights):.3f}"
    )

else:

    print("No successful recurrent weights")

print("=" * 120)

#extract results for plotting
weights = np.array([
    result["weight"]
    for result in results
])

retention_durations = np.array([
    result["retention_duration"]
    for result in results
])

total_network_spikes = np.array([
    np.sum(result["total_spikes"])
    for result in results
])

#plot memory retention duration
plt.figure(figsize=(11, 5))

plt.plot(
    weights,
    retention_durations,
    marker="o"
)

plt.axvline(
    x=3.125,
    color="red",
    linestyle="--",
    label="Theoretical minimum"
)

plt.axhline(
    y=(num_steps - stimulus_steps) * dt,
    color="green",
    linestyle="--",
    label="Maximum observable retention"
)

plt.xlabel("Recurrent synaptic weight")
plt.ylabel("Observed retention duration (s)")
plt.title("Effect of recurrent weight on memory retention")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

#plot total network spikes
plt.figure(figsize=(11, 5))

plt.plot(
    weights,
    total_network_spikes,
    marker="o"
)

plt.axvline(
    x=3.125,
    color="red",
    linestyle="--",
    label="Theoretical minimum"
)

plt.xlabel("Recurrent synaptic weight")
plt.ylabel("Total network spikes")
plt.title("Effect of recurrent weight on neural activity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

#select weights near theoretical boundary
selected_weights = [
    3.0,
    3.124,
    3.125,
    4.0
]

selected_results = [
    result
    for result in results
    if result["weight"] in selected_weights
]

#plot membrane potential comparison
fig, axes = plt.subplots(
    len(selected_results),
    1,
    figsize=(12, 10),
    sharex=True
)

for ax, result in zip(axes, selected_results):

    for i, name in enumerate(["A", "B", "C"]):

        ax.plot(
            result["times"],
            result["potentials"][:, i],
            marker="o",
            markersize=3,
            label=f"Neuron {name}"
        )

    ax.axhline(
        y=1.0,
        color="red",
        linestyle="--",
        label="Threshold"
    )

    ax.set_title(
        f"Recurrent weight: {result['weight']}"
    )

    ax.set_ylabel("Potential")
    ax.set_xlim(0, 15 * dt)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Membrane dynamics near the memory retention boundary"
)

plt.tight_layout()
plt.show()