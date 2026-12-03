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
stimulus_durations = [1, 2, 3]
weight = 4.0

#define alternative memory architectures
architectures = {
    "Self-recurrent": np.array([
        [weight]
    ]),

    "Two-neuron loop": np.array([
        [0.0, weight],
        [weight, 0.0]
    ]),

    "Three-neuron ring": np.array([
        [0.0, 0.0, weight],
        [weight, 0.0, 0.0],
        [0.0, weight, 0.0]
    ]),

    "Fully connected": np.array([
        [0.0, weight, weight],
        [weight, 0.0, weight],
        [weight, weight, 0.0]
    ])
}


#create network from supplied weight matrix
def create_network(weights):

    num_neurons = weights.shape[0]

    neurons = [
        LIFNeuron(
            tau=0.1,
            resistance=1.0,
            threshold=1.0,
            reset_potential=0.0
        )
        for _ in range(num_neurons)
    ]

    return SpikingNeuralNetwork(
        neurons=neurons,
        weights=weights.copy()
    )


#run individual memory experiment
def run_experiment(name, weights, stimulus_steps):

    snn = create_network(weights)

    num_neurons = weights.shape[0]

    times = [0.0]
    spike_history = [
        np.zeros(num_neurons, dtype=int)
    ]

    for step in range(1, num_steps + 1):

        #initialise external currents
        external_currents = np.zeros(num_neurons)

        #stimulate only the first neuron
        if step <= stimulus_steps:
            external_currents[0] = stimulus_current

        #advance network
        spikes, potentials = snn.step(
            external_currents,
            dt
        )

        #record neural activity
        times.append(step * dt)
        spike_history.append(spikes.copy())

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)

    #extract post-stimulus spikes
    observation_spikes = (
        spike_history[stimulus_steps + 1:]
    )

    observation_duration = (
        num_steps - stimulus_steps
    ) * dt

    #calculate total spikes per neuron
    total_spikes = np.sum(
        spike_history,
        axis=0
    )

    #calculate post-stimulus firing rates
    firing_rates = np.sum(
        observation_spikes,
        axis=0
    ) / observation_duration

    #calculate total network firing rate
    network_firing_rate = np.sum(firing_rates)

    #calculate active neurons per timestep
    active_neurons = np.sum(
        spike_history,
        axis=1
    )

    observation_activity = (
        active_neurons[stimulus_steps + 1:]
    )

    #calculate memory activity measurements
    active_ratio = np.mean(
        observation_activity > 0
    )

    mean_active_neurons = np.mean(
        observation_activity
    )

    memory_retained = bool(
        active_neurons[-1] > 0
    )

    #count existing synaptic connections
    num_connections = np.count_nonzero(weights)

    return {
        "name": name,
        "stimulus_steps": stimulus_steps,
        "num_neurons": num_neurons,
        "num_connections": num_connections,
        "times": times,
        "spikes": spike_history,
        "active_neurons": active_neurons,
        "total_spikes": total_spikes,
        "firing_rates": firing_rates,
        "network_firing_rate": network_firing_rate,
        "mean_active_neurons": mean_active_neurons,
        "active_ratio": active_ratio,
        "memory_retained": memory_retained
    }


#run all architecture experiments
results = []

for name, weights in architectures.items():

    for stimulus_steps in stimulus_durations:

        result = run_experiment(
            name,
            weights,
            stimulus_steps
        )

        results.append(result)


#print experiment results
for result in results:

    print("=" * 100)

    print(f"Architecture: {result['name']}")

    print(
        f"Stimulus duration: "
        f"{result['stimulus_steps']} steps"
    )

    print(
        f"Number of neurons: "
        f"{result['num_neurons']}"
    )

    print(
        f"Number of connections: "
        f"{result['num_connections']}"
    )

    print(
        f"Total spikes: "
        f"{result['total_spikes']}"
    )

    print(
        f"Post-stimulus firing rates: "
        f"{np.round(result['firing_rates'], 4)} Hz"
    )

    print(
        f"Network firing rate: "
        f"{result['network_firing_rate']:.4f} Hz"
    )

    print(
        f"Mean active neurons: "
        f"{result['mean_active_neurons']:.4f}"
    )

    print(
        f"Active observation timesteps: "
        f"{result['active_ratio'] * 100:.2f}%"
    )

    print(
        f"Memory retained: "
        f"{result['memory_retained']}"
    )

print("=" * 100)


#plot initial spike activity for each architecture
fig, axes = plt.subplots(
    len(architectures),
    len(stimulus_durations),
    figsize=(15, 10),
    sharex=True
)

for row, name in enumerate(architectures):

    for col, stimulus_steps in enumerate(
        stimulus_durations
    ):

        ax = axes[row, col]

        result = next(
            r for r in results
            if r["name"] == name
            and r["stimulus_steps"] == stimulus_steps
        )

        num_neurons = result["num_neurons"]

        spike_times = [
            result["times"][
                result["spikes"][:, i] == 1
            ]
            for i in range(num_neurons)
        ]

        ax.eventplot(
            spike_times,
            lineoffsets=np.arange(num_neurons),
            linelengths=0.7
        )

        ax.axvspan(
            0,
            stimulus_steps * dt,
            color="orange",
            alpha=0.2
        )

        ax.set_yticks(np.arange(num_neurons))

        ax.set_yticklabels([
            f"Neuron {chr(65 + i)}"
            for i in range(num_neurons)
        ])

        ax.invert_yaxis()
        ax.set_xlim(0, 24 * dt)
        ax.grid(alpha=0.3)

        if row == 0:

            ax.set_title(
                f"Stimulus: {stimulus_steps} steps"
            )

        if col == 0:
            ax.set_ylabel(name)

        if row == len(architectures) - 1:
            ax.set_xlabel("Time (s)")

fig.suptitle(
    "Spike activity across recurrent memory architectures"
)

plt.tight_layout()


#plot total network firing rates
plt.figure(figsize=(12, 6))

positions = np.arange(len(architectures))
bar_width = 0.25

for i, stimulus_steps in enumerate(
    stimulus_durations
):

    rates = [
        next(
            r["network_firing_rate"]
            for r in results
            if r["name"] == name
            and r["stimulus_steps"] == stimulus_steps
        )
        for name in architectures
    ]

    plt.bar(
        positions + (i - 1) * bar_width,
        rates,
        width=bar_width,
        label=f"{stimulus_steps} stimulus steps"
    )

plt.xticks(
    positions,
    list(architectures.keys())
)

plt.ylabel("Post-stimulus network firing rate (Hz)")
plt.title("Neural activity across memory architectures")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()


#plot persistent neural activity
fig, axes = plt.subplots(
    len(architectures),
    1,
    figsize=(12, 10),
    sharex=True
)

for ax, name in zip(axes, architectures):

    for stimulus_steps in stimulus_durations:

        result = next(
            r for r in results
            if r["name"] == name
            and r["stimulus_steps"] == stimulus_steps
        )

        ax.step(
            result["times"],
            result["active_neurons"],
            where="post",
            label=f"{stimulus_steps} stimulus steps"
        )

    ax.set_title(name)
    ax.set_ylabel("Firing neurons")
    ax.set_yticks(
        np.arange(
            architectures[name].shape[0] + 1
        )
    )

    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Persistent activity across memory architectures"
)

plt.tight_layout()
plt.show()