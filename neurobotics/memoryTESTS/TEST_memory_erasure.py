import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

from LIF_neuron import LIFNeuron
from neurobotics.archived_files.SNN import SpikingNeuralNetwork

#experiment configuration
dt = 0.032

activation_steps = 3
retention_steps = 10
inhibition_steps = 1
observation_steps = 50

num_steps = (
    activation_steps
    + retention_steps
    + inhibition_steps
    + observation_steps
)

activation_current = 4.0
weight = 4.0

inhibitory_currents = [
    0.0,
    -0.5,
    -0.874,
    -0.875,
    -0.876,
    -1.0,
    -2.0,
    -3.0,
    -4.0,
    -4.874,
    -4.875,
    -4.876,
    -5.0,
    -6.0,
    -8.0
]

#define memory architectures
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


#create network
def create_network(weights):

    neurons = [
        LIFNeuron(
            tau=0.1,
            resistance=1.0,
            threshold=1.0,
            reset_potential=0.0
        )
        for _ in range(weights.shape[0])
    ]

    return SpikingNeuralNetwork(
        neurons=neurons,
        weights=weights.copy()
    )


#run individual inhibition experiment
def run_experiment(name, weights, inhibition):

    snn = create_network(weights)

    num_neurons = weights.shape[0]

    inhibition_start = (
        activation_steps + retention_steps
    )

    inhibition_end = (
        inhibition_start + inhibition_steps
    )

    times = [0.0]

    spike_history = [
        np.zeros(num_neurons, dtype=int)
    ]

    potential_history = [
        np.zeros(num_neurons)
    ]

    current_history = [
        np.zeros(num_neurons)
    ]

    for step in range(num_steps):

        external_currents = np.zeros(num_neurons)

        #activate memory
        if step < activation_steps:

            external_currents[0] = activation_current

        #inhibit every neuron simultaneously
        elif inhibition_start <= step < inhibition_end:

            external_currents[:] = inhibition

        #advance network
        spikes, potentials = snn.step(
            external_currents,
            dt
        )

        #record network activity
        times.append((step + 1) * dt)

        spike_history.append(spikes.copy())

        potential_history.append(potentials.copy())

        current_history.append(
            external_currents.copy()
        )

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)
    potential_history = np.array(potential_history)
    current_history = np.array(current_history)

    #extract activity during inhibition
    inhibition_spikes = spike_history[
        inhibition_start + 1:
        inhibition_end + 1
    ]

    #extract activity after inhibition
    observation_spikes = spike_history[
        inhibition_end + 1:
    ]

    #calculate firing activity
    active_neurons = np.sum(
        spike_history,
        axis=1
    )

    spikes_during_inhibition = np.sum(
        inhibition_spikes
    )

    spikes_after_inhibition = np.sum(
        observation_spikes
    )

    #verify memory was active before inhibition
    memory_before = bool(
        active_neurons[inhibition_start] > 0
    )

    #determine whether memory was erased
    memory_erased = bool(
        memory_before
        and spikes_during_inhibition == 0
        and spikes_after_inhibition == 0
    )

    return {
        "name": name,
        "inhibition": inhibition,
        "times": times,
        "spikes": spike_history,
        "potentials": potential_history,
        "currents": current_history,
        "active_neurons": active_neurons,
        "memory_before": memory_before,
        "spikes_during": spikes_during_inhibition,
        "spikes_after": spikes_after_inhibition,
        "memory_erased": memory_erased
    }


#run all experiments
results = []

for name, weights in architectures.items():

    print("=" * 110)
    print(f"Architecture: {name}")
    print("=" * 110)

    for inhibition in inhibitory_currents:

        result = run_experiment(
            name,
            weights,
            inhibition
        )

        results.append(result)

        print(
            f"Inhibition: {inhibition:7.3f} | "
            f"Memory before: {result['memory_before']} | "
            f"Spikes during: {result['spikes_during']:2d} | "
            f"Spikes after: {result['spikes_after']:3d} | "
            f"Memory erased: {result['memory_erased']}"
        )

    #identify weakest successful inhibition
    successful_currents = [
        r["inhibition"]
        for r in results
        if r["name"] == name
        and r["memory_erased"]
    ]

    if successful_currents:

        weakest = max(successful_currents)

        print("-" * 110)

        print(
            f"Weakest successful tested inhibition: "
            f"{weakest:.3f}"
        )

print("=" * 110)


#calculate inhibition time boundaries
inhibition_start_time = (
    activation_steps + retention_steps
) * dt

inhibition_end_time = (
    activation_steps
    + retention_steps
    + inhibition_steps
) * dt


#plot memory erasure against inhibition strength
plt.figure(figsize=(12, 6))

for name in architectures:

    architecture_results = [
        r for r in results
        if r["name"] == name
    ]

    strengths = [
        -r["inhibition"]
        for r in architecture_results
    ]

    erased = [
        int(r["memory_erased"])
        for r in architecture_results
    ]

    plt.plot(
        strengths,
        erased,
        marker="o",
        label=name
    )

plt.axvline(
    0.875,
    color="red",
    linestyle="--",
    label="Single-input theoretical boundary"
)

plt.axvline(
    4.875,
    color="purple",
    linestyle="--",
    label="Fully connected theoretical boundary"
)

plt.yticks(
    [0, 1],
    ["Retained", "Erased"]
)

plt.xlabel("Inhibitory current magnitude")
plt.ylabel("Memory state")
plt.title("Effect of inhibition on memory erasure")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot remaining activity after inhibition
plt.figure(figsize=(12, 6))

for name in architectures:

    architecture_results = [
        r for r in results
        if r["name"] == name
    ]

    plt.plot(
        [-r["inhibition"] for r in architecture_results],
        [r["spikes_after"] for r in architecture_results],
        marker="o",
        label=name
    )

plt.xlabel("Inhibitory current magnitude")
plt.ylabel("Spikes after inhibition")
plt.title("Remaining neural activity after inhibition")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#compare activity around theoretical boundaries
selected_currents = [-0.875, -0.876, -4.875, -4.876]

fig, axes = plt.subplots(
    len(architectures),
    len(selected_currents),
    figsize=(16, 10),
    sharex=True
)

for row, name in enumerate(architectures):

    for col, inhibition in enumerate(selected_currents):

        ax = axes[row, col]

        result = next(
            r for r in results
            if r["name"] == name
            and r["inhibition"] == inhibition
        )

        num_neurons = architectures[name].shape[0]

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
            inhibition_start_time,
            inhibition_end_time,
            color="red",
            alpha=0.2
        )

        ax.set_yticks(np.arange(num_neurons))

        ax.set_yticklabels([
            f"Neuron {chr(65 + i)}"
            for i in range(num_neurons)
        ])

        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.grid(alpha=0.3)

        if row == 0:
            ax.set_title(f"Inhibition: {inhibition}")

        if col == 0:
            ax.set_ylabel(name)

        if row == len(architectures) - 1:
            ax.set_xlabel("Time (s)")

fig.suptitle(
    "Spike activity around memory erasure boundaries"
)

plt.tight_layout()
plt.show()