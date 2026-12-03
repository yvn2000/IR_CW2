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


#run localised inhibition experiment
def run_experiment(name, weights, num_inhibited):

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

    for step in range(num_steps):

        external_currents = np.zeros(num_neurons)

        transmission_mask = np.ones(
            num_neurons,
            dtype=int
        )

        #activate memory
        if step < activation_steps:

            external_currents[0] = activation_current

        #block selected spike transmissions
        elif inhibition_start <= step < inhibition_end:

            transmission_mask[:num_inhibited] = 0

        #advance network
        spikes, potentials = snn.step(
            external_currents,
            dt,
            transmission_mask=transmission_mask
        )

        #record network activity
        times.append((step + 1) * dt)
        spike_history.append(spikes.copy())
        potential_history.append(potentials.copy())

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)
    potential_history = np.array(potential_history)

    #calculate active neurons per timestep
    active_neurons = np.sum(
        spike_history,
        axis=1
    )

    #extract activity before inhibition
    before_spikes = spike_history[
        activation_steps + 1:
        inhibition_start + 1
    ]

    #extract activity during inhibition
    inhibition_spikes = spike_history[
        inhibition_start + 1:
        inhibition_end + 1
    ]

    #extract activity after inhibition
    observation_spikes = spike_history[
        inhibition_end + 1:
    ]

    #calculate baseline network firing rate
    baseline_rate = (
        np.sum(before_spikes)
        / (retention_steps * dt)
    )

    #calculate post-inhibition network firing rate
    post_rate = (
        np.sum(observation_spikes)
        / (observation_steps * dt)
    )

    #calculate percentage of baseline activity retained
    activity_retained = (
        post_rate / baseline_rate * 100
        if baseline_rate > 0
        else 0.0
    )

    #calculate final network activity
    final_active = int(active_neurons[-1])

    #check whether memory survives
    memory_retained = bool(
        baseline_rate > 0
        and final_active > 0
    )

    #calculate steady-state activity over final timesteps
    steady_state_spikes = observation_spikes[-10:]

    steady_state_rate = (
        np.sum(steady_state_spikes)
        / (10 * dt)
    )

    #check whether full activity was restored
    full_recovery = bool(
        baseline_rate > 0
        and np.all(
            np.sum(steady_state_spikes, axis=1)
            == num_neurons
        )
    )

    return {
        "name": name,
        "num_neurons": num_neurons,
        "num_inhibited": num_inhibited,
        "times": times,
        "spikes": spike_history,
        "potentials": potential_history,
        "active_neurons": active_neurons,
        "baseline_rate": baseline_rate,
        "post_rate": post_rate,
        "steady_state_rate": steady_state_rate,
        "activity_retained": activity_retained,
        "spikes_during": int(np.sum(inhibition_spikes)),
        "final_active": final_active,
        "memory_retained": memory_retained,
        "full_recovery": full_recovery
    }


#run all experiments
results = []

for name, weights in architectures.items():

    num_neurons = weights.shape[0]

    print("=" * 110)
    print(f"Architecture: {name}")
    print("=" * 110)

    for num_inhibited in range(num_neurons + 1):

        result = run_experiment(
            name,
            weights,
            num_inhibited
        )

        results.append(result)

        print(
            f"Neurons inhibited: "
            f"{num_inhibited}/{num_neurons}"
        )

        print(
            f"Baseline firing rate: "
            f"{result['baseline_rate']:.4f} Hz"
        )

        print(
            f"Spikes during inhibition: "
            f"{result['spikes_during']}"
        )

        print(
            f"Post-inhibition firing rate: "
            f"{result['post_rate']:.4f} Hz"
        )

        print(
            f"Steady-state firing rate: "
            f"{result['steady_state_rate']:.4f} Hz"
        )

        print(
            f"Activity retained: "
            f"{result['activity_retained']:.2f}%"
        )

        print(
            f"Final active neurons: "
            f"{result['final_active']}"
        )

        print(
            f"Memory retained: "
            f"{result['memory_retained']}"
        )

        print(
            f"Full activity recovered: "
            f"{result['full_recovery']}"
        )

        print("-" * 110)

print("=" * 110)


#calculate inhibition boundaries
inhibition_start_time = (
    activation_steps + retention_steps
) * dt

inhibition_end_time = (
    activation_steps
    + retention_steps
    + inhibition_steps
) * dt


#plot activity retained against number of inhibited neurons
plt.figure(figsize=(12, 6))

for name in architectures:

    architecture_results = [
        r for r in results
        if r["name"] == name
    ]

    plt.plot(
        [r["num_inhibited"] for r in architecture_results],
        [r["activity_retained"] for r in architecture_results],
        marker="o",
        label=name
    )

plt.xticks([0, 1, 2, 3])
plt.ylim(-5, 105)
plt.xlabel("Number of blocked spike sources")
plt.ylabel("Baseline firing activity retained (%)")
plt.title("Effect of missing spikes on memory activity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot steady-state network firing rates
plt.figure(figsize=(12, 6))

for name in architectures:

    architecture_results = [
        r for r in results
        if r["name"] == name
    ]

    plt.plot(
        [r["num_inhibited"] for r in architecture_results],
        [r["steady_state_rate"] for r in architecture_results],
        marker="o",
        label=name
    )

plt.xticks([0, 1, 2, 3])
plt.xlabel("Number of blocked spike sources")
plt.ylabel("Steady-state network firing rate (Hz)")
plt.title("Network recovery after missing spikes")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot spike activity for all experiments
fig, axes = plt.subplots(
    len(architectures),
    4,
    figsize=(16, 10),
    sharex=True
)

for row, name in enumerate(architectures):

    num_neurons = architectures[name].shape[0]

    for col in range(4):

        ax = axes[row, col]

        #hide invalid experiments
        if col > num_neurons:

            ax.axis("off")
            continue

        result = next(
            r for r in results
            if r["name"] == name
            and r["num_inhibited"] == col
        )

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

        ax.set_title(f"{col} blocked")

        if col == 0:
            ax.set_ylabel(name)

        if row == len(architectures) - 1:
            ax.set_xlabel("Time (s)")

fig.suptitle(
    "Spike activity following transmission disruption"
)

plt.tight_layout()
plt.show()