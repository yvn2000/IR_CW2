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

#define recurrent weight matrix
weights = np.array([
    [0.0, 0.0, 4.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0]
])


#create independent network
def create_network():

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
        weights=weights.copy()
    )


#run stimulus duration experiment
def run_experiment(stimulus_steps):

    snn = create_network()

    times = [0.0]
    spike_history = [np.zeros(3, dtype=int)]
    potential_history = [np.zeros(3)]
    current_history = [0.0]

    print("=" * 100)
    print(f"Stimulus duration: {stimulus_steps} steps")
    print(f"Stimulus time: {stimulus_steps * dt:.3f} s")
    print("=" * 100)

    for step in range(1, num_steps + 1):

        current_time = step * dt

        #apply external stimulation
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
        current_history.append(current_a)

        #print initial and final timesteps
        if step <= 12 or step > num_steps - 5:

            print(
                f"Step: {step:03d} | "
                f"Time: {current_time:.3f} s | "
                f"External A: {current_a:.1f} | "
                f"Spikes: {spikes} | "
                f"Active neurons: {np.sum(spikes)}"
            )

        elif step == 13:

            print("...")

    #convert histories into arrays
    times = np.array(times)
    spike_history = np.array(spike_history)
    potential_history = np.array(potential_history)
    current_history = np.array(current_history)

    #calculate total spikes and firing rates
    total_spikes = np.sum(
        spike_history,
        axis=0
    )

    firing_rates = total_spikes / duration

    #extract activity after stimulus removal
    observation_spikes = (
        spike_history[stimulus_steps + 1:]
    )

    observation_duration = (
        num_steps - stimulus_steps
    ) * dt

    #calculate post-stimulus firing rates
    observation_rates = (
        np.sum(observation_spikes, axis=0)
        / observation_duration
    )

    #count active neurons at each timestep
    active_neurons = np.sum(
        spike_history,
        axis=1
    )

    #calculate proportion of active observation steps
    retention_ratio = np.mean(
        np.sum(observation_spikes, axis=1) > 0
    )

    #print experiment summary
    print("=" * 100)
    print(f"Total spikes: {total_spikes}")
    print(f"Firing rates: {np.round(firing_rates, 4)} Hz")

    print(
        f"Post-stimulus firing rates: "
        f"{np.round(observation_rates, 4)} Hz"
    )

    print(
        f"Mean active neurons after stimulus: "
        f"{np.mean(np.sum(observation_spikes, axis=1)):.4f}"
    )

    print(
        f"Active observation timesteps: "
        f"{retention_ratio * 100:.2f}%"
    )

    print(
        f"Memory active at final timestep: "
        f"{bool(active_neurons[-1] > 0)}"
    )

    print("=" * 100)

    return {
        "stimulus_steps": stimulus_steps,
        "times": times,
        "spikes": spike_history,
        "potentials": potential_history,
        "currents": current_history,
        "active_neurons": active_neurons,
        "firing_rates": firing_rates,
        "observation_rates": observation_rates,
        "retention_ratio": retention_ratio
    }


#run all experiments
results = [
    run_experiment(stimulus_steps)
    for stimulus_steps in stimulus_durations
]

#plot initial spike activity
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

for ax, result in zip(axes, results):

    times = result["times"]
    spikes = result["spikes"]
    stimulus_steps = result["stimulus_steps"]

    ax.eventplot([
        times[spikes[:, i] == 1]
        for i in range(3)
    ], lineoffsets=[2, 1, 0], linelengths=0.7)

    ax.set_yticks(
        [0, 1, 2],
        ["Neuron C", "Neuron B", "Neuron A"]
    )

    ax.axvspan(
        0,
        stimulus_steps * dt,
        color="orange",
        alpha=0.2
    )

    ax.set_title(
        f"Stimulus duration: {stimulus_steps} steps"
    )

    ax.set_xlim(0, 24 * dt)
    ax.grid(axis="x", alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle("Initial recurrent spike activity")
plt.tight_layout()

#plot active neurons throughout simulation
plt.figure(figsize=(12, 5))

for result in results:

    plt.step(
        result["times"],
        result["active_neurons"],
        where="pre",
        label=(
            f"{result['stimulus_steps']} "
            f"stimulus steps"
        )
    )

plt.xlabel("Time (s)")
plt.ylabel("Number of firing neurons")
plt.title("Persistent neural activity over time")
plt.yticks([0, 1, 2, 3])
plt.ylim(-0.2, 3.3)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

#plot firing rate comparison
plt.figure(figsize=(10, 5))

positions = np.arange(3)
bar_width = 0.25

for i, result in enumerate(results):

    plt.bar(
        positions + (i - 1) * bar_width,
        result["observation_rates"],
        width=bar_width,
        label=(
            f"{result['stimulus_steps']} "
            f"stimulus steps"
        )
    )

plt.xticks(
    positions,
    ["Neuron A", "Neuron B", "Neuron C"]
)

plt.ylabel("Post-stimulus firing rate (Hz)")
plt.title("Effect of stimulus duration on firing rate")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()