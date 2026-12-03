from LIF_neuron import LIFNeuron

import matplotlib.pyplot as plt

#experiment configuration
dt = 0.032
num_steps = 32
external_current = 1.5
synaptic_weight = 3.0

#create presynaptic neuron
neuron_a = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#create postsynaptic neuron
neuron_b = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#initialise spike counters
total_spikes_a = 0
total_spikes_b = 0

#print experiment configuration
print("=" * 100)
print("Two connected LIF neurons experiment")
print(f"Timestep: {dt} seconds")
print(f"External current to neuron A: {external_current}")
print(f"Synaptic weight: {synaptic_weight}")
print(f"Experiment duration: {num_steps * dt:.3f} seconds")
print("=" * 100)

#initialise membrane potential history
times_a = [0.0]
potentials_a = [0.0]

times_b = [0.0]
potentials_b = [0.0]

#initialise spike time history
spike_times_a = []
spike_times_b = []

#run simulation
for step in range(num_steps):

    #calculate current simulation time
    current_time = (step + 1) * dt

    #update presynaptic neuron
    spike_a, potential_a = neuron_a.step(
        external_current, dt
    )

    #calculate synaptic current
    synaptic_current = synaptic_weight * spike_a

    #update postsynaptic neuron
    spike_b, potential_b = neuron_b.step(
        synaptic_current, dt
    )

    #count spikes
    total_spikes_a += spike_a
    total_spikes_b += spike_b

    #record neuron a membrane potential
    times_a.append(current_time)
    potentials_a.append(potential_a)

    #record neuron a spike and reset
    if spike_a == 1:
        spike_times_a.append(current_time)
        times_a.append(current_time)
        potentials_a.append(neuron_a.reset_potential)

    #record neuron b membrane potential
    times_b.append(current_time)
    potentials_b.append(potential_b)

    #record neuron b spike and reset
    if spike_b == 1:
        spike_times_b.append(current_time)
        times_b.append(current_time)
        potentials_b.append(neuron_b.reset_potential)

    #print neuron activity
    print(
        f"Step: {step + 1:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Potential A: {potential_a:.4f} | "
        f"Spike A: {spike_a} | "
        f"Current B: {synaptic_current:.2f} | "
        f"Potential B: {potential_b:.4f} | "
        f"Spike B: {spike_b}"
    )

#calculate experiment duration
duration = num_steps * dt

#calculate firing rates
firing_rate_a = total_spikes_a / duration
firing_rate_b = total_spikes_b / duration

#print experiment results
print("=" * 100)
print(f"Neuron A total spikes: {total_spikes_a}")
print(f"Neuron B total spikes: {total_spikes_b}")
print(f"Neuron A firing rate: {firing_rate_a:.4f} Hz")
print(f"Neuron B firing rate: {firing_rate_b:.4f} Hz")
print("=" * 100)


#create figure with four subplots
fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

#plot neuron a membrane potential
axes[0].plot(
    times_a,
    potentials_a,
    color="blue",
    label="Neuron A potential"
)

axes[0].axhline(
    y=1.0,
    color="red",
    linestyle="--",
    label="Firing threshold"
)

axes[0].set_title("Neuron A - Membrane Potential")
axes[0].set_ylabel("Potential")
axes[0].legend()
axes[0].grid(alpha=0.3)

#plot neuron a spike train
axes[1].vlines(
    spike_times_a,
    ymin=0,
    ymax=1,
    color="blue"
)

axes[1].set_title("Neuron A - Spike Train")
axes[1].set_ylabel("Spike")
axes[1].set_yticks([0, 1])
axes[1].set_ylim(-0.1, 1.1)
axes[1].grid(alpha=0.3)

#plot neuron b membrane potential
axes[2].plot(
    times_b,
    potentials_b,
    color="green",
    label="Neuron B potential"
)

axes[2].axhline(
    y=1.0,
    color="red",
    linestyle="--",
    label="Firing threshold"
)

#highlight incoming presynaptic spikes
for i, spike_time in enumerate(spike_times_a):
    axes[2].axvline(
        x=spike_time,
        color="blue",
        linestyle=":",
        alpha=0.4,
        label="Incoming spike from A" if i == 0 else None
    )

axes[2].set_title("Neuron B - Membrane Potential")
axes[2].set_ylabel("Potential")
axes[2].legend()
axes[2].grid(alpha=0.3)

#plot neuron b spike train
axes[3].vlines(
    spike_times_b,
    ymin=0,
    ymax=1,
    color="purple"
)

axes[3].set_title("Neuron B - Spike Train")
axes[3].set_ylabel("Spike")
axes[3].set_xlabel("Time (seconds)")
axes[3].set_yticks([0, 1])
axes[3].set_ylim(-0.1, 1.1)
axes[3].grid(alpha=0.3)

#set shared time range
axes[3].set_xlim(0, duration)

#set figure title
fig.suptitle(
    f"Two Connected LIF Neurons - Synaptic Weight {synaptic_weight}"
)

#display figure
plt.tight_layout()
plt.show()