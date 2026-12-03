from LIF_neuron import LIFNeuron

import matplotlib.pyplot as plt

#experiment configuration
dt = 0.032
num_steps = 32
external_current = 1.5

#experimental synaptic weights
synaptic_weights = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    2.14,
    2.15,
    2.25,
    2.5,
    2.75,
    3.0,
    3.1,
    3.125,
    3.5,
    4.0,
    5.0
]

#experiment configuration
dt = 0.032
input_current = 1.5
num_steps = 320
duration = num_steps * dt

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
print(f"Synaptic weights: {synaptic_weights}")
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
#initialise experiment results
firing_rates_a = []
firing_rates_b = []
first_spike_latencies_b = []
transmission_ratios = []

#print experiment configuration
print("=" * 110)
print("Excitatory synaptic weight experiment")
print(f"Timestep: {dt} seconds")
print(f"Experiment duration: {duration:.3f} seconds")
print(f"External current to neuron A: {input_current}")
print("=" * 110)

#test each synaptic weight independently
for synaptic_weight in synaptic_weights:

    #reset both neurons before each experiment
    neuron_a.reset()
    neuron_b.reset()

    #initialise spike counters
    total_spikes_a = 0
    total_spikes_b = 0

    #initialise first spike latency
    first_spike_b = None

    #run simulation
    for step in range(num_steps):

        #calculate current simulation time
        current_time = (step + 1) * dt

        #update presynaptic neuron
        spike_a, potential_a = neuron_a.step(input_current, dt)

        #calculate postsynaptic input current
        current_b = synaptic_weight * spike_a

        #update postsynaptic neuron
        spike_b, potential_b = neuron_b.step(current_b, dt)

        #validate binary spike outputs
        assert spike_a in (0, 1)
        assert spike_b in (0, 1)

        #count generated spikes
        total_spikes_a += int(spike_a)
        total_spikes_b += int(spike_b)

        #record first postsynaptic spike
        if spike_b == 1 and first_spike_b is None:
            first_spike_b = current_time

    #calculate firing rates
    firing_rate_a = total_spikes_a / duration
    firing_rate_b = total_spikes_b / duration

    #calculate spike transmission ratio
    transmission_ratio = total_spikes_b / total_spikes_a

    #store experiment results
    firing_rates_a.append(firing_rate_a)
    firing_rates_b.append(firing_rate_b)
    first_spike_latencies_b.append(first_spike_b)
    transmission_ratios.append(transmission_ratio)

    #format first spike latency
    latency_text = (
        f"{first_spike_b:.3f} s"
        if first_spike_b is not None
        else "N/A"
    )

    #print experiment results
    print(
        f"Weight: {synaptic_weight:6.3f} | "
        f"Spikes A: {total_spikes_a:3d} | "
        f"Spikes B: {total_spikes_b:3d} | "
        f"Rate B: {firing_rate_b:7.4f} Hz | "
        f"First spike B: {latency_text:>8} | "
        f"Transmission: {transmission_ratio:6.2%}"
    )

print("=" * 110)

#create figure with three subplots
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

#theoretical synaptic weight boundaries
minimum_weight = 2.1424
immediate_weight = 3.125

#plot firing rates
axes[0].plot(
    synaptic_weights,
    firing_rates_a,
    color="green",
    linestyle="--",
    label="Presynaptic neuron A"
)

axes[0].plot(
    synaptic_weights,
    firing_rates_b,
    color="blue",
    marker="o",
    label="Postsynaptic neuron B"
)

axes[0].set_title("Effect of Synaptic Weight on Firing Rate")
axes[0].set_ylabel("Firing Rate (Hz)")

#convert transmission ratios to percentages
transmission_percentages = [
    ratio * 100 for ratio in transmission_ratios
]

#plot transmission percentages
axes[1].plot(
    synaptic_weights,
    transmission_percentages,
    color="purple",
    marker="o",
    label="Spike transmission ratio"
)

axes[1].set_title("Effect of Synaptic Weight on Spike Transmission")
axes[1].set_ylabel("Transmission (%)")

#filter weights that generated postsynaptic spikes
valid_weights = []
valid_latencies = []

for weight, latency in zip(
    synaptic_weights,
    first_spike_latencies_b
):
    if latency is not None:
        valid_weights.append(weight)
        valid_latencies.append(latency)

#plot first spike latency
axes[2].plot(
    valid_weights,
    valid_latencies,
    color="darkorange",
    marker="o",
    label="First postsynaptic spike"
)

#highlight region where no postsynaptic firing occurs
axes[2].axvspan(
    min(synaptic_weights),
    minimum_weight,
    color="red",
    alpha=0.08,
    label="No firing region"
)

axes[2].set_title("Effect of Synaptic Weight on First Spike Latency")
axes[2].set_ylabel("First Spike Latency (s)")
axes[2].set_xlabel("Synaptic Weight")

#add theoretical boundaries to all subplots
for ax in axes:

    ax.axvline(
        minimum_weight,
        color="red",
        linestyle="--",
        label="Critical firing weight"
    )

    ax.axvline(
        immediate_weight,
        color="black",
        linestyle=":",
        label="Immediate firing boundary"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

#adjust figure layout
plt.tight_layout()

#display graphs
plt.show()
