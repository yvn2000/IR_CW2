from LIF_neuron import LIFNeuron
import matplotlib.pyplot as plt

#experiment configuration
dt = 0.032
num_steps = 320
duration = num_steps * dt

external_current_a = 1.5
external_current_b = 1.5

#experimental inhibitory synaptic weights
synaptic_weights = [
    0.0,
    -0.1,
    -0.25,
    -0.5,
    -0.75,
    -1.0,
    -1.5,
    -2.0,
    -2.25,
    -2.30,
    -2.31,
    -2.32,
    -2.35,
    -2.5,
    -3.0,
    -4.0,
    -5.0
]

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

#initialise experiment results
firing_rates_a = []
firing_rates_b = []
first_spike_latencies_b = []
suppression_ratios = []

#print experiment configuration
print("=" * 110)
print("Inhibitory synaptic weight experiment")
print(f"Timestep: {dt} seconds")
print(f"Experiment duration: {duration:.3f} seconds")
print(f"External current A: {external_current_a}")
print(f"External current B: {external_current_b}")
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
        spike_a, potential_a = neuron_a.step(
            external_current_a, dt
        )

        #calculate postsynaptic input current
        current_b = (
            external_current_b
            + synaptic_weight * spike_a
        )

        #update postsynaptic neuron
        spike_b, potential_b = neuron_b.step(
            current_b, dt
        )

        #count generated spikes
        total_spikes_a += spike_a
        total_spikes_b += spike_b

        #record first postsynaptic spike
        if spike_b == 1 and first_spike_b is None:
            first_spike_b = current_time

    #calculate firing rates
    firing_rate_a = total_spikes_a / duration
    firing_rate_b = total_spikes_b / duration

    #record uninhibited baseline firing rate
    if synaptic_weight == 0.0:
        baseline_firing_rate = firing_rate_b

    #calculate firing rate suppression
    suppression_ratio = (
        1.0 - firing_rate_b / baseline_firing_rate
    )

    #store experiment results
    firing_rates_a.append(firing_rate_a)
    firing_rates_b.append(firing_rate_b)
    first_spike_latencies_b.append(first_spike_b)
    suppression_ratios.append(suppression_ratio)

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
        f"Suppression: {suppression_ratio:6.2%}"
    )

print("=" * 110)

#calculate theoretical critical inhibitory weight
critical_weight = -(
    (external_current_b - 1.0)
    * (1.0 - 0.68**3)
) / (0.32 * 0.68**2)

#convert suppression ratios into percentages
suppression_percentages = [
    ratio * 100.0
    for ratio in suppression_ratios
]

#filter weights with valid first spike latencies
valid_weights = []
valid_latencies = []

for weight, latency in zip(
    synaptic_weights,
    first_spike_latencies_b
):
    if latency is not None:
        valid_weights.append(weight)
        valid_latencies.append(latency)

#create figure
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 10),
    sharex=True
)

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

axes[0].set_title(
    "Effect of Inhibitory Synaptic Weight on Firing Rate"
)

axes[0].set_ylabel("Firing Rate (Hz)")

#plot firing rate suppression
axes[1].plot(
    synaptic_weights,
    suppression_percentages,
    color="purple",
    marker="o",
    label="Firing rate suppression"
)

axes[1].set_title(
    "Effect of Inhibitory Synaptic Weight on Suppression"
)

axes[1].set_ylabel("Suppression (%)")

#plot first spike latency
axes[2].plot(
    valid_weights,
    valid_latencies,
    color="orange",
    marker="o",
    label="First postsynaptic spike"
)

axes[2].axvspan(
    min(synaptic_weights),
    critical_weight,
    color="red",
    alpha=0.1,
    label="Theoretical no firing region"
)

axes[2].set_title(
    "Effect of Inhibitory Synaptic Weight on First Spike Latency"
)

axes[2].set_ylabel("First Spike Latency (s)")
axes[2].set_xlabel("Synaptic Weight")

#add theoretical boundary to all graphs
for ax in axes:
    ax.axvline(
        critical_weight,
        color="red",
        linestyle="--",
        label="Critical inhibitory weight"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

#display stronger inhibition towards the right
axes[2].invert_xaxis()

#adjust layout and display graphs
plt.tight_layout()
plt.show()