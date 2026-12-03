from LIF_neuron import LIFNeuron
import matplotlib.pyplot as plt

#configure experiment parameters
dt = 0.032
number_of_steps = 320
total_duration = number_of_steps * dt
input_current = 1.5

#membrane time constants to investigate
time_constants = [
    0.032, 0.05, 0.075, 0.1, 0.15,
    0.2, 0.3, 0.5, 1.0
]

#initialise results
firing_rates = []
spike_counts = []
first_spike_times = []
final_potentials = []

#print experiment configuration
print("=" * 100)
print("LIF neuron membrane time constant experiment")
print(f"Timestep: {dt} seconds")
print(f"Input current: {input_current}")
print(f"Experiment duration: {total_duration:.3f} seconds")
print("=" * 100)

#iterate through time constant configurations
for tau in time_constants:

    #create fresh neuron for independent experiment
    neuron = LIFNeuron(
        tau=tau,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    )

    #initialise experiment measurements
    spike_count = 0
    first_spike_time = None

    #simulate neuron
    for step in range(number_of_steps):

        current_time = (step + 1) * dt

        spike, potential_before_reset = neuron.step(
            input_current, dt
        )

        #record generated spikes
        if spike == 1:
            spike_count += 1

            #record first spike time
            if first_spike_time is None:
                first_spike_time = current_time

    #calculate observed firing rate
    firing_rate = spike_count / total_duration

    #record experiment results
    firing_rates.append(firing_rate)
    spike_counts.append(spike_count)
    first_spike_times.append(first_spike_time)
    final_potentials.append(neuron.membrane_potential)

    #format first spike time
    if first_spike_time is None:
        first_spike_text = "N/A"
    else:
        first_spike_text = f"{first_spike_time:.3f} s"

    #print experiment results
    print(
        f"Tau: {tau:5.3f} s | "
        f"Spikes: {spike_count:3d} | "
        f"Firing rate: {firing_rate:7.4f} Hz | "
        f"First spike: {first_spike_text:>8} | "
        f"Final potential: {neuron.membrane_potential:.4f}"
    )

print("=" * 100)

#create figure with two graphs
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

#plot time constant against firing rate
axes[0].plot(
    time_constants,
    firing_rates,
    marker="o",
    color="blue",
    label="Observed firing rate"
)

axes[0].axhline(
    y=1 / dt,
    color="green",
    linestyle="--",
    label="Maximum discrete firing rate"
)

axes[0].axvline(
    x=0.1,
    color="red",
    linestyle="--",
    label="Baseline tau"
)

axes[0].set_title("Effect of Time Constant on Firing Rate")
axes[0].set_xlabel("Time Constant (s)")
axes[0].set_ylabel("Firing Rate (Hz)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

#plot time constant against first spike latency
axes[1].plot(
    time_constants,
    first_spike_times,
    marker="o",
    color="purple",
    label="First spike latency"
)

axes[1].axvline(
    x=0.1,
    color="red",
    linestyle="--",
    label="Baseline tau"
)

axes[1].set_title("Effect of Time Constant on First Spike Latency")
axes[1].set_xlabel("Time Constant (s)")
axes[1].set_ylabel("First Spike Latency (s)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()