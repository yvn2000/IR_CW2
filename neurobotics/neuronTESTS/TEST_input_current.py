from LIF_neuron import LIFNeuron
import matplotlib.pyplot as plt

#configure experiment parameters
dt = 0.032
number_of_steps = 320
total_duration = number_of_steps * dt

#input currents to investigate
input_currents = [
    0.0, 0.5, 0.9, 1.0, 1.1, 1.25,
    1.5, 2.0, 3.0, 4.0, 5.0
]

#initialise results
firing_rates = []
spike_counts = []
first_spike_times = []
final_potentials = []

#print experiment configuration
print("=" * 100)
print("LIF neuron input current experiment")
print(f"Timestep: {dt} seconds")
print(f"Experiment duration: {total_duration:.3f} seconds")
print("=" * 100)

#iterate through input current configurations
for input_current in input_currents:

    #create fresh neuron for independent experiment
    neuron = LIFNeuron(
        tau=0.1,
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
        f"Input: {input_current:5.2f} | "
        f"Spikes: {spike_count:3d} | "
        f"Firing rate: {firing_rate:7.4f} Hz | "
        f"First spike: {first_spike_text:>8} | "
        f"Final potential: {neuron.membrane_potential:.4f}"
    )

print("=" * 100)

#plot input current against firing rate
plt.figure(figsize=(10, 5))

plt.plot(
    input_currents,
    firing_rates,
    marker="o",
    color="blue",
    label="Observed firing rate"
)

#plot firing threshold reference
plt.axvline(
    x=1.0,
    color="red",
    linestyle="--",
    label="Equilibrium reaches threshold"
)

#plot maximum possible firing rate
plt.axhline(
    y=1 / dt,
    color="green",
    linestyle="--",
    label="Maximum discrete firing rate"
)

plt.title("Effect of Input Current on LIF Firing Rate")
plt.xlabel("Input Current")
plt.ylabel("Firing Rate (Hz)")
plt.xticks(input_currents, rotation=45)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()