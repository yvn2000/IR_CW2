from LIF_neuron import LIFNeuron

import matplotlib.pyplot as plt

#configure experiment parameters
dt = 0.032
input_current = 1.5
number_of_steps = 32

#create neuron
neuron = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#initialise spike counter
spike_count = 0


#initialise lists for recording neural activity
time_history = [0.0]
current_history = [input_current]
potential_history = [neuron.membrane_potential]
spike_times = []



#print experiment configuration
print("=" * 80)
print("LIF neuron baseline experiment")
print(f"Timestep: {dt} seconds")
print(f"Input current: {input_current}")
print(f"Tau: {neuron.tau}")
print(f"Threshold: {neuron.threshold}")
print(f"Number of steps: {number_of_steps}")
print("=" * 80)

#simulate neuron over multiple timesteps
for step in range(number_of_steps):

    #calculate current simulation time
    current_time = (step + 1) * dt

    #advance neuron by one timestep
    spike, potential_before_reset = neuron.step(
        input_current, dt
    )

    #count generated spikes
    spike_count += spike            #since spike is either 0 or 1


    #record current simulation state
    time_history.append(current_time)
    current_history.append(input_current)
    potential_history.append(potential_before_reset)
    #record spike and reset potential
    if spike == 1:
        spike_times.append(current_time)
        time_history.append(current_time)
        current_history.append(input_current)
        potential_history.append(neuron.membrane_potential)


    #print neuron state
    print(
        f"Step: {step + 1:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Potential before reset: {potential_before_reset:.4f} | "
        f"Stored potential: {neuron.membrane_potential:.4f} | "
        f"Spike: {spike}"
    )

#calculate experiment duration
total_duration = number_of_steps * dt

#calculate observed firing rate
#this is in Hz (spikes per second)
firing_rate = spike_count / total_duration

#print experiment summary
print("=" * 80)
print(f"Total duration: {total_duration:.3f} seconds")
print(f"Total spikes: {spike_count}")
print(f"Firing rate: {firing_rate:.4f} Hz")
print("=" * 80)


'''
PLOTTING
'''
#create figure containing three graphs
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)
#plot input current
axes[0].plot(time_history, current_history, color="green")
axes[0].set_title("Input Current")
axes[0].set_ylabel("Current")
axes[0].grid(True, alpha=0.3)
#plot membrane potential
axes[1].plot(time_history, potential_history, color="blue")
axes[1].axhline(
    y=neuron.threshold,
    color="red",
    linestyle="--",
    label="Firing threshold"
)
axes[1].set_title("Membrane Potential")
axes[1].set_ylabel("Potential")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
#plot spike train
axes[2].vlines(
    spike_times,
    ymin=0,
    ymax=1,
    color="purple"
)
axes[2].set_title("Spike Train")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Spike")
axes[2].set_yticks([0, 1])
axes[2].set_ylim(-0.1, 1.2)
axes[2].grid(True, alpha=0.3)
#set shared time axis limits
axes[2].set_xlim(0, total_duration)
#adjust figure layout
plt.tight_layout()
#display figure
plt.show()



