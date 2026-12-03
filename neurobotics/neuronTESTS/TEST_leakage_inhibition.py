from LIF_neuron import LIFNeuron
import matplotlib.pyplot as plt

#configure experiment parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0

#configure experiment phases
steps_per_phase = 16
number_of_steps = steps_per_phase * 4
total_duration = number_of_steps * dt

#create two identical neurons
neuron_a = LIFNeuron(
    tau=tau,
    resistance=resistance,
    threshold=threshold,
    reset_potential=0.0
)

neuron_b = LIFNeuron(
    tau=tau,
    resistance=resistance,
    threshold=threshold,
    reset_potential=0.0
)

#initialise recording lists
times = [0.0]

currents_a = []
currents_b = []

potentials_a = [0.0]
potentials_b = [0.0]

spikes_a = []
spikes_b = []

#print experiment configuration
print("=" * 100)
print("LIF neuron leakage and inhibition experiment")
print(f"Timestep: {dt} seconds")
print(f"Tau: {tau} seconds")
print(f"Experiment duration: {total_duration:.3f} seconds")
print("=" * 100)

#simulate both neurons
for step in range(number_of_steps):

    current_time = (step + 1) * dt

    #phase 1 - initial rest
    if step < steps_per_phase:
        phase = "Rest"
        current_a = 0.0
        current_b = 0.0

    #phase 2 - identical positive stimulation
    elif step < steps_per_phase * 2:
        phase = "Stimulation"
        current_a = 0.9
        current_b = 0.9

    #phase 3 - compare leakage and inhibition
    elif step < steps_per_phase * 3:
        phase = "Comparison"
        current_a = 0.0
        current_b = -1.0

    #phase 4 - recovery without stimulation
    else:
        phase = "Recovery"
        current_a = 0.0
        current_b = 0.0

    #update both neurons
    spike_a, potential_before_reset_a = neuron_a.step(
        current_a, dt
    )

    spike_b, potential_before_reset_b = neuron_b.step(
        current_b, dt
    )

    #record experiment measurements
    times.append(current_time)

    currents_a.append(current_a)
    currents_b.append(current_b)

    potentials_a.append(neuron_a.membrane_potential)
    potentials_b.append(neuron_b.membrane_potential)

    spikes_a.append(spike_a)
    spikes_b.append(spike_b)

    #print current neuron states
    print(
        f"Time: {current_time:5.3f} s | "
        f"Phase: {phase:11s} | "
        f"Input A: {current_a:5.2f} | "
        f"Potential A: {neuron_a.membrane_potential:7.4f} | "
        f"Input B: {current_b:5.2f} | "
        f"Potential B: {neuron_b.membrane_potential:7.4f}"
    )

    #print phase separator
    if (step + 1) % steps_per_phase == 0:
        print("-" * 100)

#print final measurements
print("=" * 100)
print(f"Neuron A total spikes: {sum(spikes_a)}")
print(f"Neuron B total spikes: {sum(spikes_b)}")
print(f"Neuron A final potential: {potentials_a[-1]:.6f}")
print(f"Neuron B final potential: {potentials_b[-1]:.6f}")
print("=" * 100)

#create figure
fig, axes = plt.subplots(
    2, 1, figsize=(12, 8), sharex=True
)

#plot input currents
axes[0].stairs(
    currents_a,
    times,
    color="blue",
    label="Neuron A - passive leakage"
)

axes[0].stairs(
    currents_b,
    times,
    color="red",
    linestyle="--",
    label="Neuron B - inhibition"
)

axes[0].set_title("Time-varying Input Currents")
axes[0].set_ylabel("Input Current")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

#plot membrane potentials
axes[1].plot(
    times,
    potentials_a,
    color="blue",
    label="Neuron A - passive leakage"
)

axes[1].plot(
    times,
    potentials_b,
    color="red",
    linestyle="--",
    label="Neuron B - inhibition"
)

axes[1].axhline(
    y=threshold,
    color="green",
    linestyle="--",
    label="Firing threshold"
)

axes[1].axhline(
    y=0.0,
    color="black",
    linestyle=":",
    label="Resting potential"
)

axes[1].set_title("Membrane Potential During Leakage and Inhibition")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Membrane Potential")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

#mark experiment phases
for ax in axes:
    for phase_index in range(1, 4):
        ax.axvline(
            x=phase_index * steps_per_phase * dt,
            color="grey",
            linestyle=":",
            alpha=0.7
        )

plt.tight_layout()
plt.show()