import numpy as np

from LIF_neuron import LIFNeuron

#experiment configuration
dt = 0.032
num_steps = 12
input_current = 1.5

#create neurons
neurons = [
    LIFNeuron(
        tau=0.1,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    )
    for _ in range(3)
]

neuron_a, neuron_b, neuron_c = neurons

#define synaptic weight matrix
weights = np.array([
    [0.0, 0.0, 0.0],
    [4.0, 0.0, 0.0],
    [0.0, 4.0, 0.0]
])

#define external currents
external_currents = np.array([
    input_current,
    0.0,
    0.0
])

#sequential updating experiment
print("=" * 100)
print("Sequential updating experiment")
print("=" * 100)

for neuron in neurons:
    neuron.reset()

for step in range(num_steps):

    current_time = (step + 1) * dt

    #update neuron a
    spike_a, potential_a = neuron_a.step(
        input_current, dt
    )

    #update neuron b using current spike from a
    current_b = weights[1, 0] * spike_a

    spike_b, potential_b = neuron_b.step(
        current_b, dt
    )

    #update neuron c using current spike from b
    current_c = weights[2, 1] * spike_b

    spike_c, potential_c = neuron_c.step(
        current_c, dt
    )

    print(
        f"Step: {step + 1:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Spike A: {int(spike_a)} | "
        f"Spike B: {int(spike_b)} | "
        f"Spike C: {int(spike_c)}"
    )

#synchronous updating experiment
print("=" * 100)
print("Synchronous updating experiment")
print("=" * 100)

#reset all neurons
for neuron in neurons:
    neuron.reset()

#initialise previous spike vector
previous_spikes = np.zeros(3, dtype=int)

for step in range(num_steps):

    current_time = (step + 1) * dt

    #calculate currents using previous spikes
    synaptic_currents = weights @ previous_spikes

    #combine external and synaptic currents
    total_currents = external_currents + synaptic_currents

    #initialise current spike vector
    current_spikes = np.zeros(3, dtype=int)

    #update all neurons using calculated currents
    for i, neuron in enumerate(neurons):

        spike, potential = neuron.step(
            total_currents[i], dt
        )

        current_spikes[i] = int(spike)

    #print results
    print(
        f"Step: {step + 1:02d} | "
        f"Time: {current_time:.3f} s | "
        f"Spike A: {current_spikes[0]} | "
        f"Spike B: {current_spikes[1]} | "
        f"Spike C: {current_spikes[2]}"
    )

    #store current spikes for next timestep
    previous_spikes = current_spikes.copy()

print("=" * 100)