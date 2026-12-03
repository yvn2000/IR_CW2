from LIF_neuron import LIFNeuron
from itertools import product

#experiment configuration
dt = 0.032

#synaptic weights
weight_a = 2.0
weight_b = 2.0
weight_c = -2.0

#create postsynaptic neuron
neuron_d = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#generate all possible incoming spike combinations
spike_combinations = list(product([0, 1], repeat=3))

#print experiment configuration
print("=" * 110)
print("Spatial summation experiment")
print(f"Timestep: {dt} seconds")
print(f"Weight A: {weight_a}")
print(f"Weight B: {weight_b}")
print(f"Weight C: {weight_c}")
print("=" * 110)

#test each spike combination independently
for spike_a, spike_b, spike_c in spike_combinations:

    #reset postsynaptic neuron
    neuron_d.reset()

    #calculate individual synaptic contributions
    current_a = weight_a * spike_a
    current_b = weight_b * spike_b
    current_c = weight_c * spike_c

    #calculate total postsynaptic input current
    total_current = current_a + current_b + current_c

    #update postsynaptic neuron
    spike_d, potential_d = neuron_d.step(total_current, dt)

    #print experiment results
    print(
        f"Spike A: {spike_a} | "
        f"Spike B: {spike_b} | "
        f"Spike C: {spike_c} | "
        f"Total current: {total_current:6.2f} | "
        f"Potential D: {potential_d:7.4f} | "
        f"Spike D: {spike_d}"
    )

print("=" * 110)