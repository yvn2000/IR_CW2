from LIF_neuron import LIFNeuron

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

#define experimental spike sequences
experiments = {
    "Trial A - Simultaneous excitation": [
        (1, 1, 0)
    ],

    "Trial B - Successive excitation": [
        (1, 0, 0),
        (0, 1, 0)
    ],

    "Trial C - Delayed excitation": [
        (1, 0, 0),
        (0, 0, 0),
        (0, 1, 0)
    ],

    "Trial D - Interrupted by inhibition": [
        (1, 0, 0),
        (0, 0, 1),
        (0, 1, 0)
    ]
}

#print experiment configuration
print("=" * 110)
print("Combined spatial and temporal summation experiment")
print(f"Timestep: {dt} seconds")
print(f"Weight A: {weight_a}")
print(f"Weight B: {weight_b}")
print(f"Weight C: {weight_c}")
print("=" * 110)

#run each experiment independently
for experiment_name, spike_sequence in experiments.items():

    #reset neuron before each trial
    neuron_d.reset()

    #initialise spike counter
    total_spikes = 0

    print(experiment_name)
    print("-" * 110)

    #process incoming spikes over time
    for step, (spike_a, spike_b, spike_c) in enumerate(spike_sequence):

        #calculate simulation time
        current_time = (step + 1) * dt

        #calculate total synaptic current
        total_current = (
            weight_a * spike_a
            + weight_b * spike_b
            + weight_c * spike_c
        )

        #update postsynaptic neuron
        spike_d, potential_d = neuron_d.step(total_current, dt)

        #count generated spikes
        total_spikes += spike_d

        #print timestep results
        print(
            f"Time: {current_time:.3f} s | "
            f"Spike A: {spike_a} | "
            f"Spike B: {spike_b} | "
            f"Spike C: {spike_c} | "
            f"Current: {total_current:6.2f} | "
            f"Potential D: {potential_d:8.6f} | "
            f"Spike D: {spike_d}"
        )

    print(f"Total postsynaptic spikes: {total_spikes}")
    print("=" * 110)