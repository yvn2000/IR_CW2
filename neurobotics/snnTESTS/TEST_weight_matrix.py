import numpy as np

#define synaptic weight matrix
weights = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [2.0, 2.0, -2.0, 0.0]
])

#define experimental spike vectors
spike_patterns = [
    [0, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
    [1, 0, 0, 0],
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [1, 1, 1, 0]
]

#print weight matrix
print("=" * 80)
print("Synaptic weight matrix experiment")
print("=" * 80)
print("Weight matrix:")
print(weights)
print("=" * 80)

#test each spike pattern
for pattern in spike_patterns:

    #convert spike pattern into numpy array
    spikes = np.array(pattern)

    #calculate synaptic currents for all neurons
    #@ performs matrix multiplication
    synaptic_currents = weights @ spikes

    #print results
    print(
        f"Spikes: {spikes} | "
        f"Synaptic currents: {synaptic_currents} | "
        f"Current D: {synaptic_currents[3]:.2f}"
    )

print("=" * 80)