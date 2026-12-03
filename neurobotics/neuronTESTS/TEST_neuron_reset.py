from LIF_neuron import LIFNeuron
import math

#configure neuron parameters
dt = 0.032

neuron = LIFNeuron(
    tau=0.1,
    resistance=1.0,
    threshold=1.0,
    reset_potential=0.0
)

#print experiment title
print("=" * 80)
print("LIF neuron state reset experiment")
print("=" * 80)

#test 1 - reset positive membrane potential
print("\nTEST 1 - Positive potential reset")

for step in range(2):
    neuron.step(1.5, dt)

print(f"Before reset: {neuron.membrane_potential:.6f}")

neuron.reset()

print(f"After reset:  {neuron.membrane_potential:.6f}")

assert neuron.membrane_potential == 0.0

print("Result: PASSED")

#test 2 - reset negative membrane potential
print("\nTEST 2 - Negative potential reset")

for step in range(5):
    neuron.step(-1.0, dt)

print(f"Before reset: {neuron.membrane_potential:.6f}")

neuron.reset()

print(f"After reset:  {neuron.membrane_potential:.6f}")

assert neuron.membrane_potential == 0.0

print("Result: PASSED")

#test 3 - reproducibility after reset
print("\nTEST 3 - Reproducibility after reset")

def run_trial():
    potentials = []
    spikes = []

    for step in range(10):
        spike, potential_before_reset = neuron.step(1.5, dt)

        potentials.append(neuron.membrane_potential)
        spikes.append(spike)

    return potentials, spikes

#run first trial
neuron.reset()
potentials_a, spikes_a = run_trial()

#reset neuron and repeat identical trial
neuron.reset()
potentials_b, spikes_b = run_trial()

#compare membrane potentials
potentials_match = all(
    math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    for a, b in zip(potentials_a, potentials_b)
)

#compare spike sequences
spikes_match = spikes_a == spikes_b

#print comparison results
print(f"Trial A potentials: {[round(v, 4) for v in potentials_a]}")
print(f"Trial B potentials: {[round(v, 4) for v in potentials_b]}")

print(f"Trial A spikes: {spikes_a}")
print(f"Trial B spikes: {spikes_b}")

print(f"Potentials match: {potentials_match}")
print(f"Spikes match: {spikes_match}")

assert potentials_match
assert spikes_match

print("Result: PASSED")

#print final result
print("=" * 80)
print("All neuron reset tests passed")
print("=" * 80)