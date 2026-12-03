import sys
from pathlib import Path
from itertools import product

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from BidirectionalMotorDecoder import BidirectionalMotorDecoder


dt = 0.032
window_steps = 10
max_velocity = 6.28
reference_frequency = 31.25

decoder = BidirectionalMotorDecoder(
    window_steps=window_steps,
    dt=dt,
    reference_frequency=reference_frequency,
    max_velocity=max_velocity
)

tolerance = 1e-9

print("=" * 110)
print("TEST A: Exhaustive binary motor neuron combinations")
print("=" * 110)

passed = 0

#test all sixteen binary combinations
for lf, lr, rf, rr in product([0, 1], repeat=4):

    #reset between independent configurations
    decoder.reset()

    #fill the entire window with the selected spike pattern
    for _ in range(window_steps):
        left, right, diagnostics = decoder.step(
            lf, lr, rf, rr
        )

    #calculate theoretical wheel velocities
    expected_left = max_velocity * (lf - lr)
    expected_right = max_velocity * (rf - rr)

    #compare measured and theoretical values
    correct = (
        abs(left - expected_left) < tolerance
        and abs(right - expected_right) < tolerance
    )

    if correct:
        passed += 1

    print(
        f"LF: {lf} | LR: {lr} | RF: {rf} | RR: {rr}"
        f" | Left: {left:+.4f}"
        f" | Right: {right:+.4f}"
        f" | {'PASS' if correct else 'FAIL'}"
    )

print(f"\nPassed: {passed}/16")


print("\n" + "=" * 110)
print("TEST B: Exhaustive intermediate activation combinations")
print("=" * 110)

passed = 0
total = 0
max_error = 0.0
minimum_velocity = float("inf")
maximum_velocity = float("-inf")

#test every possible spike count in the ten step window
for lf, lr, rf, rr in product(
    range(window_steps + 1),
    repeat=4
):

    decoder.reset()

    #generate the required spike count for each motor neuron
    for step in range(window_steps):
        left, right, diagnostics = decoder.step(
            int(step < lf),
            int(step < lr),
            int(step < rf),
            int(step < rr)
        )

    #calculate expected signed velocities
    expected_left = max_velocity * (lf - lr) / window_steps
    expected_right = max_velocity * (rf - rr) / window_steps

    left_error = abs(left - expected_left)
    right_error = abs(right - expected_right)

    max_error = max(max_error, left_error, right_error)

    minimum_velocity = min(minimum_velocity, left, right)
    maximum_velocity = max(maximum_velocity, left, right)

    correct = (
        left_error < tolerance
        and right_error < tolerance
        and -max_velocity <= left <= max_velocity
        and -max_velocity <= right <= max_velocity
    )

    total += 1

    if correct:
        passed += 1

print(f"Configurations tested: {total}")
print(f"Configurations passed: {passed}")
print(f"Maximum absolute error: {max_error:.12e}")
print(f"Minimum wheel velocity: {minimum_velocity:.4f}")
print(f"Maximum wheel velocity: {maximum_velocity:.4f}")


print("\n" + "=" * 110)
print("TEST C: Forward to reverse transition")
print("=" * 110)

decoder.reset()

#establish maximum forward activity
for _ in range(window_steps):
    left, right, diagnostics = decoder.step(1, 0, 1, 0)

print(f"Initial velocity: {left:+.4f} rad/s")

#switch directly to maximum reverse activity
for step in range(window_steps):
    left, right, diagnostics = decoder.step(0, 1, 0, 1)

    expected = max_velocity * (
        1 - 2 * (step + 1) / window_steps
    )

    print(
        f"Step: {step + 1:2d}"
        f" | Time: {(step + 1) * dt:.3f} s"
        f" | Left: {left:+.4f}"
        f" | Right: {right:+.4f}"
        f" | Expected: {expected:+.4f}"
    )


print("\n" + "=" * 110)
print("TEST D: Independent wheel control")
print("=" * 110)

decoder.reset()

#establish forward motion on both wheels
for _ in range(window_steps):
    left, right, diagnostics = decoder.step(1, 0, 1, 0)

#reverse the left wheel while maintaining the right wheel
for step in range(window_steps):
    left, right, diagnostics = decoder.step(0, 1, 1, 0)

    print(
        f"Step: {step + 1:2d}"
        f" | Left: {left:+.4f}"
        f" | Right: {right:+.4f}"
    )


print("\n" + "=" * 110)
print("TEST E: Reset validation")
print("=" * 110)

decoder.reset()

left, right, diagnostics = decoder.step(0, 0, 0, 0)

print(f"Left velocity after reset: {left:.6f}")
print(f"Right velocity after reset: {right:.6f}")

reset_passed = (
    abs(left) < tolerance
    and abs(right) < tolerance
    and all(
        abs(value) < tolerance
        for value in diagnostics.values()
    )
)

print(f"Reset validation: {'PASS' if reset_passed else 'FAIL'}")