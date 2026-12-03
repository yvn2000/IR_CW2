import sys
sys.path.insert(0, "../")


from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from SlidingWindowDecoder import SlidingWindowDecoder


#define decoder parameters
dt = 0.032
window_steps = 5

#create decoder
decoder = SlidingWindowDecoder(
    window_steps=window_steps,
    dt=dt,
    reference_frequency=31.25,
    max_velocity=6.28
)

#define controlled spike sequence
spike_sequence = [
    0, 0, 0, 0, 0,
    1, 1, 1, 1, 1,
    0, 0, 0, 0, 0
]

print("=" * 100)
print("Sliding window decoder validation")
print("=" * 100)

#process each spike
for i, spike in enumerate(spike_sequence):

    velocity, firing_rate, activation = decoder.step(spike)

    print(
        f"Step: {i + 1:2d} | "
        f"Spike: {spike} | "
        f"Window: {list(decoder.spike_history)} | "
        f"Rate: {firing_rate:6.2f} Hz | "
        f"Activation: {activation:.2f} | "
        f"Velocity: {velocity:.4f} rad/s"
    )

#verify decoder reset
decoder.step(1)

print("=" * 100)
print("Window before reset:", list(decoder.spike_history))

decoder.reset()

print("Window after reset: ", list(decoder.spike_history))
print("=" * 100)
