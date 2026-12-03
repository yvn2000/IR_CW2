import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

from neurobotics.archived_files.ExponentialFilterDecoder import ExponentialFilterDecoder


#create graph output directory
graph_directory = (
    Path(__file__).resolve().parent
    / f"GRAPHS_{Path(__file__).stem}"
)

graph_directory.mkdir(
    parents=True,
    exist_ok=True
)

#experiment configuration
dt = 0.032
tau = 0.1
max_velocity = 6.28

#create decoder
decoder = ExponentialFilterDecoder(
    dt=dt,
    tau=tau,
    max_velocity=max_velocity
)

#define experimental spike sequence
spikes = [
    0, 0, 0, 0, 0,
    1, 1, 1, 1, 1,
    0, 0, 0, 0, 0
]

#initialise recording arrays
firing_rates = []
activations = []
velocities = []

#print experiment configuration
print("=" * 110)
print("Exponential filter decoder validation")
print(f"Timestep: {dt:.3f} s")
print(f"Time constant: {tau:.3f} s")
print(f"Decay factor: {decoder.alpha:.6f}")
print("=" * 110)

#run experiment
for step, spike in enumerate(spikes):

    firing_rate, activation, velocity = decoder.step(
        spike
    )

    #record decoder outputs
    firing_rates.append(firing_rate)
    activations.append(activation)
    velocities.append(velocity)

    #print current results
    print(
        f"Step: {step + 1:2d} | "
        f"Spike: {spike} | "
        f"Rate: {firing_rate:8.4f} Hz | "
        f"Activation: {activation:.6f} | "
        f"Velocity: {velocity:.4f} rad/s"
    )

print("=" * 110)

#validate decoder reset
print(
    f"Activation before reset: "
    f"{decoder.activation:.6f}"
)

decoder.reset()

print(
    f"Activation after reset: "
    f"{decoder.activation:.6f}"
)

print("=" * 110)

#create time axis
times = (
    np.arange(1, len(spikes) + 1) * dt
)

#create validation graphs
fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 11),
    sharex=True
)

#plot input spikes
axes[0].stem(times, spikes)
axes[0].set_ylabel("Spike")
axes[0].set_title("Input spike sequence")
axes[0].set_ylim(-0.1, 1.1)

#plot filtered firing rate
axes[1].plot(
    times,
    firing_rates,
    marker="o"
)

axes[1].set_ylabel("Firing rate (Hz)")
axes[1].set_title("Filtered firing rate")
axes[1].set_ylim(0, 33)

#plot filtered activation
axes[2].plot(
    times,
    activations,
    marker="o"
)

axes[2].set_ylabel("Activation")
axes[2].set_title("Filtered activation")
axes[2].set_ylim(0, 1.05)

#plot motor velocity
axes[3].plot(
    times,
    velocities,
    marker="o"
)

axes[3].set_ylabel("Velocity (rad/s)")
axes[3].set_xlabel("Time (s)")
axes[3].set_title("Decoded motor velocity")
axes[3].set_ylim(0, 6.5)

#configure graph formatting
for ax in axes:

    ax.axvspan(
        5 * dt,
        10 * dt,
        alpha=0.1,
        color="green"
    )

    ax.grid(alpha=0.3)

fig.suptitle(
    "Exponential filter decoder validation"
)

plt.tight_layout()

#save generated graph
plt.savefig(
    graph_directory
    / "exponential_filter_validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()