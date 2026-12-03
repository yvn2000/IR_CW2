import sys
sys.path.insert(0, "../")


import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from SlidingWindowDecoder import SlidingWindowDecoder


#define experimental parameters
dt = 0.032
max_velocity = 6.28
reference_frequency = 31.25

window_sizes = [1, 3, 5, 10, 15, 20, 30, 40, 60]

frequencies = [
    0.0, 2.5, 5.0, 10.0,
    15.0, 20.0, 25.0, 31.25
]

rest_steps = 50
active_steps = 200
stop_steps = 70

total_steps = rest_steps + active_steps + stop_steps

active_start = rest_steps
active_end = rest_steps + active_steps

time = np.arange(1, total_steps + 1) * dt

#create directory for generated graphs
script_path = Path(__file__).resolve()
graph_dir = script_path.parent / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)

#store experimental results
results = []
velocity_traces = {}


def generate_spikes(frequency):

    #initialise spike sequence
    spikes = np.zeros(total_steps, dtype=int)

    #initialise deterministic phase accumulator
    phase = 0.0

    #generate spikes during active phase
    for i in range(active_start, active_end):

        phase += frequency * dt

        if phase >= 1.0 - 1e-12:

            spikes[i] = 1
            phase = max(0.0, phase - 1.0)

    return spikes


def run_experiment(window_steps, frequency, spikes):

    #create independent decoder
    decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    #store decoded motor velocities
    velocities = []

    #process incoming spike train
    for spike in spikes:

        velocity, firing_rate, activation = decoder.step(spike)

        velocities.append(velocity)

    velocities = np.array(velocities)

    #calculate ideal motor velocity
    target_velocity = (
        frequency / reference_frequency
    ) * max_velocity

    #use common steady state region for all windows
    steady_start = active_start + max(window_sizes)

    steady_velocities = velocities[
        steady_start:active_end
    ]

    #calculate steady state metrics
    mean_velocity = np.mean(steady_velocities)

    velocity_std = np.std(steady_velocities)

    absolute_error = abs(
        mean_velocity - target_velocity
    )

    rmse = np.sqrt(
        np.mean(
            (steady_velocities - target_velocity) ** 2
        )
    )

    #calculate peak to peak velocity fluctuation
    peak_to_peak = (
        np.max(steady_velocities)
        - np.min(steady_velocities)
    )

    #initialise latency measurements
    rise_latency = np.nan
    stop_latency = np.nan

    if frequency > 0:

        #find first crossing of 90 percent target velocity
        active_velocities = velocities[
            active_start:active_end
        ]

        rise_indices = np.where(
            active_velocities >= 0.9 * target_velocity
        )[0]

        if len(rise_indices) > 0:

            rise_latency = (
                rise_indices[0] + 1
            ) * dt

        #measure time until decoder returns to zero
        stopping_velocities = velocities[active_end:]

        if velocities[active_end - 1] <= 1e-12:

            stop_latency = 0.0

        else:

            stop_indices = np.where(
                stopping_velocities <= 1e-12
            )[0]

            if len(stop_indices) > 0:

                stop_latency = (
                    stop_indices[0] + 1
                ) * dt

    #calculate measured input firing frequency
    measured_frequency = (
        np.sum(spikes[active_start:active_end])
        / (active_steps * dt)
    )

    #store configuration results
    result = {
        "window_steps": window_steps,
        "window_duration": window_steps * dt,
        "frequency": frequency,
        "measured_frequency": measured_frequency,
        "target_velocity": target_velocity,
        "mean_velocity": mean_velocity,
        "absolute_error": absolute_error,
        "velocity_std": velocity_std,
        "rmse": rmse,
        "peak_to_peak": peak_to_peak,
        "rise_latency": rise_latency,
        "stop_latency": stop_latency
    }

    return result, velocities


#run parameter sweep
for frequency in frequencies:

    spikes = generate_spikes(frequency)

    for window_steps in window_sizes:

        result, velocities = run_experiment(
            window_steps,
            frequency,
            spikes
        )

        results.append(result)

        velocity_traces[
            (window_steps, frequency)
        ] = velocities


#print experimental results
print("=" * 150)
print("Sliding window decoder parameter sweep")
print("=" * 150)

for result in results:

    print(
        f"Window: {result['window_steps']:2d} | "
        f"Frequency: {result['frequency']:5.2f} Hz | "
        f"Target: {result['target_velocity']:.4f} | "
        f"Mean: {result['mean_velocity']:.4f} | "
        f"Error: {result['absolute_error']:.4f} | "
        f"Std: {result['velocity_std']:.4f} | "
        f"RMSE: {result['rmse']:.4f} | "
        f"Rise: {result['rise_latency']:.4f} s | "
        f"Stop: {result['stop_latency']:.4f} s"
    )

print("=" * 150)

#save numerical results
csv_path = script_path.parent / "sliding_window_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


def get_metric(window_steps, frequency, metric):

    for result in results:

        if (
            result["window_steps"] == window_steps
            and result["frequency"] == frequency
        ):

            return result[metric]

    return np.nan


#graph 1 velocity response over time
selected_windows = [1, 5, 10, 20, 40, 60]
selected_frequencies = [5.0, 15.0, 25.0]

fig, axes = plt.subplots(
    len(selected_frequencies),
    1,
    figsize=(15, 10),
    sharex=True,
    sharey=True
)

for ax, frequency in zip(
    axes, selected_frequencies
):

    target_velocity = (
        frequency / reference_frequency
    ) * max_velocity

    target_trace = np.zeros(total_steps)

    target_trace[
        active_start:active_end
    ] = target_velocity

    ax.step(
        time,
        target_trace,
        where="pre",
        color="black",
        linestyle="--",
        label="Target velocity"
    )

    for window_steps in selected_windows:

        ax.step(
            time,
            velocity_traces[
                (window_steps, frequency)
            ],
            where="pre",
            label=f"Window: {window_steps}"
        )

    ax.axvline(
        active_start * dt,
        color="grey",
        linestyle=":"
    )

    ax.axvline(
        active_end * dt,
        color="grey",
        linestyle=":"
    )

    ax.set_title(
        f"Incoming frequency = {frequency} Hz"
    )

    ax.set_ylabel("Velocity (rad/s)")
    ax.grid(alpha=0.3)

axes[0].legend(ncol=4)
axes[-1].set_xlabel("Time (s)")

fig.suptitle("Sliding window velocity response")
fig.tight_layout()

fig.savefig(
    graph_dir / "01_velocity_response.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 2 mean velocity accuracy
fig, ax = plt.subplots(figsize=(12, 7))

ideal_velocities = [
    frequency / reference_frequency * max_velocity
    for frequency in frequencies
]

ax.plot(
    frequencies,
    ideal_velocities,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Ideal velocity"
)

for window_steps in window_sizes:

    values = [
        get_metric(
            window_steps,
            frequency,
            "mean_velocity"
        )
        for frequency in frequencies
    ]

    ax.plot(
        frequencies,
        values,
        marker="o",
        label=f"Window: {window_steps}"
    )

ax.set_xlabel("Incoming firing frequency (Hz)")
ax.set_ylabel("Mean decoded velocity (rad/s)")
ax.set_title("Steady state velocity accuracy")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    graph_dir / "02_velocity_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 3 absolute mean error
fig, ax = plt.subplots(figsize=(12, 7))

for window_steps in window_sizes:

    values = [
        get_metric(
            window_steps,
            frequency,
            "absolute_error"
        )
        for frequency in frequencies
    ]

    ax.plot(
        frequencies,
        values,
        marker="o",
        label=f"Window: {window_steps}"
    )

ax.set_xlabel("Incoming firing frequency (Hz)")
ax.set_ylabel("Absolute mean velocity error (rad/s)")
ax.set_title("Absolute mean velocity error")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    graph_dir / "03_absolute_velocity_error.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 4 velocity standard deviation
fig, ax = plt.subplots(figsize=(12, 7))

for window_steps in window_sizes:

    values = [
        get_metric(
            window_steps,
            frequency,
            "velocity_std"
        )
        for frequency in frequencies
    ]

    ax.plot(
        frequencies,
        values,
        marker="o",
        label=f"Window: {window_steps}"
    )

ax.set_xlabel("Incoming firing frequency (Hz)")
ax.set_ylabel("Velocity standard deviation (rad/s)")
ax.set_title("Steady state velocity variability")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    graph_dir / "04_velocity_variability.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 5 root mean squared error
fig, ax = plt.subplots(figsize=(12, 7))

for window_steps in window_sizes:

    values = [
        get_metric(
            window_steps,
            frequency,
            "rmse"
        )
        for frequency in frequencies
    ]

    ax.plot(
        frequencies,
        values,
        marker="o",
        label=f"Window: {window_steps}"
    )

ax.set_xlabel("Incoming firing frequency (Hz)")
ax.set_ylabel("Velocity RMSE (rad/s)")
ax.set_title("Steady state velocity RMSE")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    graph_dir / "05_velocity_rmse.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 6 rise and stopping latency
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

window_durations = np.array(window_sizes) * dt

for frequency in frequencies[1:]:

    rise_values = [
        get_metric(
            window_steps,
            frequency,
            "rise_latency"
        )
        for window_steps in window_sizes
    ]

    stop_values = [
        get_metric(
            window_steps,
            frequency,
            "stop_latency"
        )
        for window_steps in window_sizes
    ]

    axes[0].plot(
        window_durations,
        rise_values,
        marker="o",
        label=f"{frequency} Hz"
    )

    axes[1].plot(
        window_durations,
        stop_values,
        marker="o",
        label=f"{frequency} Hz"
    )

axes[0].set_title("First crossing of 90% target")
axes[1].set_title("Time to return to zero")

for ax in axes:

    ax.set_xlabel("Window duration (s)")
    ax.set_ylabel("Latency (s)")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("Sliding window response latency")
fig.tight_layout()

fig.savefig(
    graph_dir / "06_response_latency.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 7 parameter comparison heatmaps
metrics = [
    ("velocity_std", "Velocity standard deviation"),
    ("rmse", "Velocity RMSE"),
    ("rise_latency", "Rise latency (s)"),
    ("stop_latency", "Stopping latency (s)")
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, (metric, title) in zip(
    axes.flat, metrics
):

    matrix = np.array([
        [
            get_metric(
                window_steps,
                frequency,
                metric
            )
            for frequency in frequencies
        ]
        for window_steps in window_sizes
    ])

    image = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        cmap="viridis"
    )

    ax.set_xticks(
        range(len(frequencies)),
        labels=frequencies
    )

    ax.set_yticks(
        range(len(window_sizes)),
        labels=window_sizes
    )

    ax.set_xlabel("Incoming frequency (Hz)")
    ax.set_ylabel("Window size (steps)")
    ax.set_title(title)

    fig.colorbar(image, ax=ax)

fig.suptitle("Sliding window parameter comparison")
fig.tight_layout()

fig.savefig(
    graph_dir / "07_parameter_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)


#print saved file locations
print("Results saved to:", csv_path)
print("Graphs saved to:", graph_dir)
print("Total configurations:", len(results))

plt.show()
