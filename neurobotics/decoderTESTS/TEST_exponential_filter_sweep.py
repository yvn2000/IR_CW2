
import sys
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from neurobotics.archived_files.ExponentialFilterDecoder import ExponentialFilterDecoder


#define fixed experimental parameters
dt = 0.032
max_velocity = 6.28
reference_frequency = 31.25

#define time constants
time_constants = [
    0.01, 0.025, 0.05, 0.075, 0.1,
    0.15, 0.2, 0.3, 0.5, 1.0
]

#define incoming firing frequencies
frequencies = [
    0.0, 2.5, 5.0, 10.0,
    15.0, 20.0, 25.0, 31.25
]

#define experimental phases
rest_steps = 50
active_steps = 400
stop_steps = 200

total_steps = (
    rest_steps + active_steps + stop_steps
)

active_start = rest_steps
active_end = rest_steps + active_steps

#calculate common settling period
settling_steps = int(
    np.ceil(5 * max(time_constants) / dt)
)

steady_start = active_start + settling_steps

#define practical stopping thresholds
absolute_stop_threshold = 0.01 * max_velocity
relative_stop_fraction = 0.01

#create time axis
time = np.arange(1, total_steps + 1) * dt

#create directory for generated graphs
script_path = Path(__file__).resolve()

graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)

#initialise result storage
results = []
velocity_traces = {}


def generate_spikes(frequency):

    #initialise spike sequence
    spikes = np.zeros(
        total_steps,
        dtype=int
    )

    #initialise deterministic phase accumulator
    phase = 0.0

    #generate spikes during active phase
    for i in range(active_start, active_end):

        phase += frequency * dt

        if phase >= 1.0 - 1e-12:

            spikes[i] = 1

            phase = max(
                0.0,
                phase - 1.0
            )

    return spikes


def calculate_stop_latency(
    initial_velocity,
    stopping_velocities,
    threshold
):

    #check whether velocity is already below threshold
    if initial_velocity <= threshold:

        return 0.0

    #find first crossing of stopping threshold
    indices = np.where(
        stopping_velocities <= threshold
    )[0]

    if len(indices) > 0:

        return (indices[0] + 1) * dt

    #return missing value if threshold is never reached
    return np.nan


def run_experiment(tau, frequency, spikes):

    #create independent decoder
    decoder = ExponentialFilterDecoder(
        dt=dt,
        tau=tau,
        max_velocity=max_velocity
    )

    #initialise recording array
    velocities = np.zeros(total_steps)

    #process incoming spike train
    for i, spike in enumerate(spikes):

        firing_rate, activation, velocity = (
            decoder.step(spike)
        )

        velocities[i] = velocity

    #calculate target velocity
    target_velocity = (
        frequency / reference_frequency
    ) * max_velocity

    #extract experimental phases
    active_velocities = velocities[
        active_start:active_end
    ]

    steady_velocities = velocities[
        steady_start:active_end
    ]

    stopping_velocities = velocities[
        active_end:
    ]

    #calculate steady state metrics
    mean_velocity = np.mean(
        steady_velocities
    )

    velocity_std = np.std(
        steady_velocities
    )

    absolute_error = abs(
        mean_velocity - target_velocity
    )

    rmse = np.sqrt(
        np.mean(
            (steady_velocities - target_velocity) ** 2
        )
    )

    peak_to_peak = (
        np.max(steady_velocities)
        - np.min(steady_velocities)
    )

    maximum_velocity = np.max(
        active_velocities
    )

    #record velocity immediately before firing stops
    initial_stop_velocity = velocities[
        active_end - 1
    ]

    #calculate residual commanded wheel rotation
    residual_rotation = (
        np.sum(stopping_velocities) * dt
    )

    #initialise latency measurements
    rise_latency = np.nan
    absolute_stop_latency = np.nan
    relative_stop_latency = np.nan
    theoretical_stop_latency = np.nan

    if frequency > 0:

        #find first crossing of 90 percent target velocity
        rise_indices = np.where(
            active_velocities >= 0.9 * target_velocity
        )[0]

        if len(rise_indices) > 0:

            rise_latency = (
                rise_indices[0] + 1
            ) * dt

        #calculate absolute stopping latency
        absolute_stop_latency = (
            calculate_stop_latency(
                initial_stop_velocity,
                stopping_velocities,
                absolute_stop_threshold
            )
        )

        #calculate relative stopping latency
        if initial_stop_velocity > 0:

            relative_threshold = (
                relative_stop_fraction
                * initial_stop_velocity
            )

            relative_stop_latency = (
                calculate_stop_latency(
                    initial_stop_velocity,
                    stopping_velocities,
                    relative_threshold
                )
            )

            #calculate theoretical continuous decay time
            theoretical_stop_latency = (
                -tau * np.log(relative_stop_fraction)
            )

    #calculate measured incoming firing frequency
    measured_frequency = (
        np.sum(spikes[active_start:active_end])
        / (active_steps * dt)
    )

    #store experimental measurements
    result = {
        "tau": tau,
        "alpha": decoder.alpha,
        "frequency": frequency,
        "measured_frequency": measured_frequency,
        "target_velocity": target_velocity,
        "mean_velocity": mean_velocity,
        "absolute_error": absolute_error,
        "velocity_std": velocity_std,
        "rmse": rmse,
        "peak_to_peak": peak_to_peak,
        "maximum_velocity": maximum_velocity,
        "initial_stop_velocity": initial_stop_velocity,
        "rise_latency": rise_latency,
        "absolute_stop_latency": absolute_stop_latency,
        "relative_stop_latency": relative_stop_latency,
        "theoretical_stop_latency": theoretical_stop_latency,
        "residual_rotation": residual_rotation
    }

    return result, velocities


#run parameter sweep
for frequency in frequencies:

    spikes = generate_spikes(frequency)

    for tau in time_constants:

        result, velocities = run_experiment(
            tau,
            frequency,
            spikes
        )

        results.append(result)

        velocity_traces[
            (tau, frequency)
        ] = velocities


#print experimental configuration
print("=" * 180)
print("Exponential filter decoder parameter sweep")
print(f"Timestep: {dt:.3f} s")
print(f"Total duration: {total_steps * dt:.3f} s")
print(f"Settling duration: {settling_steps * dt:.3f} s")
print(f"Absolute stop threshold: {absolute_stop_threshold:.4f} rad/s")
print(f"Relative stop threshold: {relative_stop_fraction * 100:.1f}%")
print("=" * 180)

#print experimental results
for result in results:

    print(
        f"Tau: {result['tau']:5.3f} s | "
        f"Frequency: {result['frequency']:5.2f} Hz | "
        f"Target: {result['target_velocity']:.4f} | "
        f"Mean: {result['mean_velocity']:.4f} | "
        f"Error: {result['absolute_error']:.4f} | "
        f"Std: {result['velocity_std']:.4f} | "
        f"RMSE: {result['rmse']:.4f} | "
        f"Rise: {result['rise_latency']:.4f} s | "
        f"Abs stop: {result['absolute_stop_latency']:.4f} s | "
        f"Rel stop: {result['relative_stop_latency']:.4f} s | "
        f"Residual: {result['residual_rotation']:.4f} rad"
    )

print("=" * 180)


#save numerical results
csv_path = (
    script_path.parent
    / "exponential_filter_results.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


def get_metric(tau, frequency, metric):

    for result in results:

        if (
            result["tau"] == tau
            and result["frequency"] == frequency
        ):

            return result[metric]

    return np.nan


def save_graph(fig, filename):

    #apply layout and save graph
    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 velocity response over time
selected_taus = [
    0.01, 0.05, 0.1, 0.2, 0.5, 1.0
]

selected_frequencies = [
    5.0, 15.0, 25.0
]

fig, axes = plt.subplots(
    len(selected_frequencies),
    1,
    figsize=(15, 11),
    sharex=True,
    sharey=True
)

for ax, frequency in zip(
    axes,
    selected_frequencies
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

    for tau in selected_taus:

        ax.step(
            time,
            velocity_traces[(tau, frequency)],
            where="pre",
            label=f"Tau: {tau} s"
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

    ax.axvspan(
        steady_start * dt,
        active_end * dt,
        color="green",
        alpha=0.05
    )

    ax.set_title(
        f"Incoming frequency = {frequency} Hz"
    )

    ax.set_ylabel("Velocity (rad/s)")
    ax.grid(alpha=0.3)

axes[0].legend(ncol=4)
axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Exponential filter velocity response"
)

save_graph(
    fig,
    "01_velocity_response.png"
)


#graph 2 mean velocity accuracy
fig, ax = plt.subplots(
    figsize=(12, 7)
)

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

for tau in time_constants:

    values = [
        get_metric(
            tau,
            frequency,
            "mean_velocity"
        )
        for frequency in frequencies
    ]

    ax.plot(
        frequencies,
        values,
        marker="o",
        label=f"Tau: {tau} s"
    )

ax.set_xlabel("Incoming firing frequency (Hz)")
ax.set_ylabel("Mean decoded velocity (rad/s)")
ax.set_title("Steady state velocity accuracy")
ax.legend(ncol=2)
ax.grid(alpha=0.3)

save_graph(
    fig,
    "02_velocity_accuracy.png"
)


#graphs 3 to 5 steady state error metrics
metric_configurations = [
    (
        "absolute_error",
        "Absolute mean velocity error (rad/s)",
        "Absolute mean velocity error",
        "03_absolute_velocity_error.png"
    ),
    (
        "velocity_std",
        "Velocity standard deviation (rad/s)",
        "Steady state velocity variability",
        "04_velocity_variability.png"
    ),
    (
        "rmse",
        "Velocity RMSE (rad/s)",
        "Steady state velocity RMSE",
        "05_velocity_rmse.png"
    )
]

for metric, ylabel, title, filename in (
    metric_configurations
):

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for tau in time_constants:

        values = [
            get_metric(
                tau,
                frequency,
                metric
            )
            for frequency in frequencies
        ]

        ax.plot(
            frequencies,
            values,
            marker="o",
            label=f"Tau: {tau} s"
        )

    ax.set_xlabel("Incoming firing frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=2)
    ax.grid(alpha=0.3)

    save_graph(fig, filename)


#graph 6 response latency
fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 6)
)

latency_metrics = [
    (
        "rise_latency",
        "First crossing of 90% target"
    ),
    (
        "absolute_stop_latency",
        "Absolute stopping latency"
    ),
    (
        "relative_stop_latency",
        "Relative stopping latency"
    )
]

for ax, (metric, title) in zip(
    axes,
    latency_metrics
):

    for frequency in frequencies[1:]:

        values = [
            get_metric(
                tau,
                frequency,
                metric
            )
            for tau in time_constants
        ]

        ax.plot(
            time_constants,
            values,
            marker="o",
            label=f"{frequency} Hz"
        )

    ax.set_xlabel("Decoder time constant (s)")
    ax.set_ylabel("Latency (s)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

#plot theoretical relative stopping latency
theoretical_latencies = [
    -tau * np.log(relative_stop_fraction)
    for tau in time_constants
]

axes[2].plot(
    time_constants,
    theoretical_latencies,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Theoretical"
)

axes[2].legend()

fig.suptitle(
    "Exponential filter response latency"
)

save_graph(
    fig,
    "06_response_latency.png"
)


#graph 7 parameter comparison heatmaps
heatmap_metrics = [
    ("velocity_std", "Velocity standard deviation"),
    ("rmse", "Velocity RMSE"),
    ("rise_latency", "Rise latency (s)"),
    ("absolute_stop_latency", "Absolute stopping latency (s)"),
    ("relative_stop_latency", "Relative stopping latency (s)"),
    ("residual_rotation", "Residual wheel rotation (rad)")
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11)
)

for ax, (metric, title) in zip(
    axes.flat,
    heatmap_metrics
):

    matrix = np.array([
        [
            get_metric(
                tau,
                frequency,
                metric
            )
            for frequency in frequencies
        ]
        for tau in time_constants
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
        range(len(time_constants)),
        labels=time_constants
    )

    ax.set_xlabel("Incoming frequency (Hz)")
    ax.set_ylabel("Time constant (s)")
    ax.set_title(title)

    fig.colorbar(image, ax=ax)

fig.suptitle(
    "Exponential filter parameter comparison"
)

save_graph(
    fig,
    "07_parameter_heatmaps.png"
)


#graph 8 residual wheel rotation
fig, ax = plt.subplots(
    figsize=(12, 7)
)

for frequency in frequencies[1:]:

    values = [
        get_metric(
            tau,
            frequency,
            "residual_rotation"
        )
        for tau in time_constants
    ]

    ax.plot(
        time_constants,
        values,
        marker="o",
        label=f"{frequency} Hz"
    )

ax.set_xlabel("Decoder time constant (s)")
ax.set_ylabel("Residual commanded wheel rotation (rad)")
ax.set_title("Residual wheel rotation after firing stops")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "08_residual_wheel_rotation.png"
)


#graph 9 detailed stopping response
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

stop_time = (
    np.arange(0, stop_steps + 1) * dt
)

frequency = 15.0

for tau in selected_taus:

    stopping_trace = velocity_traces[
        (tau, frequency)
    ][active_end - 1:]

    axes[0].plot(
        stop_time,
        stopping_trace,
        label=f"Tau: {tau} s"
    )

    #normalise velocity by initial stopping velocity
    if stopping_trace[0] > 0:

        relative_trace = (
            stopping_trace / stopping_trace[0]
        )

        axes[1].plot(
            stop_time,
            relative_trace,
            label=f"Tau: {tau} s"
        )

axes[0].axhline(
    absolute_stop_threshold,
    color="black",
    linestyle="--",
    label="Absolute threshold"
)

axes[1].axhline(
    relative_stop_fraction,
    color="black",
    linestyle="--",
    label="Relative threshold"
)

axes[0].set_title("Absolute velocity decay")
axes[0].set_ylabel("Velocity (rad/s)")

axes[1].set_title("Relative velocity decay")
axes[1].set_ylabel("Remaining velocity fraction")

for ax in axes:

    ax.set_xlabel("Time after firing stops (s)")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Stopping response at 15 Hz"
)

save_graph(
    fig,
    "09_stopping_response.png"
)


#print saved file locations
print("Results saved to:", csv_path)
print("Graphs saved to:", graph_dir)
print("Total configurations:", len(results))

plt.show()
