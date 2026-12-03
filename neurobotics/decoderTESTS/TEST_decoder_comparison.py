
import sys
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from SlidingWindowDecoder import SlidingWindowDecoder
from neurobotics.archived_files.ExponentialFilterDecoder import ExponentialFilterDecoder


#define fixed parameters
dt = 0.032
max_velocity = 6.28
reference_frequency = 1.0 / dt

absolute_stop_threshold = 0.01 * max_velocity
relative_stop_fraction = 0.01
accuracy_tolerance = 0.10

frequencies = [
    0.0, 2.5, 5.0, 10.0,
    15.0, 20.0, 25.0, 31.25
]

window_sizes = [
    3, 5, 10, 15, 20, 30, 40, 60
]

original_taus = [
    0.01, 0.025, 0.05, 0.075, 0.1,
    0.15, 0.2, 0.3, 0.5, 1.0
]

irregular_frequencies = [
    2.5, 5.0, 10.0, 15.0, 25.0
]

repetitions = 30
rng = np.random.default_rng(42)

#create output directory
script_path = Path(__file__).resolve()

graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)


def equivalent_tau(window_steps):

    #calculate equivalent exponential time constant
    return dt / np.log(
        (window_steps + 1)
        / (window_steps - 1)
    )


#create decoder configurations
configurations = [
    {
        "name": "SW_1",
        "method": "SW",
        "parameter": 1,
        "pair": 1
    }
]

for window_steps in window_sizes:

    configurations.append({
        "name": f"SW_{window_steps}",
        "method": "SW",
        "parameter": window_steps,
        "pair": window_steps
    })

    configurations.append({
        "name": f"EF_match_{window_steps}",
        "method": "EF",
        "parameter": equivalent_tau(window_steps),
        "pair": window_steps
    })

for tau in original_taus:

    configurations.append({
        "name": f"EF_{tau:g}",
        "method": "EF",
        "parameter": tau,
        "pair": None
    })

config_lookup = {
    config["name"]: config
    for config in configurations
}


def create_decoder(config):

    #create independent decoder instance
    if config["method"] == "SW":

        return SlidingWindowDecoder(
            window_steps=int(config["parameter"]),
            dt=dt,
            reference_frequency=reference_frequency,
            max_velocity=max_velocity
        )

    return ExponentialFilterDecoder(
        dt=dt,
        tau=config["parameter"],
        max_velocity=max_velocity
    )


def run_decoder(config, spikes):

    #create decoder with empty internal state
    decoder = create_decoder(config)

    velocities = np.zeros(len(spikes))

    #process identical incoming spikes
    for i, spike in enumerate(spikes):

        if config["method"] == "SW":

            velocity, firing_rate, activation = (
                decoder.step(spike)
            )

        else:

            firing_rate, activation, velocity = (
                decoder.step(spike)
            )

        velocities[i] = velocity

    return velocities


def generate_deterministic_spikes(
    frequency_profile
):

    #initialise spike sequence
    spikes = np.zeros(
        len(frequency_profile),
        dtype=int
    )

    phase = 0.0

    #generate spikes from time varying frequency
    for i, frequency in enumerate(
        frequency_profile
    ):

        phase += frequency * dt

        if phase >= 1.0 - 1e-12:

            spikes[i] = 1

            phase = max(
                0.0,
                phase - 1.0
            )

    return spikes


def generate_irregular_spikes(
    frequency_profile
):

    #calculate spike probability per timestep
    probabilities = np.clip(
        frequency_profile * dt,
        0.0,
        1.0
    )

    #generate independent random spikes
    random_values = rng.random(
        len(frequency_profile)
    )

    return (
        random_values < probabilities
    ).astype(int)


def frequency_to_velocity(frequency):

    return (
        np.asarray(frequency)
        / reference_frequency
        * max_velocity
    )


def calculate_rmse(values, target):

    return np.sqrt(
        np.mean(
            (values - target) ** 2
        )
    )


def calculate_accuracy_percentage(
    values,
    target
):

    #calculate allowed velocity deviation
    tolerance = np.where(
        np.asarray(target) > 0,
        accuracy_tolerance * np.abs(target),
        absolute_stop_threshold
    )

    #calculate percentage inside tolerance band
    return 100.0 * np.mean(
        np.abs(values - target) <= tolerance
    )


def calculate_stop_latency(
    initial_velocity,
    stopping_velocities,
    threshold
):

    #return zero if already below threshold
    if initial_velocity <= threshold:

        return 0.0

    #find first timestep below threshold
    indices = np.where(
        stopping_velocities <= threshold
    )[0]

    if len(indices) == 0:

        return np.nan

    return (indices[0] + 1) * dt


def calculate_rise_latency(
    active_velocities,
    target_velocity
):

    #ignore zero target activity
    if target_velocity <= 0:

        return np.nan

    #find first crossing of 90 percent target
    indices = np.where(
        active_velocities >= 0.9 * target_velocity
    )[0]

    if len(indices) == 0:

        return np.nan

    return (indices[0] + 1) * dt


def configuration_fields(config):

    #store common configuration information
    return {
        "name": config["name"],
        "method": config["method"],
        "parameter": config["parameter"],
        "pair": config["pair"]
    }


def save_csv(filename, rows):

    #save experimental measurements
    path = script_path.parent / filename

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def save_graph(fig, filename):

    #save graph before displaying
    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def average_metric(rows, name, metric):

    #extract valid measurements
    values = [
        row[metric]
        for row in rows
        if row["name"] == name
        and np.isfinite(row[metric])
    ]

    if not values:

        return np.nan

    return np.mean(values)


#initialise experimental result storage
constant_results = []
dynamic_results = []
burst_results = []
irregular_results = []

constant_traces = {}
dynamic_traces = {}
burst_traces = {}
irregular_traces = {}


#test a constant deterministic firing
print("=" * 100)
print("Test A: Constant firing")
print("=" * 100)

rest_steps = 50
active_steps = 400
stop_steps = 200

active_start = rest_steps
active_end = rest_steps + active_steps

total_steps = (
    rest_steps + active_steps + stop_steps
)

settling_steps = int(
    np.ceil(5.0 / dt)
)

steady_start = (
    active_start + settling_steps
)

constant_time = (
    np.arange(1, total_steps + 1) * dt
)

for frequency in frequencies:

    #construct constant frequency profile
    profile = np.zeros(total_steps)

    profile[
        active_start:active_end
    ] = frequency

    spikes = generate_deterministic_spikes(
        profile
    )

    target_velocity = float(
        frequency_to_velocity(frequency)
    )

    for config in configurations:

        velocities = run_decoder(
            config,
            spikes
        )

        steady = velocities[
            steady_start:active_end
        ]

        active = velocities[
            active_start:active_end
        ]

        stopping = velocities[
            active_end:
        ]

        initial_stop_velocity = velocities[
            active_end - 1
        ]

        mean_velocity = np.mean(steady)

        absolute_stop_latency = np.nan
        relative_stop_latency = np.nan

        if frequency > 0:

            absolute_stop_latency = (
                calculate_stop_latency(
                    initial_stop_velocity,
                    stopping,
                    absolute_stop_threshold
                )
            )

            if initial_stop_velocity > 0:

                relative_stop_latency = (
                    calculate_stop_latency(
                        initial_stop_velocity,
                        stopping,
                        initial_stop_velocity
                        * relative_stop_fraction
                    )
                )

        row = configuration_fields(config)

        row.update({
            "frequency": frequency,
            "target_velocity": target_velocity,
            "mean_velocity": mean_velocity,
            "absolute_error": abs(
                mean_velocity - target_velocity
            ),
            "velocity_std": np.std(steady),
            "rmse": calculate_rmse(
                steady,
                target_velocity
            ),
            "accuracy_percentage":
                calculate_accuracy_percentage(
                    steady,
                    target_velocity
                ),
            "peak_to_peak": np.ptp(steady),
            "rise_latency":
                calculate_rise_latency(
                    active,
                    target_velocity
                ),
            "absolute_stop_latency":
                absolute_stop_latency,
            "relative_stop_latency":
                relative_stop_latency,
            "residual_rotation":
                np.sum(stopping) * dt
        })

        constant_results.append(row)

        constant_traces[
            (config["name"], frequency)
        ] = velocities

print(
    "Configurations completed:",
    len(constant_results)
)


#test b changing firing frequency
print("=" * 100)
print("Test B: Changing firing frequency")
print("=" * 100)

dynamic_profile = np.concatenate([
    np.zeros(50),
    np.full(100, 5.0),
    np.full(100, 20.0),
    np.full(100, 25.0),
    np.full(100, 10.0),
    np.zeros(200)
])

dynamic_time = (
    np.arange(
        1,
        len(dynamic_profile) + 1
    ) * dt
)

dynamic_spikes = (
    generate_deterministic_spikes(
        dynamic_profile
    )
)

dynamic_target = frequency_to_velocity(
    dynamic_profile
)

dynamic_start = 50
dynamic_end = 450

for config in configurations:

    velocities = run_decoder(
        config,
        dynamic_spikes
    )

    #extract changing frequency interval
    active = velocities[
        dynamic_start:dynamic_end
    ]

    active_target = dynamic_target[
        dynamic_start:dynamic_end
    ]

    #include stopping response in tracking error
    full_response = velocities[
        dynamic_start:
    ]

    full_target = dynamic_target[
        dynamic_start:
    ]

    stopping = velocities[
        dynamic_end:
    ]

    initial_stop_velocity = velocities[
        dynamic_end - 1
    ]

    row = configuration_fields(config)

    row.update({
        "dynamic_rmse": calculate_rmse(
            active,
            active_target
        ),
        "full_response_rmse": calculate_rmse(
            full_response,
            full_target
        ),
        "dynamic_mae": np.mean(
            np.abs(active - active_target)
        ),
        "accuracy_percentage":
            calculate_accuracy_percentage(
                active,
                active_target
            ),
        "absolute_stop_latency":
            calculate_stop_latency(
                initial_stop_velocity,
                stopping,
                absolute_stop_threshold
            ),
        "residual_rotation":
            np.sum(stopping) * dt
    })

    dynamic_results.append(row)

    dynamic_traces[
        config["name"]
    ] = velocities

print(
    "Configurations completed:",
    len(dynamic_results)
)


#test c short bursts
print("=" * 100)
print("Test C: Short bursts")
print("=" * 100)

burst_lengths = [2, 4, 8, 16]

burst_rest_steps = 50
burst_stop_steps = 300

for burst_steps in burst_lengths:

    #create isolated maximum frequency burst
    spikes = np.concatenate([
        np.zeros(
            burst_rest_steps,
            dtype=int
        ),
        np.ones(
            burst_steps,
            dtype=int
        ),
        np.zeros(
            burst_stop_steps,
            dtype=int
        )
    ])

    burst_start = burst_rest_steps

    burst_end = (
        burst_start + burst_steps
    )

    ideal_rotation = (
        burst_steps * max_velocity * dt
    )

    for config in configurations:

        velocities = run_decoder(
            config,
            spikes
        )

        during_burst = velocities[
            burst_start:burst_end
        ]

        after_burst = velocities[
            burst_end:
        ]

        active_rotation = (
            np.sum(during_burst) * dt
        )

        residual_rotation = (
            np.sum(after_burst) * dt
        )

        total_rotation = (
            active_rotation
            + residual_rotation
        )

        #calculate theoretical burst peak
        if config["method"] == "SW":

            theoretical_peak = (
                max_velocity
                * min(
                    burst_steps
                    / config["parameter"],
                    1.0
                )
            )

        else:

            alpha = np.exp(
                -dt / config["parameter"]
            )

            theoretical_peak = (
                max_velocity
                * (1.0 - alpha ** burst_steps)
            )

        row = configuration_fields(config)

        row.update({
            "burst_steps": burst_steps,
            "burst_duration": burst_steps * dt,
            "peak_velocity": np.max(velocities),
            "theoretical_peak": theoretical_peak,
            "peak_error": abs(
                np.max(velocities)
                - theoretical_peak
            ),
            "active_rotation": active_rotation,
            "residual_rotation": residual_rotation,
            "total_rotation": total_rotation,
            "ideal_rotation": ideal_rotation,
            "rotation_error": abs(
                total_rotation - ideal_rotation
            ),
            "active_rotation_percentage":
                100.0 * active_rotation
                / total_rotation,
            "absolute_stop_latency":
                calculate_stop_latency(
                    velocities[burst_end - 1],
                    after_burst,
                    absolute_stop_threshold
                )
        })

        burst_results.append(row)

        burst_traces[
            (config["name"], burst_steps)
        ] = velocities

print(
    "Configurations completed:",
    len(burst_results)
)


#test d irregular firing
print("=" * 100)
print("Test D: Irregular firing")
print("=" * 100)

irregular_rest_steps = 50
irregular_active_steps = 800
irregular_stop_steps = 200

irregular_start = irregular_rest_steps

irregular_end = (
    irregular_start
    + irregular_active_steps
)

irregular_total_steps = (
    irregular_end
    + irregular_stop_steps
)

irregular_steady_start = (
    irregular_start + settling_steps
)

irregular_time = (
    np.arange(
        1,
        irregular_total_steps + 1
    ) * dt
)

for frequency in irregular_frequencies:

    profile = np.zeros(
        irregular_total_steps
    )

    profile[
        irregular_start:irregular_end
    ] = frequency

    target_velocity = float(
        frequency_to_velocity(frequency)
    )

    for repetition in range(repetitions):

        #generate one shared random spike train
        spikes = generate_irregular_spikes(
            profile
        )

        steady_spikes = spikes[
            irregular_steady_start:irregular_end
        ]

        realised_frequency = (
            np.mean(steady_spikes) / dt
        )

        realised_velocity = float(
            frequency_to_velocity(
                realised_frequency
            )
        )

        for config in configurations:

            velocities = run_decoder(
                config,
                spikes
            )

            steady = velocities[
                irregular_steady_start:irregular_end
            ]

            stopping = velocities[
                irregular_end:
            ]

            mean_velocity = np.mean(steady)

            row = configuration_fields(config)

            row.update({
                "frequency": frequency,
                "repetition": repetition,
                "realised_frequency":
                    realised_frequency,
                "target_velocity":
                    target_velocity,
                "realised_velocity":
                    realised_velocity,
                "mean_velocity":
                    mean_velocity,
                "absolute_error": abs(
                    mean_velocity
                    - target_velocity
                ),
                "realised_mean_error": abs(
                    mean_velocity
                    - realised_velocity
                ),
                "velocity_std": np.std(steady),
                "rmse": calculate_rmse(
                    steady,
                    target_velocity
                ),
                "realised_rmse":
                    calculate_rmse(
                        steady,
                        realised_velocity
                    ),
                "accuracy_percentage":
                    calculate_accuracy_percentage(
                        steady,
                        target_velocity
                    ),
                "absolute_stop_latency":
                    calculate_stop_latency(
                        velocities[irregular_end - 1],
                        stopping,
                        absolute_stop_threshold
                    ),
                "residual_rotation":
                    np.sum(stopping) * dt
            })

            irregular_results.append(row)

            #retain one representative trace
            if repetition == 0:

                irregular_traces[
                    (config["name"], frequency)
                ] = velocities

    print(
        f"Completed {frequency} Hz "
        f"with {repetitions} repetitions"
    )

print(
    "Configurations completed:",
    len(irregular_results)
)


#save individual experimental results
save_csv(
    "decoder_comparison_constant.csv",
    constant_results
)

save_csv(
    "decoder_comparison_dynamic.csv",
    dynamic_results
)

save_csv(
    "decoder_comparison_bursts.csv",
    burst_results
)

save_csv(
    "decoder_comparison_irregular.csv",
    irregular_results
)


#exclude zero frequency from aggregate metrics
nonzero_constant_results = [
    row for row in constant_results
    if row["frequency"] > 0
]

#create combined configuration summary
summary_results = []

for config in configurations:

    name = config["name"]

    row = configuration_fields(config)

    row.update({
        "constant_mean_error":
            average_metric(
                nonzero_constant_results,
                name,
                "absolute_error"
            ),
        "constant_std":
            average_metric(
                nonzero_constant_results,
                name,
                "velocity_std"
            ),
        "constant_rmse":
            average_metric(
                nonzero_constant_results,
                name,
                "rmse"
            ),
        "constant_accuracy":
            average_metric(
                nonzero_constant_results,
                name,
                "accuracy_percentage"
            ),
        "constant_rise_latency":
            average_metric(
                nonzero_constant_results,
                name,
                "rise_latency"
            ),
        "constant_stop_latency":
            average_metric(
                nonzero_constant_results,
                name,
                "absolute_stop_latency"
            ),
        "constant_residual_rotation":
            average_metric(
                nonzero_constant_results,
                name,
                "residual_rotation"
            ),
        "dynamic_rmse":
            average_metric(
                dynamic_results,
                name,
                "dynamic_rmse"
            ),
        "dynamic_full_rmse":
            average_metric(
                dynamic_results,
                name,
                "full_response_rmse"
            ),
        "dynamic_accuracy":
            average_metric(
                dynamic_results,
                name,
                "accuracy_percentage"
            ),
        "burst_peak_velocity":
            average_metric(
                burst_results,
                name,
                "peak_velocity"
            ),
        "burst_active_rotation_percentage":
            average_metric(
                burst_results,
                name,
                "active_rotation_percentage"
            ),
        "burst_stop_latency":
            average_metric(
                burst_results,
                name,
                "absolute_stop_latency"
            ),
        "irregular_std":
            average_metric(
                irregular_results,
                name,
                "velocity_std"
            ),
        "irregular_rmse":
            average_metric(
                irregular_results,
                name,
                "rmse"
            ),
        "irregular_realised_rmse":
            average_metric(
                irregular_results,
                name,
                "realised_rmse"
            ),
        "irregular_accuracy":
            average_metric(
                irregular_results,
                name,
                "accuracy_percentage"
            ),
        "irregular_stop_latency":
            average_metric(
                irregular_results,
                name,
                "absolute_stop_latency"
            )
    })

    summary_results.append(row)

save_csv(
    "decoder_comparison_summary.csv",
    summary_results
)

summary_lookup = {
    row["name"]: row
    for row in summary_results
}


#print combined results
print("=" * 180)
print("Combined decoder comparison")
print("=" * 180)

for row in summary_results:

    print(
        f"{row['name']:15s} | "
        f"Constant RMSE: "
        f"{row['constant_rmse']:.4f} | "
        f"Rise: "
        f"{row['constant_rise_latency']:.4f} s | "
        f"Stop: "
        f"{row['constant_stop_latency']:.4f} s | "
        f"Dynamic RMSE: "
        f"{row['dynamic_rmse']:.4f} | "
        f"Irregular RMSE: "
        f"{row['irregular_rmse']:.4f} | "
        f"Burst active rotation: "
        f"{row['burst_active_rotation_percentage']:.2f}%"
    )

print("=" * 180)


#graph 1 matched constant firing responses
selected_pairs = [5, 10, 20]
selected_frequency = 15.0

fig, axes = plt.subplots(
    len(selected_pairs),
    1,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

target_trace = np.zeros(total_steps)

target_trace[
    active_start:active_end
] = frequency_to_velocity(
    selected_frequency
)

for ax, pair in zip(
    axes,
    selected_pairs
):

    sw_name = f"SW_{pair}"
    ef_name = f"EF_match_{pair}"

    ax.step(
        constant_time,
        target_trace,
        where="pre",
        color="black",
        linestyle="--",
        label="Target"
    )

    ax.step(
        constant_time,
        constant_traces[
            (sw_name, selected_frequency)
        ],
        where="pre",
        label=sw_name
    )

    ax.step(
        constant_time,
        constant_traces[
            (ef_name, selected_frequency)
        ],
        where="pre",
        label=(
            f"EF tau = "
            f"{equivalent_tau(pair):.5f} s"
        )
    )

    ax.set_title(
        f"Equivalent pair: {pair} steps"
    )

    ax.set_ylabel("Velocity (rad/s)")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Matched decoder responses at 15 Hz"
)

save_graph(
    fig,
    "01_constant_responses.png"
)


#graph 2 matched constant firing metrics
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

constant_metrics = [
    ("constant_rmse", "RMSE (rad/s)"),
    ("constant_std", "Standard deviation (rad/s)"),
    ("constant_accuracy", "Accuracy within 10% (%)"),
    ("constant_rise_latency", "Rise latency (s)"),
    ("constant_stop_latency", "Stopping latency (s)"),
    (
        "constant_residual_rotation",
        "Residual rotation (rad)"
    )
]

for ax, (metric, ylabel) in zip(
    axes.flat,
    constant_metrics
):

    sw_values = [
        summary_lookup[
            f"SW_{pair}"
        ][metric]
        for pair in window_sizes
    ]

    ef_values = [
        summary_lookup[
            f"EF_match_{pair}"
        ][metric]
        for pair in window_sizes
    ]

    ax.plot(
        window_sizes,
        sw_values,
        marker="o",
        label="Sliding window"
    )

    ax.plot(
        window_sizes,
        ef_values,
        marker="s",
        label="Exponential filter"
    )

    ax.set_xlabel("Equivalent window steps")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Matched constant firing comparison"
)

save_graph(
    fig,
    "02_constant_metrics.png"
)


#graph 3 changing frequency responses
fig, axes = plt.subplots(
    len(selected_pairs),
    1,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for ax, pair in zip(
    axes,
    selected_pairs
):

    ax.step(
        dynamic_time,
        dynamic_target,
        where="pre",
        color="black",
        linestyle="--",
        label="Target"
    )

    ax.step(
        dynamic_time,
        dynamic_traces[
            f"SW_{pair}"
        ],
        where="pre",
        label=f"SW {pair}"
    )

    ax.step(
        dynamic_time,
        dynamic_traces[
            f"EF_match_{pair}"
        ],
        where="pre",
        label=(
            f"EF tau = "
            f"{equivalent_tau(pair):.5f} s"
        )
    )

    ax.set_title(
        f"Equivalent pair: {pair} steps"
    )

    ax.set_ylabel("Velocity (rad/s)")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Changing frequency responses"
)

save_graph(
    fig,
    "03_dynamic_responses.png"
)


#graph 4 dynamic tracking metrics
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6)
)

dynamic_metrics = [
    ("dynamic_rmse", "Active tracking RMSE"),
    ("dynamic_full_rmse", "Full response RMSE"),
    ("dynamic_accuracy", "Accuracy within 10% (%)")
]

for ax, (metric, ylabel) in zip(
    axes,
    dynamic_metrics
):

    for method, label in [
        ("SW", "Sliding window"),
        ("EF_match", "Exponential filter")
    ]:

        values = [
            summary_lookup[
                f"{method}_{pair}"
            ][metric]
            for pair in window_sizes
        ]

        ax.plot(
            window_sizes,
            values,
            marker="o",
            label=label
        )

    ax.set_xlabel("Equivalent window steps")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Dynamic tracking comparison"
)

save_graph(
    fig,
    "04_dynamic_metrics.png"
)


#graph 5 short burst responses
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

for ax, burst_steps in zip(
    axes.flat,
    burst_lengths
):

    for name in [
        "SW_5",
        "EF_match_5",
        "SW_10",
        "EF_match_10"
    ]:

        trace = burst_traces[
            (name, burst_steps)
        ][burst_rest_steps - 1:]

        burst_time = (
            np.arange(len(trace)) * dt
        )

        ax.step(
            burst_time,
            trace,
            where="pre",
            label=name
        )

    ax.axvspan(
        0,
        burst_steps * dt,
        color="grey",
        alpha=0.15
    )

    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 6.5)

    ax.set_title(
        f"Burst duration: "
        f"{burst_steps * dt * 1000:.0f} ms"
    )

    ax.set_xlabel("Time from burst onset (s)")
    ax.set_ylabel("Velocity (rad/s)")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Short neural burst responses"
)

save_graph(
    fig,
    "05_burst_responses.png"
)


#graph 6 burst peak and active rotation
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for name in [
    "SW_3",
    "EF_match_3",
    "SW_5",
    "EF_match_5",
    "SW_10",
    "EF_match_10",
    "SW_20",
    "EF_match_20"
]:

    rows = [
        row for row in burst_results
        if row["name"] == name
    ]

    durations = [
        row["burst_duration"] * 1000
        for row in rows
    ]

    axes[0].plot(
        durations,
        [
            row["peak_velocity"]
            for row in rows
        ],
        marker="o",
        label=name
    )

    axes[1].plot(
        durations,
        [
            row["active_rotation_percentage"]
            for row in rows
        ],
        marker="o",
        label=name
    )

axes[0].set_ylabel(
    "Peak velocity (rad/s)"
)

axes[1].set_ylabel(
    "Rotation during burst (%)"
)

for ax in axes:

    ax.set_xlabel("Burst duration (ms)")
    ax.legend(ncol=2)
    ax.grid(alpha=0.3)

fig.suptitle(
    "Short burst performance"
)

save_graph(
    fig,
    "06_burst_metrics.png"
)


#graph 7 irregular firing responses
fig, axes = plt.subplots(
    len(selected_pairs),
    1,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

selected_frequency = 15.0

for ax, pair in zip(
    axes,
    selected_pairs
):

    for name in [
        f"SW_{pair}",
        f"EF_match_{pair}"
    ]:

        ax.step(
            irregular_time,
            irregular_traces[
                (name, selected_frequency)
            ],
            where="pre",
            label=name
        )

    ax.axhline(
        frequency_to_velocity(
            selected_frequency
        ),
        color="black",
        linestyle="--",
        label="Target"
    )

    ax.set_xlim(8, 13)
    ax.set_title(
        f"Equivalent pair: {pair} steps"
    )

    ax.set_ylabel("Velocity (rad/s)")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Representative irregular firing at 15 Hz"
)

save_graph(
    fig,
    "07_irregular_responses.png"
)


#graph 8 irregular firing metrics
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

irregular_metrics = [
    ("velocity_std", "Velocity standard deviation"),
    ("rmse", "Intended frequency RMSE"),
    ("realised_rmse", "Realised frequency RMSE"),
    ("accuracy_percentage", "Accuracy within 10% (%)")
]

for ax, (metric, ylabel) in zip(
    axes.flat,
    irregular_metrics
):

    for name in [
        "SW_5",
        "EF_match_5",
        "SW_10",
        "EF_match_10",
        "SW_20",
        "EF_match_20"
    ]:

        values = []
        deviations = []

        for frequency in irregular_frequencies:

            trial_values = [
                row[metric]
                for row in irregular_results
                if row["name"] == name
                and row["frequency"] == frequency
            ]

            values.append(
                np.mean(trial_values)
            )

            deviations.append(
                np.std(trial_values)
            )

        ax.errorbar(
            irregular_frequencies,
            values,
            yerr=deviations,
            marker="o",
            capsize=3,
            label=name
        )

    ax.set_xlabel("Incoming firing frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Irregular firing performance across 30 trials"
)

save_graph(
    fig,
    "08_irregular_metrics.png"
)


#graph 9 all configuration tradeoffs
fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 6)
)

tradeoff_metrics = [
    ("constant_rmse", "Constant firing RMSE"),
    ("dynamic_rmse", "Dynamic tracking RMSE"),
    ("irregular_rmse", "Irregular firing RMSE")
]

for ax, (metric, ylabel) in zip(
    axes,
    tradeoff_metrics
):

    for method, label, marker in [
        ("SW", "Sliding window", "o"),
        ("EF", "Exponential filter", "s")
    ]:

        rows = [
            row for row in summary_results
            if row["method"] == method
        ]

        ax.scatter(
            [
                row["constant_stop_latency"]
                for row in rows
            ],
            [
                row[metric]
                for row in rows
            ],
            marker=marker,
            label=label
        )

    #label selected candidate configurations
    for name in [
        "SW_5",
        "SW_10",
        "SW_20",
        "EF_0.1",
        "EF_0.2",
        "EF_match_10"
    ]:

        row = summary_lookup[name]

        ax.annotate(
            name,
            (
                row["constant_stop_latency"],
                row[metric]
            ),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xlabel(
        "Mean constant firing stopping latency (s)"
    )

    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Decoder stability and responsiveness tradeoffs"
)

save_graph(
    fig,
    "09_configuration_tradeoffs.png"
)


#graph 10 matched irregular variability
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, (metric, ylabel) in zip(
    axes,
    [
        ("irregular_std", "Velocity standard deviation"),
        ("irregular_rmse", "Irregular firing RMSE")
    ]
):

    for method, label in [
        ("SW", "Sliding window"),
        ("EF_match", "Exponential filter")
    ]:

        values = [
            summary_lookup[
                f"{method}_{pair}"
            ][metric]
            for pair in window_sizes
        ]

        ax.plot(
            window_sizes,
            values,
            marker="o",
            label=label
        )

    ax.set_xlabel("Equivalent window steps")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Equivalent smoothing under irregular firing"
)

save_graph(
    fig,
    "10_matched_irregular_comparison.png"
)


#validate burst peak predictions
maximum_peak_error = max(
    row["peak_error"]
    for row in burst_results
)

maximum_rotation_error = max(
    row["rotation_error"]
    for row in burst_results
)

print("=" * 100)
print("Additional validation")
print(
    "Maximum burst peak prediction error:",
    maximum_peak_error
)
print(
    "Maximum finite duration rotation error:",
    maximum_rotation_error
)
print("=" * 100)

#print experiment totals
print(
    "Decoder configurations:",
    len(configurations)
)

print(
    "Total trials:",
    len(constant_results)
    + len(dynamic_results)
    + len(burst_results)
    + len(irregular_results)
)

print("Graphs saved to:", graph_dir)

plt.show()
