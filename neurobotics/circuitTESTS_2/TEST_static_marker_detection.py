
import sys
import csv
from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#paths
script_path = Path(__file__).resolve()

sys.path.insert(
    0,
    str(script_path.parent.parent)
)

from LIF_neuron import LIFNeuron

graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(parents=True, exist_ok=True)


#neural parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
max_neural_frequency = 1 / dt

settling_steps = 320
measurement_steps = 640

total_steps = (
    settling_steps
    + measurement_steps
)

measurement_duration = (
    measurement_steps * dt
)

tolerance = 1e-9


#experimental parameters
sensor_values = [
    0.0, 0.1, 0.25,
    0.5, 0.75, 1.0
]

weights = [
    0.5, 0.75, 1.0,
    1.25, 1.5, 1.75,
    2.0, 2.25, 2.5,
    2.75, 3.0, 3.125
]

architectures = [
    "averaged",
    "independent"
]

phase_arrangements = {
    "synchronous": (
        0.0, 0.0, 0.0
    ),

    "staggered_a": (
        0.0, 1/3, 2/3
    ),

    "staggered_b": (
        2/3, 0.0, 1/3
    ),

    "staggered_c": (
        1/3, 2/3, 0.0
    )
}

sensor_combinations = list(
    product(sensor_values, repeat=3)
)


#representative marker profiles
profiles = {
    "white": (0.0, 0.0, 0.0),

    "background": (0.1, 0.1, 0.1),

    "single_partial": (0.5, 0.0, 0.0),

    "single_black": (1.0, 0.0, 0.0),

    "centre_black": (0.0, 1.0, 0.0),

    "two_black": (1.0, 1.0, 0.0),

    "uniform_partial": (0.5, 0.5, 0.5),

    "uneven_partial": (0.25, 0.5, 0.75),

    "full_black": (1.0, 1.0, 1.0)
}


#utility functions
def finite_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    return (
        np.mean(valid)
        if len(valid)
        else np.nan
    )


def finite_max(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    return (
        np.max(valid)
        if len(valid)
        else np.nan
    )


def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#generate deterministic sensory spikes
def encode(inputs, initial_phases):

    inputs = np.asarray(
        inputs,
        dtype=float
    )

    phases = np.asarray(
        initial_phases,
        dtype=float
    ).copy()

    increments = (
        inputs * max_frequency * dt
    )

    spikes = np.zeros(
        (total_steps, len(inputs)),
        dtype=np.int8
    )

    for t in range(total_steps):

        phases += increments

        fired = (
            phases >= 1.0 - 1e-12
        )

        spikes[t] = fired

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    measured_rates = (
        np.mean(
            spikes[settling_steps:],
            axis=0
        ) / dt
    )

    expected_rates = (
        inputs * max_frequency
    )

    encoding_error = np.max(
        np.abs(
            measured_rates
            - expected_rates
        )
    )

    return spikes, encoding_error


#precompute sensory spike sequences
sensory_cache = {}

for sensor_inputs, phase_name, architecture in product(
    sensor_combinations,
    phase_arrangements,
    architectures
):

    phases = phase_arrangements[
        phase_name
    ]

    if architecture == "averaged":

        inputs = [
            np.mean(sensor_inputs)
        ]

        initial_phases = [
            phases[0]
        ]

    else:

        inputs = sensor_inputs
        initial_phases = phases

    spikes, encoding_error = encode(
        inputs,
        initial_phases
    )

    sensory_cache[
        (
            sensor_inputs,
            phase_name,
            architecture
        )
    ] = (
        spikes,
        encoding_error
    )


#simulate marker detection
def run_trial(
    sensor_inputs,
    phase_name,
    architecture,
    weight,
    return_trace=False
):

    sensory_spikes, encoding_error = (
        sensory_cache[
            (
                sensor_inputs,
                phase_name,
                architecture
            )
        ]
    )

    if architecture == "averaged":

        synaptic_weights = np.array([
            3 * weight
        ])

    else:

        synaptic_weights = np.full(
            3,
            weight
        )

    delayed_spikes = np.zeros_like(
        sensory_spikes
    )

    delayed_spikes[1:] = (
        sensory_spikes[:-1]
    )

    currents = (
        delayed_spikes
        @ synaptic_weights
    )

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    output_spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    potentials = np.zeros(
        total_steps
    )

    for t in range(total_steps):

        spike, potential = neuron.step(
            currents[t],
            dt
        )

        output_spikes[t] = int(spike)
        potentials[t] = potential

    #independently validate membrane dynamics
    previous_potentials = np.zeros(
        total_steps
    )

    previous_potentials[1:] = np.where(
        output_spikes[:-1] == 1,
        reset_potential,
        potentials[:-1]
    )

    reference_potentials = (
        previous_potentials
        + (dt / tau)
        * (
            resistance * currents
            - previous_potentials
        )
    )

    potential_error = np.max(
        np.abs(
            potentials
            - reference_potentials
        )
    )

    spike_mismatches = np.count_nonzero(
        output_spikes
        != (potentials >= threshold)
    )

    #measure steady neural activity
    measured_spikes = (
        output_spikes[settling_steps:]
    )

    measured_currents = (
        currents[settling_steps:]
    )

    measured_potentials = (
        potentials[settling_steps:]
    )

    output_count = np.sum(
        measured_spikes
    )

    output_rate = (
        output_count
        / measurement_duration
    )

    spike_indices = np.flatnonzero(
        output_spikes
    )

    first_latency = (
        (spike_indices[0] + 1) * dt
        if len(spike_indices)
        else np.nan
    )

    measured_indices = np.flatnonzero(
        measured_spikes
    )

    intervals = (
        np.diff(measured_indices) * dt
    )

    isi_cv = (
        np.std(intervals)
        / np.mean(intervals)
        if len(intervals)
        else np.nan
    )

    maximum_isi = (
        np.max(intervals)
        if len(intervals)
        else np.nan
    )

    #measure the expected input current
    expected_mean_current = (
        weight
        * max_frequency
        * dt
        * sum(sensor_inputs)
    )

    mean_current = np.mean(
        measured_currents
    )

    #account for finite spike count resolution
    current_error_bound = (
        3 * weight
        / measurement_steps
    )

    current_error = abs(
        mean_current
        - expected_mean_current
    )

    row = {
        "gs0": sensor_inputs[0],
        "gs1": sensor_inputs[1],
        "gs2": sensor_inputs[2],

        "mean_intensity":
            np.mean(sensor_inputs),

        "active_sensors":
            np.count_nonzero(sensor_inputs),

        "architecture": architecture,
        "weight": weight,
        "phase": phase_name,

        "encoder_count":
            sensory_spikes.shape[1],

        "total_synaptic_weight":
            np.sum(synaptic_weights),

        "output_spike_count":
            output_count,

        "output_rate":
            output_rate,

        "output_activation":
            output_rate / max_neural_frequency,

        "activated":
            int(output_rate > 0),

        "ever_activated":
            int(len(spike_indices) > 0),

        "saturated":
            int(
                output_rate
                >= 0.9 * max_neural_frequency
            ),

        "first_spike_latency":
            first_latency,

        "mean_current":
            mean_current,

        "expected_mean_current":
            expected_mean_current,

        "maximum_current":
            np.max(measured_currents),

        "maximum_potential":
            np.max(measured_potentials),

        "isi_cv":
            isi_cv,

        "maximum_isi":
            maximum_isi,

        "encoding_error":
            encoding_error,

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "weight_budget_error":
            abs(
                np.sum(synaptic_weights)
                - 3 * weight
            ),

        "current_error":
            current_error,

        "current_error_bound":
            current_error_bound,

        "current_bound_violation":
            int(
                current_error
                > current_error_bound + tolerance
            ),

        "output_without_input":
            int(
                sum(sensor_inputs) == 0
                and len(spike_indices) > 0
            )
    }

    if return_trace:

        return row, {
            "sensory_spikes": sensory_spikes,
            "currents": currents,
            "potentials": potentials,
            "output_spikes": output_spikes
        }

    return row


#run all trials
rows = []
lookup = {}

expected_trials = (
    len(sensor_combinations)
    * len(weights)
    * len(architectures)
    * len(phase_arrangements)
)

print("=" * 100)
print("STATIC MARKER DETECTION")
print("=" * 100)

print("Expected trials:", expected_trials)

for architecture, weight in product(
    architectures,
    weights
):

    for sensor_inputs, phase_name in product(
        sensor_combinations,
        phase_arrangements
    ):

        row = run_trial(
            sensor_inputs,
            phase_name,
            architecture,
            weight
        )

        rows.append(row)

        lookup[
            (
                sensor_inputs,
                phase_name,
                architecture,
                weight
            )
        ] = row

    print(
        f"{architecture:12s} | "
        f"W={weight:.3f} | "
        f"Completed {len(rows)}/{expected_trials}"
    )


#compare both architectures
for row in rows:

    sensor_inputs = (
        row["gs0"],
        row["gs1"],
        row["gs2"]
    )

    reference = lookup[
        (
            sensor_inputs,
            row["phase"],
            "averaged",
            row["weight"]
        )
    ]

    row["rate_difference_from_averaged"] = (
        row["output_rate"]
        - reference["output_rate"]
    )

    row["current_difference_from_averaged"] = (
        row["mean_current"]
        - reference["mean_current"]
    )


#aggregate phase dependent responses
groups = defaultdict(list)

for row in rows:

    key = (
        row["gs0"],
        row["gs1"],
        row["gs2"],
        row["architecture"],
        row["weight"]
    )

    groups[key].append(row)

summaries = []

for key, group in groups.items():

    gs0, gs1, gs2, architecture, weight = key

    rates = np.array([
        row["output_rate"]
        for row in group
    ])

    summaries.append({
        "gs0": gs0,
        "gs1": gs1,
        "gs2": gs2,

        "mean_intensity":
            np.mean([gs0, gs1, gs2]),

        "architecture": architecture,
        "weight": weight,

        "mean_rate":
            np.mean(rates),

        "minimum_rate":
            np.min(rates),

        "maximum_rate":
            np.max(rates),

        "rate_std":
            np.std(rates),

        "phase_rate_spread":
            np.ptp(rates),

        "activation_percentage":
            100 * np.mean([
                row["activated"]
                for row in group
            ]),

        "ever_activation_percentage":
            100 * np.mean([
                row["ever_activated"]
                for row in group
            ]),

        "saturation_percentage":
            100 * np.mean([
                row["saturated"]
                for row in group
            ]),

        "mean_latency":
            finite_mean([
                row["first_spike_latency"]
                for row in group
            ]),

        "maximum_latency":
            finite_max([
                row["first_spike_latency"]
                for row in group
            ]),

        "mean_current":
            np.mean([
                row["mean_current"]
                for row in group
            ]),

        "mean_isi_cv":
            finite_mean([
                row["isi_cv"]
                for row in group
            ]),

        "maximum_isi":
            finite_max([
                row["maximum_isi"]
                for row in group
            ])
    })


#extract representative profiles
profile_rows = []

for architecture, weight, profile in product(
    architectures,
    weights,
    profiles
):

    sensor_inputs = profiles[profile]

    group = [
        lookup[
            (
                sensor_inputs,
                phase,
                architecture,
                weight
            )
        ]

        for phase in phase_arrangements
    ]

    rates = [
        row["output_rate"]
        for row in group
    ]

    profile_rows.append({
        "architecture": architecture,
        "weight": weight,
        "profile": profile,

        "gs0": sensor_inputs[0],
        "gs1": sensor_inputs[1],
        "gs2": sensor_inputs[2],

        "mean_rate":
            np.mean(rates),

        "minimum_rate":
            np.min(rates),

        "maximum_rate":
            np.max(rates),

        "phase_rate_spread":
            np.ptp(rates),

        "activation_percentage":
            100 * np.mean([
                row["activated"]
                for row in group
            ]),

        "ever_activation_percentage":
            100 * np.mean([
                row["ever_activated"]
                for row in group
            ]),

        "mean_latency":
            finite_mean([
                row["first_spike_latency"]
                for row in group
            ]),

        "maximum_latency":
            finite_max([
                row["first_spike_latency"]
                for row in group
            ]),

        "mean_current":
            np.mean([
                row["mean_current"]
                for row in group
            ])
    })


#evaluate monotonicity
def evaluate_monotonicity(
    architecture,
    weight
):

    comparisons = 0
    violations = 0
    maximum_drop = 0.0

    for inputs, phase in product(
        sensor_combinations,
        phase_arrangements
    ):

        reference = lookup[
            (
                inputs,
                phase,
                architecture,
                weight
            )
        ]["output_rate"]

        for sensor in range(3):

            index = sensor_values.index(
                inputs[sensor]
            )

            if index == len(sensor_values) - 1:
                continue

            increased = list(inputs)

            increased[sensor] = (
                sensor_values[index + 1]
            )

            new_rate = lookup[
                (
                    tuple(increased),
                    phase,
                    architecture,
                    weight
                )
            ]["output_rate"]

            comparisons += 1

            drop = reference - new_rate

            if drop > tolerance:

                violations += 1

                maximum_drop = max(
                    maximum_drop,
                    drop
                )

    return (
        comparisons,
        violations,
        maximum_drop
    )


#aggregate configuration performance
performance = []

for architecture, weight in product(
    architectures,
    weights
):

    group = [
        row for row in rows

        if (
            row["architecture"] == architecture
            and row["weight"] == weight
        )
    ]

    summary_group = [
        row for row in summaries

        if (
            row["architecture"] == architecture
            and row["weight"] == weight
        )
    ]

    background = [
        row for row in group

        if max(
            row["gs0"],
            row["gs1"],
            row["gs2"]
        ) <= 0.1
    ]

    single_black = [
        row for row in group

        if sorted([
            row["gs0"],
            row["gs1"],
            row["gs2"]
        ]) == [0.0, 0.0, 1.0]
    ]

    two_black = [
        row for row in group

        if sorted([
            row["gs0"],
            row["gs1"],
            row["gs2"]
        ]) == [0.0, 1.0, 1.0]
    ]

    full_black = [
        row for row in group

        if (
            row["gs0"] == 1.0
            and row["gs1"] == 1.0
            and row["gs2"] == 1.0
        )
    ]

    comparisons, violations, maximum_drop = (
        evaluate_monotonicity(
            architecture,
            weight
        )
    )

    result = {
        "architecture": architecture,
        "weight": weight,
        "trial_count": len(group),

        "background_trial_count":
            len(background),

        "background_activation_percentage":
            100 * np.mean([
                row["activated"]
                for row in background
            ]),

        "background_ever_activation_percentage":
            100 * np.mean([
                row["ever_activated"]
                for row in background
            ]),

        "maximum_background_rate":
            max(
                row["output_rate"]
                for row in background
            ),

        "mean_phase_rate_spread":
            np.mean([
                row["phase_rate_spread"]
                for row in summary_group
            ]),

        "maximum_phase_rate_spread":
            max(
                row["phase_rate_spread"]
                for row in summary_group
            ),

        "monotonicity_comparisons":
            comparisons,

        "monotonicity_violations":
            violations,

        "monotonicity_violation_percentage":
            100 * violations / comparisons,

        "maximum_monotonicity_drop":
            maximum_drop
    }

    for name, subset in [
        ("single_black", single_black),
        ("two_black", two_black),
        ("full_black", full_black)
    ]:

        result[f"{name}_activation"] = (
            100 * np.mean([
                row["activated"]
                for row in subset
            ])
        )

        result[f"{name}_rate"] = (
            np.mean([
                row["output_rate"]
                for row in subset
            ])
        )

        result[f"{name}_minimum_rate"] = (
            min(
                row["output_rate"]
                for row in subset
            )
        )

        result[f"{name}_latency"] = (
            finite_mean([
                row["first_spike_latency"]
                for row in subset
            ])
        )

        result[f"{name}_maximum_latency"] = (
            finite_max([
                row["first_spike_latency"]
                for row in subset
            ])
        )

    performance.append(result)


#validate synchronous sensor permutation symmetry
permutation_error = 0.0

for inputs, architecture, weight in product(
    sensor_combinations,
    architectures,
    weights
):

    reference = lookup[
        (
            inputs,
            "synchronous",
            architecture,
            weight
        )
    ]

    reversed_inputs = tuple(
        reversed(inputs)
    )

    reversed_row = lookup[
        (
            reversed_inputs,
            "synchronous",
            architecture,
            weight
        )
    ]

    permutation_error = max(
        permutation_error,
        abs(
            reference["output_rate"]
            - reversed_row["output_rate"]
        )
    )


#save csv files
trials_path = (
    script_path.parent
    / "static_marker_trials.csv"
)

summary_path = (
    script_path.parent
    / "static_marker_summary.csv"
)

performance_path = (
    script_path.parent
    / "static_marker_performance.csv"
)

profiles_path = (
    script_path.parent
    / "static_marker_profiles.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)
write_csv(profiles_path, profile_rows)


#validation report
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Total trials:", len(rows))
print("Unique trials:", len(lookup))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))
print("Representative profiles:", len(profile_rows))

print(
    "Zero input controls:",
    sum(
        row["active_sensors"] == 0
        for row in rows
    )
)

print(
    "Maximum encoding error:",
    max(
        row["encoding_error"]
        for row in rows
    )
)

print(
    "Expected encoding error bound:",
    1 / measurement_duration
)

for metric in [
    "potential_error",
    "weight_budget_error"
]:

    print(
        f"Maximum {metric}:",
        max(
            row[metric]
            for row in rows
        )
    )

for metric in [
    "spike_mismatches",
    "current_bound_violation",
    "output_without_input"
]:

    print(
        f"Total {metric}:",
        sum(
            row[metric]
            for row in rows
        )
    )

print(
    "Maximum permutation error:",
    permutation_error
)

print(
    "Minimum output rate:",
    min(
        row["output_rate"]
        for row in rows
    )
)

print(
    "Maximum output rate:",
    max(
        row["output_rate"]
        for row in rows
    )
)


#report marker sensitivity
print("\n" + "=" * 100)
print("MARKER SENSITIVITY")
print("=" * 100)

for row in performance:

    print(
        f"{row['architecture']:12s} | "
        f"W={row['weight']:.3f} | "
        f"Single={row['single_black_rate']:.3f}Hz | "
        f"Double={row['two_black_rate']:.3f}Hz | "
        f"Full={row['full_black_rate']:.3f}Hz | "
        f"Single activation={row['single_black_activation']:.1f}% | "
        f"Double activation={row['two_black_activation']:.1f}% | "
        f"Full activation={row['full_black_activation']:.1f}%"
    )


#report false activation and phase sensitivity
print("\n" + "=" * 100)
print("BACKGROUND AND PHASE SENSITIVITY")
print("=" * 100)

for row in performance:

    print(
        f"{row['architecture']:12s} | "
        f"W={row['weight']:.3f} | "
        f"Background={row['background_activation_percentage']:.2f}% | "
        f"Ever fired={row['background_ever_activation_percentage']:.2f}% | "
        f"Max background={row['maximum_background_rate']:.3f}Hz | "
        f"Mean phase spread={row['mean_phase_rate_spread']:.3f}Hz | "
        f"Max phase spread={row['maximum_phase_rate_spread']:.3f}Hz | "
        f"Monotonicity violations={row['monotonicity_violation_percentage']:.2f}%"
    )


#report detection latency
print("\n" + "=" * 100)
print("DETECTION LATENCY")
print("=" * 100)

for row in performance:

    print(
        f"{row['architecture']:12s} | "
        f"W={row['weight']:.3f} | "
        f"Single={row['single_black_latency']:.3f}s | "
        f"Double={row['two_black_latency']:.3f}s | "
        f"Full={row['full_black_latency']:.3f}s | "
        f"Worst single={row['single_black_maximum_latency']:.3f}s | "
        f"Worst full={row['full_black_maximum_latency']:.3f}s"
    )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_performance(ax, metric, ylabel):

    for architecture in architectures:

        selected = [
            row for row in performance

            if row["architecture"] == architecture
        ]

        ax.plot(
            [
                row["weight"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=architecture
        )

    ax.set_xlabel("Base sensory weight")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


#graph 1 marker coverage sensitivity
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for ax, name in zip(
    axes,
    [
        "single_black",
        "two_black",
        "full_black"
    ]
):

    plot_performance(
        ax,
        f"{name}_rate",
        "Marker firing rate (Hz)"
    )

    ax.set_title(name)

save_figure(
    fig,
    "01_marker_coverage_sensitivity.png"
)


#graph 2 activation reliability
fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "single_black_activation",
        "Single sensor activation (%)"
    ),
    (
        axes[0, 1],
        "two_black_activation",
        "Two sensor activation (%)"
    ),
    (
        axes[1, 0],
        "full_black_activation",
        "Full marker activation (%)"
    ),
    (
        axes[1, 1],
        "background_ever_activation_percentage",
        "Background activation (%)"
    )
]:

    plot_performance(
        ax,
        metric,
        label
    )

save_figure(
    fig,
    "02_detection_reliability.png"
)


#graph 3 detection latency
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for ax, name in zip(
    axes,
    [
        "single_black",
        "two_black",
        "full_black"
    ]
):

    plot_performance(
        ax,
        f"{name}_latency",
        "First spike latency (s)"
    )

    ax.set_title(name)

save_figure(
    fig,
    "03_detection_latency.png"
)


#graph 4 phase and monotonicity
fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "mean_phase_rate_spread",
        "Mean phase spread (Hz)"
    ),
    (
        axes[0, 1],
        "maximum_phase_rate_spread",
        "Maximum phase spread (Hz)"
    ),
    (
        axes[1, 0],
        "monotonicity_violation_percentage",
        "Monotonicity violations (%)"
    ),
    (
        axes[1, 1],
        "maximum_monotonicity_drop",
        "Maximum rate reduction (Hz)"
    )
]:

    plot_performance(
        ax,
        metric,
        label
    )

save_figure(
    fig,
    "04_phase_and_monotonicity.png"
)


#graph 5 representative profiles
fig, axes = plt.subplots(
    3, 3,
    figsize=(16, 12)
)

for ax, profile in zip(
    axes.flat,
    profiles
):

    for architecture in architectures:

        selected = [
            row for row in profile_rows

            if (
                row["architecture"] == architecture
                and row["profile"] == profile
            )
        ]

        ax.plot(
            [
                row["weight"]
                for row in selected
            ],
            [
                row["mean_rate"]
                for row in selected
            ],
            marker="o",
            label=architecture
        )

    ax.set_title(profile)
    ax.set_xlabel("Base sensory weight")
    ax.set_ylabel("Marker firing rate (Hz)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

save_figure(
    fig,
    "05_representative_marker_profiles.png"
)


#graph 6 representative neural traces
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 8)
)

trace_steps = 100

time = (
    np.arange(trace_steps) + 1
) * dt

for i, architecture in enumerate(
    architectures
):

    for j, profile in enumerate([
        "background",
        "single_black",
        "full_black"
    ]):

        _, trace = run_trial(
            profiles[profile],
            "staggered_a",
            architecture,
            2.25,
            return_trace=True
        )

        ax = axes[i, j]

        ax.plot(
            time,
            trace["potentials"][:trace_steps],
            label="Membrane potential"
        )

        ax.axhline(
            threshold,
            linestyle="--",
            label="Threshold"
        )

        fired = (
            trace["output_spikes"][:trace_steps]
            == 1
        )

        ax.scatter(
            time[fired],
            trace["potentials"][:trace_steps][fired],
            s=15,
            label="Spike"
        )

        ax.set_title(
            f"{architecture}: {profile}"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Membrane potential")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "06_marker_neural_traces.png"
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Saved: {profiles_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
