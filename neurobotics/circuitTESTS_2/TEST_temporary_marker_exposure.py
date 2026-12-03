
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

baseline_steps = 100
recovery_steps = 100

tolerance = 1e-9


#candidate configurations
configurations = {
    "A_averaged_0.50": ("averaged", 0.50),
    "B_averaged_0.75": ("averaged", 0.75),
    "C_averaged_1.00": ("averaged", 1.00),

    "D_independent_0.50": ("independent", 0.50),
    "E_independent_0.75": ("independent", 0.75),
    "F_independent_1.00": ("independent", 1.00),

    "G_independent_1.25": ("independent", 1.25),
    "H_independent_1.50": ("independent", 1.50)
}


#marker profiles
profiles = {
    "white": (0.0, 0.0, 0.0),

    "background": (0.1, 0.1, 0.1),

    "single_partial": (0.5, 0.0, 0.0),

    "single_black": (1.0, 0.0, 0.0),

    "centre_black": (0.0, 1.0, 0.0),

    "right_black": (0.0, 0.0, 1.0),

    "two_black_left": (1.0, 1.0, 0.0),

    "two_black_right": (0.0, 1.0, 1.0),

    "uniform_partial": (0.5, 0.5, 0.5),

    "uneven_partial": (0.25, 0.5, 0.75),

    "full_black": (1.0, 1.0, 1.0)
}


#exposure durations
exposure_steps = [
    0, 1, 2, 3, 4, 5, 6, 8,
    10, 12, 15, 20, 25, 30,
    40, 50, 75, 100, 150, 200
]


#encoder phase arrangements
phase_arrangements = {
    "synchronous": (0.0, 0.0, 0.0),

    "staggered_a": (0.0, 1/3, 2/3),

    "staggered_b": (2/3, 0.0, 1/3),

    "staggered_c": (1/3, 2/3, 0.0)
}

phase_offsets = [
    0.0, 0.25, 0.50, 0.75
]

phase_conditions = {}

for name, phases in phase_arrangements.items():

    for offset in phase_offsets:

        phase_conditions[
            f"{name}_{offset:.2f}"
        ] = tuple(
            (phase + offset) % 1.0
            for phase in phases
        )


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


def finite_min(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    return (
        np.min(valid)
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


#generate temporary sensory stimulation
def encode(
    profile,
    duration,
    phase_name,
    architecture
):

    sensor_inputs = np.asarray(
        profiles[profile],
        dtype=float
    )

    initial_phases = np.asarray(
        phase_conditions[phase_name],
        dtype=float
    )

    if architecture == "averaged":

        sensor_inputs = np.array([
            np.mean(sensor_inputs)
        ])

        initial_phases = initial_phases[:1]

    phases = initial_phases.copy()

    total_steps = (
        baseline_steps
        + duration
        + recovery_steps
    )

    start = baseline_steps
    end = start + duration

    spikes = np.zeros(
        (total_steps, len(sensor_inputs)),
        dtype=np.int8
    )

    increments = (
        sensor_inputs
        * max_frequency
        * dt
    )

    #zero input preserves encoder phase
    for t in range(start, end):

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

    expected_count = (
        increments * duration
    )

    actual_count = np.sum(
        spikes,
        axis=0
    )

    count_error = np.max(
        np.abs(
            actual_count
            - expected_count
        )
    )

    conservation_error = np.max(
        np.abs(
            initial_phases
            + expected_count
            - actual_count
            - phases
        )
    )

    delayed_spikes = np.zeros_like(
        spikes
    )

    delayed_spikes[1:] = spikes[:-1]

    return {
        "spikes": spikes,
        "delayed_spikes": delayed_spikes,
        "count_error": count_error,
        "conservation_error": conservation_error,
        "start": start,
        "end": end,
        "total_steps": total_steps
    }


#precompute sensory sequences
sensory_cache = {}

for profile, duration, phase_name, architecture in product(
    profiles,
    exposure_steps,
    phase_conditions,
    ["averaged", "independent"]
):

    sensory_cache[
        (
            profile,
            duration,
            phase_name,
            architecture
        )
    ] = encode(
        profile,
        duration,
        phase_name,
        architecture
    )


#simulate marker neuron
def run_trial(
    configuration,
    profile,
    duration,
    phase_name,
    return_trace=False
):

    architecture, weight = configurations[
        configuration
    ]

    sensory = sensory_cache[
        (
            profile,
            duration,
            phase_name,
            architecture
        )
    ]

    start = sensory["start"]
    end = sensory["end"]

    total_steps = sensory[
        "total_steps"
    ]

    if architecture == "averaged":

        synaptic_weights = np.array([
            3 * weight
        ])

    else:

        synaptic_weights = np.full(
            3,
            weight
        )

    currents = (
        sensory["delayed_spikes"]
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

    #validate membrane dynamics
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

    #measure activity in each stage
    baseline_count = int(
        np.sum(output_spikes[:start])
    )

    exposure_count = int(
        np.sum(output_spikes[start:end])
    )

    recovery_count = int(
        np.sum(output_spikes[end:])
    )

    total_count = (
        exposure_count
        + recovery_count
    )

    spike_indices = np.flatnonzero(
        output_spikes[start:]
    ) + start

    first_latency = (
        (spike_indices[0] - start + 1) * dt
        if len(spike_indices)
        else np.nan
    )

    second_latency = (
        (spike_indices[1] - start + 1) * dt
        if len(spike_indices) >= 2
        else np.nan
    )

    third_latency = (
        (spike_indices[2] - start + 1) * dt
        if len(spike_indices) >= 3
        else np.nan
    )

    post_indices = np.flatnonzero(
        output_spikes[end:]
    )

    last_post_latency = (
        (post_indices[-1] + 1) * dt
        if len(post_indices)
        else np.nan
    )

    #measure post reset membrane state
    membrane_state = np.where(
        output_spikes == 1,
        reset_potential,
        potentials
    )

    end_potential = (
        membrane_state[end - 1]
        if duration > 0
        else membrane_state[start - 1]
    )

    final_potential = (
        membrane_state[-1]
    )

    #measure membrane recovery
    recovery_latency = np.nan

    recovery_tolerance = (
        0.01 * threshold
    )

    recovery_states = (
        membrane_state[end:]
    )

    for i in range(len(recovery_states)):

        remaining = recovery_states[i:]

        if (
            len(remaining) >= 10
            and np.all(
                np.abs(
                    remaining
                    - reset_potential
                ) <= recovery_tolerance
            )
            and not np.any(
                output_spikes[end + i:]
            )
        ):

            recovery_latency = (
                (i + 1) * dt
            )

            break

    #measure neural response
    sensory_count = int(
        np.sum(sensory["spikes"])
    )

    row = {
        "configuration": configuration,
        "architecture": architecture,
        "weight": weight,

        "profile": profile,

        "gs0": profiles[profile][0],
        "gs1": profiles[profile][1],
        "gs2": profiles[profile][2],

        "exposure_steps": duration,
        "exposure_duration": duration * dt,

        "phase": phase_name,

        "sensory_spike_count":
            sensory_count,

        "baseline_spike_count":
            baseline_count,

        "exposure_spike_count":
            exposure_count,

        "recovery_spike_count":
            recovery_count,

        "total_marker_spikes":
            total_count,

        "detected":
            int(total_count >= 1),

        "detected_during_exposure":
            int(exposure_count >= 1),

        "detected_only_after_exposure":
            int(
                exposure_count == 0
                and recovery_count > 0
            ),

        "two_spikes":
            int(total_count >= 2),

        "three_spikes":
            int(total_count >= 3),

        "first_spike_latency":
            first_latency,

        "second_spike_latency":
            second_latency,

        "third_spike_latency":
            third_latency,

        "last_post_exposure_latency":
            last_post_latency,

        "end_membrane_potential":
            end_potential,

        "final_membrane_potential":
            final_potential,

        "maximum_potential":
            np.max(potentials),

        "recovery_latency":
            recovery_latency,

        "recovery_failure":
            int(
                not np.isfinite(
                    recovery_latency
                )
            ),

        "encoding_count_error":
            sensory["count_error"],

        "encoding_conservation_error":
            sensory["conservation_error"],

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "weight_budget_error":
            abs(
                np.sum(synaptic_weights)
                - 3 * weight
            ),

        "output_without_input":
            int(
                sensory_count == 0
                and total_count > 0
            ),

        "spike_after_synaptic_delay":
            int(
                np.sum(
                    output_spikes[end + 1:]
                )
            ),

        "spike_accounting_error":
            abs(
                int(np.sum(output_spikes))
                - baseline_count
                - exposure_count
                - recovery_count
            )
    }

    if return_trace:

        return row, {
            "sensory_spikes":
                sensory["spikes"],

            "currents":
                currents,

            "potentials":
                potentials,

            "membrane_state":
                membrane_state,

            "output_spikes":
                output_spikes,

            "start":
                start,

            "end":
                end
        }

    return row


#run all trials
rows = []
lookup = {}

expected_trials = (
    len(configurations)
    * len(profiles)
    * len(exposure_steps)
    * len(phase_conditions)
)

print("=" * 100)
print("TEMPORARY MARKER EXPOSURE")
print("=" * 100)

print("Expected trials:", expected_trials)

for configuration in configurations:

    for profile, duration, phase_name in product(
        profiles,
        exposure_steps,
        phase_conditions
    ):

        row = run_trial(
            configuration,
            profile,
            duration,
            phase_name
        )

        rows.append(row)

        lookup[
            (
                configuration,
                profile,
                duration,
                phase_name
            )
        ] = row

    print(
        f"{configuration:24s} | "
        f"Completed {len(rows)}/{expected_trials}"
    )


#aggregate phase dependent results
groups = defaultdict(list)

for row in rows:

    key = (
        row["configuration"],
        row["profile"],
        row["exposure_steps"]
    )

    groups[key].append(row)

summaries = []

for key, group in groups.items():

    configuration, profile, duration = key

    architecture, weight = configurations[
        configuration
    ]

    counts = np.array([
        row["total_marker_spikes"]
        for row in group
    ])

    summary = {
        "configuration": configuration,
        "architecture": architecture,
        "weight": weight,

        "profile": profile,

        "exposure_steps": duration,
        "exposure_duration": duration * dt,

        "trial_count": len(group),

        "detection_percentage":
            100 * np.mean([
                row["detected"]
                for row in group
            ]),

        "during_exposure_percentage":
            100 * np.mean([
                row["detected_during_exposure"]
                for row in group
            ]),

        "delayed_detection_percentage":
            100 * np.mean([
                row["detected_only_after_exposure"]
                for row in group
            ]),

        "two_spike_percentage":
            100 * np.mean([
                row["two_spikes"]
                for row in group
            ]),

        "three_spike_percentage":
            100 * np.mean([
                row["three_spikes"]
                for row in group
            ]),

        "mean_marker_spikes":
            np.mean(counts),

        "minimum_marker_spikes":
            np.min(counts),

        "maximum_marker_spikes":
            np.max(counts),

        "marker_spike_std":
            np.std(counts),

        "phase_spike_spread":
            np.ptp(counts),

        "mean_exposure_spikes":
            np.mean([
                row["exposure_spike_count"]
                for row in group
            ]),

        "mean_recovery_spikes":
            np.mean([
                row["recovery_spike_count"]
                for row in group
            ]),

        "mean_first_latency":
            finite_mean([
                row["first_spike_latency"]
                for row in group
            ]),

        "minimum_first_latency":
            finite_min([
                row["first_spike_latency"]
                for row in group
            ]),

        "maximum_first_latency":
            finite_max([
                row["first_spike_latency"]
                for row in group
            ]),

        "mean_second_latency":
            finite_mean([
                row["second_spike_latency"]
                for row in group
            ]),

        "maximum_second_latency":
            finite_max([
                row["second_spike_latency"]
                for row in group
            ]),

        "mean_third_latency":
            finite_mean([
                row["third_spike_latency"]
                for row in group
            ]),

        "maximum_third_latency":
            finite_max([
                row["third_spike_latency"]
                for row in group
            ]),

        "mean_end_potential":
            np.mean([
                row["end_membrane_potential"]
                for row in group
            ]),

        "maximum_end_potential":
            max(
                row["end_membrane_potential"]
                for row in group
            ),

        "mean_recovery_latency":
            finite_mean([
                row["recovery_latency"]
                for row in group
            ]),

        "maximum_recovery_latency":
            finite_max([
                row["recovery_latency"]
                for row in group
            ]),

        "recovery_failures":
            sum(
                row["recovery_failure"]
                for row in group
            )
    }

    summaries.append(summary)


#find minimum reliable exposure
def minimum_reliable_duration(
    group,
    metric
):

    ordered = sorted(
        group,
        key=lambda row: row["exposure_steps"]
    )

    for i, row in enumerate(ordered):

        remaining = ordered[i:]

        if all(
            item[metric] >= 100 - tolerance
            for item in remaining
        ):

            return row["exposure_duration"]

    return np.nan


#aggregate configuration performance
performance = []

for configuration, profile in product(
    configurations,
    profiles
):

    group = [
        row for row in summaries

        if (
            row["configuration"] == configuration
            and row["profile"] == profile
        )
    ]

    trial_group = [
        row for row in rows

        if (
            row["configuration"] == configuration
            and row["profile"] == profile
        )
    ]

    architecture, weight = configurations[
        configuration
    ]

    result = {
        "configuration": configuration,
        "architecture": architecture,
        "weight": weight,
        "profile": profile,

        "minimum_reliable_exposure":
            minimum_reliable_duration(
                group,
                "detection_percentage"
            ),

        "minimum_reliable_during_exposure":
            minimum_reliable_duration(
                group,
                "during_exposure_percentage"
            ),

        "minimum_reliable_two_spikes":
            minimum_reliable_duration(
                group,
                "two_spike_percentage"
            ),

        "minimum_reliable_three_spikes":
            minimum_reliable_duration(
                group,
                "three_spike_percentage"
            ),

        "maximum_detection_percentage":
            max(
                row["detection_percentage"]
                for row in group
            ),

        "maximum_delayed_detection_percentage":
            max(
                row["delayed_detection_percentage"]
                for row in group
            ),

        "maximum_phase_spike_spread":
            max(
                row["phase_spike_spread"]
                for row in group
            ),

        "maximum_recovery_latency":
            finite_max([
                row["recovery_latency"]
                for row in trial_group
            ]),

        "recovery_failures":
            sum(
                row["recovery_failure"]
                for row in trial_group
            )
    }

    #extract selected exposure durations
    for duration in [5, 10, 20, 30, 50, 200]:

        selected = next(
            row for row in group

            if row["exposure_steps"] == duration
        )

        prefix = f"steps_{duration}"

        for metric in [
            "detection_percentage",
            "during_exposure_percentage",
            "two_spike_percentage",
            "three_spike_percentage",
            "mean_marker_spikes",
            "minimum_marker_spikes",
            "maximum_first_latency"
        ]:

            result[
                f"{prefix}_{metric}"
            ] = selected[metric]

    performance.append(result)


#validate duration prefix consistency
prefix_error = 0
prefix_comparisons = 0

for configuration, profile, phase_name in product(
    configurations,
    profiles,
    phase_conditions
):

    previous_count = 0

    for duration in exposure_steps:

        row = lookup[
            (
                configuration,
                profile,
                duration,
                phase_name
            )
        ]

        current_count = row[
            "total_marker_spikes"
        ]

        if current_count < previous_count:

            prefix_error += 1

        previous_count = current_count

        prefix_comparisons += 1


#validate mirrored profiles
mirror_error = 0.0

for configuration, duration, phase_name in product(
    configurations,
    exposure_steps,
    phase_conditions
):

    phases = phase_conditions[
        phase_name
    ]

    #synchronous phases are exactly permutation symmetric
    if not (
        abs(phases[0] - phases[1]) < tolerance
        and abs(phases[1] - phases[2]) < tolerance
    ):

        continue

    for first, second in [
        ("single_black", "right_black"),
        ("single_black", "centre_black"),
        ("two_black_left", "two_black_right")
    ]:

        first_row = lookup[
            (
                configuration,
                first,
                duration,
                phase_name
            )
        ]

        second_row = lookup[
            (
                configuration,
                second,
                duration,
                phase_name
            )
        ]

        mirror_error = max(
            mirror_error,
            abs(
                first_row["total_marker_spikes"]
                - second_row["total_marker_spikes"]
            )
        )


#save csv files
trials_path = (
    script_path.parent
    / "temporary_marker_trials.csv"
)

summary_path = (
    script_path.parent
    / "temporary_marker_summary.csv"
)

performance_path = (
    script_path.parent
    / "temporary_marker_performance.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Total trials:", len(rows))
print("Unique trials:", len(lookup))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))

print(
    "Zero duration controls:",
    sum(
        row["exposure_steps"] == 0
        for row in rows
    )
)

print(
    "White controls:",
    sum(
        row["profile"] == "white"
        for row in rows
    )
)

print(
    "Unique zero input controls:",
    sum(
        row["profile"] == "white"
        or row["exposure_steps"] == 0
        for row in rows
    )
)

for metric in [
    "encoding_count_error",
    "encoding_conservation_error",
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
    "baseline_spike_count",
    "spike_mismatches",
    "output_without_input",
    "spike_after_synaptic_delay",
    "spike_accounting_error",
    "recovery_failure"
]:

    print(
        f"Total {metric}:",
        sum(
            row[metric]
            for row in rows
        )
    )

print(
    "Duration prefix comparisons:",
    prefix_comparisons
)

print(
    "Duration prefix violations:",
    prefix_error
)

print(
    "Maximum mirror error:",
    mirror_error
)

print(
    "Maximum final membrane potential:",
    max(
        abs(row["final_membrane_potential"])
        for row in rows
    )
)


#report minimum reliable exposure
print("\n" + "=" * 100)
print("MINIMUM RELIABLE EXPOSURE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:24s} | "
        f"{row['profile']:20s} | "
        f"One={row['minimum_reliable_exposure']:.3f}s | "
        f"During={row['minimum_reliable_during_exposure']:.3f}s | "
        f"Two={row['minimum_reliable_two_spikes']:.3f}s | "
        f"Three={row['minimum_reliable_three_spikes']:.3f}s"
    )


#report short exposure performance
print("\n" + "=" * 100)
print("SHORT EXPOSURE PERFORMANCE")
print("=" * 100)

for row in performance:

    if row["profile"] not in [
        "background",
        "single_black",
        "uniform_partial",
        "two_black_left",
        "full_black"
    ]:

        continue

    print(
        f"{row['configuration']:24s} | "
        f"{row['profile']:20s} | "
        f"160ms={row['steps_5_detection_percentage']:.1f}% | "
        f"320ms={row['steps_10_detection_percentage']:.1f}% | "
        f"640ms={row['steps_20_detection_percentage']:.1f}% | "
        f"960ms={row['steps_30_detection_percentage']:.1f}% | "
        f"640ms spikes={row['steps_20_mean_marker_spikes']:.2f} | "
        f"640ms min spikes={row['steps_20_minimum_marker_spikes']}"
    )


#report background and delayed activity
print("\n" + "=" * 100)
print("BACKGROUND AND DELAYED ACTIVITY")
print("=" * 100)

for configuration in configurations:

    background = [
        row for row in rows

        if (
            row["configuration"] == configuration
            and row["profile"] == "background"
            and row["exposure_steps"] > 0
        )
    ]

    selected = [
        row for row in rows

        if (
            row["configuration"] == configuration
            and row["profile"] not in [
                "white",
                "background"
            ]
            and row["exposure_steps"] > 0
        )
    ]

    print(
        f"{configuration:24s} | "
        f"Background activation="
        f"{100 * np.mean([r['detected'] for r in background]):.2f}% | "
        f"Delayed only="
        f"{100 * np.mean([r['detected_only_after_exposure'] for r in selected]):.2f}% | "
        f"Max recovery spikes="
        f"{max(r['recovery_spike_count'] for r in selected)} | "
        f"Max recovery latency="
        f"{finite_max([r['recovery_latency'] for r in selected]):.3f}s"
    )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_metric(
    ax,
    profile,
    metric,
    ylabel
):

    for configuration in configurations:

        selected = sorted(
            [
                row for row in summaries

                if (
                    row["configuration"] == configuration
                    and row["profile"] == profile
                )
            ],
            key=lambda row: row["exposure_steps"]
        )

        ax.plot(
            [
                row["exposure_duration"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            markersize=3,
            label=configuration
        )

    ax.set_xlabel("Exposure duration (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(profile)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


#graph 1 detection reliability
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, profile in zip(
    axes.flat,
    [
        "background",
        "single_partial",
        "single_black",
        "uniform_partial",
        "two_black_left",
        "full_black"
    ]
):

    plot_metric(
        ax,
        profile,
        "detection_percentage",
        "Detection (%)"
    )

    ax.set_xlim(0, 1.6)
    ax.set_ylim(-5, 105)

save_figure(
    fig,
    "01_detection_reliability.png"
)


#graph 2 detection before leaving marker
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for ax, profile in zip(
    axes.flat,
    [
        "single_black",
        "uniform_partial",
        "two_black_left",
        "full_black"
    ]
):

    plot_metric(
        ax,
        profile,
        "during_exposure_percentage",
        "During exposure detection (%)"
    )

    ax.set_xlim(0, 1.6)
    ax.set_ylim(-5, 105)

save_figure(
    fig,
    "02_during_exposure_detection.png"
)


#graph 3 spike production
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for ax, profile in zip(
    axes.flat,
    [
        "single_black",
        "uniform_partial",
        "two_black_left",
        "full_black"
    ]
):

    plot_metric(
        ax,
        profile,
        "mean_marker_spikes",
        "Mean marker spike count"
    )

    ax.set_xlim(0, 1.6)

save_figure(
    fig,
    "03_marker_spike_production.png"
)


#graph 4 multiple spike reliability
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for j, profile in enumerate([
    "single_black",
    "uniform_partial",
    "full_black"
]):

    plot_metric(
        axes[0, j],
        profile,
        "two_spike_percentage",
        "Two spike reliability (%)"
    )

    plot_metric(
        axes[1, j],
        profile,
        "three_spike_percentage",
        "Three spike reliability (%)"
    )

    for i in range(2):

        axes[i, j].set_xlim(0, 1.6)
        axes[i, j].set_ylim(-5, 105)

save_figure(
    fig,
    "04_multiple_spike_reliability.png"
)


#graph 5 latency and recovery
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for j, profile in enumerate([
    "single_black",
    "uniform_partial",
    "full_black"
]):

    plot_metric(
        axes[0, j],
        profile,
        "maximum_first_latency",
        "Worst successful detection latency (s)"
    )

    plot_metric(
        axes[1, j],
        profile,
        "maximum_recovery_latency",
        "Worst recovery latency (s)"
    )

    for i in range(2):

        axes[i, j].set_xlim(0, 1.6)

save_figure(
    fig,
    "05_detection_and_recovery_latency.png"
)


#graph 6 minimum reliable exposure
selected_profiles = [
    "single_partial",
    "single_black",
    "uniform_partial",
    "two_black_left",
    "full_black"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 7)
)

for ax, metric, title in [
    (
        axes[0],
        "minimum_reliable_exposure",
        "One spike"
    ),
    (
        axes[1],
        "minimum_reliable_two_spikes",
        "Two spikes"
    ),
    (
        axes[2],
        "minimum_reliable_three_spikes",
        "Three spikes"
    )
]:

    matrix = np.full(
        (
            len(configurations),
            len(selected_profiles)
        ),
        np.nan
    )

    for i, configuration in enumerate(
        configurations
    ):

        for j, profile in enumerate(
            selected_profiles
        ):

            selected = next(
                row for row in performance

                if (
                    row["configuration"] == configuration
                    and row["profile"] == profile
                )
            )

            matrix[i, j] = selected[metric]

    masked = np.ma.masked_invalid(matrix)

    image = ax.imshow(
        masked,
        aspect="auto",
        vmin=0,
        vmax=6.4
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            label = (
                f"{value:.3f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8
            )

    ax.set_xticks(
        range(len(selected_profiles)),
        selected_profiles,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(configurations)),
        list(configurations)
    )

    ax.set_title(title)

    fig.colorbar(
        image,
        ax=ax,
        label="Minimum reliable exposure (s)"
    )

save_figure(
    fig,
    "06_minimum_reliable_exposure.png"
)


#graph 7 representative neural traces
fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 9)
)

for i, configuration in enumerate([
    "C_averaged_1.00",
    "F_independent_1.00"
]):

    for j, profile in enumerate([
        "background",
        "single_black",
        "full_black"
    ]):

        _, trace = run_trial(
            configuration,
            profile,
            20,
            "staggered_a_0.25",
            return_trace=True
        )

        start = trace["start"]
        end = trace["end"]

        first = start - 10
        last = end + 30

        time = (
            np.arange(first, last)
            - start + 1
        ) * dt

        ax = axes[i, j]

        ax.axvspan(
            0,
            20 * dt,
            alpha=0.12,
            label="Marker exposure"
        )

        ax.plot(
            time,
            trace["potentials"][first:last],
            label="Membrane potential"
        )

        ax.axhline(
            threshold,
            linestyle="--",
            label="Threshold"
        )

        fired = (
            trace["output_spikes"][first:last]
            == 1
        )

        ax.scatter(
            time[fired],
            trace["potentials"][first:last][fired],
            s=20,
            label="Marker spike"
        )

        ax.set_title(
            f"{configuration}: {profile}"
        )

        ax.set_xlabel("Time from exposure onset (s)")
        ax.set_ylabel("Membrane potential")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "07_temporary_marker_neural_traces.png"
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
