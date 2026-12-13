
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
background_steps = 1000

repetitions = 30
random_seed = 42
tolerance = 1e-9


#candidate configurations
configurations = {
    "B_averaged_0.75": ("averaged", 0.75),
    "C_averaged_1.00": ("averaged", 1.00),
    "E_independent_0.75": ("independent", 0.75),
    "F_independent_1.00": ("independent", 1.00)
}


#experimental parameters
background_values = [
    0.0, 0.05, 0.1
]

noise_levels = [
    0.0, 0.01, 0.025,
    0.05, 0.1, 0.15, 0.2
]

noise_modes = [
    "independent",
    "common"
]

marker_profiles = {
    "single_partial": (0.5, 0.0, 0.0),
    "single_black": (1.0, 0.0, 0.0),
    "uniform_partial": (0.5, 0.5, 0.5),
    "uneven_partial": (0.25, 0.5, 0.75),
    "two_black": (1.0, 1.0, 0.0),
    "full_black": (1.0, 1.0, 1.0)
}

marker_durations = [
    3, 5, 10, 20, 40
]

disturbance_intensities = [
    0.25, 0.5, 0.75, 1.0
]

disturbance_steps = [
    1, 2, 3, 5, 10, 20
]

disturbance_profiles = {
    "single_sensor": (1.0, 0.0, 0.0),
    "two_sensors": (1.0, 1.0, 0.0),
    "all_sensors": (1.0, 1.0, 1.0)
}


#deterministic phase conditions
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
        ] = np.array([
            (phase + offset) % 1.0
            for phase in phases
        ])


#shared random sequences
rng = np.random.default_rng(random_seed)

maximum_steps = max(
    background_steps,
    baseline_steps
    + max(marker_durations)
    + recovery_steps
)

independent_noise = rng.standard_normal(
    (repetitions, maximum_steps, 3)
)

common_noise = rng.standard_normal(
    (repetitions, maximum_steps, 1)
)

random_phases = rng.uniform(
    0.0,
    1.0,
    size=(repetitions, 3)
)


#utility functions
def finite_mean(values):

    """calculates the mean of finite values"""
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

    """calculates the maximum of finite values"""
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

    """writes experiment records to a csv file"""
    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, filename):

    """saves a figure in the experiment graph directory"""
    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#apply sensor noise
def apply_noise(
    clean_inputs,
    noise_std,
    noise_mode,
    repetition
):

    """applies independent or common sensor noise and measures clipping"""
    steps = len(clean_inputs)

    if noise_mode == "independent":

        noise = independent_noise[
            repetition, :steps
        ]

    elif noise_mode == "common":

        noise = common_noise[
            repetition, :steps
        ]

    else:

        raise ValueError(
            "Invalid noise mode"
        )

    raw_noisy = (
        clean_inputs
        + noise_std * noise
    )

    noisy_inputs = np.clip(
        raw_noisy,
        0.0,
        1.0
    )

    clipped_percentage = (
        100 * np.mean(
            (raw_noisy < 0)
            | (raw_noisy > 1)
        )
    )

    return (
        noisy_inputs,
        clipped_percentage
    )


#deterministic sensory encoding
def encode(
    sensor_inputs,
    architecture,
    initial_phases
):

    """encodes sensor inputs as deterministic spikes and measures encoding errors"""
    if architecture == "averaged":

        encoded_inputs = np.mean(
            sensor_inputs,
            axis=1,
            keepdims=True
        )

        phases = initial_phases[:1].copy()

    else:

        encoded_inputs = sensor_inputs

        phases = initial_phases.copy()

    starting_phases = phases.copy()

    increments = (
        encoded_inputs
        * max_frequency
        * dt
    )

    spikes = np.zeros(
        increments.shape,
        dtype=np.int8
    )

    for t in range(len(increments)):

        phases += increments[t]

        fired = (
            phases >= 1.0 - 1e-12
        )

        spikes[t] = fired

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    expected_counts = np.sum(
        increments,
        axis=0
    )

    actual_counts = np.sum(
        spikes,
        axis=0
    )

    count_error = np.max(
        np.abs(
            actual_counts
            - expected_counts
        )
    )

    conservation_error = np.max(
        np.abs(
            starting_phases
            + expected_counts
            - actual_counts
            - phases
        )
    )

    return (
        spikes,
        count_error,
        conservation_error
    )


#simulate marker neuron
def simulate(
    configuration,
    sensor_inputs,
    initial_phases
):

    """simulates marker neuron activity and validates the neural dynamics"""
    architecture, weight = configurations[
        configuration
    ]

    sensory_spikes, count_error, conservation_error = encode(
        sensor_inputs,
        architecture,
        initial_phases
    )

    if architecture == "averaged":

        weights = np.array([
            3 * weight
        ])

    else:

        weights = np.full(
            3,
            weight
        )

    delayed_spikes = np.zeros_like(
        sensory_spikes
    )

    delayed_spikes[1:] = (
        sensory_spikes[:-1]
    )

    currents = delayed_spikes @ weights

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    output_spikes = np.zeros(
        len(sensor_inputs),
        dtype=np.int8
    )

    potentials = np.zeros(
        len(sensor_inputs)
    )

    for t in range(len(sensor_inputs)):

        spike, potential = neuron.step(
            currents[t],
            dt
        )

        output_spikes[t] = int(spike)
        potentials[t] = potential

    #validate membrane dynamics
    previous_potentials = np.zeros(
        len(sensor_inputs)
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

    return {
        "sensory_spikes": sensory_spikes,
        "output_spikes": output_spikes,
        "potentials": potentials,
        "currents": currents,

        "encoding_count_error":
            count_error,

        "encoding_conservation_error":
            conservation_error,

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "weight_budget_error":
            abs(np.sum(weights) - 3 * weight),

        "output_without_input":
            int(
                np.sum(sensory_spikes) == 0
                and np.sum(output_spikes) > 0
            ),

        "current_bound_violations":
            np.count_nonzero(
                (currents < -tolerance)
                | (
                    currents
                    > np.sum(weights) + tolerance
                )
            )
    }


#extract validation metrics
def validation_metrics(trace):

    """extracts validation measurements from a simulation trace"""
    return {
        key: trace[key]

        for key in [
            "encoding_count_error",
            "encoding_conservation_error",
            "potential_error",
            "spike_mismatches",
            "weight_budget_error",
            "output_without_input",
            "current_bound_violations"
        ]
    }


#measure temporary response
def measure_response(
    trace,
    start,
    end
):

    """measures baseline, exposure and recovery activity including delayed sensory input"""
    spikes = trace["output_spikes"]

    baseline_count = int(
        np.sum(spikes[:start])
    )

    exposure_count = int(
        np.sum(spikes[start:end])
    )

    #include final delayed sensory input
    response_end = min(
        end + 1,
        len(spikes)
    )

    response_count = int(
        np.sum(
            spikes[start:response_end]
        )
    )

    recovery_count = int(
        np.sum(spikes[response_end:])
    )

    response_indices = np.flatnonzero(
        spikes[start:response_end]
    )

    latency = (
        (response_indices[0] + 1) * dt
        if len(response_indices)
        else np.nan
    )

    return {
        "baseline_spikes":
            baseline_count,

        "baseline_false_detection":
            int(baseline_count > 0),

        "exposure_spikes":
            exposure_count,

        "response_spikes":
            response_count,

        "recovery_spikes":
            recovery_count,

        "detected":
            int(response_count > 0),

        "detected_during_exposure":
            int(exposure_count > 0),

        "delayed_only":
            int(
                exposure_count == 0
                and response_count > 0
            ),

        "two_spikes":
            int(response_count >= 2),

        "three_spikes":
            int(response_count >= 3),

        "first_latency":
            latency,

        "maximum_potential":
            np.max(
                trace["potentials"][
                    start:response_end
                ]
            ),

        "spike_accounting_error":
            abs(
                int(np.sum(spikes))
                - baseline_count
                - response_count
                - recovery_count
            )
    }


#experiment a continuous background noise
background_rows = []

print("=" * 100)
print("EXPERIMENT A: CONTINUOUS BACKGROUND NOISE")
print("=" * 100)

for configuration in configurations:

    architecture, weight = configurations[
        configuration
    ]

    for background, noise_std, noise_mode, repetition in product(
        background_values,
        noise_levels,
        noise_modes,
        range(repetitions)
    ):

        clean = np.full(
            (background_steps, 3),
            background
        )

        noisy, clipped = apply_noise(
            clean,
            noise_std,
            noise_mode,
            repetition
        )

        trace = simulate(
            configuration,
            noisy,
            random_phases[repetition]
        )

        spikes = trace["output_spikes"]

        spike_count = int(
            np.sum(spikes)
        )

        spike_indices = np.flatnonzero(
            spikes
        )

        first_latency = (
            (spike_indices[0] + 1) * dt
            if len(spike_indices)
            else np.nan
        )

        row = {
            "configuration": configuration,
            "architecture": architecture,
            "weight": weight,

            "background": background,
            "noise_std": noise_std,
            "noise_mode": noise_mode,
            "repetition": repetition,

            "mean_sensor_input":
                np.mean(noisy),

            "sensor_input_std":
                np.std(noisy),

            "mean_averaged_input":
                np.mean(
                    np.mean(noisy, axis=1)
                ),

            "averaged_input_std":
                np.std(
                    np.mean(noisy, axis=1)
                ),

            "clipped_percentage":
                clipped,

            "marker_spikes":
                spike_count,

            "marker_rate":
                spike_count
                / (background_steps * dt),

            "false_detection":
                int(spike_count > 0),

            "two_spikes":
                int(spike_count >= 2),

            "three_spikes":
                int(spike_count >= 3),

            "first_false_latency":
                first_latency,

            "maximum_potential":
                np.max(trace["potentials"])
        }

        row.update(
            validation_metrics(trace)
        )

        background_rows.append(row)

    print(
        f"{configuration:24s} | "
        f"Completed {len(background_rows)}/5040"
    )


#experiment b noisy marker exposure
marker_rows = []

print("\n" + "=" * 100)
print("EXPERIMENT B: NOISY MARKER EXPOSURE")
print("=" * 100)

for configuration in configurations:

    architecture, weight = configurations[
        configuration
    ]

    for profile, duration, noise_std, noise_mode, repetition in product(
        marker_profiles,
        marker_durations,
        noise_levels,
        noise_modes,
        range(repetitions)
    ):

        total_steps = (
            baseline_steps
            + duration
            + recovery_steps
        )

        start = baseline_steps
        end = start + duration

        clean = np.zeros(
            (total_steps, 3)
        )

        clean[start:end] = (
            marker_profiles[profile]
        )

        noisy, clipped = apply_noise(
            clean,
            noise_std,
            noise_mode,
            repetition
        )

        trace = simulate(
            configuration,
            noisy,
            random_phases[repetition]
        )

        #create matched no marker control
        control_clean = np.zeros_like(
            clean
        )

        control_noisy, _ = apply_noise(
            control_clean,
            noise_std,
            noise_mode,
            repetition
        )

        control_trace = simulate(
            configuration,
            control_noisy,
            random_phases[repetition]
        )

        response = measure_response(
            trace,
            start,
            end
        )

        control_response = measure_response(
            control_trace,
            start,
            end
        )

        row = {
            "configuration": configuration,
            "architecture": architecture,
            "weight": weight,

            "profile": profile,
            "exposure_steps": duration,
            "exposure_duration": duration * dt,

            "noise_std": noise_std,
            "noise_mode": noise_mode,
            "repetition": repetition,

            "mean_marker_input":
                np.mean(noisy[start:end]),

            "mean_background_input":
                np.mean(noisy[:start]),

            "clipped_percentage":
                clipped,

            "control_response_spikes":
                control_response["response_spikes"],

            "control_detected":
                control_response["detected"],

            "clean_detection":
                int(
                    response["detected"]
                    and not response[
                        "baseline_false_detection"
                    ]
                    and not control_response[
                        "detected"
                    ]
                ),

            "additional_marker_spikes":
                response["response_spikes"]
                - control_response["response_spikes"],

            "baseline_control_mismatch":
                np.count_nonzero(
                    trace["output_spikes"][:start]
                    != control_trace[
                        "output_spikes"
                    ][:start]
                )
        }

        row.update(response)

        row.update(
            validation_metrics(trace)
        )

        for key, value in validation_metrics(
            control_trace
        ).items():

            row[f"control_{key}"] = value

        marker_rows.append(row)

    print(
        f"{configuration:24s} | "
        f"Completed {len(marker_rows)}/50400"
    )


#experiment c temporary sensor disturbances
disturbance_rows = []

print("\n" + "=" * 100)
print("EXPERIMENT C: TEMPORARY DISTURBANCES")
print("=" * 100)

for configuration in configurations:

    architecture, weight = configurations[
        configuration
    ]

    for profile, intensity, duration, phase_name in product(
        disturbance_profiles,
        disturbance_intensities,
        disturbance_steps,
        phase_conditions
    ):

        total_steps = (
            baseline_steps
            + duration
            + recovery_steps
        )

        start = baseline_steps
        end = start + duration

        clean = np.zeros(
            (total_steps, 3)
        )

        clean[start:end] = (
            np.asarray(
                disturbance_profiles[profile]
            )
            * intensity
        )

        trace = simulate(
            configuration,
            clean,
            phase_conditions[phase_name]
        )

        response = measure_response(
            trace,
            start,
            end
        )

        row = {
            "configuration": configuration,
            "architecture": architecture,
            "weight": weight,

            "profile": profile,
            "intensity": intensity,

            "duration_steps": duration,
            "duration": duration * dt,

            "phase": phase_name
        }

        row.update(response)

        row.update(
            validation_metrics(trace)
        )

        disturbance_rows.append(row)

    print(
        f"{configuration:24s} | "
        f"Completed {len(disturbance_rows)}/4608"
    )


#aggregate continuous background results
background_groups = defaultdict(list)

for row in background_rows:

    key = (
        row["configuration"],
        row["background"],
        row["noise_std"],
        row["noise_mode"]
    )

    background_groups[key].append(row)

background_summary = []

for key, group in background_groups.items():

    configuration, background, noise_std, noise_mode = key

    result = {
        "configuration": configuration,
        "background": background,
        "noise_std": noise_std,
        "noise_mode": noise_mode,

        "trial_count": len(group),

        "false_detection_percentage":
            100 * np.mean([
                row["false_detection"]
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
            np.mean([
                row["marker_spikes"]
                for row in group
            ]),

        "maximum_marker_spikes":
            max(
                row["marker_spikes"]
                for row in group
            ),

        "mean_marker_rate":
            np.mean([
                row["marker_rate"]
                for row in group
            ]),

        "marker_rate_std":
            np.std([
                row["marker_rate"]
                for row in group
            ]),

        "mean_first_false_latency":
            finite_mean([
                row["first_false_latency"]
                for row in group
            ]),

        "mean_sensor_input":
            np.mean([
                row["mean_sensor_input"]
                for row in group
            ]),

        "mean_sensor_input_std":
            np.mean([
                row["sensor_input_std"]
                for row in group
            ]),

        "mean_averaged_input_std":
            np.mean([
                row["averaged_input_std"]
                for row in group
            ]),

        "mean_clipped_percentage":
            np.mean([
                row["clipped_percentage"]
                for row in group
            ]),

        "maximum_potential":
            max(
                row["maximum_potential"]
                for row in group
            )
    }

    background_summary.append(result)


#aggregate noisy marker results
marker_groups = defaultdict(list)

for row in marker_rows:

    key = (
        row["configuration"],
        row["profile"],
        row["exposure_steps"],
        row["noise_std"],
        row["noise_mode"]
    )

    marker_groups[key].append(row)

marker_summary = []

for key, group in marker_groups.items():

    configuration, profile, duration, noise_std, noise_mode = key

    result = {
        "configuration": configuration,
        "profile": profile,

        "exposure_steps": duration,
        "exposure_duration": duration * dt,

        "noise_std": noise_std,
        "noise_mode": noise_mode,

        "trial_count": len(group),

        "detection_percentage":
            100 * np.mean([
                row["detected"]
                for row in group
            ]),

        "clean_detection_percentage":
            100 * np.mean([
                row["clean_detection"]
                for row in group
            ]),

        "during_exposure_percentage":
            100 * np.mean([
                row["detected_during_exposure"]
                for row in group
            ]),

        "baseline_false_percentage":
            100 * np.mean([
                row["baseline_false_detection"]
                for row in group
            ]),

        "control_false_percentage":
            100 * np.mean([
                row["control_detected"]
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
            np.mean([
                row["response_spikes"]
                for row in group
            ]),

        "minimum_marker_spikes":
            min(
                row["response_spikes"]
                for row in group
            ),

        "maximum_marker_spikes":
            max(
                row["response_spikes"]
                for row in group
            ),

        "mean_additional_marker_spikes":
            np.mean([
                row["additional_marker_spikes"]
                for row in group
            ]),

        "mean_recovery_spikes":
            np.mean([
                row["recovery_spikes"]
                for row in group
            ]),

        "mean_first_latency":
            finite_mean([
                row["first_latency"]
                for row in group
            ]),

        "maximum_first_latency":
            finite_max([
                row["first_latency"]
                for row in group
            ]),

        "mean_marker_input":
            np.mean([
                row["mean_marker_input"]
                for row in group
            ])
    }

    marker_summary.append(result)


#aggregate temporary disturbances
disturbance_groups = defaultdict(list)

for row in disturbance_rows:

    key = (
        row["configuration"],
        row["profile"],
        row["intensity"],
        row["duration_steps"]
    )

    disturbance_groups[key].append(row)

disturbance_summary = []

for key, group in disturbance_groups.items():

    configuration, profile, intensity, duration = key

    result = {
        "configuration": configuration,
        "profile": profile,
        "intensity": intensity,

        "duration_steps": duration,
        "duration": duration * dt,

        "trial_count": len(group),

        "activation_percentage":
            100 * np.mean([
                row["detected"]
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
            np.mean([
                row["response_spikes"]
                for row in group
            ]),

        "maximum_marker_spikes":
            max(
                row["response_spikes"]
                for row in group
            ),

        "mean_first_latency":
            finite_mean([
                row["first_latency"]
                for row in group
            ]),

        "maximum_first_latency":
            finite_max([
                row["first_latency"]
                for row in group
            ]),

        "maximum_potential":
            max(
                row["maximum_potential"]
                for row in group
            )
    }

    disturbance_summary.append(result)


#aggregate overall candidate performance
performance = []

for configuration, noise_std, noise_mode in product(
    configurations,
    noise_levels,
    noise_modes
):

    bg = [
        row for row in background_rows

        if (
            row["configuration"] == configuration
            and row["noise_std"] == noise_std
            and row["noise_mode"] == noise_mode
        )
    ]

    mk = [
        row for row in marker_rows

        if (
            row["configuration"] == configuration
            and row["noise_std"] == noise_std
            and row["noise_mode"] == noise_mode
        )
    ]

    result = {
        "configuration": configuration,
        "noise_std": noise_std,
        "noise_mode": noise_mode,

        "background_false_percentage":
            100 * np.mean([
                row["false_detection"]
                for row in bg
            ]),

        "background_maximum_spikes":
            max(
                row["marker_spikes"]
                for row in bg
            ),

        "background_mean_rate":
            np.mean([
                row["marker_rate"]
                for row in bg
            ]),

        "marker_detection_percentage":
            100 * np.mean([
                row["detected"]
                for row in mk
            ]),

        "marker_clean_detection_percentage":
            100 * np.mean([
                row["clean_detection"]
                for row in mk
            ]),

        "marker_baseline_false_percentage":
            100 * np.mean([
                row["baseline_false_detection"]
                for row in mk
            ]),

        "marker_control_false_percentage":
            100 * np.mean([
                row["control_detected"]
                for row in mk
            ])
    }

    for profile in marker_profiles:

        for duration in marker_durations:

            selected = next(
                row for row in marker_summary

                if (
                    row["configuration"]
                    == configuration

                    and row["noise_std"]
                    == noise_std

                    and row["noise_mode"]
                    == noise_mode

                    and row["profile"]
                    == profile

                    and row["exposure_steps"]
                    == duration
                )
            )

            prefix = (
                f"{profile}_{duration}_steps"
            )

            for metric in [
                "detection_percentage",
                "clean_detection_percentage",
                "two_spike_percentage",
                "three_spike_percentage",
                "mean_marker_spikes",
                "minimum_marker_spikes",
                "mean_first_latency"
            ]:

                result[
                    f"{prefix}_{metric}"
                ] = selected[metric]

    performance.append(result)


#validate all experiments
all_rows = (
    background_rows
    + marker_rows
    + disturbance_rows
)

validation_keys = [
    "encoding_count_error",
    "encoding_conservation_error",
    "potential_error",
    "weight_budget_error"
]

print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print(
    "Background trials:",
    len(background_rows)
)

print(
    "Marker trials:",
    len(marker_rows)
)

print(
    "Disturbance trials:",
    len(disturbance_rows)
)

print(
    "Total primary trials:",
    len(all_rows)
)

print(
    "Additional matched control simulations:",
    len(marker_rows)
)

print(
    "Background summary configurations:",
    len(background_summary)
)

print(
    "Marker summary configurations:",
    len(marker_summary)
)

print(
    "Disturbance summary configurations:",
    len(disturbance_summary)
)

print(
    "Performance configurations:",
    len(performance)
)

for metric in validation_keys:

    print(
        f"Maximum {metric}:",
        max(
            row[metric]
            for row in all_rows
        )
    )

    print(
        f"Maximum control_{metric}:",
        max(
            row[f"control_{metric}"]
            for row in marker_rows
        )
    )

for metric in [
    "spike_mismatches",
    "output_without_input",
    "current_bound_violations"
]:

    print(
        f"Total {metric}:",
        sum(
            row[metric]
            for row in all_rows
        )
    )

    print(
        f"Total control_{metric}:",
        sum(
            row[f"control_{metric}"]
            for row in marker_rows
        )
    )

print(
    "Baseline control mismatches:",
    sum(
        row["baseline_control_mismatch"]
        for row in marker_rows
    )
)

print(
    "Spike accounting errors:",
    sum(
        row["spike_accounting_error"]
        for row in marker_rows
        + disturbance_rows
    )
)

print(
    "Zero input background spikes:",
    sum(
        row["marker_spikes"]
        for row in background_rows

        if (
            row["background"] == 0
            and row["noise_std"] == 0
        )
    )
)

print(
    "Noiseless marker baseline spikes:",
    sum(
        row["baseline_spikes"]
        for row in marker_rows

        if row["noise_std"] == 0
    )
)

print(
    "Noiseless marker recovery spikes:",
    sum(
        row["recovery_spikes"]
        for row in marker_rows

        if row["noise_std"] == 0
    )
)

print(
    "Disturbance baseline spikes:",
    sum(
        row["baseline_spikes"]
        for row in disturbance_rows
    )
)

print(
    "Disturbance recovery spikes:",
    sum(
        row["recovery_spikes"]
        for row in disturbance_rows
    )
)


#validate identical zero noise conditions
zero_noise_lookup = {}

for row in background_rows:

    if row["noise_std"] != 0:

        continue

    key = (
        row["configuration"],
        row["background"],
        row["repetition"]
    )

    zero_noise_lookup.setdefault(
        key, []
    ).append(row["marker_spikes"])

print(
    "Zero noise background mode mismatches:",
    sum(
        len(set(values)) != 1
        for values in zero_noise_lookup.values()
    )
)

zero_noise_lookup = {}

for row in marker_rows:

    if row["noise_std"] != 0:

        continue

    key = (
        row["configuration"],
        row["profile"],
        row["exposure_steps"],
        row["repetition"]
    )

    zero_noise_lookup.setdefault(
        key, []
    ).append(row["response_spikes"])

print(
    "Zero noise marker mode mismatches:",
    sum(
        len(set(values)) != 1
        for values in zero_noise_lookup.values()
    )
)


#save csv files
output_files = {
    "marker_noise_background_trials.csv":
        background_rows,

    "marker_noise_background_summary.csv":
        background_summary,

    "marker_noise_exposure_trials.csv":
        marker_rows,

    "marker_noise_exposure_summary.csv":
        marker_summary,

    "marker_noise_disturbance_trials.csv":
        disturbance_rows,

    "marker_noise_disturbance_summary.csv":
        disturbance_summary,

    "marker_noise_performance.csv":
        performance
}

for filename, data in output_files.items():

    write_csv(
        script_path.parent / filename,
        data
    )


#console report background robustness
print("\n" + "=" * 100)
print("CONTINUOUS BACKGROUND NOISE PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:24s} | "
        f"{row['noise_mode']:11s} | "
        f"Noise={row['noise_std']:.3f} | "
        f"False={row['background_false_percentage']:.2f}% | "
        f"Max spikes={row['background_maximum_spikes']} | "
        f"Mean rate={row['background_mean_rate']:.4f}Hz"
    )


#console report noisy marker detection
print("\n" + "=" * 100)
print("NOISY MARKER DETECTION PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:24s} | "
        f"{row['noise_mode']:11s} | "
        f"Noise={row['noise_std']:.3f} | "
        f"Full96ms="
        f"{row['full_black_3_steps_clean_detection_percentage']:.1f}% | "
        f"Full160ms="
        f"{row['full_black_5_steps_clean_detection_percentage']:.1f}% | "
        f"Partial320ms="
        f"{row['uniform_partial_10_steps_clean_detection_percentage']:.1f}% | "
        f"Single640ms="
        f"{row['single_black_20_steps_clean_detection_percentage']:.1f}% | "
        f"Full320ms min spikes="
        f"{row['full_black_10_steps_minimum_marker_spikes']} | "
        f"Baseline false="
        f"{row['marker_baseline_false_percentage']:.2f}%"
    )


#console report short disturbances
print("\n" + "=" * 100)
print("TEMPORARY DISTURBANCE PERFORMANCE")
print("=" * 100)

for configuration, profile in product(
    configurations,
    disturbance_profiles
):

    group = [
        row for row in disturbance_summary

        if (
            row["configuration"] == configuration
            and row["profile"] == profile
            and row["intensity"] == 1.0
        )
    ]

    group = sorted(
        group,
        key=lambda row: row["duration_steps"]
    )

    values = {
        row["duration_steps"]:
            row["activation_percentage"]

        for row in group
    }

    print(
        f"{configuration:24s} | "
        f"{profile:15s} | "
        f"32ms={values[1]:.1f}% | "
        f"64ms={values[2]:.1f}% | "
        f"96ms={values[3]:.1f}% | "
        f"160ms={values[5]:.1f}% | "
        f"320ms={values[10]:.1f}% | "
        f"640ms={values[20]:.1f}%"
    )


#graph 1 background false detection
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for i, noise_mode in enumerate(
    noise_modes
):

    for j, background in enumerate(
        background_values
    ):

        ax = axes[i, j]

        for configuration in configurations:

            selected = sorted(
                [
                    row for row in background_summary

                    if (
                        row["configuration"]
                        == configuration

                        and row["background"]
                        == background

                        and row["noise_mode"]
                        == noise_mode
                    )
                ],
                key=lambda row: row["noise_std"]
            )

            ax.plot(
                [
                    row["noise_std"]
                    for row in selected
                ],
                [
                    row["false_detection_percentage"]
                    for row in selected
                ],
                marker="o",
                label=configuration
            )

        ax.set_title(
            f"{noise_mode}, background={background}"
        )

        ax.set_xlabel("Noise standard deviation")
        ax.set_ylabel("False detection (%)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "01_background_false_detection.png"
)


#graph 2 background spike production
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for i, noise_mode in enumerate(
    noise_modes
):

    for configuration in configurations:

        selected = sorted(
            [
                row for row in background_summary

                if (
                    row["configuration"]
                    == configuration

                    and row["background"] == 0.1

                    and row["noise_mode"]
                    == noise_mode
                )
            ],
            key=lambda row: row["noise_std"]
        )

        for j, metric in enumerate([
            "mean_marker_rate",
            "maximum_marker_spikes"
        ]):

            axes[i, j].plot(
                [
                    row["noise_std"]
                    for row in selected
                ],
                [
                    row[metric]
                    for row in selected
                ],
                marker="o",
                label=configuration
            )

    axes[i, 0].set_ylabel(
        "Mean marker firing rate (Hz)"
    )

    axes[i, 1].set_ylabel(
        "Maximum marker spike count"
    )

    for ax in axes[i]:

        ax.set_title(
            f"{noise_mode}, background=0.1"
        )

        ax.set_xlabel(
            "Noise standard deviation"
        )

        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "02_background_spike_production.png"
)


#graph 3 noise suppression through averaging
fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, noise_mode in zip(
    axes,
    noise_modes
):

    selected = sorted(
        [
            row for row in background_summary

            if (
                row["configuration"]
                == "C_averaged_1.00"

                and row["background"] == 0.1

                and row["noise_mode"]
                == noise_mode
            )
        ],
        key=lambda row: row["noise_std"]
    )

    for metric, label in [
        (
            "mean_sensor_input_std",
            "Individual sensor readings"
        ),
        (
            "mean_averaged_input_std",
            "Averaged sensor readings"
        )
    ]:

        ax.plot(
            [
                row["noise_std"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=label
        )

    ax.set_title(noise_mode)
    ax.set_xlabel("Injected noise standard deviation")
    ax.set_ylabel("Measured input standard deviation")
    ax.grid(alpha=0.3)
    ax.legend()

save_figure(
    fig,
    "03_averaging_noise_suppression.png"
)


#graph 4 noisy marker reliability
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for i, noise_mode in enumerate(
    noise_modes
):

    for j, profile in enumerate([
        "single_black",
        "uniform_partial",
        "full_black"
    ]):

        ax = axes[i, j]

        for configuration in configurations:

            selected = sorted(
                [
                    row for row in marker_summary

                    if (
                        row["configuration"]
                        == configuration

                        and row["profile"]
                        == profile

                        and row["exposure_steps"]
                        == 10

                        and row["noise_mode"]
                        == noise_mode
                    )
                ],
                key=lambda row: row["noise_std"]
            )

            ax.plot(
                [
                    row["noise_std"]
                    for row in selected
                ],
                [
                    row["clean_detection_percentage"]
                    for row in selected
                ],
                marker="o",
                label=configuration
            )

        ax.set_title(
            f"{noise_mode}: {profile}"
        )

        ax.set_xlabel("Noise standard deviation")
        ax.set_ylabel("Clean detection (%)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "04_noisy_marker_detection.png"
)


#graph 5 multiple spike reliability
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for i, noise_mode in enumerate(
    noise_modes
):

    for j, profile in enumerate([
        "single_black",
        "uniform_partial",
        "full_black"
    ]):

        ax = axes[i, j]

        for configuration in configurations:

            selected = sorted(
                [
                    row for row in marker_summary

                    if (
                        row["configuration"]
                        == configuration

                        and row["profile"]
                        == profile

                        and row["exposure_steps"]
                        == 20

                        and row["noise_mode"]
                        == noise_mode
                    )
                ],
                key=lambda row: row["noise_std"]
            )

            ax.plot(
                [
                    row["noise_std"]
                    for row in selected
                ],
                [
                    row["three_spike_percentage"]
                    for row in selected
                ],
                marker="o",
                label=configuration
            )

        ax.set_title(
            f"{noise_mode}: {profile}"
        )

        ax.set_xlabel("Noise standard deviation")
        ax.set_ylabel("Three spike reliability (%)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "05_multiple_spike_noise_robustness.png"
)


#graph 6 disturbance sensitivity
fig, axes = plt.subplots(
    4, 3,
    figsize=(17, 16)
)

for i, configuration in enumerate(
    configurations
):

    for j, profile in enumerate(
        disturbance_profiles
    ):

        matrix = np.zeros(
            (
                len(disturbance_intensities),
                len(disturbance_steps)
            )
        )

        for a, intensity in enumerate(
            disturbance_intensities
        ):

            for b, duration in enumerate(
                disturbance_steps
            ):

                selected = next(
                    row for row in disturbance_summary

                    if (
                        row["configuration"]
                        == configuration

                        and row["profile"]
                        == profile

                        and row["intensity"]
                        == intensity

                        and row["duration_steps"]
                        == duration
                    )
                )

                matrix[a, b] = selected[
                    "activation_percentage"
                ]

        ax = axes[i, j]

        image = ax.imshow(
            matrix,
            aspect="auto",
            vmin=0,
            vmax=100
        )

        for a in range(matrix.shape[0]):

            for b in range(matrix.shape[1]):

                ax.text(
                    b,
                    a,
                    f"{matrix[a, b]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

        ax.set_xticks(
            range(len(disturbance_steps)),
            [
                int(step * dt * 1000)
                for step in disturbance_steps
            ]
        )

        ax.set_yticks(
            range(len(disturbance_intensities)),
            disturbance_intensities
        )

        ax.set_xlabel("Duration (ms)")
        ax.set_ylabel("Disturbance intensity")

        ax.set_title(
            f"{configuration}\n{profile}"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Activation (%)"
        )

save_figure(
    fig,
    "06_temporary_disturbance_sensitivity.png"
)


#graph 7 representative noisy neural traces
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for i, configuration in enumerate([
    "C_averaged_1.00",
    "F_independent_1.00"
]):

    for j, noise_std in enumerate([
        0.0, 0.1, 0.2
    ]):

        duration = 20

        start = baseline_steps
        end = start + duration

        clean = np.zeros(
            (
                baseline_steps
                + duration
                + recovery_steps,
                3
            )
        )

        clean[start:end] = (
            marker_profiles["uniform_partial"]
        )

        noisy, _ = apply_noise(
            clean,
            noise_std,
            "independent",
            0
        )

        trace = simulate(
            configuration,
            noisy,
            random_phases[0]
        )

        first = start - 30
        last = end + 30

        time = (
            np.arange(first, last)
            - start + 1
        ) * dt

        ax = axes[i, j]

        ax.axvspan(
            0,
            duration * dt,
            alpha=0.12,
            label="Marker exposure"
        )

        ax.plot(
            time,
            np.mean(
                noisy[first:last],
                axis=1
            ),
            alpha=0.7,
            label="Mean ground input"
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
            f"{configuration}, noise={noise_std}"
        )

        ax.set_xlabel("Time from marker onset (s)")
        ax.set_ylabel("Normalized input / potential")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "07_noisy_marker_neural_traces.png"
)


print("\n" + "=" * 100)
print("OUTPUT FILES")
print("=" * 100)

for filename in output_files:

    print(
        f"Saved: {script_path.parent / filename}"
    )

print(
    f"Graphs saved to: {graph_dir}"
)

plt.show()
