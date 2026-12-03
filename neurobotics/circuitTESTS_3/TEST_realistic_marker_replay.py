
import csv
import sys
from pathlib import Path
from collections import defaultdict
from itertools import product

import numpy as np
import matplotlib.pyplot as plt


#paths
script_path = Path(__file__).resolve()
sys.path.insert(0, str(script_path.parent.parent))

from LIF_neuron import LIFNeuron

output_dir = script_path.parent

graph_dir = (
    output_dir / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(parents=True, exist_ok=True)


#experimental parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0

white_reference = 846.0
black_reference = 300.0

coverage_threshold = 0.5
synaptic_delay = 1

candidates = {
    "B_averaged_0.75": {
        "architecture": "averaged",
        "weight": 0.75
    },
    "C_averaged_1.00": {
        "architecture": "averaged",
        "weight": 1.0
    },
    "E_independent_0.75": {
        "architecture": "independent",
        "weight": 0.75
    },
    "F_independent_1.00": {
        "architecture": "independent",
        "weight": 1.0
    }
}

candidate_names = list(candidates)

base_phases = {
    "synchronous": (0.0, 0.0, 0.0),
    "staggered_a": (0.0, 1/3, 2/3),
    "staggered_b": (2/3, 0.0, 1/3),
    "staggered_c": (1/3, 2/3, 0.0)
}

phase_offsets = [
    0.0, 0.25, 0.5, 0.75
]

phase_configurations = {}

for name, phases in base_phases.items():

    for offset in phase_offsets:

        phase_configurations[
            f"{name}_{offset:.2f}"
        ] = (
            np.asarray(phases) + offset
        ) % 1.0


#csv utilities
def read_csv(path):

    with open(path, newline="") as file:

        return list(csv.DictReader(file))


def write_csv(path, rows):

    if not rows:

        return

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def finite_values(values):

    values = np.asarray(
        values,
        dtype=float
    )

    return values[np.isfinite(values)]


def finite_mean(values):

    values = finite_values(values)

    return (
        float(np.mean(values))
        if len(values)
        else np.nan
    )


def finite_min(values):

    values = finite_values(values)

    return (
        float(np.min(values))
        if len(values)
        else np.nan
    )


def finite_max(values):

    values = finite_values(values)

    return (
        float(np.max(values))
        if len(values)
        else np.nan
    )


#load recorded webots data
sample_rows = read_csv(
    output_dir / "marker_crossing_samples.csv"
)

summary_rows = read_csv(
    output_dir / "marker_crossing_summary.csv"
)

grouped_samples = defaultdict(list)

for row in sample_rows:

    grouped_samples[
        int(row["trial_id"])
    ].append(row)

recordings = {}

maximum_time_error = 0.0
maximum_normalization_error = 0.0
maximum_coverage_error = 0.0

sample_count_mismatches = 0
sample_index_mismatches = 0
metadata_mismatches = 0
stage_mismatches = 0
nonfinite_values = 0

missing_marker_windows = 0
unexpected_marker_windows = 0


#validate and prepare each recorded trial
for summary in summary_rows:

    trial_id = int(summary["trial_id"])

    rows = sorted(
        grouped_samples[trial_id],
        key=lambda row: int(row["sample_index"])
    )

    sample_indices = np.array([
        int(row["sample_index"])
        for row in rows
    ])

    time = np.array([
        float(row["time"])
        for row in rows
    ])

    stages = np.array([
        row["stage"]
        for row in rows
    ])

    raw = np.array([
        [
            float(row[f"gs{i}_raw"])
            for i in range(3)
        ]
        for row in rows
    ])

    normalized = np.array([
        [
            float(row[f"gs{i}_normalized"])
            for i in range(3)
        ]
        for row in rows
    ])

    robot_y = np.array([
        float(row["robot_y"])
        for row in rows
    ])

    robot_z = np.array([
        float(row["robot_z"])
        for row in rows
    ])

    marker_present = int(
        summary["marker_present"]
    )

    velocity = float(
        summary["wheel_velocity"]
    )

    lateral_offset = float(
        summary["lateral_offset"]
    )

    orientation_offset = float(
        summary["orientation_offset"]
    )

    repetition = int(
        summary["repetition"]
    )

    #validate sample counts and timestamps
    sample_count_mismatches += int(
        len(rows) != int(summary["total_samples"])
    )

    sample_index_mismatches += int(
        not np.array_equal(
            sample_indices,
            np.arange(len(rows))
        )
    )

    maximum_time_error = max(
        maximum_time_error,
        np.max(
            np.abs(
                time - sample_indices * dt
            )
        )
    )

    #validate metadata consistency
    for row in rows:

        metadata_mismatches += int(
            int(row["marker_present"])
            != marker_present

            or float(row["target_wheel_velocity"])
            != velocity

            or float(row["lateral_offset"])
            != lateral_offset

            or float(row["orientation_offset"])
            != orientation_offset

            or int(row["repetition"])
            != repetition
        )

    expected_stages = (
        ["baseline"] * 32
        + ["movement"] * int(
            summary["movement_samples"]
        )
        + ["recovery"] * 32
    )

    stage_mismatches += int(
        not np.array_equal(
            stages,
            expected_stages
        )
    )

    nonfinite_values += np.sum(
        ~np.isfinite(raw)
    )

    nonfinite_values += np.sum(
        ~np.isfinite(normalized)
    )

    #verify recorded normalization
    expected_normalized = np.clip(
        (
            white_reference - raw
        ) / (
            white_reference - black_reference
        ),
        0.0,
        1.0
    )

    maximum_normalization_error = max(
        maximum_normalization_error,
        np.max(
            np.abs(
                normalized
                - expected_normalized
            )
        )
    )

    #identify diagnostic marker coverage
    black_count = np.sum(
        normalized >= coverage_threshold,
        axis=1
    )

    movement_mask = (
        stages == "movement"
    )

    coverage_indices = np.flatnonzero(
        (black_count >= 1)
        & movement_mask
    )

    coverage_durations = [
        np.sum(
            (black_count >= count)
            & movement_mask
        ) * dt
        for count in [1, 2, 3]
    ]

    recorded_durations = [
        float(summary["any_black_duration"]),
        float(summary["two_black_duration"]),
        float(summary["all_black_duration"])
    ]

    maximum_coverage_error = max(
        maximum_coverage_error,
        np.max(
            np.abs(
                np.asarray(coverage_durations)
                - recorded_durations
            )
        )
    )

    if len(coverage_indices):

        marker_start = int(
            coverage_indices[0]
        )

        marker_end = int(
            coverage_indices[-1]
        )

    else:

        marker_start = -1
        marker_end = -1

    missing_marker_windows += int(
        marker_present == 1
        and marker_start == -1
    )

    unexpected_marker_windows += int(
        marker_present == 0
        and marker_start != -1
    )

    recordings[trial_id] = {
        "trial_id": trial_id,
        "marker_present": marker_present,
        "velocity": velocity,
        "lateral_offset": lateral_offset,
        "orientation_offset": orientation_offset,
        "repetition": repetition,
        "status": summary["status"],
        "time": time,
        "stages": stages,
        "raw": raw,
        "normalized": normalized,
        "robot_y": robot_y,
        "robot_z": robot_z,
        "marker_start": marker_start,
        "marker_end": marker_end,
        "any_black_duration":
            coverage_durations[0],
        "two_black_duration":
            coverage_durations[1],
        "all_black_duration":
            coverage_durations[2],
        "peak_ground":
            np.max(
                np.mean(
                    normalized,
                    axis=1
                )
            ),
        "minimum_robot_y":
            np.min(robot_y)
    }


#validate experimental design
configuration_counts = defaultdict(int)

for recording in recordings.values():

    key = (
        recording["marker_present"],
        recording["velocity"],
        recording["lateral_offset"],
        recording["orientation_offset"]
    )

    configuration_counts[key] += 1

configuration_count_errors = sum(
    count != 3
    for count in configuration_counts.values()
)

print("=" * 100)
print("REALISTIC MARKER NEURAL REPLAY")
print("=" * 100)

print("Recorded samples:", len(sample_rows))
print("Recorded trials:", len(recordings))
print("Unique configurations:", len(configuration_counts))
print("Candidates:", len(candidates))
print("Phase configurations:", len(phase_configurations))

print(
    "Planned replay trials:",
    len(recordings)
    * len(candidates)
    * len(phase_configurations)
)

print("\nINPUT DATA VALIDATION")

print("Maximum timestamp error:", maximum_time_error)
print("Maximum normalization error:", maximum_normalization_error)
print("Maximum coverage error:", maximum_coverage_error)
print("Sample count mismatches:", sample_count_mismatches)
print("Sample index mismatches:", sample_index_mismatches)
print("Metadata mismatches:", metadata_mismatches)
print("Stage mismatches:", stage_mismatches)
print("Nonfinite values:", nonfinite_values)
print("Configuration count errors:", configuration_count_errors)
print("Missing marker windows:", missing_marker_windows)
print("Unexpected marker windows:", unexpected_marker_windows)

assert len(recordings) == 210
assert len(sample_rows) == 44984
assert len(grouped_samples) == 210
assert len(configuration_counts) == 70

assert sum(
    r["marker_present"]
    for r in recordings.values()
) == 105

assert all(
    r["status"] == "completed"
    for r in recordings.values()
)

assert maximum_time_error < 1e-9
assert maximum_normalization_error < 1e-9
assert maximum_coverage_error < 1e-9

assert sample_count_mismatches == 0
assert sample_index_mismatches == 0
assert metadata_mismatches == 0
assert stage_mismatches == 0
assert nonfinite_values == 0
assert configuration_count_errors == 0
assert missing_marker_windows == 0
assert unexpected_marker_windows == 0


#deterministic rate encoding
def encode(inputs, initial_phases):

    inputs = np.asarray(
        inputs,
        dtype=float
    )

    phases = np.asarray(
        initial_phases,
        dtype=float
    ).copy()

    initial_phases = phases.copy()

    spikes = np.zeros(
        inputs.shape,
        dtype=np.int8
    )

    for t in range(len(inputs)):

        phases += (
            inputs[t]
            * max_frequency
            * dt
        )

        fired = phases >= 1.0 - 1e-12

        spikes[t] = fired.astype(
            np.int8
        )

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    expected_counts = (
        np.sum(inputs, axis=0)
        * max_frequency
        * dt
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
            initial_phases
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


#cache sensory encoding for fair comparisons
encoding_cache = {}

def get_encoding(
    recording,
    architecture,
    phase_name
):

    key = (
        recording["trial_id"],
        architecture,
        phase_name
    )

    if key in encoding_cache:

        return encoding_cache[key]

    normalized = recording["normalized"]

    phases = phase_configurations[
        phase_name
    ]

    if architecture == "averaged":

        inputs = np.mean(
            normalized,
            axis=1,
            keepdims=True
        )

        phases = phases[:1]

    else:

        inputs = normalized

    result = encode(
        inputs,
        phases
    )

    encoding_cache[key] = result

    return result


#simulate marker neuron
def run_replay(
    recording,
    candidate_name,
    phase_name,
    return_trace=False
):

    candidate = candidates[
        candidate_name
    ]

    architecture = candidate[
        "architecture"
    ]

    weight = candidate["weight"]

    sensory_spikes, count_error, conservation_error = (
        get_encoding(
            recording,
            architecture,
            phase_name
        )
    )

    if architecture == "averaged":

        weights = np.array([
            3.0 * weight
        ])

    else:

        weights = np.full(
            3,
            weight
        )

    steps = len(sensory_spikes)

    delayed_spikes = np.zeros_like(
        sensory_spikes
    )

    delayed_spikes[1:] = (
        sensory_spikes[:-1]
    )

    currents = (
        delayed_spikes @ weights
    )

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    output_spikes = np.zeros(
        steps,
        dtype=np.int8
    )

    potentials = np.zeros(steps)

    post_reset_potentials = np.zeros(
        steps
    )

    reference_potential = (
        reset_potential
    )

    maximum_potential_error = 0.0
    spike_mismatches = 0

    #simulate and independently verify lif dynamics
    for t, current in enumerate(currents):

        spike, potential = neuron.step(
            float(current),
            dt
        )

        output_spikes[t] = int(spike)

        potentials[t] = potential

        post_reset_potentials[t] = (
            reset_potential
            if spike
            else potential
        )

        reference_pre_reset = (
            reference_potential
            + dt / tau
            * (
                -reference_potential
                + resistance * current
            )
        )

        reference_spike = int(
            reference_pre_reset >= threshold
        )

        maximum_potential_error = max(
            maximum_potential_error,
            abs(
                potential
                - reference_pre_reset
            )
        )

        spike_mismatches += int(
            int(spike) != reference_spike
        )

        reference_potential = (
            reset_potential
            if reference_spike
            else reference_pre_reset
        )

    spike_indices = np.flatnonzero(
        output_spikes
    )

    stages = recording["stages"]

    marker_present = recording[
        "marker_present"
    ]

    marker_start = recording[
        "marker_start"
    ]

    marker_end = recording[
        "marker_end"
    ]

    total_spikes = int(
        np.sum(output_spikes)
    )

    baseline_spikes = int(
        np.sum(
            output_spikes[
                stages == "baseline"
            ]
        )
    )

    movement_spikes = int(
        np.sum(
            output_spikes[
                stages == "movement"
            ]
        )
    )

    recovery_spikes = int(
        np.sum(
            output_spikes[
                stages == "recovery"
            ]
        )
    )

    pre_marker_spikes = 0
    marker_spikes = 0
    post_marker_spikes = 0

    first_latency = np.nan
    second_latency = np.nan
    third_latency = np.nan

    first_trial_spike_time = np.nan

    last_post_marker_latency = np.nan

    if len(spike_indices):

        first_trial_spike_time = (
            spike_indices[0] * dt
        )

    if marker_present:

        detection_end = min(
            marker_end + synaptic_delay,
            steps - 1
        )

        pre_marker_spikes = int(
            np.sum(
                output_spikes[:marker_start]
            )
        )

        marker_indices = spike_indices[
            (
                spike_indices >= marker_start
            )
            & (
                spike_indices <= detection_end
            )
        ]

        marker_spikes = len(
            marker_indices
        )

        post_marker_spikes = int(
            np.sum(
                output_spikes[detection_end + 1:]
            )
        )

        if marker_spikes >= 1:

            first_latency = (
                marker_indices[0]
                - marker_start
            ) * dt

        if marker_spikes >= 2:

            second_latency = (
                marker_indices[1]
                - marker_start
            ) * dt

        if marker_spikes >= 3:

            third_latency = (
                marker_indices[2]
                - marker_start
            ) * dt

        post_indices = spike_indices[
            spike_indices > detection_end
        ]

        if len(post_indices):

            last_post_marker_latency = (
                post_indices[-1]
                - marker_end
            ) * dt

    #measure background and residual activity
    if marker_present:

        background_spikes = (
            pre_marker_spikes
            + post_marker_spikes
        )

    else:

        background_spikes = total_spikes

    spike_accounting_error = abs(
        total_spikes
        - baseline_spikes
        - movement_spikes
        - recovery_spikes
    )

    marker_accounting_error = (
        abs(
            total_spikes
            - pre_marker_spikes
            - marker_spikes
            - post_marker_spikes
        )
        if marker_present
        else 0
    )

    output_without_input = int(
        np.sum(output_spikes)
        if not np.any(sensory_spikes)
        else 0
    )

    current_bound_violations = int(
        np.sum(
            (currents < -1e-10)
            | (
                currents
                > np.sum(weights) + 1e-10
            )
        )
    )

    row = {
        "trial_id":
            recording["trial_id"],

        "candidate":
            candidate_name,

        "architecture":
            architecture,

        "weight":
            weight,

        "total_weight":
            np.sum(weights),

        "phase":
            phase_name,

        "marker_present":
            marker_present,

        "velocity":
            recording["velocity"],

        "lateral_offset":
            recording["lateral_offset"],

        "orientation_offset":
            recording["orientation_offset"],

        "repetition":
            recording["repetition"],

        "sample_count":
            steps,

        "trial_duration":
            steps * dt,

        "marker_start":
            marker_start,

        "marker_end":
            marker_end,

        "any_black_duration":
            recording["any_black_duration"],

        "two_black_duration":
            recording["two_black_duration"],

        "all_black_duration":
            recording["all_black_duration"],

        "peak_ground":
            recording["peak_ground"],

        "minimum_robot_y":
            recording["minimum_robot_y"],

        "sensory_spikes":
            int(np.sum(sensory_spikes)),

        "total_spikes":
            total_spikes,

        "baseline_spikes":
            baseline_spikes,

        "movement_spikes":
            movement_spikes,

        "recovery_spikes":
            recovery_spikes,

        "pre_marker_spikes":
            pre_marker_spikes,

        "marker_spikes":
            marker_spikes,

        "post_marker_spikes":
            post_marker_spikes,

        "background_spikes":
            background_spikes,

        "detected":
            int(marker_spikes >= 1),

        "two_spikes":
            int(marker_spikes >= 2),

        "three_spikes":
            int(marker_spikes >= 3),

        "false_detection":
            int(
                not marker_present
                and total_spikes >= 1
            ),

        "pre_marker_activity":
            int(pre_marker_spikes > 0),

        "post_marker_activity":
            int(post_marker_spikes > 0),

        "first_latency":
            first_latency,

        "second_latency":
            second_latency,

        "third_latency":
            third_latency,

        "first_trial_spike_time":
            first_trial_spike_time,

        "last_post_marker_latency":
            last_post_marker_latency,

        "maximum_potential":
            np.max(potentials),

        "final_potential":
            post_reset_potentials[-1],

        "encoding_count_error":
            count_error,

        "encoding_conservation_error":
            conservation_error,

        "potential_error":
            maximum_potential_error,

        "spike_mismatches":
            spike_mismatches,

        "weight_budget_error":
            abs(
                np.sum(weights)
                - 3.0 * weight
            ),

        "current_bound_violations":
            current_bound_violations,

        "output_without_input":
            output_without_input,

        "spike_accounting_error":
            spike_accounting_error,

        "marker_accounting_error":
            marker_accounting_error
    }

    if return_trace:

        trace = {
            "time":
                recording["time"],

            "normalized":
                recording["normalized"],

            "sensory_spikes":
                sensory_spikes,

            "currents":
                currents,

            "potentials":
                potentials,

            "output_spikes":
                output_spikes
        }

        return row, trace

    return row


#execute all replay trials
trial_results = []

print("\nRUNNING NEURAL REPLAY")

for candidate_name in candidates:

    print("Running:", candidate_name)

    for recording in recordings.values():

        for phase_name in phase_configurations:

            trial_results.append(
                run_replay(
                    recording,
                    candidate_name,
                    phase_name
                )
            )

print("Completed replays:", len(trial_results))


#aggregate results
def summarize(rows):

    present = [
        row for row in rows
        if row["marker_present"]
    ]

    absent = [
        row for row in rows
        if not row["marker_present"]
    ]

    def percentage(group, key):

        return (
            100 * np.mean([
                row[key]
                for row in group
            ])
            if group
            else np.nan
        )

    def values(group, key):

        return [
            row[key]
            for row in group
        ]

    return {
        "replays":
            len(rows),

        "present_replays":
            len(present),

        "absent_replays":
            len(absent),

        "detection_pct":
            percentage(present, "detected"),

        "two_spike_pct":
            percentage(present, "two_spikes"),

        "three_spike_pct":
            percentage(present, "three_spikes"),

        "false_detection_pct":
            percentage(absent, "false_detection"),

        "false_detection_count":
            sum(
                row["false_detection"]
                for row in absent
            ),

        "mean_marker_spikes":
            finite_mean(
                values(present, "marker_spikes")
            ),

        "minimum_marker_spikes":
            finite_min(
                values(present, "marker_spikes")
            ),

        "maximum_marker_spikes":
            finite_max(
                values(present, "marker_spikes")
            ),

        "mean_first_latency":
            finite_mean(
                values(present, "first_latency")
            ),

        "maximum_first_latency":
            finite_max(
                values(present, "first_latency")
            ),

        "mean_second_latency":
            finite_mean(
                values(present, "second_latency")
            ),

        "maximum_second_latency":
            finite_max(
                values(present, "second_latency")
            ),

        "mean_third_latency":
            finite_mean(
                values(present, "third_latency")
            ),

        "maximum_third_latency":
            finite_max(
                values(present, "third_latency")
            ),

        "mean_absent_spikes":
            finite_mean(
                values(absent, "total_spikes")
            ),

        "maximum_absent_spikes":
            finite_max(
                values(absent, "total_spikes")
            ),

        "pre_marker_activity_pct":
            percentage(
                present,
                "pre_marker_activity"
            ),

        "post_marker_activity_pct":
            percentage(
                present,
                "post_marker_activity"
            ),

        "maximum_pre_marker_spikes":
            finite_max(
                values(
                    present,
                    "pre_marker_spikes"
                )
            ),

        "maximum_post_marker_spikes":
            finite_max(
                values(
                    present,
                    "post_marker_spikes"
                )
            ),

        "maximum_post_marker_latency":
            finite_max(
                values(
                    present,
                    "last_post_marker_latency"
                )
            ),

        "maximum_baseline_spikes":
            finite_max(
                values(rows, "baseline_spikes")
            ),

        "maximum_recovery_spikes":
            finite_max(
                values(rows, "recovery_spikes")
            ),

        "maximum_absent_potential":
            finite_max(
                values(absent, "maximum_potential")
            ),

        "maximum_final_potential":
            finite_max(
                values(rows, "final_potential")
            )
    }


#summarize each recording across encoder phases
recording_groups = defaultdict(list)

for row in trial_results:

    key = (
        row["candidate"],
        row["trial_id"]
    )

    recording_groups[key].append(row)

recording_results = []

for key, rows in recording_groups.items():

    candidate_name, trial_id = key

    first = rows[0]

    counts = np.array([
        row["marker_spikes"]
        if row["marker_present"]
        else row["total_spikes"]
        for row in rows
    ])

    latencies = finite_values([
        row["first_latency"]
        for row in rows
    ])

    result = {
        "candidate": candidate_name,
        "trial_id": trial_id,
        "marker_present": first["marker_present"],
        "velocity": first["velocity"],
        "lateral_offset": first["lateral_offset"],
        "orientation_offset": first["orientation_offset"],
        "repetition": first["repetition"],
        "all_black_duration": first["all_black_duration"],
        "minimum_robot_y": first["minimum_robot_y"],

        "phase_spike_count_spread":
            np.ptp(counts),

        "phase_latency_spread":
            np.ptp(latencies)
            if len(latencies)
            else np.nan
    }

    result.update(
        summarize(rows)
    )

    recording_results.append(result)


#summarize by physical configuration
configuration_groups = defaultdict(list)

for row in trial_results:

    key = (
        row["candidate"],
        row["velocity"],
        row["lateral_offset"],
        row["orientation_offset"]
    )

    configuration_groups[key].append(row)

configuration_results = []

for key, rows in configuration_groups.items():

    candidate_name, velocity, offset, angle = key

    result = {
        "candidate": candidate_name,
        "velocity": velocity,
        "lateral_offset": offset,
        "orientation_offset": angle
    }

    result.update(
        summarize(rows)
    )

    configuration_results.append(result)


#summarize by candidate and velocity
velocity_groups = defaultdict(list)

for row in trial_results:

    key = (
        row["candidate"],
        row["velocity"]
    )

    velocity_groups[key].append(row)

velocity_results = []

for key, rows in velocity_groups.items():

    candidate_name, velocity = key

    result = {
        "candidate": candidate_name,
        "velocity": velocity
    }

    result.update(
        summarize(rows)
    )

    velocity_results.append(result)


#overall candidate performance
performance_results = []

for candidate_name in candidates:

    rows = [
        row for row in trial_results
        if row["candidate"] == candidate_name
    ]

    recording_rows = [
        row for row in recording_results
        if row["candidate"] == candidate_name
    ]

    present_recordings = [
        row for row in recording_rows
        if row["marker_present"]
    ]

    absent_recordings = [
        row for row in recording_rows
        if not row["marker_present"]
    ]

    result = {
        "candidate": candidate_name
    }

    result.update(
        summarize(rows)
    )

    result.update({
        "reliable_detection_recordings_pct":
            100 * np.mean([
                row["detection_pct"] == 100
                for row in present_recordings
            ]),

        "reliable_three_spike_recordings_pct":
            100 * np.mean([
                row["three_spike_pct"] == 100
                for row in present_recordings
            ]),

        "false_positive_recordings_pct":
            100 * np.mean([
                row["false_detection_count"] > 0
                for row in absent_recordings
            ]),

        "mean_phase_count_spread":
            finite_mean([
                row["phase_spike_count_spread"]
                for row in present_recordings
            ]),

        "maximum_phase_count_spread":
            finite_max([
                row["phase_spike_count_spread"]
                for row in present_recordings
            ]),

        "maximum_phase_latency_spread":
            finite_max([
                row["phase_latency_spread"]
                for row in present_recordings
            ])
    })

    performance_results.append(result)


#save numerical results
write_csv(
    output_dir / "realistic_marker_replay_trials.csv",
    trial_results
)

write_csv(
    output_dir / "realistic_marker_replay_recordings.csv",
    recording_results
)

write_csv(
    output_dir / "realistic_marker_replay_summary.csv",
    configuration_results
)

write_csv(
    output_dir / "realistic_marker_replay_velocity.csv",
    velocity_results
)

write_csv(
    output_dir / "realistic_marker_replay_performance.csv",
    performance_results
)


#validate neural simulation
print("\n" + "=" * 100)
print("NEURAL VALIDATION")
print("=" * 100)

validation_keys = [
    "encoding_count_error",
    "encoding_conservation_error",
    "potential_error",
    "spike_mismatches",
    "weight_budget_error",
    "current_bound_violations",
    "output_without_input",
    "spike_accounting_error",
    "marker_accounting_error"
]

validation_results = {}

for key in validation_keys:

    maximum = max(
        row[key]
        for row in trial_results
    )

    validation_results[key] = maximum

    print(f"Maximum {key}: {maximum:.12g}")

print("Replay trial rows:", len(trial_results))
print("Recording summary rows:", len(recording_results))
print("Configuration summary rows:", len(configuration_results))
print("Velocity summary rows:", len(velocity_results))
print("Performance rows:", len(performance_results))

assert len(trial_results) == 13440
assert len(recording_results) == 840
assert len(configuration_results) == 140
assert len(velocity_results) == 20
assert len(performance_results) == 4

assert validation_results[
    "encoding_count_error"
] <= 1.0 + 1e-9

for key in validation_keys[1:]:

    assert validation_results[key] < 1e-9

print("All validation checks passed")


#print overall performance
print("\n" + "=" * 100)
print("OVERALL CANDIDATE PERFORMANCE")
print("=" * 100)

for row in performance_results:

    print("\nCandidate:", row["candidate"])

    for key, value in row.items():

        if key == "candidate":

            continue

        print(f"  {key}: {value:.6f}")


#print speed-dependent performance
print("\n" + "=" * 100)
print("VELOCITY PERFORMANCE")
print("=" * 100)

for row in velocity_results:

    print(
        f"{row['candidate']:24s} | "
        f"V={row['velocity']:.3f} | "
        f"Detect={row['detection_pct']:.2f}% | "
        f"Three={row['three_spike_pct']:.2f}% | "
        f"False={row['false_detection_pct']:.2f}% | "
        f"Mean spikes={row['mean_marker_spikes']:.2f} | "
        f"Min spikes={row['minimum_marker_spikes']:.0f} | "
        f"First max={row['maximum_first_latency']:.3f}s | "
        f"Third max={row['maximum_third_latency']:.3f}s | "
        f"Absent max V={row['maximum_absent_potential']:.3f}"
    )


#identify worst marker exposure
present_recordings = [
    recording
    for recording in recordings.values()
    if recording["marker_present"]
]

shortest_recording = min(
    present_recordings,
    key=lambda recording:
        recording["all_black_duration"]
)

absent_recordings = [
    recording
    for recording in recordings.values()
    if not recording["marker_present"]
]

strongest_background = max(
    absent_recordings,
    key=lambda recording:
        recording["peak_ground"]
)

print("\n" + "=" * 100)
print("CHALLENGING RECORDED TRIALS")
print("=" * 100)

print(
    "Shortest full coverage trial:",
    shortest_recording["trial_id"]
)

print(
    "Full coverage duration:",
    shortest_recording["all_black_duration"]
)

print(
    "Strongest background trial:",
    strongest_background["trial_id"]
)

print(
    "Peak background intensity:",
    strongest_background["peak_ground"]
)

for candidate_name in candidates:

    for recording in [
        shortest_recording,
        strongest_background
    ]:

        rows = recording_groups[
            (
                candidate_name,
                recording["trial_id"]
            )
        ]

        counts = [
            row["marker_spikes"]
            if recording["marker_present"]
            else row["total_spikes"]
            for row in rows
        ]

        print(
            f"{candidate_name:24s} | "
            f"Trial={recording['trial_id']:03d} | "
            f"Min spikes={min(counts)} | "
            f"Max spikes={max(counts)} | "
            f"Max potential="
            f"{max(row['maximum_potential'] for row in rows):.4f}"
        )


#graph utilities
velocities = sorted({
    recording["velocity"]
    for recording in recordings.values()
})

short_names = [
    name.split("_")[0]
    for name in candidate_names
]

def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def candidate_velocity_rows(name):

    return sorted(
        [
            row for row in velocity_results
            if row["candidate"] == name
        ],
        key=lambda row: row["velocity"]
    )


#graph 1 detection reliability
fig, ax = plt.subplots(
    figsize=(10, 5)
)

x = np.arange(len(candidates))
width = 0.25

for i, (key, label) in enumerate([
    ("detection_pct", "At least 1 spike"),
    ("two_spike_pct", "At least 2 spikes"),
    ("three_spike_pct", "At least 3 spikes")
]):

    ax.bar(
        x + (i - 1) * width,
        [
            row[key]
            for row in performance_results
        ],
        width,
        label=label
    )

ax.set_xticks(x, short_names)
ax.set_ylim(0, 105)
ax.set_ylabel("Successful replays (%)")
ax.set_xlabel("Candidate")
ax.set_title("Realistic marker detection reliability")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "01_detection_reliability.png"
)


#graph 2 false detections by speed
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in candidates:

    rows = candidate_velocity_rows(name)

    ax.plot(
        [row["velocity"] for row in rows],
        [row["false_detection_pct"] for row in rows],
        marker="o",
        label=name
    )

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("False detection (%)")
ax.set_title("False marker detection by velocity")
ax.set_ylim(-2, 102)
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "02_false_detection_by_velocity.png"
)


#graph 3 available marker spikes
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in candidates:

    rows = candidate_velocity_rows(name)

    speed = [
        row["velocity"]
        for row in rows
    ]

    mean = [
        row["mean_marker_spikes"]
        for row in rows
    ]

    minimum = [
        row["minimum_marker_spikes"]
        for row in rows
    ]

    line, = ax.plot(
        speed,
        mean,
        marker="o",
        label=name
    )

    ax.plot(
        speed,
        minimum,
        linestyle="--",
        color=line.get_color()
    )

ax.axhline(
    3,
    linestyle=":",
    label="Three-spike reference"
)

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Marker neuron spikes")
ax.set_title(
    "Marker spike counts: solid mean, dashed minimum"
)
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "03_marker_spike_counts.png"
)


#graph 4 detection latency
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in candidates:

    rows = candidate_velocity_rows(name)

    line, = ax.plot(
        [row["velocity"] for row in rows],
        [row["mean_first_latency"] for row in rows],
        marker="o",
        label=name
    )

    ax.plot(
        [row["velocity"] for row in rows],
        [row["maximum_first_latency"] for row in rows],
        linestyle="--",
        color=line.get_color()
    )

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Latency (s)")
ax.set_title(
    "First-spike latency: solid mean, dashed maximum"
)
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_detection_latency.png"
)


#graph 5 background membrane potential
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in candidates:

    rows = candidate_velocity_rows(name)

    ax.plot(
        [row["velocity"] for row in rows],
        [
            row["maximum_absent_potential"]
            for row in rows
        ],
        marker="o",
        label=name
    )

ax.axhline(
    threshold,
    linestyle="--",
    label="Firing threshold"
)

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Maximum pre-reset potential")
ax.set_title("Neural response to marker-absent recordings")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_background_potential.png"
)


#graph 6 encoder phase sensitivity
fig, ax = plt.subplots(
    figsize=(10, 5)
)

ax.bar(
    x - 0.18,
    [
        row["mean_phase_count_spread"]
        for row in performance_results
    ],
    width=0.36,
    label="Mean spread"
)

ax.bar(
    x + 0.18,
    [
        row["maximum_phase_count_spread"]
        for row in performance_results
    ],
    width=0.36,
    label="Maximum spread"
)

ax.set_xticks(x, short_names)
ax.set_ylabel("Spike count spread")
ax.set_xlabel("Candidate")
ax.set_title("Sensitivity to initial encoder phases")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "06_encoder_phase_sensitivity.png"
)


#graph 7 and 8 representative neural traces
def plot_recording(
    recording,
    filename,
    title
):

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 10),
        sharex=True
    )

    time = recording["time"]

    #ground sensor readings
    for i in range(3):

        axes[0].plot(
            time,
            recording["normalized"][:, i],
            label=f"gs{i}"
        )

    axes[0].axhline(
        coverage_threshold,
        linestyle="--",
        label="Diagnostic threshold"
    )

    axes[0].set_ylabel("Ground intensity")
    axes[0].legend(loc="upper right")

    #membrane potentials and output spikes
    for i, name in enumerate(candidates):

        _, trace = run_replay(
            recording,
            name,
            "synchronous_0.00",
            return_trace=True
        )

        axes[1].plot(
            time,
            trace["potentials"],
            label=name
        )

        spike_times = time[
            trace["output_spikes"] == 1
        ]

        axes[2].eventplot(
            spike_times,
            lineoffsets=i,
            linelengths=0.7
        )

    axes[1].axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    axes[1].set_ylabel("Membrane potential")
    axes[1].legend(loc="upper right")

    axes[2].set_yticks(
        np.arange(len(candidates)),
        short_names
    )

    axes[2].set_ylabel("Marker spikes")

    #recorded vertical movement
    axes[3].plot(
        time,
        recording["robot_y"] * 1000
    )

    axes[3].set_ylabel("Robot Y (mm)")
    axes[3].set_xlabel("Time (s)")

    if recording["marker_present"]:

        start = time[
            recording["marker_start"]
        ]

        end = time[
            recording["marker_end"]
        ] + dt

        for ax in axes:

            ax.axvspan(
                start,
                end,
                alpha=0.1
            )

    for ax in axes:

        ax.grid(alpha=0.3)

    fig.suptitle(
        f"{title} — Trial {recording['trial_id']}"
    )

    save_graph(
        fig,
        filename
    )


plot_recording(
    shortest_recording,
    "07_shortest_marker_exposure.png",
    "Shortest recorded full marker coverage"
)

plot_recording(
    strongest_background,
    "08_strongest_background.png",
    "Strongest recorded marker-absent background"
)

print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
