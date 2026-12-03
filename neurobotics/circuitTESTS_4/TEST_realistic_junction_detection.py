
import csv
import sys

from pathlib import Path
from collections import defaultdict
from itertools import product

import numpy as np
import matplotlib.pyplot as plt


#paths
root = Path(__file__).resolve().parent

sys.path.insert(0, str(root.parent))

from LIF_neuron import LIFNeuron

graph_dir = root / f"GRAPHS_{Path(__file__).stem}"

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)


#simulation parameters
dt = 0.032

tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0

proximity_min = 67.19
proximity_max = 800.0

robot_radius = 0.037

left_wall_end_z = -0.077
right_wall_end_z = -0.069

front_wall_z = -0.212401

baseline_speed = 3.14

sensor_indices = [0, 7, 2, 5]


#candidate configurations
candidates = [
    {
        "name": "B1_direct",
        "architecture": "B",
        "front_weight": 2.0,
        "side_weight": 4.0,
        "feature_weight": 0.0,
        "confirmation_tau": 0.0,
        "confirmation_weight": 0.0
    },
    {
        "name": "B2_direct",
        "architecture": "B",
        "front_weight": 2.25,
        "side_weight": 4.0,
        "feature_weight": 0.0,
        "confirmation_tau": 0.0,
        "confirmation_weight": 0.0
    },
    {
        "name": "B3_direct",
        "architecture": "B",
        "front_weight": 2.5,
        "side_weight": 4.0,
        "feature_weight": 0.0,
        "confirmation_tau": 0.0,
        "confirmation_weight": 0.0
    },
    {
        "name": "B2_confirmed",
        "architecture": "B",
        "front_weight": 2.25,
        "side_weight": 4.0,
        "feature_weight": 0.0,
        "confirmation_tau": 0.15,
        "confirmation_weight": 4.453125
    },
    {
        "name": "C1_confirmed",
        "architecture": "C",
        "front_weight": 2.25,
        "side_weight": 4.0,
        "feature_weight": 3.25,
        "confirmation_tau": 0.15,
        "confirmation_weight": 4.453125
    }
]


#encoder phase configurations
base_phases = [
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.25, 0.5, 0.75),
    (0.75, 0.5, 0.25, 0.0)
]

phase_offsets = [
    0.0, 0.25, 0.5, 0.75
]

phases = [
    tuple(
        (np.asarray(base) + offset) % 1.0
    )
    for base, offset in product(
        base_phases,
        phase_offsets
    )
]

assert len(phases) == 16
assert len(set(phases)) == 16


#csv utilities
def read_csv(filename):

    with (root / filename).open(
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_csv(filename, rows):

    with (root / filename).open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def safe_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    return (
        float(np.mean(values))
        if len(values)
        else float("nan")
    )


def safe_min(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    return (
        float(np.min(values))
        if len(values)
        else float("nan")
    )


def safe_max(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    return (
        float(np.max(values))
        if len(values)
        else float("nan")
    )


#load and validate recordings
def load_recordings(prefix, source):

    samples = read_csv(
        f"{prefix}_samples.csv"
    )

    summaries = read_csv(
        f"{prefix}_summary.csv"
    )

    groups = defaultdict(list)

    for row in samples:

        groups[int(row["trial_id"])].append(
            row
        )

    assert len(groups) == len(summaries)

    assert len(samples) == sum(
        int(row["sample_count"])
        for row in summaries
    )

    recordings = []

    for summary in summaries:

        trial_id = int(summary["trial_id"])

        rows = sorted(
            groups[trial_id],
            key=lambda row: int(
                row["sample_index"]
            )
        )

        assert summary["stop_reason"] == (
            "target_reached"
        )

        assert len(rows) == int(
            summary["sample_count"]
        )

        assert [
            int(row["sample_index"])
            for row in rows
        ] == list(range(len(rows)))

        times = np.array([
            float(row["time"])
            for row in rows
        ])

        assert np.allclose(
            np.diff(times),
            dt,
            atol=1e-8
        )

        stages = np.array([
            row["stage"]
            for row in rows
        ])

        raw = np.array([
            [
                float(row[f"ps{i}_raw"])
                for i in sensor_indices
            ]
            for row in rows
        ])

        normalized = np.clip(
            (raw - proximity_min)
            / (proximity_max - proximity_min),
            0.0,
            1.0
        )

        recorded_normalized = np.array([
            [
                float(
                    row[f"ps{i}_normalized"]
                )
                for i in sensor_indices
            ]
            for row in rows
        ])

        assert np.isfinite(raw).all()

        assert np.allclose(
            normalized,
            recorded_normalized,
            atol=1e-10
        )

        z = np.array([
            float(row["robot_z"])
            for row in rows
        ])

        x = np.array([
            float(row["robot_x"])
            for row in rows
        ])

        clearance = np.array([
            float(row["front_clearance"])
            for row in rows
        ])

        inside = np.array([
            int(row["fully_inside_junction"])
            for row in rows
        ], dtype=bool)

        expected_clearance = (
            z - front_wall_z - robot_radius
        )

        assert np.allclose(
            clearance,
            expected_clearance,
            atol=1e-9
        )

        expected_inside = (
            (z + robot_radius < left_wall_end_z)
            & (
                z + robot_radius
                < right_wall_end_z
            )
        )

        assert np.array_equal(
            inside,
            expected_inside
        )

        #geometric labels are evaluation only
        entered = (
            z - robot_radius
            <= max(
                left_wall_end_z,
                right_wall_end_z
            )
        )

        movement = stages == "movement"
        baseline = stages == "baseline"
        recovery = stages == "recovery"

        assert baseline.sum() == 32
        assert recovery.sum() == 32

        assert movement.sum() == int(
            summary["movement_steps"]
        )

        assert np.all(
            clearance >= 0.0
        )

        entry_indices = np.flatnonzero(
            movement & entered
        )

        inside_indices = np.flatnonzero(
            movement & inside
        )

        movement_indices = np.flatnonzero(
            movement
        )

        assert len(entry_indices) > 0
        assert len(inside_indices) > 0

        recordings.append({
            "source": source,
            "trial_id": trial_id,

            "speed": float(
                summary[
                    "target_wheel_velocity"
                ]
            ),

            "offset": float(
                summary["lateral_offset"]
            ),

            "angle": float(
                summary["orientation_offset"]
            ),

            "repetition": int(
                summary["repetition"]
            ),

            "time": times,
            "stage": stages,

            "raw": raw,
            "normalized": normalized,

            "x": x,
            "z": z,
            "clearance": clearance,

            "entered": entered,
            "inside": inside,

            "entry_index":
                int(entry_indices[0]),

            "inside_index":
                int(inside_indices[0]),

            "stop_index":
                int(movement_indices[-1])
        })

    return recordings


#deterministic sensory encoding
def encode_sensors(normalized, phase):

    accumulator = np.array(
        phase,
        dtype=float
    )

    initial_phase = accumulator.copy()

    spikes = np.zeros(
        normalized.shape,
        dtype=np.int8
    )

    for t, values in enumerate(normalized):

        accumulator += (
            values * max_frequency * dt
        )

        fired = accumulator >= (
            1.0 - 1e-12
        )

        spikes[t] = fired

        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator,
            0.0
        )

    expected_counts = (
        normalized.sum(axis=0)
        * max_frequency
        * dt
        + initial_phase
        - accumulator
    )

    error = float(
        np.max(
            np.abs(
                spikes.sum(axis=0)
                - expected_counts
            )
        )
    )

    assert error < 1e-8

    return spikes, error


#construct neural weight matrices
def build_network(candidate):

    architecture = candidate[
        "architecture"
    ]

    confirmed = (
        candidate["confirmation_tau"] > 0
    )

    names = (
        ["junction"]
        if architecture == "B"
        else [
            "front_feature",
            "side_feature",
            "junction"
        ]
    )

    junction_index = names.index(
        "junction"
    )

    if confirmed:

        names.append("confirmation")

    n = len(names)

    sensory_weights = np.zeros(
        (n, 4)
    )

    recurrent_weights = np.zeros(
        (n, n)
    )

    taus = np.full(n, tau)

    if architecture == "B":

        sensory_weights[
            junction_index, :2
        ] = candidate["front_weight"]

        sensory_weights[
            junction_index, 2:
        ] = -candidate["side_weight"]

    else:

        sensory_weights[
            0, :2
        ] = candidate["front_weight"]

        sensory_weights[
            1, 2:
        ] = 2.25

        recurrent_weights[
            junction_index, 0
        ] = candidate["feature_weight"]

        recurrent_weights[
            junction_index, 1
        ] = -candidate["side_weight"]

    output_index = junction_index

    if confirmed:

        output_index = n - 1

        taus[output_index] = (
            candidate["confirmation_tau"]
        )

        recurrent_weights[
            output_index,
            junction_index
        ] = candidate[
            "confirmation_weight"
        ]

    return (
        names,
        sensory_weights,
        recurrent_weights,
        taus,
        junction_index,
        output_index
    )


#simulate neural responses
def simulate(candidate, sensory_spikes):

    (
        names,
        B,
        W,
        taus,
        junction_index,
        output_index
    ) = build_network(candidate)

    n = len(names)
    steps = len(sensory_spikes)

    neurons = [
        LIFNeuron(
            tau=float(neuron_tau),
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for neuron_tau in taus
    ]

    spikes = np.zeros(
        (steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (steps, n)
    )

    previous_spikes = np.zeros(n)
    previous_sensory = np.zeros(4)

    reference_v = np.zeros(n)

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    spike_mismatches = 0

    for t in range(steps):

        current = (
            B @ previous_sensory
            + W @ previous_spikes
        )

        reference_current = np.array([
            sum(
                B[i, j] * previous_sensory[j]
                for j in range(4)
            )
            + sum(
                W[i, j] * previous_spikes[j]
                for j in range(n)
            )
            for i in range(n)
        ])

        maximum_current_error = max(
            maximum_current_error,
            float(
                np.max(
                    np.abs(
                        current
                        - reference_current
                    )
                )
            )
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                float(current[i]),
                dt
            )

            expected_v = (
                reference_v[i]
                + (dt / taus[i])
                * (
                    -reference_v[i]
                    + resistance
                    * reference_current[i]
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            maximum_potential_error = max(
                maximum_potential_error,
                abs(
                    potential - expected_v
                )
            )

            spike_mismatches += int(
                spike != expected_spike
            )

            reference_v[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

            spikes[t, i] = spike
            potentials[t, i] = potential

        previous_spikes = (
            spikes[t].copy()
        )

        previous_sensory = (
            sensory_spikes[t].copy()
        )

    assert maximum_potential_error < 1e-9
    assert maximum_current_error < 1e-9
    assert spike_mismatches == 0

    return {
        "names": names,
        "spikes": spikes,
        "potentials": potentials,

        "junction":
            spikes[:, junction_index],

        "output":
            spikes[:, output_index],

        "output_potential":
            potentials[:, output_index],

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches
    }


#evaluate one replay
def evaluate(
    recording,
    candidate,
    phase_id,
    result,
    encoder_error
):

    output = result["output"]
    junction = result["junction"]

    times = recording["time"]
    stages = recording["stage"]

    baseline = stages == "baseline"
    movement = stages == "movement"
    recovery = stages == "recovery"

    entered = recording["entered"]
    inside = recording["inside"]

    premature_mask = (
        baseline
        | (movement & ~entered)
    )

    entering_mask = (
        movement & entered & ~inside
    )

    inside_mask = movement & inside

    hits = np.flatnonzero(output)

    first = (
        int(hits[0])
        if len(hits)
        else -1
    )

    if first == -1:

        outcome = "missed"

    elif premature_mask[first]:

        outcome = "premature"

    elif entering_mask[first]:

        outcome = "entering"

    elif inside_mask[first]:

        outcome = "inside"

    elif recovery[first]:

        outcome = "delayed"

    else:

        raise RuntimeError(
            "Unclassified detection"
        )

    premature_spikes = int(
        output[premature_mask].sum()
    )

    entering_spikes = int(
        output[entering_mask].sum()
    )

    inside_spikes = int(
        output[inside_mask].sum()
    )

    recovery_spikes = int(
        output[recovery].sum()
    )

    assert output.sum() == (
        premature_spikes
        + entering_spikes
        + inside_spikes
        + recovery_spikes
    )

    valid_hits = np.flatnonzero(
        output & movement & entered
    )

    first_valid = (
        int(valid_hits[0])
        if len(valid_hits)
        else -1
    )

    detected_before_stop = int(
        first_valid >= 0
    )

    valid_detection = int(
        outcome in ["entering", "inside"]
    )

    entry_index = recording[
        "entry_index"
    ]

    inside_index = recording[
        "inside_index"
    ]

    stop_index = recording[
        "stop_index"
    ]

    movement_start = int(
        np.flatnonzero(movement)[0]
    )

    junction_hits = np.flatnonzero(
        junction
    )

    first_junction = (
        int(junction_hits[0])
        if len(junction_hits)
        else -1
    )

    nan = float("nan")

    return {
        "source": recording["source"],
        "trial_id": recording["trial_id"],

        "candidate": candidate["name"],
        "phase": phase_id,

        "speed": recording["speed"],
        "offset": recording["offset"],
        "angle": recording["angle"],
        "repetition": recording["repetition"],

        "outcome": outcome,

        "detected": int(first >= 0),

        "valid_detection":
            valid_detection,

        "detected_before_stop":
            detected_before_stop,

        "premature":
            int(outcome == "premature"),

        "entering":
            int(outcome == "entering"),

        "inside":
            int(outcome == "inside"),

        "delayed":
            int(outcome == "delayed"),

        "missed":
            int(outcome == "missed"),

        "total_output_spikes":
            int(output.sum()),

        "junction_spikes":
            int(junction.sum()),

        "premature_spikes":
            premature_spikes,

        "entering_spikes":
            entering_spikes,

        "inside_spikes":
            inside_spikes,

        "recovery_spikes":
            recovery_spikes,

        "first_detection_index":
            first,

        "first_detection_time":
            times[first]
            if first >= 0 else nan,

        "first_detection_x":
            recording["x"][first]
            if first >= 0 else nan,

        "first_detection_z":
            recording["z"][first]
            if first >= 0 else nan,

        "first_detection_clearance":
            recording["clearance"][first]
            if first >= 0 else nan,

        "valid_detection_clearance":
            recording["clearance"][first_valid]
            if first_valid >= 0 else nan,

        "movement_relative_latency":
            (first - movement_start) * dt
            if first >= 0 else nan,

        "entry_relative_latency":
            (first - entry_index) * dt
            if first >= 0 else nan,

        "inside_relative_latency":
            (first - inside_index) * dt
            if first >= 0 else nan,

        "remaining_movement_time":
            (stop_index - first_valid) * dt
            if first_valid >= 0 else nan,

        "remaining_forward_distance":
            (
                recording["z"][first_valid]
                - recording["z"][stop_index]
            )
            if first_valid >= 0 else nan,

        "first_junction_time":
            times[first_junction]
            if first_junction >= 0 else nan,

        "additional_output_latency":
            (first - first_junction) * dt
            if first >= 0
            and first_junction >= 0
            else nan,

        "inside_output_rate":
            inside_spikes
            / (inside_mask.sum() * dt),

        "movement_output_rate":
            output[movement].sum()
            / (movement.sum() * dt),

        "maximum_output_potential":
            float(
                result[
                    "output_potential"
                ].max()
            ),

        "encoder_error":
            encoder_error,

        "potential_error":
            result["potential_error"],

        "current_error":
            result["current_error"],

        "spike_mismatches":
            result["spike_mismatches"]
    }


#aggregate replay measurements
def summarize(rows):

    valid = [
        row for row in rows
        if row["valid_detection"]
    ]

    return {
        "trials": len(rows),

        "detection_pct":
            100 * safe_mean([
                row["detected"]
                for row in rows
            ]),

        "valid_detection_pct":
            100 * safe_mean([
                row["valid_detection"]
                for row in rows
            ]),

        "premature_pct":
            100 * safe_mean([
                row["premature"]
                for row in rows
            ]),

        "entering_pct":
            100 * safe_mean([
                row["entering"]
                for row in rows
            ]),

        "inside_pct":
            100 * safe_mean([
                row["inside"]
                for row in rows
            ]),

        "delayed_pct":
            100 * safe_mean([
                row["delayed"]
                for row in rows
            ]),

        "missed_pct":
            100 * safe_mean([
                row["missed"]
                for row in rows
            ]),

        "mean_detection_clearance":
            safe_mean([
                row["first_detection_clearance"]
                for row in valid
            ]),

        "minimum_detection_clearance":
            safe_min([
                row["first_detection_clearance"]
                for row in valid
            ]),

        "maximum_detection_clearance":
            safe_max([
                row["first_detection_clearance"]
                for row in valid
            ]),

        "mean_inside_relative_latency":
            safe_mean([
                row["inside_relative_latency"]
                for row in valid
            ]),

        "worst_inside_relative_latency":
            safe_max([
                row["inside_relative_latency"]
                for row in valid
            ]),

        "mean_remaining_movement_time":
            safe_mean([
                row["remaining_movement_time"]
                for row in valid
            ]),

        "minimum_remaining_movement_time":
            safe_min([
                row["remaining_movement_time"]
                for row in valid
            ]),

        "minimum_remaining_forward_distance":
            safe_min([
                row["remaining_forward_distance"]
                for row in valid
            ]),

        "mean_inside_output_rate":
            safe_mean([
                row["inside_output_rate"]
                for row in rows
            ]),

        "mean_additional_output_latency":
            safe_mean([
                row["additional_output_latency"]
                for row in rows
            ])
    }


#load full and pilot datasets
recordings = load_recordings(
    "junction_approach",
    "full"
)

pilot_recordings = load_recordings(
    "junction_approach_pilot",
    "pilot"
)

assert len(recordings) == 105
assert len(pilot_recordings) == 7

all_recordings = (
    recordings + pilot_recordings
)

planned_trials = (
    len(all_recordings)
    * len(candidates)
    * len(phases)
)

print("=" * 100)
print("REALISTIC JUNCTION DETECTION")
print("=" * 100)

print("Full recordings:", len(recordings))
print("Pilot recordings:", len(pilot_recordings))
print("Candidates:", len(candidates))
print("Encoder phases:", len(phases))
print("Planned trials:", planned_trials)


#zero sensory input controls
control_rows = []

for candidate in candidates:

    for phase_id, phase in enumerate(phases):

        encoded, error = encode_sensors(
            np.zeros((320, 4)),
            phase
        )

        result = simulate(
            candidate,
            encoded
        )

        control_rows.append({
            "candidate": candidate["name"],
            "phase": phase_id,
            "sensory_spikes":
                int(encoded.sum()),
            "network_spikes":
                int(result["spikes"].sum()),
            "maximum_absolute_potential":
                float(
                    np.abs(
                        result["potentials"]
                    ).max()
                )
        })

assert all(
    row["sensory_spikes"] == 0
    and row["network_spikes"] == 0
    and row[
        "maximum_absolute_potential"
    ] == 0
    for row in control_rows
)


#isolated confirmation spike controls
isolated_controls = []

for candidate in candidates:

    if candidate["confirmation_tau"] == 0:

        continue

    confirmation_tau = candidate[
        "confirmation_tau"
    ]

    weight = candidate[
        "confirmation_weight"
    ]

    neuron = LIFNeuron(
        tau=confirmation_tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    observed = []
    spikes = []

    for t in range(100):

        spike, potential = neuron.step(
            weight if t == 0 else 0.0,
            dt
        )

        observed.append(potential)
        spikes.append(spike)

    expected_peak = (
        dt / confirmation_tau
        * resistance
        * weight
    )

    peak_error = abs(
        max(observed) - expected_peak
    )

    assert peak_error < 1e-9
    assert sum(spikes) == 0

    isolated_controls.append({
        "candidate": candidate["name"],
        "expected_peak": expected_peak,
        "observed_peak": max(observed),
        "peak_error": peak_error,
        "spikes": sum(spikes)
    })


#run recorded sensory sequences
trial_rows = []
representative_traces = {}

total_timesteps = 0

for recording_index, recording in enumerate(
    all_recordings,
    start=1
):

    print(
        f"Recording {recording_index}/"
        f"{len(all_recordings)} | "
        f"{recording['source']} | "
        f"trial={recording['trial_id']} | "
        f"speed={recording['speed']:.3f}",
        flush=True
    )

    representative = (
        recording["source"] == "full"
        and recording["offset"] == 0.0
        and recording["angle"] == 0.0
        and recording["repetition"] == 0
    )

    for phase_id, phase in enumerate(phases):

        encoded, encoder_error = (
            encode_sensors(
                recording["normalized"],
                phase
            )
        )

        for candidate in candidates:

            result = simulate(
                candidate,
                encoded
            )

            total_timesteps += len(encoded)

            row = evaluate(
                recording,
                candidate,
                phase_id,
                result,
                encoder_error
            )

            trial_rows.append(row)

            if representative and phase_id == 0:

                representative_traces[
                    (
                        recording["speed"],
                        candidate["name"]
                    )
                ] = (
                    recording,
                    result
                )


#validate replay counts
assert len(trial_rows) == planned_trials

assert all(
    sum(
        row[key]
        for key in [
            "premature",
            "entering",
            "inside",
            "delayed",
            "missed"
        ]
    ) == 1
    for row in trial_rows
)

full_rows = [
    row for row in trial_rows
    if row["source"] == "full"
]

pilot_rows = [
    row for row in trial_rows
    if row["source"] == "pilot"
]

assert len(full_rows) == 8400
assert len(pilot_rows) == 560


#summarize individual recordings
recording_groups = defaultdict(list)

for row in trial_rows:

    key = (
        row["source"],
        row["trial_id"],
        row["candidate"]
    )

    recording_groups[key].append(row)

recording_summary = []

for key, rows in recording_groups.items():

    assert len(rows) == 16

    outcomes = {
        row["outcome"]
        for row in rows
    }

    recording_summary.append({
        "source": key[0],
        "trial_id": key[1],
        "candidate": key[2],

        "speed": rows[0]["speed"],
        "offset": rows[0]["offset"],
        "angle": rows[0]["angle"],
        "repetition": rows[0]["repetition"],

        **summarize(rows),

        "phase_sensitive":
            int(len(outcomes) > 1),

        "robust_detection":
            int(
                all(
                    row["valid_detection"]
                    for row in rows
                )
            )
    })


#summarize movement speeds
speed_groups = defaultdict(list)

for row in trial_rows:

    key = (
        row["source"],
        row["candidate"],
        row["speed"]
    )

    speed_groups[key].append(row)

speed_summary = []

for key, rows in speed_groups.items():

    speed_summary.append({
        "source": key[0],
        "candidate": key[1],
        "speed": key[2],
        **summarize(rows)
    })


#summarize starting configurations
position_groups = defaultdict(list)

for row in full_rows:

    key = (
        row["candidate"],
        row["speed"],
        row["offset"],
        row["angle"]
    )

    position_groups[key].append(row)

position_summary = []

for key, rows in position_groups.items():

    assert len(rows) == 48

    position_summary.append({
        "candidate": key[0],
        "speed": key[1],
        "offset": key[2],
        "angle": key[3],
        **summarize(rows)
    })


#overall candidate performance
performance = []

for candidate in candidates:

    name = candidate["name"]

    rows = [
        row for row in full_rows
        if row["candidate"] == name
    ]

    baseline_rows = [
        row for row in rows
        if np.isclose(
            row["speed"],
            baseline_speed
        )
    ]

    candidate_recordings = [
        row for row in recording_summary
        if row["source"] == "full"
        and row["candidate"] == name
    ]

    baseline_recordings = [
        row for row in candidate_recordings
        if np.isclose(
            row["speed"],
            baseline_speed
        )
    ]

    overall = summarize(rows)

    baseline_results = summarize(
        baseline_rows
    )

    performance.append({
        "candidate": name,

        **overall,

        "robust_recordings":
            sum(
                row["robust_detection"]
                for row in candidate_recordings
            ),

        "phase_sensitive_recordings":
            sum(
                row["phase_sensitive"]
                for row in candidate_recordings
            ),

        "baseline_robust_recordings":
            sum(
                row["robust_detection"]
                for row in baseline_recordings
            ),

        **{
            f"baseline_{key}": value
            for key, value
            in baseline_results.items()
        }
    })


#save experimental data
write_csv(
    "realistic_junction_trials.csv",
    trial_rows
)

write_csv(
    "realistic_junction_recording_summary.csv",
    recording_summary
)

write_csv(
    "realistic_junction_speed_summary.csv",
    speed_summary
)

write_csv(
    "realistic_junction_position_summary.csv",
    position_summary
)

write_csv(
    "realistic_junction_performance.csv",
    performance
)

write_csv(
    "realistic_junction_controls.csv",
    control_rows
)

write_csv(
    "realistic_junction_isolated_controls.csv",
    isolated_controls
)


#print validation results
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Replay trials:", len(trial_rows))
print("Full replay trials:", len(full_rows))
print("Pilot replay trials:", len(pilot_rows))
print("Simulation timesteps:", total_timesteps)

print(
    "Recording summary rows:",
    len(recording_summary)
)

print(
    "Speed summary rows:",
    len(speed_summary)
)

print(
    "Position summary rows:",
    len(position_summary)
)

print(
    "Performance rows:",
    len(performance)
)

print(
    "Zero input controls:",
    len(control_rows)
)

print(
    "Isolated spike controls:",
    len(isolated_controls)
)

for key in [
    "encoder_error",
    "potential_error",
    "current_error"
]:

    print(
        f"Maximum {key}:",
        max(
            row[key]
            for row in trial_rows
        )
    )

print(
    "Spike mismatches:",
    sum(
        row["spike_mismatches"]
        for row in trial_rows
    )
)

print("All validation checks passed")


#print performance by speed
print("\n" + "=" * 100)
print("PERFORMANCE BY MOVEMENT SPEED")
print("=" * 100)

for candidate in candidates:

    name = candidate["name"]

    print(f"\n{name}")

    rows = sorted(
        [
            row for row in speed_summary
            if row["source"] == "full"
            and row["candidate"] == name
        ],
        key=lambda row: row["speed"]
    )

    for row in rows:

        print(
            f"Speed={row['speed']:.3f} | "
            f"Valid={row['valid_detection_pct']:.2f}% | "
            f"Premature={row['premature_pct']:.2f}% | "
            f"Entering={row['entering_pct']:.2f}% | "
            f"Inside={row['inside_pct']:.2f}% | "
            f"Delayed={row['delayed_pct']:.2f}% | "
            f"Missed={row['missed_pct']:.2f}% | "
            f"Min clearance="
            f"{row['minimum_detection_clearance']*1000:.2f}mm | "
            f"Min remaining="
            f"{row['minimum_remaining_movement_time']:.3f}s"
        )


#print baseline performance
print("\n" + "=" * 100)
print("BASELINE SPEED PERFORMANCE")
print("=" * 100)

for row in performance:

    print(f"\n{row['candidate']}")

    print(
        "Valid detection:",
        f"{row['baseline_valid_detection_pct']:.2f}%"
    )

    print(
        "Premature detection:",
        f"{row['baseline_premature_pct']:.2f}%"
    )

    print(
        "Delayed detection:",
        f"{row['baseline_delayed_pct']:.2f}%"
    )

    print(
        "Missed detection:",
        f"{row['baseline_missed_pct']:.2f}%"
    )

    print(
        "Robust baseline recordings:",
        f"{row['baseline_robust_recordings']}/21"
    )

    print(
        "Minimum detection clearance:",
        f"{row['baseline_minimum_detection_clearance']*1000:.3f}mm"
    )

    print(
        "Mean detection clearance:",
        f"{row['baseline_mean_detection_clearance']*1000:.3f}mm"
    )

    print(
        "Minimum remaining movement time:",
        f"{row['baseline_minimum_remaining_movement_time']:.3f}s"
    )

    print(
        "Mean remaining movement time:",
        f"{row['baseline_mean_remaining_movement_time']:.3f}s"
    )

    print(
        "Worst inside-relative latency:",
        f"{row['baseline_worst_inside_relative_latency']:.3f}s"
    )


#print overall performance
print("\n" + "=" * 100)
print("OVERALL PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['candidate']} | "
        f"Valid={row['valid_detection_pct']:.2f}% | "
        f"Robust={row['robust_recordings']}/105 | "
        f"Phase sensitive="
        f"{row['phase_sensitive_recordings']}/105 | "
        f"Premature={row['premature_pct']:.2f}% | "
        f"Delayed={row['delayed_pct']:.2f}% | "
        f"Missed={row['missed_pct']:.2f}%"
    )


#graph utilities
candidate_names = [
    candidate["name"]
    for candidate in candidates
]

speeds = sorted({
    row["speed"]
    for row in full_rows
})


def get_speed_row(name, speed):

    return next(
        row for row in speed_summary
        if row["source"] == "full"
        and row["candidate"] == name
        and np.isclose(
            row["speed"],
            speed
        )
    )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 detection reliability
fig, ax = plt.subplots(
    figsize=(10, 6)
)

for name in candidate_names:

    values = [
        get_speed_row(
            name,
            speed
        )["valid_detection_pct"]
        for speed in speeds
    ]

    ax.plot(
        speeds,
        values,
        marker="o",
        label=name
    )

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Valid detection (%)")
ax.set_title("Junction detection reliability")
ax.set_ylim(-2, 102)
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "01_detection_reliability.png"
)


#graph 2 baseline detection outcomes
fig, ax = plt.subplots(
    figsize=(11, 6)
)

bottom = np.zeros(
    len(candidate_names)
)

for outcome in [
    "premature",
    "entering",
    "inside",
    "delayed",
    "missed"
]:

    values = np.array([
        get_speed_row(
            name,
            baseline_speed
        )[f"{outcome}_pct"]
        for name in candidate_names
    ])

    ax.bar(
        candidate_names,
        values,
        bottom=bottom,
        label=outcome
    )

    bottom += values

ax.set_ylabel("Trials (%)")
ax.set_title("Detection outcomes at baseline speed")
ax.tick_params(axis="x", rotation=20)
ax.legend()

save_figure(
    fig,
    "02_baseline_detection_outcomes.png"
)


#graph 3 detection clearance
fig, ax = plt.subplots(
    figsize=(10, 6)
)

for name in candidate_names:

    mean_values = [
        get_speed_row(
            name,
            speed
        )["mean_detection_clearance"]
        * 1000
        for speed in speeds
    ]

    minimum_values = [
        get_speed_row(
            name,
            speed
        )["minimum_detection_clearance"]
        * 1000
        for speed in speeds
    ]

    maximum_values = [
        get_speed_row(
            name,
            speed
        )["maximum_detection_clearance"]
        * 1000
        for speed in speeds
    ]

    line, = ax.plot(
        speeds,
        mean_values,
        marker="o",
        label=name
    )

    ax.fill_between(
        speeds,
        minimum_values,
        maximum_values,
        color=line.get_color(),
        alpha=0.1
    )

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Front clearance (mm)")
ax.set_title("Clearance at valid detection")
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "03_detection_clearance.png"
)


#graph 4 remaining movement time
fig, ax = plt.subplots(
    figsize=(10, 6)
)

for name in candidate_names:

    values = [
        get_speed_row(
            name,
            speed
        )[
            "minimum_remaining_movement_time"
        ]
        for speed in speeds
    ]

    ax.plot(
        speeds,
        values,
        marker="o",
        label=name
    )

ax.set_xlabel("Wheel velocity (rad/s)")
ax.set_ylabel("Remaining movement time (s)")
ax.set_title("Worst observed time margin after detection")
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "04_remaining_movement_time.png"
)


#graph 5 starting position robustness
baseline_positions = sorted({
    (row["offset"], row["angle"])
    for row in position_summary
    if np.isclose(
        row["speed"],
        baseline_speed
    )
})

matrix = np.zeros((
    len(candidate_names),
    len(baseline_positions)
))

for i, name in enumerate(candidate_names):

    for j, (offset, angle) in enumerate(
        baseline_positions
    ):

        row = next(
            row for row in position_summary
            if row["candidate"] == name
            and np.isclose(
                row["speed"],
                baseline_speed
            )
            and row["offset"] == offset
            and row["angle"] == angle
        )

        matrix[i, j] = row[
            "valid_detection_pct"
        ]

fig, ax = plt.subplots(
    figsize=(12, 5)
)

image = ax.imshow(
    matrix,
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    range(len(baseline_positions))
)

ax.set_xticklabels([
    f"{offset*1000:.0f}mm\n{angle:.1f}deg"
    for offset, angle in baseline_positions
])

ax.set_yticks(
    range(len(candidate_names))
)

ax.set_yticklabels(candidate_names)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        ax.text(
            j,
            i,
            f"{matrix[i, j]:.1f}",
            ha="center",
            va="center"
        )

ax.set_title("Baseline starting position robustness")

fig.colorbar(
    image,
    ax=ax,
    label="Valid detection (%)"
)

save_figure(
    fig,
    "05_starting_position_robustness.png"
)


#graph 6 representative neural responses
for speed in [
    1.256,
    3.14,
    6.28
]:

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 11),
        sharex=True
    )

    recording, _ = representative_traces[
        (speed, candidate_names[0])
    ]

    inside_time = recording["time"][
        recording["inside_index"]
    ]

    stop_time = recording["time"][
        recording["stop_index"]
    ]

    entry_time = recording["time"][
        recording["entry_index"]
    ]

    times = (
        recording["time"] - inside_time
    )

    raw = recording["raw"]

    axes[0].plot(
        times,
        raw[:, :2].mean(axis=1),
        label="Frontal mean"
    )

    axes[0].plot(
        times,
        raw[:, 2:].mean(axis=1),
        label="Lateral mean"
    )

    axes[0].set_ylabel("Raw proximity")
    axes[0].legend()

    axes[1].plot(
        times,
        recording["clearance"] * 1000
    )

    axes[1].set_ylabel("Clearance (mm)")

    for i, name in enumerate(candidate_names):

        _, result = representative_traces[
            (speed, name)
        ]

        hits = np.flatnonzero(
            result["output"]
        )

        axes[2].scatter(
            times[hits],
            np.full(len(hits), i),
            marker="|",
            s=100
        )

        axes[3].plot(
            times,
            result["output_potential"],
            label=name
        )

    axes[2].set_yticks(
        range(len(candidate_names))
    )

    axes[2].set_yticklabels(
        candidate_names
    )

    axes[2].set_ylabel("Output spikes")

    axes[3].axhline(
        threshold,
        linestyle=":",
        label="Threshold"
    )

    axes[3].set_ylabel("Membrane potential")
    axes[3].set_xlabel("Time relative to full entry (s)")
    axes[3].legend()

    for ax in axes:

        ax.axvline(
            entry_time - inside_time,
            linestyle=":",
            color="grey"
        )

        ax.axvline(
            0.0,
            linestyle="--",
            color="black"
        )

        ax.axvline(
            stop_time - inside_time,
            linestyle="--",
            color="red"
        )

        ax.grid(alpha=0.2)

        ax.set_xlim(
            max(times[0], -2.0),
            times[-1]
        )

    fig.suptitle(
        f"Representative junction approach "
        f"at {speed:.3f} rad/s"
    )

    save_figure(
        fig,
        f"06_neural_response_{speed:.3f}.png"
    )


print("\nCSV files saved to:", root)
print("Graphs saved to:", graph_dir)

plt.show()
