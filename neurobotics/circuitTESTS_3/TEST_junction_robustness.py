
import csv
import sys
from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#paths
script_path = Path(__file__).resolve()
sys.path.insert(0, str(script_path.parent.parent))

from LIF_neuron import LIFNeuron

output_dir = script_path.parent
graph_dir = output_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


#fixed parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
proximity_min = 67.19
proximity_max = 800.0

side_feature_weight = 2.25

baseline_steps = 100
recovery_steps = 100
noise_exposure_steps = 200
spatial_exposure_steps = 200

repetitions = 20
rng = np.random.default_rng(42)


#candidate junction architectures
architectures = {
    "B1": ("B", 2.00, 4.00, 0.00),
    "B2": ("B", 2.25, 4.00, 0.00),
    "B3": ("B", 2.50, 4.00, 0.00),
    "B4": ("B", 2.00, 3.00, 0.00),
    "C1": ("C", 2.25, 4.00, 3.25)
}


#candidate output configurations
candidates = [
    ("B1_direct", "B1", 0.00, 0.00),
    ("B2_direct", "B2", 0.00, 0.00),
    ("B3_direct", "B3", 0.00, 0.00),
    ("B4_direct", "B4", 0.00, 0.00),

    ("B1_confirmed", "B1", 0.20, 5.9375),
    ("B2_confirmed", "B2", 0.15, 4.453125),

    ("B3_confirmed_A", "B3", 0.10, 2.96875),
    ("B3_confirmed_B", "B3", 0.20, 5.9375),
    ("B3_confirmed_C", "B3", 0.30, 8.90625),

    ("C1_confirmed", "C1", 0.15, 4.453125)
]


#sensor order is ps0 ps7 ps2 ps5
profiles = {
    "centre": [67, 67, 229, 283],
    "left": [67, 67, 143, 766],
    "right": [67, 67, 477, 163],
    "entrance": [67, 67, 237, 312],
    "junction": [239, 240, 65, 67],

    "asymmetric_left": [160, 320, 67, 120],
    "asymmetric_right": [320, 160, 120, 67],
    "weak_junction": [160, 160, 67, 67],

    "obstacle": [240, 240, 250, 250],
    "strong_obstacle": [400, 400, 350, 350],
    "open_obstacle": [400, 400, 67, 67],

    "clear": [67, 67, 67, 67]
}

profiles = {
    name: np.asarray(values, dtype=float)
    for name, values in profiles.items()
}


#experiment parameters
noise_levels = [0, 5, 15, 30, 50]

noise_profiles = {
    "centre": 0,
    "left": 0,
    "right": 0,
    "entrance": 0,
    "junction": 1,
    "obstacle": 0,
    "strong_obstacle": 0,
    "asymmetric_left": -1,
    "asymmetric_right": -1,
    "weak_junction": -1,
    "open_obstacle": -1
}

front_values = [
    100, 160, 200, 240, 300, 400, 500
]

side_values = [
    67, 100, 150, 200, 300, 400, 500
]

asymmetry_values = [
    -0.50, -0.25, 0.00, 0.25, 0.50
]

durations = [
    1, 2, 3, 5, 10, 15,
    20, 30, 40, 60, 100
]

junction_profiles = [
    "junction",
    "asymmetric_left",
    "asymmetric_right",
    "weak_junction"
]

obstacle_profiles = [
    "obstacle",
    "strong_obstacle",
    "open_obstacle"
]


#shared randomized phases and noise
max_steps = (
    baseline_steps
    + noise_exposure_steps
    + recovery_steps
)

phase_bank = rng.random(
    (repetitions, 4)
)

independent_noise_bank = rng.standard_normal(
    (repetitions, max_steps, 4)
)

common_noise_bank = rng.standard_normal(
    (repetitions, max_steps, 1)
)


#validation counters
validation = {
    "potential_error": 0.0,
    "current_error": 0.0,
    "spike_mismatches": 0,
    "encoder_error": 0.0,
    "maximum_rate": 0.0,
    "simulation_steps": 0
}


#construct a sensor exposure sequence
def make_sequence(
    target,
    duration,
    background="centre"
):

    return np.concatenate([
        np.repeat(
            profiles[background][None, :],
            baseline_steps,
            axis=0
        ),

        np.repeat(
            np.asarray(target)[None, :],
            duration,
            axis=0
        ),

        np.repeat(
            profiles[background][None, :],
            recovery_steps,
            axis=0
        )
    ])


#deterministic sensory encoding
def encode(raw, phase):

    normalized = np.clip(
        (raw - proximity_min)
        / (proximity_max - proximity_min),
        0.0,
        1.0
    )

    accumulator = np.asarray(
        phase, dtype=float
    ).copy()

    spikes = np.zeros(
        normalized.shape,
        dtype=np.int8
    )

    for t in range(len(normalized)):

        accumulator += (
            normalized[t]
            * max_frequency
            * dt
        )

        fired = accumulator >= 1.0 - 1e-12

        spikes[t] = fired
        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator, 0.0
        )

    expected = (
        normalized.sum(axis=0)
        * max_frequency
        * dt
    )

    error = np.max(
        np.abs(
            spikes.sum(axis=0) - expected
        )
    )

    validation["encoder_error"] = max(
        validation["encoder_error"],
        float(error)
    )

    return spikes


#simulate a synchronous lif network
def simulate(encoded, B, W, taus):

    n = len(taus)
    steps = len(encoded)

    neurons = [
        LIFNeuron(
            tau=tc,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for tc in taus
    ]

    spikes = np.zeros(
        (steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (steps, n),
        dtype=float
    )

    previous_sensory = np.zeros(
        encoded.shape[1]
    )

    previous_spikes = np.zeros(n)

    reference_v = np.zeros(n)
    reference_spikes = np.zeros(n)

    for t in range(steps):

        current = (
            B @ previous_sensory
            + W @ previous_spikes
        )

        next_reference = np.zeros(n)

        for i in range(n):

            reference_current = sum(
                B[i, j] * previous_sensory[j]
                for j in range(B.shape[1])
            )

            reference_current += sum(
                W[i, j] * reference_spikes[j]
                for j in range(n)
            )

            expected_v = (
                reference_v[i]
                + dt / taus[i] * (
                    -reference_v[i]
                    + resistance * reference_current
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            spike, potential = neurons[i].step(
                float(current[i]), dt
            )

            spikes[t, i] = int(spike)
            potentials[t, i] = potential

            validation["potential_error"] = max(
                validation["potential_error"],
                abs(potential - expected_v)
            )

            validation["current_error"] = max(
                validation["current_error"],
                abs(current[i] - reference_current)
            )

            validation["spike_mismatches"] += int(
                int(spike) != expected_spike
            )

            next_reference[i] = expected_spike

            reference_v[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

        previous_spikes = spikes[t].astype(float)
        previous_sensory = encoded[t].astype(float)
        reference_spikes = next_reference

    validation["simulation_steps"] += steps

    validation["maximum_rate"] = max(
        validation["maximum_rate"],
        float(spikes.mean(axis=0).max() / dt)
    )

    return spikes, potentials


#simulate the junction architecture
def simulate_junction(name, encoded):

    architecture, fw, sw, jw = architectures[name]

    n = 3 if architecture == "C" else 1

    B = np.zeros((n, 4))
    W = np.zeros((n, n))

    if architecture == "B":

        B[0, :2] = fw
        B[0, 2:] = -sw

    else:

        B[0, :2] = fw
        B[1, 2:] = side_feature_weight

        W[2, 0] = jw
        W[2, 1] = -sw

    spikes, potentials = simulate(
        encoded,
        B,
        W,
        [tau] * n
    )

    return spikes[:, -1], potentials[:, -1]


#simulate confirmation if required
def simulate_output(
    candidate,
    junction_spikes,
    junction_potentials
):

    name, architecture, tc, weight = candidate

    if tc == 0:

        return (
            junction_spikes,
            junction_potentials
        )

    spikes, potentials = simulate(
        junction_spikes[:, None],
        np.array([[weight]]),
        np.zeros((1, 1)),
        [tc]
    )

    return spikes[:, 0], potentials[:, 0]


#first spike within an interval
def first_spike(spikes, start, end):

    indices = np.flatnonzero(
        spikes[start:end]
    )

    if len(indices):

        return int(start + indices[0])

    return -1


#evaluate a single output sequence
def evaluate(
    metadata,
    candidate,
    junction_spikes,
    output_spikes,
    output_potentials,
    duration
):

    start = baseline_steps
    end = start + duration

    baseline_count = int(
        output_spikes[:start].sum()
    )

    exposure_count = int(
        output_spikes[start:end].sum()
    )

    recovery_count = int(
        output_spikes[end:].sum()
    )

    first = first_spike(
        output_spikes,
        start,
        len(output_spikes)
    )

    junction_first = first_spike(
        junction_spikes,
        start,
        len(junction_spikes)
    )

    recovery_indices = np.flatnonzero(
        output_spikes[end:]
    )

    late_recovery_count = int(
        output_spikes[-50:].sum()
    )

    expected = metadata["expected"]

    return {
        **metadata,

        "candidate": candidate[0],
        "architecture": candidate[1],
        "confirmation_tau": candidate[2],
        "confirmation_weight": candidate[3],

        "duration_steps": duration,
        "duration_seconds": duration * dt,

        "junction_spikes": int(
            junction_spikes.sum()
        ),

        "baseline_spikes": baseline_count,
        "exposure_spikes": exposure_count,
        "recovery_spikes": recovery_count,

        "total_spikes": int(
            output_spikes.sum()
        ),

        "detected_during": int(
            exposure_count > 0
        ),

        "detected_event": int(
            exposure_count + recovery_count > 0
        ),

        "delayed_only": int(
            exposure_count == 0
            and recovery_count > 0
        ),

        "positive_success": (
            int(
                exposure_count > 0
                and baseline_count == 0
            )
            if expected == 1
            else np.nan
        ),

        "false_detection": (
            int(output_spikes.sum() > 0)
            if expected == 0
            else np.nan
        ),

        "latency": (
            (first - start) * dt
            if first >= 0
            else np.nan
        ),

        "additional_latency": (
            (first - junction_first) * dt
            if first >= 0
            and junction_first >= 0
            else np.nan
        ),

        "exposure_rate": (
            exposure_count / (duration * dt)
        ),

        "maximum_potential": float(
            output_potentials.max()
        ),

        "departure_latency": (
            (recovery_indices[-1] + 1) * dt
            if len(recovery_indices)
            else 0.0
        ),

        "late_recovery_spikes":
            late_recovery_count
    }


#run all candidates with identical sensory input
def run_case(
    metadata,
    raw,
    duration,
    repetition
):

    encoded = encode(
        raw,
        phase_bank[repetition]
    )

    junction_cache = {}

    for name in architectures:

        junction_cache[name] = simulate_junction(
            name, encoded
        )

    rows = []

    for candidate in candidates:

        junction_spikes, junction_v = (
            junction_cache[candidate[1]]
        )

        output_spikes, output_v = simulate_output(
            candidate,
            junction_spikes,
            junction_v
        )

        rows.append(
            evaluate(
                metadata,
                candidate,
                junction_spikes,
                output_spikes,
                output_v,
                duration
            )
        )

    return rows


#metadata template
def metadata(
    experiment,
    profile,
    expected,
    repetition,
    noise_std=0.0,
    noise_type="none",
    front=-1,
    side=-1,
    asymmetry=0.0
):

    return {
        "experiment": experiment,
        "profile": profile,
        "expected": expected,
        "repetition": repetition,
        "noise_std": noise_std,
        "noise_type": noise_type,
        "front": front,
        "side": side,
        "asymmetry": asymmetry
    }


#csv utility
def write_csv(filename, rows):

    with open(
        output_dir / filename,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#numeric aggregation utilities
def finite_values(rows, key):

    return [
        row[key] for row in rows
        if np.isfinite(row[key])
    ]


def mean(rows, key):

    values = finite_values(rows, key)

    return (
        float(np.mean(values))
        if values else np.nan
    )


def maximum(rows, key):

    values = finite_values(rows, key)

    return max(values) if values else np.nan


#experiment a sensor noise
print("=" * 100)
print("EXPERIMENT A: SENSOR NOISE")
print("=" * 100)

noise_rows = []

for name, expected in noise_profiles.items():

    print("Testing:", name, flush=True)

    clean = make_sequence(
        profiles[name],
        noise_exposure_steps
    )

    for std in noise_levels:

        noise_types = (
            ["none"]
            if std == 0
            else ["independent", "common"]
        )

        for noise_type in noise_types:

            for rep in range(repetitions):

                if noise_type == "independent":

                    noise = (
                        independent_noise_bank[
                            rep, :len(clean)
                        ] * std
                    )

                elif noise_type == "common":

                    noise = (
                        common_noise_bank[
                            rep, :len(clean)
                        ] * std
                    )

                else:

                    noise = 0.0

                raw = clean + noise

                noise_rows.extend(
                    run_case(
                        metadata(
                            "noise",
                            name,
                            expected,
                            rep,
                            std,
                            noise_type
                        ),
                        raw,
                        noise_exposure_steps,
                        rep
                    )
                )

write_csv(
    "junction_robustness_noise_trials.csv",
    noise_rows
)

print("Noise trial rows:", len(noise_rows))


#experiment b spatial variation
print("\n" + "=" * 100)
print("EXPERIMENT B: SPATIAL VARIATION")
print("=" * 100)

spatial_rows = []

for front in front_values:

    print(
        "Testing frontal intensity:",
        front,
        flush=True
    )

    for side, asymmetry in product(
        side_values,
        asymmetry_values
    ):

        target = [
            front * (1 + asymmetry),
            front * (1 - asymmetry),
            side,
            side
        ]

        raw = make_sequence(
            target,
            spatial_exposure_steps
        )

        for rep in range(repetitions):

            spatial_rows.extend(
                run_case(
                    metadata(
                        "spatial",
                        "synthetic_grid",
                        -1,
                        rep,
                        front=front,
                        side=side,
                        asymmetry=asymmetry
                    ),
                    raw,
                    spatial_exposure_steps,
                    rep
                )
            )

write_csv(
    "junction_robustness_spatial_trials.csv",
    spatial_rows
)

print("Spatial trial rows:", len(spatial_rows))


#experiments c and d exposure duration
print("\n" + "=" * 100)
print("EXPERIMENTS C AND D: SHORT EXPOSURES")
print("=" * 100)

exposure_rows = []

for experiment, names in [
    ("junction_exposure", junction_profiles),
    ("obstacle_exposure", obstacle_profiles)
]:

    for name in names:

        print(
            experiment, name,
            flush=True
        )

        if name == "junction":

            expected = 1

        elif name in [
            "obstacle",
            "strong_obstacle"
        ]:

            expected = 0

        else:

            expected = -1

        for duration in durations:

            raw = make_sequence(
                profiles[name],
                duration
            )

            for rep in range(repetitions):

                exposure_rows.extend(
                    run_case(
                        metadata(
                            experiment,
                            name,
                            expected,
                            rep
                        ),
                        raw,
                        duration,
                        rep
                    )
                )

write_csv(
    "junction_robustness_exposure_trials.csv",
    exposure_rows
)

print(
    "Exposure trial rows:",
    len(exposure_rows)
)


#isolated spike and clear surroundings controls
print("\n" + "=" * 100)
print("CONTROL EXPERIMENTS")
print("=" * 100)

control_rows = []

clear = np.repeat(
    profiles["clear"][None, :],
    300,
    axis=0
)

for rep in range(repetitions):

    control_rows.extend(
        run_case(
            metadata(
                "control",
                "clear",
                0,
                rep
            ),
            clear,
            100,
            rep
        )
    )

isolated_controls = []

for candidate in candidates:

    if candidate[2] == 0:

        continue

    for index in [0, 10, 50]:

        source = np.zeros(
            150,
            dtype=np.int8
        )

        source[index] = 1

        spikes, potentials = simulate_output(
            candidate,
            source,
            np.zeros(len(source))
        )

        expected_peak = (
            dt / candidate[2]
            * resistance
            * candidate[3]
        )

        isolated_controls.append({
            "candidate": candidate[0],
            "source_index": index,
            "output_spikes": int(spikes.sum()),
            "maximum_potential": float(
                potentials.max()
            ),
            "expected_peak": expected_peak,
            "peak_error": abs(
                potentials.max() - expected_peak
            )
        })

write_csv(
    "junction_robustness_controls.csv",
    control_rows
)

write_csv(
    "junction_robustness_isolated_controls.csv",
    isolated_controls
)


#summarize trial groups
def summarize(rows):

    keys = [
        "experiment",
        "candidate",
        "profile",
        "expected",
        "noise_std",
        "noise_type",
        "front",
        "side",
        "asymmetry",
        "duration_steps"
    ]

    groups = defaultdict(list)

    for row in rows:

        groups[
            tuple(row[key] for key in keys)
        ].append(row)

    summary = []

    for values, group in groups.items():

        summary.append({
            **dict(zip(keys, values)),

            "duration_seconds":
                group[0]["duration_seconds"],

            "trials": len(group),

            "during_detection_pct":
                100 * mean(
                    group, "detected_during"
                ),

            "event_detection_pct":
                100 * mean(
                    group, "detected_event"
                ),

            "delayed_only_pct":
                100 * mean(
                    group, "delayed_only"
                ),

            "positive_success_pct":
                100 * mean(
                    group, "positive_success"
                ),

            "false_detection_pct":
                100 * mean(
                    group, "false_detection"
                ),

            "baseline_failure_pct":
                100 * np.mean([
                    row["baseline_spikes"] > 0
                    for row in group
                ]),

            "mean_latency":
                mean(group, "latency"),

            "worst_latency":
                maximum(group, "latency"),

            "mean_additional_latency":
                mean(group, "additional_latency"),

            "mean_exposure_rate":
                mean(group, "exposure_rate"),

            "minimum_exposure_rate":
                min(
                    row["exposure_rate"]
                    for row in group
                ),

            "maximum_output_spikes":
                maximum(group, "total_spikes"),

            "worst_departure_latency":
                maximum(
                    group, "departure_latency"
                ),

            "maximum_late_recovery_spikes":
                maximum(
                    group, "late_recovery_spikes"
                )
        })

    return summary


noise_summary = summarize(noise_rows)
spatial_summary = summarize(spatial_rows)
exposure_summary = summarize(exposure_rows)

write_csv(
    "junction_robustness_noise_summary.csv",
    noise_summary
)

write_csv(
    "junction_robustness_spatial_summary.csv",
    spatial_summary
)

write_csv(
    "junction_robustness_exposure_summary.csv",
    exposure_summary
)


#minimum tested reliable exposure
def minimum_duration(rows, metric):

    successful = [
        row["duration_seconds"]
        for row in rows
        if row[metric] == 100
    ]

    return min(successful) if successful else np.nan


#configuration performance
performance = []

for candidate in candidates:

    name = candidate[0]

    noise = [
        row for row in noise_rows
        if row["candidate"] == name
    ]

    positive_noise = [
        row for row in noise
        if row["expected"] == 1
    ]

    negative_noise = [
        row for row in noise
        if row["expected"] == 0
    ]

    exposure = [
        row for row in exposure_summary
        if row["candidate"] == name
    ]

    genuine = [
        row for row in exposure
        if row["profile"] == "junction"
    ]

    weak = [
        row for row in exposure
        if row["profile"] == "weak_junction"
    ]

    left = [
        row for row in exposure
        if row["profile"] == "asymmetric_left"
    ]

    right = [
        row for row in exposure
        if row["profile"] == "asymmetric_right"
    ]

    obstacles = [
        row for row in exposure_rows
        if row["candidate"] == name
        and row["expected"] == 0
    ]

    open_obstacles = [
        row for row in exposure_rows
        if row["candidate"] == name
        and row["profile"] == "open_obstacle"
    ]

    performance.append({
        "candidate": name,

        "noise_detection_pct":
            100 * mean(
                positive_noise,
                "positive_success"
            ),

        "noise_false_detection_pct":
            100 * mean(
                negative_noise,
                "false_detection"
            ),

        "worst_noise_latency":
            maximum(
                positive_noise,
                "latency"
            ),

        "minimum_junction_exposure":
            minimum_duration(
                genuine,
                "positive_success_pct"
            ),

        "minimum_asymmetric_left_exposure":
            minimum_duration(
                left,
                "during_detection_pct"
            ),

        "minimum_asymmetric_right_exposure":
            minimum_duration(
                right,
                "during_detection_pct"
            ),

        "minimum_weak_junction_exposure":
            minimum_duration(
                weak,
                "during_detection_pct"
            ),

        "temporary_obstacle_false_pct":
            100 * mean(
                obstacles,
                "false_detection"
            ),

        "open_obstacle_detection_pct":
            100 * mean(
                open_obstacles,
                "detected_event"
            ),

        "worst_exposure_departure_latency":
            maximum(
                [
                    row for row in exposure_rows
                    if row["candidate"] == name
                    and row["profile"] == "junction"
                ],
                "departure_latency"
            )
    })

write_csv(
    "junction_robustness_performance.csv",
    performance
)


#validation
expected_noise = (
    len(noise_profiles)
    * (1 + 2 * (len(noise_levels) - 1))
    * repetitions
    * len(candidates)
)

expected_spatial = (
    len(front_values)
    * len(side_values)
    * len(asymmetry_values)
    * repetitions
    * len(candidates)
)

expected_exposure = (
    (
        len(junction_profiles)
        + len(obstacle_profiles)
    )
    * len(durations)
    * repetitions
    * len(candidates)
)

control_failures = sum(
    row["total_spikes"] > 0
    for row in control_rows
)

isolated_failures = sum(
    row["output_spikes"] > 0
    for row in isolated_controls
)

maximum_peak_error = max(
    row["peak_error"]
    for row in isolated_controls
)

print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

for key, value in validation.items():

    print(f"{key}: {value:.12g}")

print("Noise trials:", len(noise_rows))
print("Spatial trials:", len(spatial_rows))
print("Exposure trials:", len(exposure_rows))

print("Noise summary rows:", len(noise_summary))
print("Spatial summary rows:", len(spatial_summary))
print("Exposure summary rows:", len(exposure_summary))

print("Performance rows:", len(performance))

print("Clear controls:", len(control_rows))
print("Clear control failures:", control_failures)

print("Isolated controls:", len(isolated_controls))
print("Isolated control failures:", isolated_failures)
print("Maximum peak error:", maximum_peak_error)

assert len(noise_rows) == expected_noise
assert len(spatial_rows) == expected_spatial
assert len(exposure_rows) == expected_exposure

assert len(noise_summary) == (
    expected_noise // repetitions
)

assert len(spatial_summary) == (
    expected_spatial // repetitions
)

assert len(exposure_summary) == (
    expected_exposure // repetitions
)

assert len(performance) == len(candidates)

assert len(control_rows) == (
    repetitions * len(candidates)
)

assert len(isolated_controls) == 18

assert validation["potential_error"] < 1e-9
assert validation["current_error"] < 1e-9
assert validation["spike_mismatches"] == 0
assert validation["encoder_error"] <= 1.0 + 1e-9

assert validation["maximum_rate"] <= (
    1 / dt + 1e-9
)

assert control_failures == 0
assert isolated_failures == 0
assert maximum_peak_error < 1e-9

for rows in [
    noise_rows,
    spatial_rows,
    exposure_rows,
    control_rows
]:

    assert all(
        row["exposure_rate"] <= 1 / dt + 1e-9
        for row in rows
    )

    assert all(
        row["additional_latency"] >= 0
        for row in rows
        if np.isfinite(row["additional_latency"])
    )

print("All validation checks passed")


#report overall performance
print("\n" + "=" * 100)
print("CONFIGURATION PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"\n{row['candidate']}"
    )

    for key, value in row.items():

        if key == "candidate":

            continue

        print(f"  {key}: {value:.4f}")


#report noise performance by level
print("\n" + "=" * 100)
print("NOISE PERFORMANCE BY LEVEL")
print("=" * 100)

for candidate in candidates:

    name = candidate[0]

    print(f"\n{name}")

    for std in noise_levels:

        types = (
            ["none"]
            if std == 0
            else ["independent", "common"]
        )

        for noise_type in types:

            rows = [
                row for row in noise_rows
                if row["candidate"] == name
                and row["noise_std"] == std
                and row["noise_type"] == noise_type
            ]

            positive = [
                row for row in rows
                if row["expected"] == 1
            ]

            negative = [
                row for row in rows
                if row["expected"] == 0
            ]

            print(
                f"  Noise={std:2d} | "
                f"{noise_type:11s} | "
                f"Detection="
                f"{100 * mean(positive, 'positive_success'):6.2f}% | "
                f"False="
                f"{100 * mean(negative, 'false_detection'):6.2f}% | "
                f"Worst latency="
                f"{maximum(positive, 'latency'):.3f}s"
            )


#report exposure thresholds
print("\n" + "=" * 100)
print("EXPOSURE RESPONSE")
print("=" * 100)

for candidate in candidates:

    name = candidate[0]

    print(f"\n{name}")

    for duration in durations:

        rows = [
            row for row in exposure_summary
            if row["candidate"] == name
            and row["duration_steps"] == duration
        ]

        genuine = next(
            row for row in rows
            if row["profile"] == "junction"
        )

        obstacle = next(
            row for row in rows
            if row["profile"] == "obstacle"
        )

        strong = next(
            row for row in rows
            if row["profile"] == "strong_obstacle"
        )

        print(
            f"  Duration={duration * dt:.3f}s | "
            f"Junction="
            f"{genuine['during_detection_pct']:6.2f}% | "
            f"Delayed="
            f"{genuine['delayed_only_pct']:6.2f}% | "
            f"Obstacle="
            f"{obstacle['false_detection_pct']:6.2f}% | "
            f"Strong obstacle="
            f"{strong['false_detection_pct']:6.2f}%"
        )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 noise detection
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, noise_type in zip(
    axes,
    ["independent", "common"]
):

    for candidate in candidates:

        name = candidate[0]

        values = []

        for std in noise_levels:

            rows = [
                row for row in noise_rows
                if row["candidate"] == name
                and row["expected"] == 1
                and row["noise_std"] == std
                and row["noise_type"] == (
                    "none" if std == 0
                    else noise_type
                )
            ]

            values.append(
                100 * mean(
                    rows,
                    "positive_success"
                )
            )

        ax.plot(
            noise_levels,
            values,
            marker="o",
            label=name
        )

    ax.set_title(noise_type)
    ax.set_xlabel("Raw noise standard deviation")
    ax.set_ylabel("Detection (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

save_graph(
    fig,
    "01_noise_detection.png"
)


#graph 2 noise false detection
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, noise_type in zip(
    axes,
    ["independent", "common"]
):

    for candidate in candidates:

        name = candidate[0]

        values = []

        for std in noise_levels:

            rows = [
                row for row in noise_rows
                if row["candidate"] == name
                and row["expected"] == 0
                and row["noise_std"] == std
                and row["noise_type"] == (
                    "none" if std == 0
                    else noise_type
                )
            ]

            values.append(
                100 * mean(
                    rows,
                    "false_detection"
                )
            )

        ax.plot(
            noise_levels,
            values,
            marker="o",
            label=name
        )

    ax.set_title(noise_type)
    ax.set_xlabel("Raw noise standard deviation")
    ax.set_ylabel("False detection (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

save_graph(
    fig,
    "02_noise_false_detection.png"
)


#graph 3 spatial activation maps
fig, axes = plt.subplots(
    2, 5,
    figsize=(21, 9)
)

for ax, candidate in zip(
    axes.flat, candidates
):

    name = candidate[0]

    lookup = {
        (row["front"], row["side"]):
            row["during_detection_pct"]
        for row in spatial_summary
        if row["candidate"] == name
        and row["asymmetry"] == 0
    }

    matrix = np.array([
        [
            lookup[(front, side)]
            for front in front_values
        ]
        for side in side_values
    ])

    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(
        range(len(front_values)),
        front_values,
        rotation=45
    )

    ax.set_yticks(
        range(len(side_values)),
        side_values
    )

    ax.set_title(name)
    ax.set_xlabel("Frontal reading")
    ax.set_ylabel("Lateral reading")

    fig.colorbar(image, ax=ax)

save_graph(
    fig,
    "03_spatial_activation_maps.png"
)


#graph 4 short junction exposure
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, profile in zip(
    axes.flat,
    junction_profiles
):

    for candidate in candidates:

        rows = sorted(
            [
                row for row in exposure_summary
                if row["candidate"] == candidate[0]
                and row["profile"] == profile
            ],
            key=lambda row: row["duration_steps"]
        )

        ax.plot(
            [
                row["duration_seconds"]
                for row in rows
            ],
            [
                row["during_detection_pct"]
                for row in rows
            ],
            marker="o",
            label=candidate[0]
        )

    ax.set_title(profile)
    ax.set_xlabel("Exposure duration (s)")
    ax.set_ylabel("Detection during exposure (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

save_graph(
    fig,
    "04_short_junction_exposure.png"
)


#graph 5 temporary obstacles
fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 6)
)

for ax, profile in zip(
    axes,
    obstacle_profiles
):

    for candidate in candidates:

        rows = sorted(
            [
                row for row in exposure_summary
                if row["candidate"] == candidate[0]
                and row["profile"] == profile
            ],
            key=lambda row: row["duration_steps"]
        )

        ax.plot(
            [
                row["duration_seconds"]
                for row in rows
            ],
            [
                row["event_detection_pct"]
                for row in rows
            ],
            marker="o",
            label=candidate[0]
        )

    ax.set_title(profile)
    ax.set_xlabel("Exposure duration (s)")
    ax.set_ylabel("Event activation (%)")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

save_graph(
    fig,
    "05_temporary_obstacles.png"
)


#graph 6 delayed junction detection
fig, ax = plt.subplots(
    figsize=(12, 7)
)

for candidate in candidates:

    rows = sorted(
        [
            row for row in exposure_summary
            if row["candidate"] == candidate[0]
            and row["profile"] == "junction"
        ],
        key=lambda row: row["duration_steps"]
    )

    ax.plot(
        [
            row["duration_seconds"]
            for row in rows
        ],
        [
            row["delayed_only_pct"]
            for row in rows
        ],
        marker="o",
        label=candidate[0]
    )

ax.set_xlabel("Exposure duration (s)")
ax.set_ylabel("Delayed-only detection (%)")
ax.set_ylim(-2, 102)
ax.set_title("Detection after junction exposure")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "06_delayed_detection.png"
)


#graph 7 noise robustness and exposure tradeoff
fig, ax = plt.subplots(
    figsize=(11, 7)
)

for row in performance:

    x = row["minimum_junction_exposure"]
    y = row["noise_false_detection_pct"]

    if np.isfinite(x):

        ax.scatter(
            x,
            y,
            label=row["candidate"],
            s=70
        )

ax.set_xlabel(
    "Minimum reliable tested junction exposure (s)"
)

ax.set_ylabel("Noise false detection (%)")
ax.set_title("Sensitivity and robustness tradeoff")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "07_robustness_tradeoff.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
