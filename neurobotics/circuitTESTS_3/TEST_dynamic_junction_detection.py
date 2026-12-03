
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

baseline_steps = 100
side_feature_weight = 2.25


#shortlisted junction configurations
candidates = [
    ("A1", "A", 2.50, 0.00, 0.00),
    ("B1", "B", 2.00, 4.00, 0.00),
    ("B2", "B", 2.25, 4.00, 0.00),
    ("B3", "B", 2.50, 4.00, 0.00),
    ("B4", "B", 2.00, 3.00, 0.00),
    ("C1", "C", 2.25, 4.00, 3.25)
]


#confirmation parameters
confirmation_taus = [
    0.10, 0.15, 0.20, 0.30, 0.50
]

confirmation_fractions = [
    0.40, 0.60, 0.75, 0.85, 0.95
]

confirmation_settings = [
    ("direct", 0.0, 0.0, 0.0)
]

for tc, fraction in product(
    confirmation_taus,
    confirmation_fractions
):

    weight = fraction * tc / (
        dt * resistance
    )

    confirmation_settings.append((
        f"T{tc:.2f}_K{fraction:.2f}",
        tc,
        fraction,
        weight
    ))


#encoder phase arrangements
phases = [
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.25, 0.5, 0.75),
    (0.75, 0.5, 0.25, 0.0)
]


#raw sensor profiles
profiles = {
    "centre": [
        67, 113, 229, 98, 99, 283, 133, 67
    ],
    "left": [
        67, 66, 143, 99, 100, 766, 242, 67
    ],
    "right": [
        67, 191, 477, 98, 98, 163, 88, 67
    ],
    "entrance": [
        67, 67, 237, 67, 66, 312, 69, 67
    ],
    "junction": [
        239, 111, 65, 67, 66, 67, 113, 240
    ],
    "asymmetric_left": [
        160, 90, 67, 67, 67, 120, 150, 320
    ],
    "asymmetric_right": [
        320, 150, 120, 67, 67, 67, 90, 160
    ],
    "weak_junction": [
        160, 90, 67, 67, 67, 67, 90, 160
    ],
    "obstacle": [
        240, 150, 250, 67, 67, 250, 150, 240
    ],
    "strong_obstacle": [
        400, 200, 350, 67, 67, 350, 200, 400
    ],
    "open_obstacle": [
        400, 150, 67, 67, 67, 67, 150, 400
    ],
    "clear": [67] * 8
}

profiles = {
    name: np.asarray(values, dtype=float)
    for name, values in profiles.items()
}


#construct constant and changing sensor sequences
def hold(name, steps):

    return np.repeat(
        profiles[name][None, :],
        steps,
        axis=0
    )


def ramp(start, end, steps):

    return np.linspace(
        profiles[start],
        profiles[end],
        steps + 1
    )[1:]


def build_scenario(
    name,
    expected,
    segments,
    event_start,
    target_start,
    target_end,
    departure_start=-1
):

    raw = np.concatenate(
        [hold("centre", baseline_steps)]
        + segments,
        axis=0
    )

    return {
        "name": name,
        "expected": expected,
        "raw": raw,
        "event_start": event_start,
        "target_start": target_start,
        "target_end": target_end,
        "departure_start": departure_start
    }


#scenario labels are used only for evaluation
scenarios = [
    build_scenario(
        "gradual_approach", 1,
        [
            ramp("centre", "entrance", 50),
            ramp("entrance", "junction", 50),
            hold("junction", 200)
        ],
        100, 200, 400
    ),

    build_scenario(
        "rapid_approach", 1,
        [
            ramp("centre", "junction", 10),
            hold("junction", 290)
        ],
        100, 110, 400
    ),

    build_scenario(
        "slow_approach", 1,
        [
            ramp("centre", "entrance", 100),
            ramp("entrance", "junction", 100),
            hold("junction", 200)
        ],
        100, 300, 500
    ),

    build_scenario(
        "asymmetric_left", -1,
        [
            ramp("centre", "asymmetric_left", 50),
            hold("asymmetric_left", 250)
        ],
        100, 150, 400
    ),

    build_scenario(
        "asymmetric_right", -1,
        [
            ramp("centre", "asymmetric_right", 50),
            hold("asymmetric_right", 250)
        ],
        100, 150, 400
    ),

    build_scenario(
        "weak_junction", -1,
        [
            ramp("centre", "weak_junction", 50),
            hold("weak_junction", 250)
        ],
        100, 150, 400
    ),

    build_scenario(
        "temporary_obstacle", 0,
        [
            hold("obstacle", 10),
            hold("centre", 290)
        ],
        100, 100, 110
    ),

    build_scenario(
        "sustained_obstacle", 0,
        [
            ramp("centre", "obstacle", 25),
            hold("obstacle", 275)
        ],
        100, 125, 400
    ),

    build_scenario(
        "strong_obstacle", 0,
        [
            ramp("centre", "strong_obstacle", 25),
            hold("strong_obstacle", 275)
        ],
        100, 125, 400
    ),

    build_scenario(
        "corridor_navigation", 0,
        [
            ramp("centre", "left", 25),
            hold("left", 75),
            ramp("left", "right", 50),
            hold("right", 75),
            ramp("right", "centre", 25),
            hold("centre", 50)
        ],
        100, 100, 400
    ),

    build_scenario(
        "junction_departure", 1,
        [
            ramp("centre", "junction", 50),
            hold("junction", 150),
            ramp("junction", "clear", 25),
            hold("clear", 175)
        ],
        100, 150, 300, 300
    ),

    build_scenario(
        "open_frontal_obstacle", -1,
        [
            ramp("centre", "open_obstacle", 50),
            hold("open_obstacle", 250)
        ],
        100, 150, 400
    )
]


#normalize and encode the sensor sequences
def encode(raw, phase):

    x = np.clip(
        (raw - proximity_min)
        / (proximity_max - proximity_min),
        0.0,
        1.0
    )[:, [0, 7, 2, 5]]

    accumulator = np.asarray(
        phase, dtype=float
    ).copy()

    encoded = np.zeros(
        x.shape,
        dtype=np.int8
    )

    for t in range(len(x)):

        accumulator += (
            x[t] * max_frequency * dt
        )

        fired = accumulator >= 1.0 - 1e-12

        encoded[t] = fired

        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator, 0.0
        )

    error = np.max(
        np.abs(
            encoded.sum(axis=0)
            - x.sum(axis=0) * max_frequency * dt
        )
    )

    return encoded, x, float(error)


#validation metrics
validation = {
    "potential_error": 0.0,
    "current_error": 0.0,
    "spike_mismatches": 0,
    "encoder_error": 0.0
}


#simulate a synchronous lif network
def simulate_network(
    encoded,
    B,
    W,
    time_constants
):

    n = len(time_constants)
    steps = len(encoded)

    neurons = [
        LIFNeuron(
            tau=tc,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for tc in time_constants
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
                + dt / time_constants[i] * (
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

        reference_spikes = next_reference

        previous_sensory = encoded[t].astype(float)

    return spikes, potentials


#simulate shortlisted junction architectures
def simulate_junction(candidate, encoded):

    name, architecture, fw, sw, jw = candidate

    n = 3 if architecture == "C" else 1

    B = np.zeros((n, 4))
    W = np.zeros((n, n))

    if architecture == "A":

        B[0, :2] = fw

    elif architecture == "B":

        B[0, :2] = fw
        B[0, 2:] = -sw

    else:

        B[0, :2] = fw
        B[1, 2:] = side_feature_weight

        W[2, 0] = jw
        W[2, 1] = -sw

    spikes, potentials = simulate_network(
        encoded,
        B,
        W,
        [tau] * n
    )

    return spikes[:, -1], potentials[:, -1]


#simulate the downstream confirmation neuron
def simulate_confirmation(
    junction_spikes,
    junction_potentials,
    setting
):

    name, tc, fraction, weight = setting

    if name == "direct":

        return (
            junction_spikes.copy(),
            junction_potentials.copy()
        )

    spikes, potentials = simulate_network(
        junction_spikes[:, None],
        np.array([[weight]]),
        np.zeros((1, 1)),
        [tc]
    )

    return spikes[:, 0], potentials[:, 0]


#find the first spike within a specified interval
def first_spike(spikes, start, end):

    indices = np.flatnonzero(
        spikes[start:end]
    )

    if len(indices):

        return int(start + indices[0])

    return -1


#calculate latency relative to a reference timestep
def latency(index, reference):

    if index < 0:

        return np.nan

    return (index - reference) * dt


#evaluate output activity
def evaluate(
    candidate,
    scenario,
    phase_index,
    setting,
    junction_spikes,
    output_spikes
):

    name = scenario["name"]
    expected = scenario["expected"]

    event = scenario["event_start"]
    target = scenario["target_start"]
    end = scenario["target_end"]
    departure = scenario["departure_start"]

    junction_first = first_spike(
        junction_spikes, event, end
    )

    output_first = first_spike(
        output_spikes, event, end
    )

    baseline_count = int(
        output_spikes[:event].sum()
    )

    event_count = int(
        output_spikes[event:end].sum()
    )

    target_count = int(
        output_spikes[target:end].sum()
    )

    total_count = int(output_spikes.sum())

    target_rate = target_count / (
        (end - target) * dt
    )

    late_start = max(target, end - 50)

    late_rate = np.mean(
        output_spikes[late_start:end]
    ) / dt

    detected = int(event_count > 0)

    false_detection = (
        int(total_count > 0)
        if expected == 0
        else np.nan
    )

    positive_success = (
        int(
            detected
            and baseline_count == 0
        )
        if expected == 1
        else np.nan
    )

    departure_latency = np.nan
    departure_final_spikes = np.nan

    if departure >= 0:

        after = np.flatnonzero(
            output_spikes[departure:]
        )

        departure_latency = (
            (after[-1] + 1) * dt
            if len(after)
            else 0.0
        )

        departure_final_spikes = int(
            output_spikes[-50:].sum()
        )

    return {
        "configuration":
            f"{candidate[0]}_{setting[0]}",

        "candidate": candidate[0],
        "architecture": candidate[1],
        "front_weight": candidate[2],
        "side_weight": candidate[3],
        "feature_weight": candidate[4],

        "confirmation": setting[0],
        "confirmation_tau": setting[1],
        "confirmation_fraction": setting[2],
        "confirmation_weight": setting[3],

        "scenario": name,
        "expected": expected,
        "phase": phase_index,

        "junction_spikes": int(
            junction_spikes.sum()
        ),

        "output_spikes": total_count,
        "baseline_spikes": baseline_count,
        "event_spikes": event_count,
        "target_spikes": target_count,

        "junction_latency":
            latency(junction_first, event),

        "output_latency":
            latency(output_first, event),

        "target_relative_latency":
            latency(output_first, target),

        "additional_latency": (
            (output_first - junction_first) * dt
            if output_first >= 0
            and junction_first >= 0
            else np.nan
        ),

        "target_rate": target_rate,
        "late_rate": late_rate,
        "detected": detected,

        "positive_success": positive_success,
        "false_detection": false_detection,

        "departure_latency":
            departure_latency,

        "departure_final_spikes":
            departure_final_spikes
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


def finite_mean(rows, key):

    values = finite_values(rows, key)

    return (
        float(np.mean(values))
        if values else np.nan
    )


def finite_max(rows, key):

    values = finite_values(rows, key)

    return max(values) if values else np.nan


#precompute identical sensory inputs
encoded_cache = {}

for scenario in scenarios:

    for phase_index, phase in enumerate(phases):

        encoded, normalized, error = encode(
            scenario["raw"], phase
        )

        encoded_cache[
            (scenario["name"], phase_index)
        ] = (encoded, normalized)

        validation["encoder_error"] = max(
            validation["encoder_error"],
            error
        )


#isolated spike confirmation controls
control_rows = []

for setting in confirmation_settings[1:]:

    for spike_index in [0, 10, 50]:

        source = np.zeros(
            150,
            dtype=np.int8
        )

        source[spike_index] = 1

        spikes, potentials = simulate_confirmation(
            source,
            np.zeros(len(source)),
            setting
        )

        control_rows.append({
            "confirmation": setting[0],
            "tau": setting[1],
            "fraction": setting[2],
            "weight": setting[3],
            "source_spike_index": spike_index,
            "output_spikes": int(spikes.sum()),
            "maximum_potential": float(
                potentials.max()
            ),
            "expected_peak": setting[2],
            "peak_error": abs(
                potentials.max() - setting[2]
            )
        })


#run dynamic experiments
print("=" * 100)
print("DYNAMIC JUNCTION DETECTION")
print("=" * 100)

planned_trials = (
    len(candidates)
    * len(scenarios)
    * len(phases)
    * len(confirmation_settings)
)

print("Candidates:", len(candidates))
print("Scenarios:", len(scenarios))
print(
    "Output configurations per candidate:",
    len(confirmation_settings)
)
print("Planned trials:", planned_trials)

results = []

for candidate in candidates:

    print(
        f"Testing candidate {candidate[0]}",
        flush=True
    )

    for scenario in scenarios:

        for phase_index in range(len(phases)):

            encoded, _ = encoded_cache[
                (scenario["name"], phase_index)
            ]

            junction_spikes, junction_v = (
                simulate_junction(
                    candidate, encoded
                )
            )

            for setting in confirmation_settings:

                output_spikes, _ = (
                    simulate_confirmation(
                        junction_spikes,
                        junction_v,
                        setting
                    )
                )

                row = evaluate(
                    candidate,
                    scenario,
                    phase_index,
                    setting,
                    junction_spikes,
                    output_spikes
                )

                results.append(row)

write_csv(
    "dynamic_junction_trials.csv",
    results
)

write_csv(
    "dynamic_junction_controls.csv",
    control_rows
)


#summarize individual scenarios
groups = defaultdict(list)

for row in results:

    groups[
        (row["configuration"], row["scenario"])
    ].append(row)

summary = []

for (cid, scenario_name), rows in groups.items():

    first = rows[0]

    summary.append({
        "configuration": cid,
        "candidate": first["candidate"],
        "confirmation": first["confirmation"],
        "confirmation_tau":
            first["confirmation_tau"],
        "confirmation_fraction":
            first["confirmation_fraction"],
        "confirmation_weight":
            first["confirmation_weight"],

        "scenario": scenario_name,
        "expected": first["expected"],

        "detection_pct": 100 * finite_mean(
            rows, "detected"
        ),

        "false_detection_pct": 100 * finite_mean(
            rows, "false_detection"
        ),

        "mean_output_latency": finite_mean(
            rows, "output_latency"
        ),

        "worst_output_latency": finite_max(
            rows, "output_latency"
        ),

        "mean_additional_latency": finite_mean(
            rows, "additional_latency"
        ),

        "worst_additional_latency": finite_max(
            rows, "additional_latency"
        ),

        "mean_target_relative_latency": finite_mean(
            rows, "target_relative_latency"
        ),

        "mean_target_rate": finite_mean(
            rows, "target_rate"
        ),

        "minimum_target_rate": min(
            row["target_rate"] for row in rows
        ),

        "mean_late_rate": finite_mean(
            rows, "late_rate"
        ),

        "maximum_output_spikes": max(
            row["output_spikes"] for row in rows
        ),

        "maximum_baseline_spikes": max(
            row["baseline_spikes"] for row in rows
        ),

        "worst_departure_latency": finite_max(
            rows, "departure_latency"
        ),

        "maximum_departure_final_spikes": finite_max(
            rows, "departure_final_spikes"
        ),

        "phase_sensitive": int(
            len(set(
                row["detected"] for row in rows
            )) > 1
        )
    })

write_csv(
    "dynamic_junction_summary.csv",
    summary
)


#configuration-level performance
configuration_groups = defaultdict(list)

for row in results:

    configuration_groups[
        row["configuration"]
    ].append(row)

performance = []

for cid, rows in configuration_groups.items():

    first = rows[0]

    positives = [
        row for row in rows
        if row["expected"] == 1
    ]

    negatives = [
        row for row in rows
        if row["expected"] == 0
    ]

    exploratory = [
        row for row in rows
        if row["expected"] == -1
    ]

    departures = [
        row for row in rows
        if row["scenario"] == "junction_departure"
    ]

    detection = 100 * finite_mean(
        positives, "positive_success"
    )

    false_detection = 100 * finite_mean(
        negatives, "false_detection"
    )

    departure_failures = sum(
        row["departure_final_spikes"] > 0
        for row in departures
    )

    performance.append({
        "configuration": cid,
        "candidate": first["candidate"],
        "architecture": first["architecture"],
        "confirmation": first["confirmation"],

        "confirmation_tau":
            first["confirmation_tau"],

        "confirmation_fraction":
            first["confirmation_fraction"],

        "confirmation_weight":
            first["confirmation_weight"],

        "detection_pct": detection,
        "false_detection_pct": false_detection,

        "mean_latency": finite_mean(
            positives, "output_latency"
        ),

        "worst_latency": finite_max(
            positives, "output_latency"
        ),

        "mean_additional_latency": finite_mean(
            positives, "additional_latency"
        ),

        "worst_additional_latency": finite_max(
            positives, "additional_latency"
        ),

        "mean_target_relative_latency": finite_mean(
            positives, "target_relative_latency"
        ),

        "worst_target_relative_latency": finite_max(
            positives, "target_relative_latency"
        ),

        "minimum_positive_rate": min(
            row["target_rate"]
            for row in positives
        ),

        "maximum_negative_rate": max(
            row["target_rate"]
            for row in negatives
        ),

        "exploratory_detection_pct":
            100 * finite_mean(
                exploratory, "detected"
            ),

        "baseline_failures": sum(
            row["baseline_spikes"] > 0
            for row in rows
        ),

        "departure_failures":
            departure_failures,

        "worst_departure_latency": finite_max(
            departures, "departure_latency"
        ),

        "phase_sensitive_scenarios": sum(
            row["phase_sensitive"]
            for row in summary
            if row["configuration"] == cid
        ),

        "strict_robust": int(
            detection == 100
            and false_detection == 0
            and departure_failures == 0
            and all(
                row["baseline_spikes"] == 0
                for row in rows
            )
        )
    })

write_csv(
    "dynamic_junction_performance.csv",
    performance
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

for key, value in validation.items():

    print(f"{key}: {value:.12g}")

assert validation["potential_error"] < 1e-9
assert validation["current_error"] < 1e-9
assert validation["spike_mismatches"] == 0
assert validation["encoder_error"] <= 1.0 + 1e-9

control_failures = sum(
    row["output_spikes"] > 0
    for row in control_rows
)

maximum_peak_error = max(
    row["peak_error"]
    for row in control_rows
)

print("Isolated spike controls:", len(control_rows))
print("Control failures:", control_failures)
print("Maximum control peak error:", maximum_peak_error)

assert control_failures == 0
assert maximum_peak_error < 1e-9

assert len(results) == planned_trials

assert len(summary) == (
    len(candidates)
    * len(confirmation_settings)
    * len(scenarios)
)

assert len(performance) == (
    len(candidates)
    * len(confirmation_settings)
)

assert all(
    row["additional_latency"] >= 0
    for row in results
    if np.isfinite(row["additional_latency"])
)

assert all(
    row["target_rate"] <= 1 / dt + 1e-9
    for row in results
)

print("Trial rows:", len(results))
print("Summary rows:", len(summary))
print("Performance rows:", len(performance))
print("All validation checks passed")


#rank configurations
def ranking_key(row):

    worst_latency = row[
        "worst_target_relative_latency"
    ]

    if not np.isfinite(worst_latency):

        worst_latency = np.inf

    return (
        -row["detection_pct"],
        row["false_detection_pct"],
        row["baseline_failures"],
        row["departure_failures"],
        worst_latency,
        -row["minimum_positive_rate"]
    )


print("\n" + "=" * 100)
print("CANDIDATE PERFORMANCE")
print("=" * 100)

best_candidates = []

for candidate in candidates:

    rows = [
        row for row in performance
        if row["candidate"] == candidate[0]
    ]

    direct = next(
        row for row in rows
        if row["confirmation"] == "direct"
    )

    confirmed = [
        row for row in rows
        if row["confirmation"] != "direct"
    ]

    ranked = sorted(
        confirmed,
        key=ranking_key
    )

    best_candidates.append(ranked[0])

    print(f"\nCandidate {candidate[0]}")

    print(
        f"Direct detection: "
        f"{direct['detection_pct']:.2f}%"
    )

    print(
        f"Direct false detection: "
        f"{direct['false_detection_pct']:.2f}%"
    )

    print(
        "Strict robust confirmation settings:",
        sum(
            row["strict_robust"]
            for row in confirmed
        )
    )

    print("Top five confirmation settings:")

    for row in ranked[:5]:

        print(
            f"{row['configuration']} | "
            f"Weight={row['confirmation_weight']:.4f} | "
            f"Detection={row['detection_pct']:.2f}% | "
            f"False={row['false_detection_pct']:.2f}% | "
            f"Extra latency="
            f"{row['mean_additional_latency']:.3f}s | "
            f"Worst target-relative latency="
            f"{row['worst_target_relative_latency']:.3f}s | "
            f"Min rate="
            f"{row['minimum_positive_rate']:.3f}Hz | "
            f"Departure="
            f"{row['worst_departure_latency']:.3f}s"
        )


#report best scenario responses
print("\n" + "=" * 100)
print("BEST CONFIRMATION SCENARIO RESPONSES")
print("=" * 100)

for candidate in best_candidates:

    print(f"\n{candidate['configuration']}")

    for row in summary:

        if row["configuration"] != candidate[
            "configuration"
        ]:

            continue

        print(
            f"{row['scenario']:25s} | "
            f"Detection={row['detection_pct']:6.2f}% | "
            f"Mean rate={row['mean_target_rate']:6.3f}Hz | "
            f"Worst latency="
            f"{row['worst_output_latency']:.3f}s | "
            f"Max spikes={row['maximum_output_spikes']}"
        )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 dynamic sensor profiles
fig, axes = plt.subplots(
    3, 2,
    figsize=(14, 10)
)

for ax, name in zip(
    axes.flat,
    [
        "gradual_approach",
        "rapid_approach",
        "slow_approach",
        "temporary_obstacle",
        "sustained_obstacle",
        "junction_departure"
    ]
):

    scenario = next(
        s for s in scenarios
        if s["name"] == name
    )

    _, normalized = encoded_cache[(name, 0)]

    time = np.arange(len(normalized)) * dt

    for i, sensor in enumerate(
        ["PS0", "PS7", "PS2", "PS5"]
    ):

        ax.plot(
            time,
            normalized[:, i],
            label=sensor
        )

    ax.axvline(
        scenario["target_start"] * dt,
        linestyle="--",
        color="grey"
    )

    ax.set_title(name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized intensity")
    ax.legend()

save_graph(
    fig,
    "01_dynamic_sensor_profiles.png"
)


#graph 2 direct versus confirmation
fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

positions = np.arange(len(candidates))

direct_rows = [
    next(
        row for row in performance
        if row["candidate"] == candidate[0]
        and row["confirmation"] == "direct"
    )
    for candidate in candidates
]

for ax, metric, title in [
    (
        axes[0],
        "detection_pct",
        "Positive detection"
    ),
    (
        axes[1],
        "false_detection_pct",
        "False detection"
    )
]:

    ax.bar(
        positions - 0.18,
        [row[metric] for row in direct_rows],
        width=0.36,
        label="Direct"
    )

    ax.bar(
        positions + 0.18,
        [row[metric] for row in best_candidates],
        width=0.36,
        label="Best confirmation"
    )

    ax.set_xticks(
        positions,
        [candidate[0] for candidate in candidates]
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage")
    ax.set_title(title)
    ax.legend()

save_graph(
    fig,
    "02_direct_confirmation_comparison.png"
)


#graph 3 confirmation parameter heatmaps
fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

for ax, candidate in zip(
    axes.flat, candidates
):

    lookup = {
        (
            row["confirmation_tau"],
            row["confirmation_fraction"]
        ): row
        for row in performance
        if row["candidate"] == candidate[0]
        and row["confirmation"] != "direct"
    }

    matrix = np.array([
        [
            lookup[(tc, fraction)]["strict_robust"]
            for fraction in confirmation_fractions
        ]
        for tc in confirmation_taus
    ])

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(len(confirmation_fractions)),
        confirmation_fractions
    )

    ax.set_yticks(
        range(len(confirmation_taus)),
        confirmation_taus
    )

    ax.set_title(candidate[0])
    ax.set_xlabel("Single-spike fraction")
    ax.set_ylabel("Time constant (s)")

    fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1]
    )

save_graph(
    fig,
    "03_confirmation_robustness.png"
)


#graph 4 latency and false detection
fig, ax = plt.subplots(figsize=(10, 7))

for candidate in candidates:

    rows = [
        row for row in performance
        if row["candidate"] == candidate[0]
        and row["detection_pct"] == 100
    ]

    ax.scatter(
        [
            row["worst_target_relative_latency"]
            for row in rows
        ],
        [
            row["false_detection_pct"]
            for row in rows
        ],
        label=candidate[0],
        alpha=0.65
    )

ax.set_xlabel(
    "Worst target-relative latency (s)"
)

ax.set_ylabel("False detection (%)")
ax.set_title("Detection latency and false activity")
ax.axvline(0, linestyle="--", color="grey")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_latency_false_detection.png"
)


#graph 5 representative neural traces
best = sorted(
    best_candidates,
    key=ranking_key
)[0]

candidate = next(
    c for c in candidates
    if c[0] == best["candidate"]
)

setting = next(
    s for s in confirmation_settings
    if s[0] == best["confirmation"]
)

fig, axes = plt.subplots(
    3, 2,
    figsize=(14, 10)
)

for i, name in enumerate([
    "gradual_approach",
    "strong_obstacle",
    "junction_departure"
]):

    scenario = next(
        s for s in scenarios
        if s["name"] == name
    )

    encoded, _ = encoded_cache[(name, 0)]

    junction_spikes, junction_v = (
        simulate_junction(candidate, encoded)
    )

    output_spikes, output_v = (
        simulate_confirmation(
            junction_spikes,
            junction_v,
            setting
        )
    )

    time = np.arange(len(encoded)) * dt

    for j, (spikes, potentials, title) in enumerate([
        (
            junction_spikes,
            junction_v,
            "Junction"
        ),
        (
            output_spikes,
            output_v,
            "Confirmation"
        )
    ]):

        ax = axes[i, j]

        ax.plot(
            time,
            potentials,
            label="Membrane potential"
        )

        indices = np.flatnonzero(spikes)

        ax.scatter(
            time[indices],
            potentials[indices],
            s=12,
            label="Spike"
        )

        ax.axhline(
            threshold,
            linestyle="--",
            label="Threshold"
        )

        ax.axvline(
            scenario["target_start"] * dt,
            linestyle=":",
            color="grey"
        )

        ax.set_title(f"{name} | {title}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Potential")
        ax.legend()

save_graph(
    fig,
    "05_neural_traces.png"
)


#graph 6 scenario detection comparison
fig, ax = plt.subplots(figsize=(15, 7))

direct_id = f"{candidate[0]}_direct"

direct_lookup = {
    row["scenario"]: row
    for row in summary
    if row["configuration"] == direct_id
}

confirmed_lookup = {
    row["scenario"]: row
    for row in summary
    if row["configuration"] == best["configuration"]
}

names = [s["name"] for s in scenarios]
positions = np.arange(len(names))

ax.bar(
    positions - 0.18,
    [
        direct_lookup[name]["detection_pct"]
        for name in names
    ],
    width=0.36,
    label="Direct"
)

ax.bar(
    positions + 0.18,
    [
        confirmed_lookup[name]["detection_pct"]
        for name in names
    ],
    width=0.36,
    label="Confirmation"
)

ax.set_xticks(
    positions,
    names,
    rotation=45,
    ha="right"
)

ax.set_ylabel("Event activation (%)")
ax.set_title(best["configuration"])
ax.legend()

save_graph(
    fig,
    "06_scenario_detection.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
