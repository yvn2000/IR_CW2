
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
graph_dir = output_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


#fixed neural parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
proximity_min = 67.19
proximity_max = 800.0

settling_steps = 100
measurement_steps = 200
total_steps = settling_steps + measurement_steps

alpha = dt / tau


#experimental parameters
front_weights = [
    1.5, 2, 2.25, 2.5, 3,
    3.25, 4, 5, 6
]

side_weights = [
    0.5, 1, 1.5, 2, 2.5, 3, 4
]

feature_weights = [
    2.25, 3.25, 4
]

side_feature_weight = 2.25


#sensor order is ps0 ps7 ps2 ps5
phases = [
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.25, 0.5, 0.75),
    (0.75, 0.5, 0.25, 0.0)
]


#profile definitions
#expected is 1 for active 0 for inactive and -1 for exploratory
profiles = [
    (
        "corridor_centre", "measured", 0,
        [67, 113, 229, 98, 99, 283, 133, 67]
    ),
    (
        "near_left_wall", "measured", 0,
        [67, 66, 143, 99, 100, 766, 242, 67]
    ),
    (
        "near_right_wall", "measured", 0,
        [67, 191, 477, 98, 98, 163, 88, 67]
    ),
    (
        "junction_entrance", "measured", -1,
        [67, 67, 237, 67, 66, 312, 69, 67]
    ),
    (
        "inside_junction", "measured", 1,
        [239, 111, 65, 67, 66, 67, 113, 240]
    ),
    (
        "mirrored_junction", "derived", 1,
        [240, 113, 67, 66, 67, 65, 111, 239]
    ),
    (
        "clear", "synthetic", 0,
        [67] * 8
    ),
    (
        "front_obstacle_with_sides", "synthetic", 0,
        [240, 150, 250, 67, 67, 250, 150, 240]
    ),
    (
        "strong_front_with_sides", "synthetic", 0,
        [400, 200, 350, 67, 67, 350, 200, 400]
    ),
    (
        "front_obstacle_open_sides", "synthetic", -1,
        [400, 150, 67, 67, 67, 67, 150, 400]
    ),
    (
        "asymmetric_junction_left", "synthetic", -1,
        [160, 90, 67, 67, 67, 120, 150, 320]
    ),
    (
        "asymmetric_junction_right", "synthetic", -1,
        [320, 150, 120, 67, 67, 67, 90, 160]
    ),
    (
        "weak_front_junction", "synthetic", -1,
        [160, 90, 67, 67, 67, 67, 90, 160]
    ),
    (
        "one_sided_front", "synthetic", -1,
        [400, 150, 67, 67, 67, 67, 67, 67]
    )
]


#build candidate configurations
configurations = []

for fw in front_weights:

    configurations.append(("A", fw, 0.0, 0.0))

for fw, sw in product(front_weights, side_weights):

    configurations.append(("B", fw, sw, 0.0))

for fw, sw, jw in product(
    front_weights,
    side_weights,
    feature_weights
):

    configurations.append(("C", fw, sw, jw))


def config_id(config):

    architecture, fw, sw, jw = config

    return (
        f"{architecture}_F{fw:.2f}"
        f"_S{sw:.2f}_J{jw:.2f}"
    )


#normalize proximity readings
def normalize(raw):

    return np.clip(
        (np.asarray(raw, dtype=float) - proximity_min)
        / (proximity_max - proximity_min),
        0.0,
        1.0
    )


#precompute sensory spike trains
def encode_profile(raw, phase):

    x = normalize(raw)[[0, 7, 2, 5]]

    accumulator = np.asarray(
        phase, dtype=float
    ).copy()

    encoded = np.zeros(
        (total_steps, 4),
        dtype=np.int8
    )

    for t in range(total_steps):

        accumulator += x * max_frequency * dt

        fired = accumulator >= 1.0 - 1e-12

        encoded[t] = fired

        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator, 0.0
        )

    return encoded, x


encoded_profiles = {}

maximum_encoder_error = 0.0

for name, origin, expected, raw in profiles:

    for phase_index, phase in enumerate(phases):

        encoded, x = encode_profile(raw, phase)

        expected_count = (
            x * max_frequency * dt * total_steps
        )

        error = np.max(
            np.abs(
                np.sum(encoded, axis=0)
                - expected_count
            )
        )

        maximum_encoder_error = max(
            maximum_encoder_error,
            float(error)
        )

        encoded_profiles[(name, phase_index)] = (
            encoded, x
        )


#simulate a junction circuit
def run_trial(config, profile, phase_index,
              save_trace=False):

    architecture, fw, sw, jw = config

    name, origin, expected, raw = profile

    encoded, x = encoded_profiles[
        (name, phase_index)
    ]

    n = 3 if architecture == "C" else 1

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(n)
    ]

    #sensory connection matrix
    B = np.zeros((n, 4))

    #internal connection matrix
    W = np.zeros((n, n))

    if architecture == "A":

        B[0, :2] = fw

    elif architecture == "B":

        B[0, :2] = fw
        B[0, 2:] = -sw

    else:

        #front feature neuron
        B[0, :2] = fw

        #side feature neuron
        B[1, 2:] = side_feature_weight

        #junction neuron
        W[2, 0] = jw
        W[2, 1] = -sw

    spikes = np.zeros(
        (total_steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, n)
    ) if save_trace else None

    previous_spikes = np.zeros(n)
    previous_sensory = np.zeros(4)

    reference_v = np.zeros(n)
    reference_spikes = np.zeros(n)

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    spike_mismatches = 0

    maximum_junction_potential = -np.inf

    for t in range(total_steps):

        #synchronous neural update
        current = (
            B @ previous_sensory
            + W @ previous_spikes
        )

        next_spikes = np.zeros(n)

        #independent scalar reference
        next_reference_spikes = np.zeros(n)

        for i in range(n):

            reference_current = sum(
                B[i, j] * previous_sensory[j]
                for j in range(4)
            )

            reference_current += sum(
                W[i, j] * reference_spikes[j]
                for j in range(n)
            )

            expected_v = (
                reference_v[i]
                + alpha * (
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

            spike = int(spike)

            next_spikes[i] = spike
            spikes[t, i] = spike

            if save_trace:

                potentials[t, i] = potential

            maximum_potential_error = max(
                maximum_potential_error,
                abs(potential - expected_v)
            )

            maximum_current_error = max(
                maximum_current_error,
                abs(current[i] - reference_current)
            )

            spike_mismatches += int(
                spike != expected_spike
            )

            next_reference_spikes[i] = (
                expected_spike
            )

            reference_v[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

            if i == n - 1:

                maximum_junction_potential = max(
                    maximum_junction_potential,
                    potential
                )

        previous_spikes = next_spikes
        reference_spikes = next_reference_spikes

        #sensory spikes propagate on the next step
        previous_sensory = encoded[t].astype(float)

    junction_spikes = spikes[:, -1]

    steady = junction_spikes[settling_steps:]

    spike_count = int(np.sum(junction_spikes))

    steady_count = int(np.sum(steady))

    junction_rate = steady_count / (
        measurement_steps * dt
    )

    indices = np.flatnonzero(junction_spikes)

    latency = (
        (indices[0] + 1) * dt
        if len(indices)
        else np.nan
    )

    #include silent intervals at both boundaries
    boundaries = np.concatenate(
        ([-1], indices, [total_steps])
    )

    longest_silent_gap = (
        np.max(np.diff(boundaries) - 1) * dt
    )

    #evaluation only and not a controller flag
    active = int(steady_count > 0)

    correct = (
        int(active == expected)
        if expected >= 0
        else np.nan
    )

    #negative profiles must not spike even during settling
    strict_correct = (
        int(spike_count == 0)
        if expected == 0
        else active if expected == 1
        else np.nan
    )

    result = {
        "configuration": config_id(config),
        "architecture": architecture,
        "front_weight": fw,
        "side_weight": sw,
        "feature_weight": jw,
        "profile": name,
        "origin": origin,
        "expected": expected,
        "phase": phase_index,

        "ps0_normalized": x[0],
        "ps7_normalized": x[1],
        "ps2_normalized": x[2],
        "ps5_normalized": x[3],

        "junction_spikes": spike_count,
        "steady_spikes": steady_count,
        "junction_rate": junction_rate,

        "front_feature_rate": (
            np.mean(spikes[settling_steps:, 0]) / dt
            if architecture == "C"
            else np.nan
        ),

        "side_feature_rate": (
            np.mean(spikes[settling_steps:, 1]) / dt
            if architecture == "C"
            else np.nan
        ),

        "first_spike_latency": latency,
        "longest_silent_gap": longest_silent_gap,

        "maximum_junction_potential":
            maximum_junction_potential,

        "active": active,
        "correct": correct,
        "strict_correct": strict_correct,

        "potential_error": maximum_potential_error,
        "current_error": maximum_current_error,
        "spike_mismatches": spike_mismatches,

        "maximum_individual_rate": float(
            np.max(np.mean(spikes, axis=0)) / dt
        )
    }

    trace = None

    if save_trace:

        trace = {
            "spikes": spikes,
            "potentials": potentials,
            "encoded": encoded
        }

    return result, trace


#csv utility
def write_csv(filename, rows):

    if not rows:
        return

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


#run experiment
print("=" * 100)
print("STATIC JUNCTION DETECTION")
print("=" * 100)

planned_trials = (
    len(configurations)
    * len(profiles)
    * len(phases)
)

print("Configurations:", len(configurations))
print("Profiles:", len(profiles))
print("Planned trials:", planned_trials)
print("Planned timesteps:", planned_trials * total_steps)

results = []

for i, config in enumerate(configurations):

    if i % 20 == 0:

        print(
            f"Configuration {i + 1}/"
            f"{len(configurations)} | "
            f"{config_id(config)}",
            flush=True
        )

    for profile in profiles:

        for phase_index in range(len(phases)):

            row, _ = run_trial(
                config, profile, phase_index
            )

            results.append(row)

write_csv(
    "static_junction_trials.csv",
    results
)


#summarize phase-dependent behaviour
groups = defaultdict(list)

for row in results:

    groups[
        (row["configuration"], row["profile"])
    ].append(row)

summary = []

for key, rows in groups.items():

    first = rows[0]

    latencies = [
        row["first_spike_latency"]
        for row in rows
        if np.isfinite(row["first_spike_latency"])
    ]

    rates = [
        row["junction_rate"]
        for row in rows
    ]

    summary.append({
        "configuration": key[0],
        "architecture": first["architecture"],
        "front_weight": first["front_weight"],
        "side_weight": first["side_weight"],
        "feature_weight": first["feature_weight"],
        "profile": key[1],
        "origin": first["origin"],
        "expected": first["expected"],

        "activation_pct": 100 * np.mean([
            row["active"] for row in rows
        ]),

        "any_spike_pct": 100 * np.mean([
            row["junction_spikes"] > 0
            for row in rows
        ]),

        "mean_rate": float(np.mean(rates)),
        "minimum_rate": min(rates),
        "maximum_rate": max(rates),
        "rate_std": float(np.std(rates)),

        "mean_latency": (
            float(np.mean(latencies))
            if latencies else np.nan
        ),

        "maximum_latency": (
            max(latencies)
            if latencies else np.nan
        ),

        "maximum_silent_gap": max(
            row["longest_silent_gap"]
            for row in rows
        ),

        "phase_sensitive": int(
            len(set(
                row["active"] for row in rows
            )) > 1
        )
    })

write_csv(
    "static_junction_summary.csv",
    summary
)


#configuration-level performance
performance = []

for config in configurations:

    cid = config_id(config)

    rows = [
        row for row in results
        if row["configuration"] == cid
    ]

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

    measured_negatives = [
        row for row in negatives
        if row["origin"] == "measured"
    ]

    synthetic_negatives = [
        row for row in negatives
        if row["origin"] == "synthetic"
    ]

    detection = 100 * np.mean([
        row["active"] for row in positives
    ])

    false_detection = 100 * np.mean([
        row["junction_spikes"] > 0
        for row in negatives
    ])

    measured_false = 100 * np.mean([
        row["junction_spikes"] > 0
        for row in measured_negatives
    ])

    synthetic_false = 100 * np.mean([
        row["junction_spikes"] > 0
        for row in synthetic_negatives
    ])

    positive_latencies = [
        row["first_spike_latency"]
        for row in positives
        if np.isfinite(row["first_spike_latency"])
    ]

    worst_latency = (
        max(positive_latencies)
        if positive_latencies
        else np.inf
    )

    minimum_positive_rate = min(
        row["junction_rate"]
        for row in positives
    )

    maximum_negative_rate = max(
        row["junction_rate"]
        for row in negatives
    )

    performance.append({
        "configuration": cid,
        "architecture": config[0],
        "front_weight": config[1],
        "side_weight": config[2],
        "feature_weight": config[3],

        "detection_pct": detection,
        "false_detection_pct": false_detection,

        "measured_false_detection_pct":
            measured_false,

        "synthetic_false_detection_pct":
            synthetic_false,

        "minimum_positive_rate":
            minimum_positive_rate,

        "maximum_negative_rate":
            maximum_negative_rate,

        "rate_separation": (
            minimum_positive_rate
            - maximum_negative_rate
        ),

        "mean_positive_latency": (
            float(np.mean(positive_latencies))
            if positive_latencies else np.nan
        ),

        "worst_positive_latency": worst_latency,

        "exploratory_activation_pct":
            100 * np.mean([
                row["active"]
                for row in exploratory
            ]),

        "phase_sensitive_profiles": sum(
            row["phase_sensitive"]
            for row in summary
            if row["configuration"] == cid
        ),

        "measured_robust": int(
            detection == 100
            and measured_false == 0
        ),

        "strict_robust": int(
            detection == 100
            and false_detection == 0
        )
    })

write_csv(
    "static_junction_performance.csv",
    performance
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

for key in [
    "potential_error",
    "current_error",
    "spike_mismatches"
]:

    maximum = max(row[key] for row in results)

    print(f"Maximum {key}: {maximum:.12g}")

    assert maximum < 1e-9

print(
    "Maximum encoder spike-count error:",
    maximum_encoder_error
)

assert maximum_encoder_error <= 1.0 + 1e-9

clear_controls = [
    row for row in results
    if row["profile"] == "clear"
]

control_failures = sum(
    row["junction_spikes"] > 0
    for row in clear_controls
)

print("Clear controls:", len(clear_controls))
print("Control failures:", control_failures)

assert control_failures == 0

maximum_rate = max(
    row["maximum_individual_rate"]
    for row in results
)

print("Maximum individual rate:", maximum_rate)

assert maximum_rate <= 1 / dt + 1e-9

assert len(results) == planned_trials

assert len(summary) == (
    len(configurations) * len(profiles)
)

assert len(performance) == len(configurations)

print("Trial rows:", len(results))
print("Summary rows:", len(summary))
print("Performance rows:", len(performance))
print("All validation checks passed")


#rank candidates using explicit criteria
def ranking_key(row):

    return (
        -row["detection_pct"],
        row["measured_false_detection_pct"],
        row["synthetic_false_detection_pct"],
        row["worst_positive_latency"],
        -row["rate_separation"],
        row["phase_sensitive_profiles"]
    )


print("\n" + "=" * 100)
print("ARCHITECTURE PERFORMANCE")
print("=" * 100)

best_candidates = []

for architecture in ["A", "B", "C"]:

    rows = [
        row for row in performance
        if row["architecture"] == architecture
    ]

    ranked = sorted(rows, key=ranking_key)

    best_candidates.append(ranked[0])

    print(f"\nArchitecture {architecture}")

    print("Configurations:", len(rows))

    print(
        "Measured robust:",
        sum(row["measured_robust"] for row in rows)
    )

    print(
        "Strict robust:",
        sum(row["strict_robust"] for row in rows)
    )

    print("Top five candidates:")

    for row in ranked[:5]:

        print(
            f"{row['configuration']} | "
            f"Detection={row['detection_pct']:.2f}% | "
            f"Measured false="
            f"{row['measured_false_detection_pct']:.2f}% | "
            f"Synthetic false="
            f"{row['synthetic_false_detection_pct']:.2f}% | "
            f"Minimum rate="
            f"{row['minimum_positive_rate']:.3f}Hz | "
            f"Worst latency="
            f"{row['worst_positive_latency']:.3f}s | "
            f"Phase-sensitive="
            f"{row['phase_sensitive_profiles']}"
        )


#report individual profile responses
print("\n" + "=" * 100)
print("BEST CANDIDATE PROFILE RESPONSES")
print("=" * 100)

for candidate in best_candidates:

    cid = candidate["configuration"]

    print(f"\n{cid}")

    for row in summary:

        if row["configuration"] != cid:
            continue

        print(
            f"{row['profile']:30s} | "
            f"Activation={row['activation_pct']:6.2f}% | "
            f"Any spike={row['any_spike_pct']:6.2f}% | "
            f"Mean rate={row['mean_rate']:7.3f}Hz | "
            f"Min rate={row['minimum_rate']:7.3f}Hz | "
            f"Max latency={row['maximum_latency']:.3f}s"
        )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 sensor profiles
fig, ax = plt.subplots(figsize=(12, 8))

matrix = np.array([
    normalize(profile[3])
    for profile in profiles
])

image = ax.imshow(
    matrix,
    aspect="auto",
    vmin=0,
    vmax=1
)

ax.set_xticks(
    range(8),
    [f"PS{i}" for i in range(8)]
)

ax.set_yticks(
    range(len(profiles)),
    [profile[0] for profile in profiles]
)

ax.set_title("Normalized proximity sensor profiles")

fig.colorbar(
    image,
    ax=ax,
    label="Normalized intensity"
)

save_graph(
    fig,
    "01_sensor_profiles.png"
)


#graph 2 robust configuration counts
fig, ax = plt.subplots(figsize=(9, 6))

architectures = ["A", "B", "C"]

measured_counts = []
strict_counts = []

for architecture in architectures:

    rows = [
        row for row in performance
        if row["architecture"] == architecture
    ]

    measured_counts.append(
        100 * np.mean([
            row["measured_robust"] for row in rows
        ])
    )

    strict_counts.append(
        100 * np.mean([
            row["strict_robust"] for row in rows
        ])
    )

positions = np.arange(3)

ax.bar(
    positions - 0.18,
    measured_counts,
    width=0.36,
    label="Measured robustness"
)

ax.bar(
    positions + 0.18,
    strict_counts,
    width=0.36,
    label="Strict robustness"
)

ax.set_xticks(positions, architectures)
ax.set_ylabel("Configurations (%)")
ax.set_title("Robust configurations by architecture")
ax.legend()

save_graph(
    fig,
    "02_architecture_robustness.png"
)


#graph 3 architecture b weight heatmaps
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

lookup = {
    (
        row["front_weight"],
        row["side_weight"]
    ): row
    for row in performance
    if row["architecture"] == "B"
}

for ax, metric, title in [
    (
        axes[0],
        "detection_pct",
        "Junction detection"
    ),
    (
        axes[1],
        "false_detection_pct",
        "False detection"
    )
]:

    matrix = np.array([
        [
            lookup[(fw, sw)][metric]
            for fw in front_weights
        ]
        for sw in side_weights
    ])

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(
        range(len(front_weights)),
        front_weights
    )

    ax.set_yticks(
        range(len(side_weights)),
        side_weights
    )

    ax.set_xlabel("Frontal excitatory weight")
    ax.set_ylabel("Lateral inhibitory magnitude")
    ax.set_title(title)

    fig.colorbar(image, ax=ax, label="%")

save_graph(
    fig,
    "03_architecture_b_weights.png"
)


#graph 4 candidate profile comparison
fig, ax = plt.subplots(figsize=(15, 7))

positions = np.arange(len(profiles))

for i, candidate in enumerate(best_candidates):

    cid = candidate["configuration"]

    rows = {
        row["profile"]: row
        for row in summary
        if row["configuration"] == cid
    }

    rates = [
        rows[profile[0]]["mean_rate"]
        for profile in profiles
    ]

    ax.bar(
        positions + (i - 1) * 0.25,
        rates,
        width=0.25,
        label=cid
    )

ax.set_xticks(
    positions,
    [profile[0] for profile in profiles],
    rotation=45,
    ha="right"
)

ax.set_ylabel("Junction firing rate (Hz)")
ax.set_title("Best candidate responses across profiles")
ax.legend()

save_graph(
    fig,
    "04_candidate_profile_comparison.png"
)


#graph 5 detection latency and false activity
fig, ax = plt.subplots(figsize=(10, 7))

for architecture in architectures:

    rows = [
        row for row in performance
        if (
            row["architecture"] == architecture
            and row["detection_pct"] == 100
            and np.isfinite(
                row["worst_positive_latency"]
            )
        )
    ]

    ax.scatter(
        [
            row["worst_positive_latency"]
            for row in rows
        ],
        [
            row["false_detection_pct"]
            for row in rows
        ],
        alpha=0.6,
        label=architecture
    )

ax.set_xlabel("Worst junction activation latency (s)")
ax.set_ylabel("False detection (%)")
ax.set_title("Latency and false detection trade-off")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_latency_false_detection.png"
)


#graph 6 representative neural traces
fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 10)
)

config_lookup = {
    config_id(config): config
    for config in configurations
}

profile_lookup = {
    profile[0]: profile
    for profile in profiles
}

time = np.arange(total_steps) * dt

for i, candidate in enumerate(best_candidates):

    config = config_lookup[
        candidate["configuration"]
    ]

    for j, name in enumerate([
        "inside_junction",
        "front_obstacle_with_sides"
    ]):

        _, trace = run_trial(
            config,
            profile_lookup[name],
            0,
            save_trace=True
        )

        ax = axes[i, j]

        ax.plot(
            time,
            trace["potentials"][:, -1],
            label="Junction potential"
        )

        indices = np.flatnonzero(
            trace["spikes"][:, -1]
        )

        ax.scatter(
            time[indices],
            trace["potentials"][indices, -1],
            s=10,
            label="Spike"
        )

        ax.axhline(
            threshold,
            linestyle="--",
            label="Threshold"
        )

        ax.set_xlim(0, 2)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Membrane potential")

        ax.set_title(
            f"{candidate['architecture']} | {name}"
        )

        ax.legend()

save_graph(
    fig,
    "06_representative_neural_traces.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
