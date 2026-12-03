
import sys
import csv
from pathlib import Path
from itertools import product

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

graph_dir.mkdir(
    parents=True,
    exist_ok=True
)


#neuron parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
max_neural_frequency = 1 / dt

tolerance = 1e-9


#experimental parameters
sensor_values = [
    0.0, 0.1, 0.25,
    0.5, 0.75, 1.0
]

base_weights = [
    1.5, 2.0, 2.25, 2.5
]

strategies = {
    "equal": (1.0, 1.0, 1.0),
    "moderate_front": (1.25, 1.0, 0.75),
    "strong_front": (1.5, 1.0, 0.5),
    "moderate_side": (0.75, 1.0, 1.25),
    "strong_side": (0.5, 1.0, 1.5)
}

phase_arrangements = {
    "synchronous": (0.0, 0.0, 0.0),
    "staggered_a": (0.0, 1/3, 2/3),
    "staggered_b": (2/3, 0.0, 1/3),
    "staggered_c": (1/3, 2/3, 0.0)
}

settling_steps = 320
measurement_steps = 640

total_steps = (
    settling_steps + measurement_steps
)

measurement_duration = (
    measurement_steps * dt
)

sensor_combinations = list(
    product(sensor_values, repeat=3)
)


#representative sensory profiles
profiles = {
    "background": (0.1, 0.1, 0.1),

    "front_moderate": (0.5, 0.0, 0.0),
    "diagonal_moderate": (0.0, 0.5, 0.0),
    "side_moderate": (0.0, 0.0, 0.5),

    "front_maximum": (1.0, 0.0, 0.0),
    "diagonal_maximum": (0.0, 1.0, 0.0),
    "side_maximum": (0.0, 0.0, 1.0),

    "front_obstacle": (1.0, 0.5, 0.1),
    "side_obstacle": (0.1, 0.5, 1.0),

    "front_diagonal": (0.75, 0.75, 0.1),
    "side_diagonal": (0.1, 0.75, 0.75),

    "moderate_uniform": (0.5, 0.5, 0.5),
    "maximum_uniform": (1.0, 1.0, 1.0)
}


#deterministic sensory encoding
def generate_sensory_spikes(
    sensor_inputs,
    initial_phases
):

    phases = np.array(
        initial_phases,
        dtype=float
    )

    increments = (
        np.asarray(sensor_inputs)
        * max_frequency
        * dt
    )

    spikes = np.zeros(
        (total_steps, 3),
        dtype=int
    )

    for t in range(total_steps):

        phases += increments

        fired = phases >= 1.0 - 1e-12

        spikes[t] = fired.astype(int)

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    return spikes


def finite_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        return np.nan

    return np.mean(valid)


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#simulate one weighting configuration
def run_trial(
    inputs,
    base_weight,
    strategy,
    phase_name,
    sensory_spikes
):

    weights = (
        base_weight
        * np.asarray(strategies[strategy])
    )

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    #apply one-step synaptic delay
    incoming_spikes = np.zeros_like(
        sensory_spikes
    )

    incoming_spikes[1:] = sensory_spikes[:-1]

    currents = incoming_spikes @ weights

    output_spikes = np.zeros(
        total_steps,
        dtype=int
    )

    potentials = np.zeros(total_steps)

    maximum_potential_error = 0.0
    spike_mismatches = 0

    reference_potential = 0.0

    for t in range(total_steps):

        spike, potential = neuron.step(
            currents[t],
            dt
        )

        output_spikes[t] = int(spike)
        potentials[t] = potential

        #validate against reference lif equation
        expected_potential = (
            reference_potential
            + (dt / tau)
            * (
                resistance * currents[t]
                - reference_potential
            )
        )

        expected_spike = int(
            expected_potential >= threshold
        )

        maximum_potential_error = max(
            maximum_potential_error,
            abs(
                potential
                - expected_potential
            )
        )

        spike_mismatches += int(
            int(spike) != expected_spike
        )

        reference_potential = (
            reset_potential
            if expected_spike
            else expected_potential
        )

    steady = slice(
        settling_steps,
        total_steps
    )

    steady_output = output_spikes[steady]

    steady_incoming = incoming_spikes[steady]

    steady_currents = currents[steady]

    sensory_rates = (
        np.sum(sensory_spikes[steady], axis=0)
        / measurement_duration
    )

    expected_rates = (
        np.asarray(inputs) * max_frequency
    )

    output_count = int(
        np.sum(steady_output)
    )

    output_rate = (
        output_count / measurement_duration
    )

    incoming_counts = np.sum(
        steady_incoming,
        axis=1
    )

    #measure contribution of each sensory pathway
    current_contributions = np.mean(
        steady_incoming * weights,
        axis=0
    )

    total_contribution = np.sum(
        current_contributions
    )

    if total_contribution > 0:

        contribution_percentages = (
            100
            * current_contributions
            / total_contribution
        )

    else:

        contribution_percentages = (
            np.full(3, np.nan)
        )

    spike_indices = np.flatnonzero(
        steady_output
    )

    intervals = (
        np.diff(spike_indices) * dt
    )

    isi_cv = (
        np.std(intervals) / np.mean(intervals)
        if len(intervals) > 0
        else np.nan
    )

    reference_currents = (
        incoming_spikes[:, 0] * weights[0]
        + incoming_spikes[:, 1] * weights[1]
        + incoming_spikes[:, 2] * weights[2]
    )

    row = {
        "front": inputs[0],
        "diagonal": inputs[1],
        "side": inputs[2],

        "base_weight": base_weight,
        "strategy": strategy,
        "phase": phase_name,

        "front_weight": weights[0],
        "diagonal_weight": weights[1],
        "side_weight": weights[2],

        "total_weight": np.sum(weights),

        "active_sensors": np.count_nonzero(
            np.asarray(inputs) > 0
        ),

        "front_rate": sensory_rates[0],
        "diagonal_rate": sensory_rates[1],
        "side_rate": sensory_rates[2],

        "output_spike_count": output_count,
        "output_rate": output_rate,

        "output_activation":
            output_rate / max_neural_frequency,

        "activated": int(output_count > 0),

        "saturated": int(
            output_rate
            >= 0.9 * max_neural_frequency
        ),

        "first_spike_latency":
            first_latency(output_spikes == 1),

        "mean_current":
            np.mean(steady_currents),

        "maximum_current":
            np.max(steady_currents),

        "maximum_potential":
            np.max(potentials[steady]),

        "front_current_contribution":
            current_contributions[0],

        "diagonal_current_contribution":
            current_contributions[1],

        "side_current_contribution":
            current_contributions[2],

        "front_contribution_percentage":
            contribution_percentages[0],

        "diagonal_contribution_percentage":
            contribution_percentages[1],

        "side_contribution_percentage":
            contribution_percentages[2],

        "isi_cv": isi_cv,

        "coincident_input_percentage":
            100 * np.mean(incoming_counts >= 2),

        "maximum_encoding_error":
            np.max(
                np.abs(
                    sensory_rates
                    - expected_rates
                )
            ),

        "maximum_potential_error":
            maximum_potential_error,

        "spike_mismatches":
            spike_mismatches,

        "current_error":
            np.max(
                np.abs(
                    currents
                    - reference_currents
                )
            ),

        "weight_budget_error":
            abs(
                np.sum(weights)
                - 3 * base_weight
            ),

        "output_without_input":
            int(
                np.sum(
                    (steady_output == 1)
                    & (incoming_counts == 0)
                )
            )
    }

    return row


#run all configurations
rows = []
lookup = {}

expected_trials = (
    len(sensor_combinations)
    * len(base_weights)
    * len(strategies)
    * len(phase_arrangements)
)

print("=" * 110)
print("SENSOR WEIGHT DISTRIBUTION")
print("=" * 110)

print("Expected trials:", expected_trials)

for phase_name, initial_phases in (
    phase_arrangements.items()
):

    print(f"\nRunning {phase_name}")

    for inputs in sensor_combinations:

        sensory_spikes = generate_sensory_spikes(
            inputs,
            initial_phases
        )

        for base_weight in base_weights:

            for strategy in strategies:

                row = run_trial(
                    inputs,
                    base_weight,
                    strategy,
                    phase_name,
                    sensory_spikes
                )

                key = (
                    *inputs,
                    base_weight,
                    strategy,
                    phase_name
                )

                rows.append(row)
                lookup[key] = row

    print(
        f"Completed: "
        f"{len(rows)}/{expected_trials}"
    )


#compare each strategy with equal weighting
for row in rows:

    inputs = (
        row["front"],
        row["diagonal"],
        row["side"]
    )

    base_weight = row["base_weight"]
    phase = row["phase"]
    strategy = row["strategy"]

    equal_reference = lookup[
        (
            *inputs,
            base_weight,
            "equal",
            phase
        )
    ]

    row["equal_reference_rate"] = (
        equal_reference["output_rate"]
    )

    row["rate_difference_from_equal"] = (
        row["output_rate"]
        - equal_reference["output_rate"]
    )

    isolated_rates = []

    for i in range(3):

        isolated = [0.0, 0.0, 0.0]
        isolated[i] = inputs[i]

        isolated_rates.append(
            lookup[
                (
                    *isolated,
                    base_weight,
                    strategy,
                    phase
                )
            ]["output_rate"]
        )

    row["maximum_isolated_rate"] = (
        max(isolated_rates)
    )

    row["convergence_gain"] = (
        row["output_rate"]
        - max(isolated_rates)
    )

    row["emergent_activation"] = int(
        row["active_sensors"] >= 2
        and max(isolated_rates) == 0
        and row["output_rate"] > 0
    )


#aggregate phase arrangements
groups = {}

for row in rows:

    key = (
        row["front"],
        row["diagonal"],
        row["side"],
        row["base_weight"],
        row["strategy"]
    )

    groups.setdefault(key, []).append(row)

summaries = []

excluded = {
    "front",
    "diagonal",
    "side",
    "base_weight",
    "strategy",
    "phase"
}

for key, group in groups.items():

    front, diagonal, side, base_weight, strategy = key

    summary = {
        "front": front,
        "diagonal": diagonal,
        "side": side,
        "base_weight": base_weight,
        "strategy": strategy,
        "trial_count": len(group)
    }

    for metric in group[0]:

        if metric in excluded:
            continue

        values = np.asarray(
            [row[metric] for row in group],
            dtype=float
        )

        valid = values[np.isfinite(values)]

        for name, function in [
            ("mean", np.mean),
            ("std", np.std),
            ("min", np.min),
            ("max", np.max)
        ]:

            summary[f"{name}_{metric}"] = (
                function(valid)
                if len(valid) > 0
                else np.nan
            )

    summary["phase_rate_spread"] = (
        summary["max_output_rate"]
        - summary["min_output_rate"]
    )

    summary["activation_percentage"] = (
        100 * summary["mean_activated"]
    )

    summaries.append(summary)


summary_lookup = {
    (
        row["front"],
        row["diagonal"],
        row["side"],
        row["base_weight"],
        row["strategy"]
    ): row

    for row in summaries
}


#evaluate monotonicity
monotonicity = {}

for base_weight in base_weights:

    for strategy in strategies:

        comparisons = 0
        violations = 0
        maximum_drop = 0.0

        sensor_comparisons = np.zeros(
            3,
            dtype=int
        )

        sensor_violations = np.zeros(
            3,
            dtype=int
        )

        for phase in phase_arrangements:

            for inputs in sensor_combinations:

                current_rate = lookup[
                    (
                        *inputs,
                        base_weight,
                        strategy,
                        phase
                    )
                ]["output_rate"]

                for i in range(3):

                    index = sensor_values.index(
                        inputs[i]
                    )

                    if index == len(sensor_values) - 1:
                        continue

                    increased = list(inputs)

                    increased[i] = (
                        sensor_values[index + 1]
                    )

                    increased_rate = lookup[
                        (
                            *increased,
                            base_weight,
                            strategy,
                            phase
                        )
                    ]["output_rate"]

                    comparisons += 1
                    sensor_comparisons[i] += 1

                    drop = (
                        current_rate
                        - increased_rate
                    )

                    if drop > tolerance:

                        violations += 1
                        sensor_violations[i] += 1

                        maximum_drop = max(
                            maximum_drop,
                            drop
                        )

        monotonicity[
            (base_weight, strategy)
        ] = {
            "monotonicity_comparisons":
                comparisons,

            "monotonicity_violations":
                violations,

            "monotonicity_violation_percentage":
                100 * violations / comparisons,

            "maximum_monotonicity_drop":
                maximum_drop,

            "front_violation_percentage":
                100
                * sensor_violations[0]
                / sensor_comparisons[0],

            "diagonal_violation_percentage":
                100
                * sensor_violations[1]
                / sensor_comparisons[1],

            "side_violation_percentage":
                100
                * sensor_violations[2]
                / sensor_comparisons[2]
        }


#aggregate representative profiles
profile_rows = []
profile_lookup = {}

for base_weight in base_weights:

    for strategy in strategies:

        for profile, inputs in profiles.items():

            summary = summary_lookup[
                (
                    *inputs,
                    base_weight,
                    strategy
                )
            ]

            row = {
                "base_weight": base_weight,
                "strategy": strategy,
                "profile": profile,

                "front": inputs[0],
                "diagonal": inputs[1],
                "side": inputs[2],

                "mean_rate":
                    summary["mean_output_rate"],

                "minimum_rate":
                    summary["min_output_rate"],

                "maximum_rate":
                    summary["max_output_rate"],

                "activation_percentage":
                    summary["activation_percentage"],

                "mean_latency":
                    summary["mean_first_spike_latency"],

                "maximum_latency":
                    summary["max_first_spike_latency"],

                "phase_rate_spread":
                    summary["phase_rate_spread"],

                "mean_current":
                    summary["mean_mean_current"],

                "rate_difference_from_equal":
                    summary[
                        "mean_rate_difference_from_equal"
                    ]
            }

            profile_rows.append(row)

            profile_lookup[
                (base_weight, strategy, profile)
            ] = row


#aggregate overall performance
performance = []

for base_weight in base_weights:

    for strategy in strategies:

        selected = [
            row for row in rows

            if row["base_weight"] == base_weight
            and row["strategy"] == strategy
        ]

        selected_summaries = [
            row for row in summaries

            if row["base_weight"] == base_weight
            and row["strategy"] == strategy
        ]

        background = [
            row for row in selected

            if max(
                row["front"],
                row["diagonal"],
                row["side"]
            ) <= 0.1
        ]

        nonzero = [
            row for row in selected
            if row["active_sensors"] > 0
        ]

        multiple = [
            row for row in selected
            if row["active_sensors"] >= 2
        ]

        maximum_uniform = [
            row for row in selected

            if row["front"]
            == row["diagonal"]
            == row["side"]
            == 1.0
        ]

        result = {
            "base_weight": base_weight,
            "strategy": strategy,

            "front_weight":
                base_weight * strategies[strategy][0],

            "diagonal_weight":
                base_weight * strategies[strategy][1],

            "side_weight":
                base_weight * strategies[strategy][2],

            "background_activation_percentage":
                100 * finite_mean([
                    row["activated"]
                    for row in background
                ]),

            "maximum_background_rate":
                max(
                    row["output_rate"]
                    for row in background
                ),

            "nonzero_activation_percentage":
                100 * finite_mean([
                    row["activated"]
                    for row in nonzero
                ]),

            "overall_saturation_percentage":
                100 * finite_mean([
                    row["saturated"]
                    for row in nonzero
                ]),

            "maximum_uniform_saturation_percentage":
                100 * finite_mean([
                    row["saturated"]
                    for row in maximum_uniform
                ]),

            "mean_phase_rate_spread":
                finite_mean([
                    row["phase_rate_spread"]
                    for row in selected_summaries
                ]),

            "maximum_phase_rate_spread":
                max(
                    row["phase_rate_spread"]
                    for row in selected_summaries
                ),

            "emergent_activation_percentage":
                100 * finite_mean([
                    row["emergent_activation"]
                    for row in multiple
                ])
        }

        #include representative profile responses
        for profile in profiles:

            reference = profile_lookup[
                (base_weight, strategy, profile)
            ]

            result[f"{profile}_rate"] = (
                reference["mean_rate"]
            )

            result[f"{profile}_activation"] = (
                reference["activation_percentage"]
            )

            result[f"{profile}_latency"] = (
                reference["mean_latency"]
            )

        #measure positional preference
        result["moderate_front_side_difference"] = (
            result["front_moderate_rate"]
            - result["side_moderate_rate"]
        )

        result["maximum_front_side_difference"] = (
            result["front_maximum_rate"]
            - result["side_maximum_rate"]
        )

        result["obstacle_front_side_difference"] = (
            result["front_obstacle_rate"]
            - result["side_obstacle_rate"]
        )

        result.update(
            monotonicity[
                (base_weight, strategy)
            ]
        )

        performance.append(result)


#validate mirrored strategies
mirror_strategies = {
    "equal": "equal",
    "moderate_front": "moderate_side",
    "strong_front": "strong_side",
    "moderate_side": "moderate_front",
    "strong_side": "strong_front"
}

#synchronous phases remain identical after mirroring
mirror_errors = []

for row in rows:

    if row["phase"] != "synchronous":
        continue

    mirrored = lookup[
        (
            row["side"],
            row["diagonal"],
            row["front"],
            row["base_weight"],
            mirror_strategies[row["strategy"]],
            "synchronous"
        )
    ]

    mirror_errors.append(
        abs(
            row["output_rate"]
            - mirrored["output_rate"]
        )
    )


#save csv files
trials_path = (
    script_path.parent
    / "sensor_weight_distribution_trials.csv"
)

summary_path = (
    script_path.parent
    / "sensor_weight_distribution_summary.csv"
)

performance_path = (
    script_path.parent
    / "sensor_weight_distribution_performance.csv"
)

profiles_path = (
    script_path.parent
    / "sensor_weight_distribution_profiles.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)
write_csv(profiles_path, profile_rows)


#validation report
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print("Total trials:", len(rows))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))
print("Representative profiles:", len(profile_rows))

controls = [
    row for row in rows
    if row["active_sensors"] == 0
]

print("Control trials:", len(controls))

print(
    "Control output spikes:",
    sum(
        row["output_spike_count"]
        for row in controls
    )
)

for metric in [
    "maximum_encoding_error",
    "maximum_potential_error",
    "current_error",
    "weight_budget_error"
]:

    print(
        f"Maximum {metric}:",
        max(row[metric] for row in rows)
    )

print(
    "Theoretical encoding error bound:",
    1 / measurement_duration
)

print(
    "Total spike mismatches:",
    sum(row["spike_mismatches"] for row in rows)
)

print(
    "Maximum mirror error:",
    max(mirror_errors)
)

print(
    "Output spikes without incoming spikes:",
    sum(
        row["output_without_input"]
        for row in rows
    )
)

print(
    "Minimum output rate:",
    min(row["output_rate"] for row in rows)
)

print(
    "Maximum output rate:",
    max(row["output_rate"] for row in rows)
)


#report isolated sensory sensitivity
print("\n" + "=" * 110)
print("ISOLATED MODERATE SENSOR RESPONSES")
print("=" * 110)

for row in performance:

    print(
        f"W={row['base_weight']:4.2f} | "
        f"{row['strategy']:15s} | "
        f"Front={row['front_moderate_rate']:6.2f}Hz | "
        f"Diagonal={row['diagonal_moderate_rate']:6.2f}Hz | "
        f"Side={row['side_moderate_rate']:6.2f}Hz | "
        f"Front-side={row['moderate_front_side_difference']:7.3f}Hz"
    )


#report representative obstacle responses
print("\n" + "=" * 110)
print("REPRESENTATIVE OBSTACLE RESPONSES")
print("=" * 110)

for row in performance:

    print(
        f"W={row['base_weight']:4.2f} | "
        f"{row['strategy']:15s} | "
        f"Front obstacle={row['front_obstacle_rate']:6.2f}Hz | "
        f"Side obstacle={row['side_obstacle_rate']:6.2f}Hz | "
        f"Uniform moderate={row['moderate_uniform_rate']:6.2f}Hz | "
        f"Uniform maximum={row['maximum_uniform_rate']:6.2f}Hz"
    )


#report reliability and limitations
print("\n" + "=" * 110)
print("BACKGROUND, SATURATION AND PHASE SENSITIVITY")
print("=" * 110)

for row in performance:

    print(
        f"W={row['base_weight']:4.2f} | "
        f"{row['strategy']:15s} | "
        f"Background={row['background_activation_percentage']:6.2f}% | "
        f"Max background={row['maximum_background_rate']:6.2f}Hz | "
        f"Saturation={row['overall_saturation_percentage']:6.2f}% | "
        f"Mean phase spread={row['mean_phase_rate_spread']:6.3f}Hz | "
        f"Max phase spread={row['maximum_phase_rate_spread']:6.3f}Hz | "
        f"Monotonicity violations={row['monotonicity_violation_percentage']:6.2f}%"
    )


#report activation reliability and latency
print("\n" + "=" * 110)
print("MODERATE STIMULUS ACTIVATION AND LATENCY")
print("=" * 110)

for row in performance:

    print(
        f"W={row['base_weight']:4.2f} | "
        f"{row['strategy']:15s} | "
        f"Front={row['front_moderate_activation']:6.1f}% "
        f"({row['front_moderate_latency']:.3f}s) | "
        f"Diagonal={row['diagonal_moderate_activation']:6.1f}% "
        f"({row['diagonal_moderate_latency']:.3f}s) | "
        f"Side={row['side_moderate_activation']:6.1f}% "
        f"({row['side_moderate_latency']:.3f}s)"
    )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_strategy_metric(
    ax,
    metric,
    ylabel
):

    for strategy in strategies:

        selected = [
            row for row in performance
            if row["strategy"] == strategy
        ]

        ax.plot(
            [
                row["base_weight"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=strategy
        )

    ax.set_xlabel("Base sensory weight")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


#graph 1 isolated sensor sensitivity
fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

for ax, sensor in zip(
    axes,
    ["front", "diagonal", "side"]
):

    plot_strategy_metric(
        ax,
        f"{sensor}_moderate_rate",
        "Output firing rate (Hz)"
    )

    ax.set_title(
        f"Moderate {sensor} stimulus"
    )

save_figure(
    fig,
    "01_isolated_sensor_sensitivity.png"
)


#graph 2 representative obstacle profiles
fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

plot_strategy_metric(
    axes[0],
    "front_obstacle_rate",
    "Output firing rate (Hz)"
)

plot_strategy_metric(
    axes[1],
    "side_obstacle_rate",
    "Output firing rate (Hz)"
)

axes[0].set_title("Front obstacle")
axes[1].set_title("Side obstacle")

save_figure(
    fig,
    "02_obstacle_profiles.png"
)


#graph 3 positional preference
fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

for ax, metric, title in [
    (
        axes[0],
        "moderate_front_side_difference",
        "Moderate isolated stimuli"
    ),
    (
        axes[1],
        "maximum_front_side_difference",
        "Maximum isolated stimuli"
    ),
    (
        axes[2],
        "obstacle_front_side_difference",
        "Obstacle profiles"
    )
]:

    plot_strategy_metric(
        ax,
        metric,
        "Front-side rate difference (Hz)"
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title(title)

save_figure(
    fig,
    "03_positional_preference.png"
)


#graph 4 background and saturation
fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

plot_strategy_metric(
    axes[0],
    "background_activation_percentage",
    "Background activation (%)"
)

plot_strategy_metric(
    axes[1],
    "overall_saturation_percentage",
    "Saturated nonzero trials (%)"
)

save_figure(
    fig,
    "04_background_and_saturation.png"
)


#graph 5 phase sensitivity and monotonicity
fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

plot_strategy_metric(
    axes[0],
    "mean_phase_rate_spread",
    "Mean phase spread (Hz)"
)

plot_strategy_metric(
    axes[1],
    "maximum_phase_rate_spread",
    "Maximum phase spread (Hz)"
)

plot_strategy_metric(
    axes[2],
    "monotonicity_violation_percentage",
    "Monotonicity violations (%)"
)

save_figure(
    fig,
    "05_phase_and_monotonicity.png"
)


#graph 6 isolated intensity response curves
fig, axes = plt.subplots(
    len(base_weights),
    3,
    figsize=(17, 16)
)

for i, base_weight in enumerate(base_weights):

    for j, sensor in enumerate(
        ["front", "diagonal", "side"]
    ):

        ax = axes[i, j]

        for strategy in strategies:

            rates = []

            for intensity in sensor_values:

                inputs = [0.0, 0.0, 0.0]
                inputs[j] = intensity

                summary = summary_lookup[
                    (
                        *inputs,
                        base_weight,
                        strategy
                    )
                ]

                rates.append(
                    summary["mean_output_rate"]
                )

            ax.plot(
                sensor_values,
                rates,
                marker="o",
                label=strategy
            )

        ax.set_title(
            f"W={base_weight}, {sensor}"
        )

        ax.set_xlabel("Sensor intensity")
        ax.set_ylabel("Output firing rate (Hz)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

save_figure(
    fig,
    "06_isolated_intensity_response.png"
)


#graph 7 representative profile heatmaps
profile_names = list(profiles)

fig, axes = plt.subplots(
    2, 2,
    figsize=(19, 11)
)

for ax, base_weight in zip(
    axes.flat,
    base_weights
):

    matrix = np.zeros(
        (len(strategies), len(profiles))
    )

    for i, strategy in enumerate(strategies):

        for j, profile in enumerate(profile_names):

            matrix[i, j] = profile_lookup[
                (
                    base_weight,
                    strategy,
                    profile
                )
            ]["mean_rate"]

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=max_neural_frequency,
        cmap="viridis"
    )

    ax.set_xticks(
        range(len(profile_names))
    )

    ax.set_xticklabels(
        profile_names,
        rotation=60,
        ha="right"
    )

    ax.set_yticks(
        range(len(strategies))
    )

    ax.set_yticklabels(
        list(strategies)
    )

    ax.set_title(
        f"Base weight = {base_weight}"
    )

    for i in range(len(strategies)):

        for j in range(len(profiles)):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if value < 16
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Firing rate (Hz)"
    )

save_figure(
    fig,
    "07_profile_response_heatmaps.png"
)


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Saved: {profiles_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
