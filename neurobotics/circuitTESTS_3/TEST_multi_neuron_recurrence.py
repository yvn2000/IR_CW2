
import csv
import sys
from pathlib import Path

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

baseline_steps = 100
activation_steps = 1
retention_steps = 1000
measurement_steps = 300

total_steps = (
    baseline_steps
    + activation_steps
    + retention_steps
)

activation_index = baseline_steps
retention_start = activation_index + 1

critical_single = (
    threshold * tau / (dt * resistance)
)

critical_double = critical_single / 2

recurrent_weights = [
    0.0,
    0.5,
    1.0,
    1.25,
    1.5,
    1.55,
    1.562499,
    1.5625,
    1.562501,
    1.575,
    1.65,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.1,
    3.124999,
    3.125,
    3.125001,
    3.15,
    3.25,
    3.5,
    4.0,
    8.0
]

activation_conditions = [
    "no_activation",
    "subthreshold",
    "single_neuron",
    "all_neurons"
]


#architecture definitions
#connections are defined as source and destination
architectures = {
    "A_self_recurrent": {
        "neurons": 1,
        "connections": [
            (0, 0)
        ]
    },

    "B_two_neuron_loop": {
        "neurons": 2,
        "connections": [
            (0, 1),
            (1, 0)
        ]
    },

    "C_three_neuron_ring": {
        "neurons": 3,
        "connections": [
            (0, 1),
            (1, 2),
            (2, 0)
        ]
    },

    "D_fully_connected": {
        "neurons": 3,
        "connections": [
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 2),
            (2, 0),
            (2, 1)
        ]
    }
}

architecture_names = list(architectures)


#csv utilities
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


def finite_mean(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    return (
        float(np.mean(values))
        if len(values)
        else np.nan
    )


def finite_min(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    return (
        float(np.min(values))
        if len(values)
        else np.nan
    )


#construct recurrent weight matrix
def build_weight_matrix(
    architecture_name,
    weight
):

    architecture = architectures[
        architecture_name
    ]

    n = architecture["neurons"]

    W = np.zeros((n, n))

    for source, destination in architecture[
        "connections"
    ]:

        W[destination, source] = weight

    return W


#construct external activation current
def build_external_current(
    n,
    condition
):

    external = np.zeros(
        (total_steps, n)
    )

    if condition == "subthreshold":

        external[activation_index, 0] = 2.5

    elif condition == "single_neuron":

        external[activation_index, 0] = 3.25

    elif condition == "all_neurons":

        external[activation_index, :] = 3.25

    return external


#predict analytically understood cases
def theoretical_prediction(
    architecture_name,
    weight,
    condition
):

    n = architectures[
        architecture_name
    ]["neurons"]

    if condition in [
        "no_activation",
        "subthreshold"
    ]:

        return 0, 0.0

    if architecture_name != "D_fully_connected":

        persistent = int(
            weight >= critical_single
        )

        if not persistent:

            return 0, 0.0

        if condition == "single_neuron":

            return 1, 1.0 / dt

        return 1, n / dt

    if condition == "all_neurons":

        persistent = int(
            weight >= critical_double
        )

        return (
            persistent,
            n / dt if persistent else 0.0
        )

    if weight < critical_single:

        return 0, 0.0

    return 1, n / dt


#simulate recurrent network
def run_trial(
    architecture_name,
    weight,
    condition,
    return_trace=False
):

    architecture = architectures[
        architecture_name
    ]

    n = architecture["neurons"]

    W = build_weight_matrix(
        architecture_name,
        weight
    )

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(n)
    ]

    external_current = build_external_current(
        n,
        condition
    )

    recurrent_current = np.zeros(
        (total_steps, n)
    )

    total_current = np.zeros(
        (total_steps, n)
    )

    spikes = np.zeros(
        (total_steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, n)
    )

    post_reset_potentials = np.zeros(
        (total_steps, n)
    )

    previous_spikes = np.zeros(n)

    reference_potentials = np.zeros(n)
    reference_spikes = np.zeros(n)

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    spike_mismatches = 0

    #synchronous recurrent simulation
    for t in range(total_steps):

        recurrent_current[t] = (
            W @ previous_spikes
        )

        total_current[t] = (
            external_current[t]
            + recurrent_current[t]
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                float(total_current[t, i]),
                dt
            )

            spikes[t, i] = int(spike)
            potentials[t, i] = potential

            post_reset_potentials[t, i] = (
                reset_potential
                if spike
                else potential
            )

        #independent vectorized reference calculation
        reference_current = (
            external_current[t]
            + W @ reference_spikes
        )

        reference_pre_reset = (
            reference_potentials
            + dt / tau
            * (
                -reference_potentials
                + resistance * reference_current
            )
        )

        expected_spikes = (
            reference_pre_reset >= threshold
        ).astype(np.int8)

        maximum_current_error = max(
            maximum_current_error,
            np.max(
                np.abs(
                    total_current[t]
                    - reference_current
                )
            )
        )

        maximum_potential_error = max(
            maximum_potential_error,
            np.max(
                np.abs(
                    potentials[t]
                    - reference_pre_reset
                )
            )
        )

        spike_mismatches += int(
            np.sum(
                spikes[t] != expected_spikes
            )
        )

        reference_potentials = np.where(
            expected_spikes == 1,
            reset_potential,
            reference_pre_reset
        )

        reference_spikes = expected_spikes.copy()

        #commit all neuron outputs simultaneously
        previous_spikes = spikes[t].copy()

    #separate experimental stages
    baseline = spikes[:activation_index]

    activation = spikes[activation_index]

    retention = spikes[retention_start:]

    steady = spikes[-measurement_steps:]

    retention_network_counts = np.sum(
        retention,
        axis=1
    )

    steady_network_counts = np.sum(
        steady,
        axis=1
    )

    retention_activity = (
        retention_network_counts > 0
    )

    steady_activity = (
        steady_network_counts > 0
    )

    retention_count = int(
        np.sum(retention)
    )

    steady_count = int(
        np.sum(steady)
    )

    retention_rates = (
        np.sum(retention, axis=0)
        / (retention_steps * dt)
    )

    steady_rates = (
        np.sum(steady, axis=0)
        / (measurement_steps * dt)
    )

    network_rate = float(
        np.sum(steady_rates)
    )

    #measure continuous network activity
    consecutive_active_steps = 0

    for active in retention_activity:

        if active:

            consecutive_active_steps += 1

        else:

            break

    persistent = int(
        np.all(steady_activity)
    )

    continuous_retention = int(
        np.all(retention_activity)
    )

    active_indices = np.flatnonzero(
        retention_activity
    )

    last_activity_time = (
        (active_indices[-1] + 1) * dt
        if len(active_indices)
        else np.nan
    )

    #measure silent intervals
    longest_silent_gap = 0
    current_silent_gap = 0

    for active in steady_activity:

        if active:

            current_silent_gap = 0

        else:

            current_silent_gap += 1

            longest_silent_gap = max(
                longest_silent_gap,
                current_silent_gap
            )

    #measure population synchrony
    active_steps = int(
        np.sum(steady_activity)
    )

    simultaneous_steps = int(
        np.sum(
            steady_network_counts >= 2
        )
    )

    fully_synchronous_steps = int(
        np.sum(
            steady_network_counts == n
        )
    )

    simultaneous_activity_pct = (
        100 * simultaneous_steps / active_steps
        if active_steps
        else np.nan
    )

    fully_synchronous_pct = (
        100 * fully_synchronous_steps / active_steps
        if active_steps and n > 1
        else np.nan
    )

    #detect exact repeating spike pattern
    period_steps = np.nan

    if persistent:

        for period in range(1, 51):

            if np.array_equal(
                steady[period:],
                steady[:-period]
            ):

                period_steps = period
                break

    #verify recurrent propagation
    expected_recurrent_current = np.zeros_like(
        recurrent_current
    )

    expected_recurrent_current[1:] = (
        spikes[:-1] @ W.T
    )

    delay_error = np.max(
        np.abs(
            recurrent_current
            - expected_recurrent_current
        )
    )

    #verify matrix topology
    expected_mask = np.zeros(
        (n, n),
        dtype=bool
    )

    for source, destination in architecture[
        "connections"
    ]:

        expected_mask[destination, source] = True

    topology_error = int(
        np.sum(
            np.abs(W[~expected_mask]) > 1e-12
        )
    )

    weight_error = (
        np.max(
            np.abs(
                W[expected_mask] - weight
            )
        )
        if np.any(expected_mask)
        else 0.0
    )

    expected_activation_count = (
        0
        if condition in [
            "no_activation",
            "subthreshold"
        ]
        else (
            1
            if condition == "single_neuron"
            else n
        )
    )

    expected_persistence, expected_rate = (
        theoretical_prediction(
            architecture_name,
            weight,
            condition
        )
    )

    expected_current_bound = (
        np.sum(W, axis=1)
    )

    current_bound_violations = int(
        np.sum(
            recurrent_current
            > expected_current_bound + 1e-10
        )
        + np.sum(
            recurrent_current < -1e-10
        )
    )

    #pad unused neuron columns with nan
    padded_retention_rates = np.full(
        3,
        np.nan
    )

    padded_steady_rates = np.full(
        3,
        np.nan
    )

    padded_retention_rates[:n] = (
        retention_rates
    )

    padded_steady_rates[:n] = (
        steady_rates
    )

    result = {
        "architecture":
            architecture_name,

        "neurons":
            n,

        "connections":
            len(architecture["connections"]),

        "recurrent_weight":
            weight,

        "total_weight":
            np.sum(W),

        "maximum_incoming_weight":
            np.max(np.sum(W, axis=1)),

        "condition":
            condition,

        "baseline_spikes":
            int(np.sum(baseline)),

        "activation_spikes":
            int(np.sum(activation)),

        "retention_spikes":
            retention_count,

        "steady_spikes":
            steady_count,

        "retention_network_rate":
            retention_count
            / (retention_steps * dt),

        "steady_network_rate":
            network_rate,

        "mean_neuron_rate":
            np.mean(steady_rates),

        "minimum_neuron_rate":
            np.min(steady_rates),

        "maximum_neuron_rate":
            np.max(steady_rates),

        "m1_retention_rate":
            padded_retention_rates[0],

        "m2_retention_rate":
            padded_retention_rates[1],

        "m3_retention_rate":
            padded_retention_rates[2],

        "m1_steady_rate":
            padded_steady_rates[0],

        "m2_steady_rate":
            padded_steady_rates[1],

        "m3_steady_rate":
            padded_steady_rates[2],

        "active_neurons":
            int(np.sum(steady_rates > 0)),

        "persistent":
            persistent,

        "continuous_retention":
            continuous_retention,

        "retention_active_pct":
            100 * np.mean(retention_activity),

        "steady_active_pct":
            100 * np.mean(steady_activity),

        "consecutive_active_duration":
            consecutive_active_steps * dt,

        "last_activity_time":
            last_activity_time,

        "longest_steady_silent_gap":
            longest_silent_gap * dt,

        "simultaneous_activity_pct":
            simultaneous_activity_pct,

        "fully_synchronous_pct":
            fully_synchronous_pct,

        "mean_spikes_per_active_step":
            steady_count / active_steps
            if active_steps
            else np.nan,

        "maximum_spikes_per_step":
            np.max(steady_network_counts),

        "period_steps":
            period_steps,

        "period_seconds":
            period_steps * dt,

        "maximum_potential":
            np.max(potentials),

        "maximum_recurrent_current":
            np.max(recurrent_current),

        "maximum_final_potential":
            np.max(post_reset_potentials[-1]),

        "expected_activation":
            expected_activation_count,

        "expected_persistence":
            expected_persistence,

        "expected_network_rate":
            expected_rate,

        "activation_error":
            abs(
                np.sum(activation)
                - expected_activation_count
            ),

        "persistence_error":
            abs(
                persistent
                - expected_persistence
            ),

        "network_rate_error":
            abs(
                network_rate
                - expected_rate
            ),

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "delay_error":
            delay_error,

        "topology_error":
            topology_error,

        "weight_error":
            weight_error,

        "current_bound_violations":
            current_bound_violations
    }

    if return_trace:

        trace = {
            "external_current":
                external_current,

            "recurrent_current":
                recurrent_current,

            "potentials":
                potentials,

            "post_reset_potentials":
                post_reset_potentials,

            "spikes":
                spikes
        }

        return result, trace

    return result


#execute all trials
results = []

print("=" * 100)
print("MULTI-NEURON RECURRENT MEMORY")
print("=" * 100)

print("Timestep:", dt)
print("Architectures:", len(architectures))
print("Recurrent weights:", len(recurrent_weights))
print("Activation conditions:", len(activation_conditions))
print("Retention duration:", retention_steps * dt)
print("Single-input critical weight:", critical_single)
print("Double-input critical weight:", critical_double)

print(
    "Planned trials:",
    len(architectures)
    * len(recurrent_weights)
    * len(activation_conditions)
)

for architecture_name in architectures:

    print("Running:", architecture_name)

    for condition in activation_conditions:

        for weight in recurrent_weights:

            results.append(
                run_trial(
                    architecture_name,
                    weight,
                    condition
                )
            )


#summarize architecture performance
summary = []

for architecture_name in architectures:

    for condition in activation_conditions:

        rows = [
            row for row in results
            if (
                row["architecture"]
                == architecture_name

                and row["condition"]
                == condition
            )
        ]

        persistent_rows = [
            row for row in rows
            if row["persistent"]
        ]

        summary.append({
            "architecture":
                architecture_name,

            "condition":
                condition,

            "trials":
                len(rows),

            "activated_trials":
                sum(
                    row["activation_spikes"] > 0
                    for row in rows
                ),

            "persistent_trials":
                len(persistent_rows),

            "continuous_retention_trials":
                sum(
                    row["continuous_retention"]
                    for row in rows
                ),

            "minimum_persistent_weight":
                finite_min([
                    row["recurrent_weight"]
                    for row in persistent_rows
                ]),

            "maximum_network_rate":
                max(
                    row["steady_network_rate"]
                    for row in rows
                ),

            "mean_persistent_neuron_rate":
                finite_mean([
                    row["mean_neuron_rate"]
                    for row in persistent_rows
                ]),

            "mean_persistent_network_rate":
                finite_mean([
                    row["steady_network_rate"]
                    for row in persistent_rows
                ]),

            "mean_simultaneous_activity_pct":
                finite_mean([
                    row["simultaneous_activity_pct"]
                    for row in persistent_rows
                ]),

            "maximum_retention_duration":
                max(
                    row["consecutive_active_duration"]
                    for row in rows
                )
        })


#compare representative recurrent weights
comparison_weights = [
    1.5625,
    1.75,
    2.5,
    3.125,
    3.25,
    3.5,
    4.0
]

comparison = [
    row for row in results
    if (
        row["condition"] in [
            "single_neuron",
            "all_neurons"
        ]

        and row["recurrent_weight"]
        in comparison_weights
    )
]


#save numerical results
write_csv(
    output_dir / "multi_neuron_recurrence_trials.csv",
    results
)

write_csv(
    output_dir / "multi_neuron_recurrence_summary.csv",
    summary
)

write_csv(
    output_dir / "multi_neuron_recurrence_comparison.csv",
    comparison
)


#validate numerical simulation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

validation_keys = [
    "activation_error",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "delay_error",
    "topology_error",
    "weight_error",
    "current_bound_violations",
    "baseline_spikes"
]

validation = {}

for key in validation_keys:

    maximum = max(
        row[key]
        for row in results
    )

    validation[key] = maximum

    print(
        f"Maximum {key}: {maximum:.12g}"
    )

spontaneous_spikes = sum(
    row["retention_spikes"]
    for row in results
    if row["condition"] == "no_activation"
)

subthreshold_spikes = sum(
    row["retention_spikes"]
    for row in results
    if row["condition"] == "subthreshold"
)

maximum_neuron_rate = max(
    row["maximum_neuron_rate"]
    for row in results
)

print("Spontaneous retention spikes:", spontaneous_spikes)
print("Subthreshold retention spikes:", subthreshold_spikes)
print("Maximum individual firing rate:", maximum_neuron_rate)

print("Trial rows:", len(results))
print("Summary rows:", len(summary))
print("Comparison rows:", len(comparison))

assert len(results) == 416
assert len(summary) == 16
assert len(comparison) == 56

assert spontaneous_spikes == 0
assert subthreshold_spikes == 0

assert maximum_neuron_rate <= (
    1.0 / dt + 1e-9
)

for key in validation_keys:

    assert validation[key] < 1e-9


#compare self-recurrent results with previous experiment
previous_path = (
    output_dir / "self_recurrent_excitation_trials.csv"
)

reference_matches = 0
reference_missing = 0
maximum_reference_error = 0.0

if previous_path.exists():

    with open(previous_path, newline="") as file:

        previous_rows = list(
            csv.DictReader(file)
        )

    previous_lookup = {
        (
            row["condition"],
            float(row["recurrent_weight"])
        ): row
        for row in previous_rows
    }

    condition_mapping = {
        "no_activation": "no_activation",
        "subthreshold": "subthreshold",
        "single_neuron": "single_spike",
        "all_neurons": "single_spike"
    }

    for row in results:

        if row["architecture"] != "A_self_recurrent":

            continue

        key = (
            condition_mapping[row["condition"]],
            row["recurrent_weight"]
        )

        if key not in previous_lookup:

            reference_missing += 1
            continue

        reference = previous_lookup[key]

        error = max(
            abs(
                row["retention_spikes"]
                - float(reference["retention_spikes"])
            ),

            abs(
                row["persistent"]
                - float(reference["persistent"])
            ),

            abs(
                row["retention_network_rate"]
                - float(reference["retention_rate"])
            )
        )

        maximum_reference_error = max(
            maximum_reference_error,
            error
        )

        reference_matches += 1

    print(
        "Previous experiment comparisons:",
        reference_matches
    )

    print(
        "New weights without previous reference:",
        reference_missing
    )

    print(
        "Maximum previous experiment error:",
        maximum_reference_error
    )

    assert maximum_reference_error < 1e-9

else:

    print(
        "Previous experiment csv not found, "
        "reference comparison skipped"
    )


#report theoretical discrepancies without discarding results
prediction_failures = [
    row for row in results
    if (
        row["persistence_error"] > 0

        or row["network_rate_error"] > 1e-9
    )
]

print(
    "Theoretical prediction discrepancies:",
    len(prediction_failures)
)

for row in prediction_failures:

    print(
        f"{row['architecture']} | "
        f"{row['condition']} | "
        f"W={row['recurrent_weight']:.6f} | "
        f"Expected persistent={row['expected_persistence']} | "
        f"Actual persistent={row['persistent']} | "
        f"Expected rate={row['expected_network_rate']:.6f} | "
        f"Actual rate={row['steady_network_rate']:.6f}"
    )

print("All numerical validation checks passed")


#print architecture summary
print("\n" + "=" * 100)
print("ARCHITECTURE SUMMARY")
print("=" * 100)

for row in summary:

    print(
        f"{row['architecture']:23s} | "
        f"{row['condition']:16s} | "
        f"Persistent={row['persistent_trials']:2d}/{row['trials']} | "
        f"Continuous={row['continuous_retention_trials']:2d} | "
        f"Critical W={row['minimum_persistent_weight']:.6f} | "
        f"Network rate={row['mean_persistent_network_rate']:.3f}Hz | "
        f"Neuron rate={row['mean_persistent_neuron_rate']:.3f}Hz | "
        f"Synchrony={row['mean_simultaneous_activity_pct']:.2f}%"
    )


#print representative comparisons
print("\n" + "=" * 100)
print("REPRESENTATIVE WEIGHT COMPARISON")
print("=" * 100)

for row in comparison:

    print(
        f"{row['architecture']:23s} | "
        f"{row['condition']:16s} | "
        f"W={row['recurrent_weight']:.4f} | "
        f"Persistent={row['persistent']} | "
        f"Network={row['steady_network_rate']:.3f}Hz | "
        f"M1={row['m1_steady_rate']:.3f} | "
        f"M2={row['m2_steady_rate']:.3f} | "
        f"M3={row['m3_steady_rate']:.3f} | "
        f"Period={row['period_steps']} | "
        f"Simultaneous={row['simultaneous_activity_pct']:.2f}%"
    )


#graph utilities
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def select_rows(
    architecture_name,
    condition
):

    return sorted(
        [
            row for row in results
            if (
                row["architecture"]
                == architecture_name

                and row["condition"]
                == condition
            )
        ],
        key=lambda row:
            row["recurrent_weight"]
    )


#graph 1 single-neuron activation
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in architectures:

    rows = select_rows(
        name,
        "single_neuron"
    )

    ax.plot(
        [
            row["recurrent_weight"]
            for row in rows
        ],
        [
            row["steady_network_rate"]
            for row in rows
        ],
        marker="o",
        label=name
    )

ax.axvline(
    critical_single,
    linestyle="--",
    label="Single-input critical weight"
)

ax.set_xlabel("Recurrent connection weight")
ax.set_ylabel("Total network firing rate (Hz)")
ax.set_title("Persistent activity after single-neuron activation")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "01_single_neuron_activation.png"
)


#graph 2 all-neuron activation
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for name in architectures:

    rows = select_rows(
        name,
        "all_neurons"
    )

    ax.plot(
        [
            row["recurrent_weight"]
            for row in rows
        ],
        [
            row["steady_network_rate"]
            for row in rows
        ],
        marker="o",
        label=name
    )

ax.axvline(
    critical_double,
    linestyle=":",
    label="Double-input critical weight"
)

ax.axvline(
    critical_single,
    linestyle="--",
    label="Single-input critical weight"
)

ax.set_xlabel("Recurrent connection weight")
ax.set_ylabel("Total network firing rate (Hz)")
ax.set_title("Persistent activity after all-neuron activation")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "02_all_neuron_activation.png"
)


#graph 3 critical recurrent weights
fig, ax = plt.subplots(
    figsize=(10, 5)
)

x = np.arange(len(architectures))

for i, condition in enumerate([
    "single_neuron",
    "all_neurons"
]):

    values = [
        next(
            row["minimum_persistent_weight"]
            for row in summary
            if (
                row["architecture"] == name
                and row["condition"] == condition
            )
        )
        for name in architecture_names
    ]

    ax.bar(
        x + (i - 0.5) * 0.35,
        values,
        width=0.35,
        label=condition
    )

ax.set_xticks(
    x,
    ["A", "B", "C", "D"]
)

ax.set_ylabel("Minimum persistent weight")
ax.set_xlabel("Architecture")
ax.set_title("Activation-dependent critical recurrent weights")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "03_critical_recurrent_weights.png"
)


#graph 4 individual and network firing rates
fig, ax = plt.subplots(
    figsize=(10, 5)
)

reference_rows = [
    next(
        row for row in results
        if (
            row["architecture"] == name

            and row["condition"] == "single_neuron"

            and row["recurrent_weight"] == 3.25
        )
    )
    for name in architecture_names
]

ax.bar(
    x - 0.18,
    [
        row["mean_neuron_rate"]
        for row in reference_rows
    ],
    width=0.36,
    label="Mean individual neuron rate"
)

ax.bar(
    x + 0.18,
    [
        row["steady_network_rate"]
        for row in reference_rows
    ],
    width=0.36,
    label="Total network rate"
)

ax.set_xticks(
    x,
    ["A", "B", "C", "D"]
)

ax.set_xlabel("Architecture")
ax.set_ylabel("Firing rate (Hz)")
ax.set_title("Neural activity comparison at recurrent weight 3.25")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "04_neural_activity_comparison.png"
)


#graph 5 spike raster comparison
fig, axes = plt.subplots(
    4,
    1,
    figsize=(12, 10),
    sharex=True
)

time = (
    np.arange(total_steps)
    - activation_index
) * dt

display_mask = (
    (time >= -0.16)
    & (time <= 1.28)
)

for ax, name in zip(
    axes,
    architecture_names
):

    _, trace = run_trial(
        name,
        3.25,
        "single_neuron",
        return_trace=True
    )

    n = architectures[name]["neurons"]

    for i in range(n):

        spike_times = time[
            (trace["spikes"][:, i] == 1)
            & display_mask
        ]

        ax.eventplot(
            spike_times,
            lineoffsets=i,
            linelengths=0.7
        )

    ax.axvspan(
        0,
        dt,
        alpha=0.15
    )

    ax.set_yticks(
        np.arange(n),
        [
            f"M{i + 1}"
            for i in range(n)
        ]
    )

    ax.set_ylim(
        -0.6,
        n - 0.4
    )

    ax.set_title(name)
    ax.grid(axis="x", alpha=0.3)

axes[-1].set_xlabel(
    "Time relative to activation (s)"
)

save_graph(
    fig,
    "05_recurrent_spike_rasters.png"
)


#graph 6 fully connected activation comparison
fig, axes = plt.subplots(
    2,
    1,
    figsize=(12, 8),
    sharex=True
)

for ax, condition in zip(
    axes,
    [
        "single_neuron",
        "all_neurons"
    ]
):

    _, trace = run_trial(
        "D_fully_connected",
        1.75,
        condition,
        return_trace=True
    )

    for i in range(3):

        ax.plot(
            time[display_mask],
            trace["potentials"][display_mask, i],
            label=f"M{i + 1}"
        )

    ax.axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    ax.axvspan(
        0,
        dt,
        alpha=0.15
    )

    ax.set_title(condition)
    ax.set_ylabel("Pre-reset potential")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel(
    "Time relative to activation (s)"
)

fig.suptitle(
    "Fully connected network at recurrent weight 1.75"
)

save_graph(
    fig,
    "06_fully_connected_activation.png"
)


#graph 7 synchrony comparison
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for i, condition in enumerate([
    "single_neuron",
    "all_neurons"
]):

    rows = [
        next(
            row for row in results
            if (
                row["architecture"] == name

                and row["condition"] == condition

                and row["recurrent_weight"] == 3.25
            )
        )
        for name in architecture_names
    ]

    ax.bar(
        x + (i - 0.5) * 0.35,
        [
            row["simultaneous_activity_pct"]
            for row in rows
        ],
        width=0.35,
        label=condition
    )

ax.set_xticks(
    x,
    ["A", "B", "C", "D"]
)

ax.set_ylim(0, 105)
ax.set_xlabel("Architecture")
ax.set_ylabel("Simultaneous firing among active steps (%)")
ax.set_title("Population synchrony at recurrent weight 3.25")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "07_population_synchrony.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
