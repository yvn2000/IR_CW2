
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

graph_dir = output_dir / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


#experimental parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

baseline_steps = 100
retention_steps = 320
measurement_steps = 120

decay = 1 - dt / tau
current_gain = dt * resistance / tau

activation_weights = [
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    1.86,
    1.87,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.124,
    3.125,
    3.5
]

spike_counts = [
    0, 1, 2, 3, 4, 5, 8, 12
]

spike_intervals = [
    1, 2, 3, 4, 5, 8, 10
]


#candidate definitions
candidates = {
    "A1": ("self_recurrent", 1, 3.25),
    "A2": ("self_recurrent", 1, 3.50),
    "A3": ("self_recurrent", 1, 4.00),

    "B1": ("two_neuron_loop", 2, 3.25),

    "C1": ("three_neuron_ring", 3, 3.25),

    "D1": ("fully_connected", 3, 1.75),
    "D2": ("fully_connected", 3, 2.50),
    "D3": ("fully_connected", 3, 3.25),
    "D4": ("fully_connected", 3, 3.50),
    "D5": ("fully_connected", 3, 4.00)
}


#construct activation pathways
def get_pathways(n):

    if n == 1:

        return {
            "single": [0]
        }

    if n == 2:

        return {
            "single": [0],
            "all": [0, 1]
        }

    return {
        "single": [0],
        "partial": [0, 1],
        "all": [0, 1, 2]
    }


#construct recurrent matrix
def build_matrix(
    architecture,
    n,
    recurrent_weight
):

    W = np.zeros((n, n))

    if architecture == "self_recurrent":

        W[0, 0] = recurrent_weight

    elif architecture in [
        "two_neuron_loop",
        "three_neuron_ring"
    ]:

        for source in range(n):

            destination = (source + 1) % n

            W[destination, source] = (
                recurrent_weight
            )

    elif architecture == "fully_connected":

        W[:] = recurrent_weight

        np.fill_diagonal(W, 0.0)

    return W


#csv utility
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


#predict first activation before recurrence begins
def predict_first_activation(
    activation_weight,
    spike_count,
    interval
):

    potential = 0.0

    for i in range(spike_count):

        potential = (
            decay ** interval * potential
            + current_gain * activation_weight
        )

        if potential >= threshold:

            return i + 1

    return 0


#simulate memory activation
def run_trial(
    candidate,
    pathway,
    activation_weight,
    spike_count,
    interval,
    return_trace=False
):

    architecture, n, recurrent_weight = (
        candidates[candidate]
    )

    targets = get_pathways(n)[pathway]

    W = build_matrix(
        architecture,
        n,
        recurrent_weight
    )

    activation_vector = np.zeros(n)

    activation_vector[targets] = (
        activation_weight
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

    stimulus_steps = (
        (spike_count - 1) * interval + 1
        if spike_count > 0
        else 1
    )

    stimulus_start = baseline_steps

    stimulus_end = (
        stimulus_start + stimulus_steps
    )

    #include final delayed input before retention
    retention_start = stimulus_end + 1

    total_steps = (
        retention_start + retention_steps
    )

    input_spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    if spike_count > 0:

        indices = (
            stimulus_start
            + np.arange(spike_count) * interval
        )

        input_spikes[indices] = 1

    spikes = np.zeros(
        (total_steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, n)
    )

    activation_currents = np.zeros(
        (total_steps, n)
    )

    recurrent_currents = np.zeros(
        (total_steps, n)
    )

    previous_spikes = np.zeros(n)

    reference_potentials = np.zeros(n)
    reference_spikes = np.zeros(n)

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    spike_mismatches = 0

    #synchronous simulation
    for t in range(total_steps):

        delayed_input = (
            input_spikes[t - 1]
            if t > 0
            else 0
        )

        activation_current = (
            activation_vector * delayed_input
        )

        recurrent_current = (
            W @ previous_spikes
        )

        total_current = (
            activation_current
            + recurrent_current
        )

        activation_currents[t] = (
            activation_current
        )

        recurrent_currents[t] = (
            recurrent_current
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                float(total_current[i]),
                dt
            )

            spikes[t, i] = int(spike)
            potentials[t, i] = potential

        #independent reference calculation
        reference_current = (
            activation_vector * delayed_input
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
                    total_current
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

        reference_spikes = (
            expected_spikes.copy()
        )

        previous_spikes = spikes[t].copy()

    #measure first memory activation
    population_counts = np.sum(
        spikes,
        axis=1
    )

    active_indices = np.flatnonzero(
        population_counts > 0
    )

    activated = int(
        len(active_indices) > 0
    )

    first_activation_index = (
        int(active_indices[0])
        if activated
        else -1
    )

    activation_latency = (
        (
            first_activation_index
            - stimulus_start
        ) * dt
        if activated
        else np.nan
    )

    incoming_spikes_to_activation = (
        int(
            np.sum(
                input_spikes[
                    :first_activation_index
                ]
            )
        )
        if activated
        else 0
    )

    initially_active_neurons = (
        int(
            population_counts[
                first_activation_index
            ]
        )
        if activated
        else 0
    )

    #measure activity after external stimulation
    retention = spikes[retention_start:]

    steady = spikes[-measurement_steps:]

    retention_counts = np.sum(
        retention,
        axis=1
    )

    steady_counts = np.sum(
        steady,
        axis=1
    )

    retention_activity = (
        retention_counts > 0
    )

    steady_activity = (
        steady_counts > 0
    )

    #retain both strict and periodic activity metrics
    continuous_persistence = int(
        np.all(steady_activity)
    )

    final_window_activity = int(
        np.any(steady_activity)
    )

    first_half_active = np.any(
        steady_activity[
            :measurement_steps // 2
        ]
    )

    second_half_active = np.any(
        steady_activity[
            measurement_steps // 2:
        ]
    )

    period_steps = np.nan

    if final_window_activity:

        for period in range(1, 31):

            if np.array_equal(
                steady[period:],
                steady[:-period]
            ):

                period_steps = period
                break

    periodic_persistence = int(
        first_half_active
        and second_half_active
        and np.isfinite(period_steps)
    )

    persistent = int(
        continuous_persistence
        or periodic_persistence
    )

    steady_rates = (
        np.sum(steady, axis=0)
        / (measurement_steps * dt)
    )

    padded_rates = np.full(3, np.nan)

    padded_rates[:n] = steady_rates

    retention_active_indices = (
        np.flatnonzero(retention_activity)
    )

    last_retention_activity = (
        (
            retention_active_indices[-1] + 1
        ) * dt
        if len(retention_active_indices)
        else np.nan
    )

    #measure silent gaps
    longest_gap = 0
    current_gap = 0

    for active in steady_activity:

        if active:

            current_gap = 0

        else:

            current_gap += 1

            longest_gap = max(
                longest_gap,
                current_gap
            )

    #verify analytical first activation
    expected_first_activation = (
        predict_first_activation(
            activation_weight,
            spike_count,
            interval
        )
    )

    expected_activation_index = (
        stimulus_start
        + (
            expected_first_activation - 1
        ) * interval
        + 1
        if expected_first_activation
        else -1
    )

    activation_count_error = abs(
        incoming_spikes_to_activation
        - expected_first_activation
    )

    activation_timing_error = abs(
        first_activation_index
        - expected_activation_index
    )

    #verify delayed synaptic currents
    expected_activation_currents = (
        np.zeros_like(
            activation_currents
        )
    )

    expected_activation_currents[1:] = (
        input_spikes[:-1, None]
        * activation_vector[None, :]
    )

    expected_recurrent_currents = (
        np.zeros_like(
            recurrent_currents
        )
    )

    expected_recurrent_currents[1:] = (
        spikes[:-1] @ W.T
    )

    activation_delay_error = np.max(
        np.abs(
            activation_currents
            - expected_activation_currents
        )
    )

    recurrent_delay_error = np.max(
        np.abs(
            recurrent_currents
            - expected_recurrent_currents
        )
    )

    result = {
        "candidate": candidate,
        "architecture": architecture,
        "neurons": n,
        "recurrent_weight": recurrent_weight,

        "pathway": pathway,
        "target_neurons": len(targets),

        "activation_weight": activation_weight,

        "total_activation_weight":
            np.sum(activation_vector),

        "input_spike_count": spike_count,
        "interval_steps": interval,
        "interval_seconds": interval * dt,

        "nominal_input_frequency":
            1 / (interval * dt),

        "stimulus_duration":
            stimulus_steps * dt,

        "baseline_spikes":
            int(
                np.sum(
                    spikes[:stimulus_start]
                )
            ),

        "activated": activated,

        "first_activation_index":
            first_activation_index,

        "activation_latency":
            activation_latency,

        "incoming_spikes_to_activation":
            incoming_spikes_to_activation,

        "initially_active_neurons":
            initially_active_neurons,

        "persistent": persistent,

        "continuous_persistence":
            continuous_persistence,

        "periodic_persistence":
            periodic_persistence,

        "final_window_activity":
            final_window_activity,

        "activated_but_not_persistent":
            int(activated and not persistent),

        "retention_spikes":
            int(np.sum(retention)),

        "retention_active_pct":
            100 * np.mean(retention_activity),

        "steady_active_pct":
            100 * np.mean(steady_activity),

        "steady_network_rate":
            np.sum(steady_rates),

        "mean_neuron_rate":
            np.mean(steady_rates),

        "m1_rate": padded_rates[0],
        "m2_rate": padded_rates[1],
        "m3_rate": padded_rates[2],

        "active_neurons":
            int(np.sum(steady_rates > 0)),

        "period_steps": period_steps,

        "longest_steady_silent_gap":
            longest_gap * dt,

        "last_retention_activity":
            last_retention_activity,

        "maximum_potential":
            np.max(potentials),

        "maximum_recurrent_current":
            np.max(recurrent_currents),

        "expected_first_activation":
            expected_first_activation,

        "activation_count_error":
            activation_count_error,

        "activation_timing_error":
            activation_timing_error,

        "input_count_error":
            abs(
                int(np.sum(input_spikes))
                - spike_count
            ),

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "activation_delay_error":
            activation_delay_error,

        "recurrent_delay_error":
            recurrent_delay_error,

        "retention_external_current":
            np.max(
                np.abs(
                    activation_currents[
                        retention_start:
                    ]
                )
            )
    }

    if return_trace:

        trace = {
            "input_spikes": input_spikes,
            "spikes": spikes,
            "potentials": potentials,

            "activation_currents":
                activation_currents,

            "recurrent_currents":
                recurrent_currents,

            "stimulus_start":
                stimulus_start,

            "retention_start":
                retention_start
        }

        return result, trace

    return result


#execute trials
results = []

pathway_count = sum(
    len(get_pathways(n))
    for _, n, _ in candidates.values()
)

planned_trials = (
    pathway_count
    * len(activation_weights)
    * len(spike_counts)
    * len(spike_intervals)
)

print("=" * 100)
print("RECURRENT MEMORY ACTIVATION")
print("=" * 100)

print("Candidates:", len(candidates))
print("Candidate-pathway combinations:", pathway_count)
print("Activation weights:", len(activation_weights))
print("Spike counts:", len(spike_counts))
print("Spike intervals:", len(spike_intervals))
print("Planned trials:", planned_trials)
print("Retention duration:", retention_steps * dt)

for candidate, (_, n, _) in candidates.items():

    for pathway in get_pathways(n):

        print(
            f"Running {candidate} | "
            f"Pathway={pathway}",
            flush=True
        )

        for weight in activation_weights:

            for count in spike_counts:

                for interval in spike_intervals:

                    results.append(
                        run_trial(
                            candidate,
                            pathway,
                            weight,
                            count,
                            interval
                        )
                    )


#group results for analysis
groups = {}

for row in results:

    key = (
        row["candidate"],
        row["pathway"],
        row["activation_weight"],
        row["interval_steps"]
    )

    groups.setdefault(key, []).append(row)


#summarize minimum activation requirements
summary = []

for key, rows in groups.items():

    candidate, pathway, weight, interval = key

    activated_rows = [
        row for row in rows
        if row["activated"]
    ]

    persistent_rows = [
        row for row in rows
        if row["persistent"]
    ]

    single_spike_row = next(
        row for row in rows
        if row["input_spike_count"] == 1
    )

    minimum_activation = finite_min([
        row["input_spike_count"]
        for row in activated_rows
    ])

    minimum_persistence = finite_min([
        row["input_spike_count"]
        for row in persistent_rows
    ])

    #check whether all tested larger counts retain memory
    nonmonotonic_persistence = 0

    if np.isfinite(minimum_persistence):

        nonmonotonic_persistence = sum(
            row["persistent"] == 0
            for row in rows
            if (
                row["input_spike_count"]
                > minimum_persistence
            )
        )

    summary.append({
        "candidate": candidate,
        "pathway": pathway,
        "activation_weight": weight,
        "interval_steps": interval,

        "input_frequency":
            1 / (interval * dt),

        "minimum_activation_spikes":
            minimum_activation,

        "minimum_persistence_spikes":
            minimum_persistence,

        "single_spike_activation":
            single_spike_row["activated"],

        "single_spike_persistence":
            single_spike_row["persistent"],

        "persistent_trials":
            len(persistent_rows),

        "activated_but_not_persistent":
            sum(
                row[
                    "activated_but_not_persistent"
                ]
                for row in rows
            ),

        "minimum_activation_latency":
            finite_min([
                row["activation_latency"]
                for row in persistent_rows
            ]),

        "minimum_persistent_network_rate":
            finite_min([
                row["steady_network_rate"]
                for row in persistent_rows
            ]),

        "maximum_persistent_network_rate":
            max(
                [
                    row["steady_network_rate"]
                    for row in persistent_rows
                ],
                default=np.nan
            ),

        "nonmonotonic_persistence":
            nonmonotonic_persistence
    })


#group candidate weight performance
performance_groups = {}

for row in summary:

    key = (
        row["candidate"],
        row["pathway"],
        row["activation_weight"]
    )

    performance_groups.setdefault(
        key, []
    ).append(row)


performance = []

for key, rows in performance_groups.items():

    candidate, pathway, weight = key

    successful = [
        row for row in rows
        if np.isfinite(
            row["minimum_persistence_spikes"]
        )
    ]

    #focus on short and moderate spike intervals
    practical_rows = [
        row for row in rows
        if row["interval_steps"] <= 3
    ]

    practical_success = [
        row for row in practical_rows
        if np.isfinite(
            row["minimum_persistence_spikes"]
        )
    ]

    single_spike_rejected = int(
        all(
            row["single_spike_persistence"] == 0
            for row in rows
        )
    )

    reliable_short_intervals = int(
        len(practical_success)
        == len(practical_rows)
    )

    worst_practical_spike_count = (
        max(
            row["minimum_persistence_spikes"]
            for row in practical_success
        )
        if reliable_short_intervals
        else np.nan
    )

    practical_monotonic = int(
        all(
            row["nonmonotonic_persistence"] == 0
            for row in practical_rows
        )
    )

    promising = int(
        single_spike_rejected
        and reliable_short_intervals
        and practical_monotonic
        and worst_practical_spike_count <= 5
    )

    performance.append({
        "candidate": candidate,
        "pathway": pathway,
        "activation_weight": weight,

        "single_spike_rejected":
            single_spike_rejected,

        "single_spike_neural_activation":
            max(
                row["single_spike_activation"]
                for row in rows
            ),

        "successful_intervals":
            len(successful),

        "successful_practical_intervals":
            len(practical_success),

        "minimum_persistence_spikes":
            finite_min([
                row["minimum_persistence_spikes"]
                for row in successful
            ]),

        "worst_practical_spike_count":
            worst_practical_spike_count,

        "mean_practical_activation_latency":
            finite_mean([
                row["minimum_activation_latency"]
                for row in practical_success
            ]),

        "practical_monotonic":
            practical_monotonic,

        "nonmonotonic_intervals":
            sum(
                row["nonmonotonic_persistence"] > 0
                for row in rows
            ),

        "promising":
            promising
    })


#save results
write_csv(
    output_dir / "memory_activation_trials.csv",
    results
)

write_csv(
    output_dir / "memory_activation_summary.csv",
    summary
)

write_csv(
    output_dir / "memory_activation_performance.csv",
    performance
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

validation_keys = [
    "baseline_spikes",
    "input_count_error",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "activation_delay_error",
    "recurrent_delay_error",
    "retention_external_current"
]

for key in validation_keys:

    maximum = max(
        row[key]
        for row in results
    )

    print(
        f"Maximum {key}: {maximum:.12g}"
    )

    assert maximum < 1e-9

zero_input_rows = [
    row for row in results
    if row["input_spike_count"] == 0
]

spontaneous_activations = sum(
    row["activated"]
    for row in zero_input_rows
)

spontaneous_persistence = sum(
    row["persistent"]
    for row in zero_input_rows
)

maximum_individual_rate = max(
    max(
        row["m1_rate"],
        row["m2_rate"]
        if np.isfinite(row["m2_rate"])
        else 0,
        row["m3_rate"]
        if np.isfinite(row["m3_rate"])
        else 0
    )
    for row in results
)

print("Zero-input controls:", len(zero_input_rows))

print(
    "Spontaneous activations:",
    spontaneous_activations
)

print(
    "Spontaneous persistence:",
    spontaneous_persistence
)

print(
    "Maximum individual firing rate:",
    maximum_individual_rate
)

assert spontaneous_activations == 0
assert spontaneous_persistence == 0

assert maximum_individual_rate <= (
    1 / dt + 1e-9
)

assert len(results) == planned_trials

assert len(summary) == (
    pathway_count
    * len(activation_weights)
    * len(spike_intervals)
)

assert len(performance) == (
    pathway_count
    * len(activation_weights)
)

#report analytical discrepancies separately
prediction_failures = [
    row for row in results
    if (
        row["activation_count_error"] > 0
        or row["activation_timing_error"] > 0
    )
]

print(
    "Analytical activation discrepancies:",
    len(prediction_failures)
)

for row in prediction_failures[:20]:

    print(
        row["candidate"],
        row["pathway"],
        row["activation_weight"],
        row["input_spike_count"],
        row["interval_steps"],
        row["expected_first_activation"],
        row["incoming_spikes_to_activation"]
    )

print("Trial rows:", len(results))
print("Summary rows:", len(summary))
print("Performance rows:", len(performance))

print(
    "All numerical validation checks passed"
)


#report architecture performance
print("\n" + "=" * 100)
print("CANDIDATE PERFORMANCE")
print("=" * 100)

for candidate, (_, n, _) in candidates.items():

    for pathway in get_pathways(n):

        rows = [
            row for row in results
            if (
                row["candidate"] == candidate
                and row["pathway"] == pathway
            )
        ]

        performance_rows = [
            row for row in performance
            if (
                row["candidate"] == candidate
                and row["pathway"] == pathway
            )
        ]

        single_spike_rows = [
            row for row in rows
            if row["input_spike_count"] == 1
        ]

        persistent_rows = [
            row for row in rows
            if row["persistent"]
        ]

        promising_rows = [
            row for row in performance_rows
            if row["promising"]
        ]

        print(
            f"{candidate} | "
            f"{pathway:7s} | "
            f"Persistent="
            f"{len(persistent_rows)}/{len(rows)} | "
            f"Single-spike persistence="
            f"{sum(r['persistent'] for r in single_spike_rows)}"
            f"/{len(single_spike_rows)} | "
            f"Activated without persistence="
            f"{sum(r['activated_but_not_persistent'] for r in rows)} | "
            f"Promising weights={len(promising_rows)}"
        )


#print promising configurations
print("\n" + "=" * 100)
print("PROMISING ACTIVATION CONFIGURATIONS")
print("=" * 100)

promising_rows = [
    row for row in performance
    if row["promising"]
]

promising_rows.sort(
    key=lambda row: (
        row["candidate"],
        row["pathway"],
        row["worst_practical_spike_count"],
        row["activation_weight"]
    )
)

for row in promising_rows:

    print(
        f"{row['candidate']} | "
        f"{row['pathway']:7s} | "
        f"W={row['activation_weight']:.3f} | "
        f"Worst required spikes="
        f"{row['worst_practical_spike_count']:.0f} | "
        f"Successful intervals="
        f"{row['successful_intervals']}/7 | "
        f"Mean latency="
        f"{row['mean_practical_activation_latency']:.3f}s"
    )


#representative comparison
print("\n" + "=" * 100)
print("REPRESENTATIVE ACTIVATION WEIGHTS")
print("=" * 100)

representative_weights = [
    1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.125
]

representative_rows = [
    row for row in performance
    if (
        row["candidate"] in [
            "A1", "B1", "C1", "D1", "D2", "D3"
        ]

        and row["activation_weight"]
        in representative_weights
    )
]

for row in representative_rows:

    print(
        f"{row['candidate']} | "
        f"{row['pathway']:7s} | "
        f"W={row['activation_weight']:.3f} | "
        f"Reject single="
        f"{row['single_spike_rejected']} | "
        f"Intervals="
        f"{row['successful_intervals']}/7 | "
        f"Worst practical count="
        f"{row['worst_practical_spike_count']} | "
        f"Promising={row['promising']}"
    )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 theoretical activation requirements
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for interval in [1, 2, 3, 5, 10]:

    required_weights = []

    for count in range(1, 13):

        summation = sum(
            decay ** (interval * i)
            for i in range(count)
        )

        required_weights.append(
            threshold
            / (current_gain * summation)
        )

    ax.plot(
        range(1, 13),
        required_weights,
        marker="o",
        label=f"Interval={interval * dt:.3f}s"
    )

ax.set_xlabel("Number of incoming spikes")
ax.set_ylabel("Minimum activation weight")
ax.set_title("Theoretical temporal summation requirements")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "01_theoretical_activation_requirements.png"
)


#graph 2 minimum persistent activation counts
graph_configurations = [
    ("A1", "single"),
    ("B1", "single"),
    ("C1", "single"),
    ("D1", "all"),
    ("D2", "partial"),
    ("D3", "single")
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 9)
)

for ax, (candidate, pathway) in zip(
    axes.flat,
    graph_configurations
):

    matrix = np.full(
        (
            len(spike_intervals),
            len(activation_weights)
        ),
        np.nan
    )

    for row in summary:

        if (
            row["candidate"] == candidate
            and row["pathway"] == pathway
        ):

            i = spike_intervals.index(
                row["interval_steps"]
            )

            j = activation_weights.index(
                row["activation_weight"]
            )

            matrix[i, j] = (
                row["minimum_persistence_spikes"]
            )

    image = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        vmin=1,
        vmax=12
    )

    ax.set_xticks(
        range(len(activation_weights)),
        activation_weights,
        rotation=90
    )

    ax.set_yticks(
        range(len(spike_intervals)),
        spike_intervals
    )

    ax.set_xlabel("Activation weight")
    ax.set_ylabel("Spike interval (steps)")
    ax.set_title(f"{candidate} — {pathway}")

    fig.colorbar(
        image,
        ax=ax,
        label="Minimum input spikes"
    )

save_graph(
    fig,
    "02_minimum_persistent_activation.png"
)


#graph 3 single-spike rejection
fig, ax = plt.subplots(
    figsize=(11, 5)
)

for candidate, pathway in graph_configurations:

    rows = sorted(
        [
            row for row in performance
            if (
                row["candidate"] == candidate
                and row["pathway"] == pathway
            )
        ],
        key=lambda row:
            row["activation_weight"]
    )

    ax.plot(
        [
            row["activation_weight"]
            for row in rows
        ],
        [
            row["single_spike_rejected"]
            for row in rows
        ],
        marker="o",
        label=f"{candidate}-{pathway}"
    )

ax.set_xlabel("Activation weight")
ax.set_ylabel("Single-spike rejection")
ax.set_yticks([0, 1], ["No", "Yes"])
ax.set_title("Rejection of isolated input spikes")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "03_single_spike_rejection.png"
)


#graph 4 pathway comparison
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for ax, candidate in zip(
    axes,
    ["D1", "D2", "D3"]
):

    for pathway in [
        "single",
        "partial",
        "all"
    ]:

        rows = sorted(
            [
                row for row in summary
                if (
                    row["candidate"] == candidate
                    and row["pathway"] == pathway
                    and row["interval_steps"] == 2
                )
            ],
            key=lambda row:
                row["activation_weight"]
        )

        ax.plot(
            [
                row["activation_weight"]
                for row in rows
            ],
            [
                row["minimum_persistence_spikes"]
                for row in rows
            ],
            marker="o",
            label=pathway
        )

    ax.set_xlabel("Activation weight")
    ax.set_ylabel("Minimum input spikes")
    ax.set_title(candidate)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Activation pathway comparison at 64 ms spike separation"
)

save_graph(
    fig,
    "04_activation_pathway_comparison.png"
)


#graph 5 practical activation requirements
fig, ax = plt.subplots(
    figsize=(11, 5)
)

for candidate, pathway in graph_configurations:

    rows = sorted(
        [
            row for row in performance
            if (
                row["candidate"] == candidate
                and row["pathway"] == pathway
                and row["single_spike_rejected"]
            )
        ],
        key=lambda row:
            row["activation_weight"]
    )

    ax.plot(
        [
            row["activation_weight"]
            for row in rows
        ],
        [
            row["worst_practical_spike_count"]
            for row in rows
        ],
        marker="o",
        label=f"{candidate}-{pathway}"
    )

ax.set_xlabel("Activation weight")
ax.set_ylabel("Worst required input spike count")
ax.set_title("Activation requirements across 32–96 ms intervals")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_practical_activation_requirements.png"
)


#graph 6 representative neural traces
trace_configurations = [
    ("A1", "single", 2.25, 1, 2),
    ("A1", "single", 2.25, 3, 2),
    ("D1", "single", 2.25, 5, 2),
    ("D1", "all", 2.25, 3, 2)
]

fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 12)
)

for ax, configuration in zip(
    axes,
    trace_configurations
):

    result, trace = run_trial(
        *configuration,
        return_trace=True
    )

    time = (
        np.arange(
            len(trace["input_spikes"])
        )
        - trace["stimulus_start"]
    ) * dt

    mask = (
        (time >= -0.16)
        & (time <= 1.6)
    )

    n = result["neurons"]

    for i in range(n):

        ax.plot(
            time[mask],
            trace["potentials"][mask, i],
            label=f"M{i + 1}"
        )

    input_times = time[
        (trace["input_spikes"] == 1)
        & mask
    ]

    ax.scatter(
        input_times,
        np.full(len(input_times), -0.1),
        marker="|",
        label="Incoming spikes"
    )

    ax.axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    ax.axvline(
        (
            trace["retention_start"]
            - trace["stimulus_start"]
        ) * dt,
        linestyle=":",
        label="Retention begins"
    )

    ax.set_title(
        f"{configuration[0]} | "
        f"{configuration[1]} | "
        f"W={configuration[2]} | "
        f"Spikes={configuration[3]} | "
        f"Persistent={result['persistent']}"
    )

    ax.set_ylabel("Membrane potential")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel(
    "Time relative to first input (s)"
)

save_graph(
    fig,
    "06_memory_activation_traces.png"
)


#graph 7 persistent network firing rates
fig, ax = plt.subplots(
    figsize=(11, 5)
)

for candidate, pathway in graph_configurations:

    rows = sorted(
        [
            row for row in summary
            if (
                row["candidate"] == candidate
                and row["pathway"] == pathway
                and row["interval_steps"] == 2
            )
        ],
        key=lambda row:
            row["activation_weight"]
    )

    ax.plot(
        [
            row["activation_weight"]
            for row in rows
        ],
        [
            row["maximum_persistent_network_rate"]
            for row in rows
        ],
        marker="o",
        label=f"{candidate}-{pathway}"
    )

ax.set_xlabel("Activation weight")
ax.set_ylabel("Maximum persistent network rate (Hz)")
ax.set_title("Retained neural activity after activation")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "07_persistent_network_activity.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("Promising configurations:", len(promising_rows))
print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
