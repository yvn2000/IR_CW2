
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

noise_steps = 1000
noise_repetitions = 100

maximum_frequency = 1 / dt

rng = np.random.default_rng(42)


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


#configurations
configurations = [
    ("A1", "single", 2.25),
    ("A1", "single", 2.50),
    ("A1", "single", 2.75),
    ("A1", "single", 3.00),
    ("A1", "single", 3.124),

    ("A2", "single", 2.50),
    ("A3", "single", 2.50),

    ("B1", "single", 2.50),
    ("C1", "single", 2.50),

    ("D1", "all", 2.25),
    ("D1", "all", 2.50),
    ("D1", "all", 2.75),
    ("D1", "all", 3.00),
    ("D1", "all", 3.124),

    ("D2", "single", 3.125),
    ("D2", "single", 3.50),
    ("D2", "all", 2.50),

    ("D3", "single", 2.25),
    ("D3", "single", 2.50),
    ("D3", "single", 2.75),
    ("D3", "single", 3.00),
    ("D3", "single", 3.124),

    ("D3", "all", 2.50),

    ("D4", "single", 2.50),
    ("D5", "single", 2.50)
]


#controlled disturbance parameters
spike_counts = [0, 1, 2, 3, 4, 5]

interval_steps = [
    1, 2, 3, 4, 5, 6,
    8, 10, 15, 20, 30, 50
]


#random noise parameters
noise_rates = [
    0.0,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0
]


#reference stimulus parameters
reference_intervals = [
    1, 2, 3, 4, 5, 6, 8, 10
]

reference_durations = [
    5, 10, 20, 24
]


#generate shared random sequences
random_values = rng.random(
    (noise_repetitions, noise_steps)
)

noise_sequences = {
    rate: (
        random_values < rate * dt
    ).astype(np.int8)

    for rate in noise_rates
}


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


#configuration identifier
def configuration_id(configuration):

    candidate, pathway, weight = configuration

    return f"{candidate}_{pathway}_{weight:.3f}"


#construct recurrent matrix
def build_matrix(architecture, n, weight):

    W = np.zeros((n, n))

    if architecture == "self_recurrent":

        W[0, 0] = weight

    elif architecture in [
        "two_neuron_loop",
        "three_neuron_ring"
    ]:

        for source in range(n):

            destination = (source + 1) % n

            W[destination, source] = weight

    elif architecture == "fully_connected":

        W[:] = weight

        np.fill_diagonal(W, 0.0)

    return W


#construct regular spike sequence
def regular_sequence(count, interval):

    if count == 0:

        return np.zeros(1, dtype=np.int8)

    indices = np.arange(count) * interval

    sequence = np.zeros(
        indices[-1] + 1,
        dtype=np.int8
    )

    sequence[indices] = 1

    return sequence


#calculate longest silent gap
def longest_silent_gap(activity):

    longest = 0
    current = 0

    for active in activity:

        if active:

            current = 0

        else:

            current += 1
            longest = max(longest, current)

    return longest * dt


#simulate one trial
def run_trial(configuration, sequence):

    candidate, pathway, activation_weight = (
        configuration
    )

    architecture, n, recurrent_weight = (
        candidates[candidate]
    )

    W = build_matrix(
        architecture,
        n,
        recurrent_weight
    )

    activation_vector = np.zeros(n)

    if pathway == "single":

        activation_vector[0] = activation_weight

    elif pathway == "all":

        activation_vector[:] = activation_weight

    else:

        raise ValueError(pathway)

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(n)
    ]

    stimulus_start = baseline_steps

    stimulus_end = (
        stimulus_start + len(sequence)
    )

    retention_start = stimulus_end + 1

    total_steps = (
        retention_start + retention_steps
    )

    input_spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    input_spikes[
        stimulus_start:stimulus_end
    ] = sequence

    spikes = np.zeros(
        (total_steps, n),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, n)
    )

    previous_spikes = np.zeros(n)

    reference_spikes = np.zeros(n)
    reference_potentials = np.zeros(n)

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    maximum_retention_external = 0.0

    spike_mismatches = 0

    seen_states = {}

    exact_active_cycle = 0
    exact_cycle_period = np.nan
    exact_cycle_start = np.nan

    cycle_found = False

    for t in range(total_steps):

        delayed_input = (
            input_spikes[t - 1]
            if t > 0
            else 0
        )

        activation_current = (
            activation_vector * delayed_input
        )

        total_current = (
            activation_current
            + W @ previous_spikes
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
            float(
                np.max(
                    np.abs(
                        total_current
                        - reference_current
                    )
                )
            )
        )

        maximum_potential_error = max(
            maximum_potential_error,
            float(
                np.max(
                    np.abs(
                        potentials[t]
                        - reference_pre_reset
                    )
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
        previous_spikes = spikes[t].copy()

        if t >= retention_start:

            maximum_retention_external = max(
                maximum_retention_external,
                float(
                    np.max(
                        np.abs(activation_current)
                    )
                )
            )

            #detect exact recurrent state repetition
            if not cycle_found:

                post_reset = np.where(
                    spikes[t] == 1,
                    reset_potential,
                    potentials[t]
                )

                state = (
                    tuple(post_reset),
                    tuple(spikes[t])
                )

                if state in seen_states:

                    previous_t = seen_states[state]

                    exact_cycle_period = (
                        t - previous_t
                    )

                    exact_cycle_start = (
                        previous_t - retention_start
                    ) * dt

                    exact_active_cycle = int(
                        np.any(
                            spikes[
                                previous_t + 1:t + 1
                            ]
                        )
                    )

                    cycle_found = True

                else:

                    seen_states[state] = t

    #measure activation
    population_activity = (
        np.sum(spikes, axis=1) > 0
    )

    active_indices = np.flatnonzero(
        population_activity
    )

    activated = int(len(active_indices) > 0)

    first_activation = (
        int(active_indices[0])
        if activated
        else -1
    )

    activation_latency = (
        (first_activation - stimulus_start) * dt
        if activated
        else np.nan
    )

    input_indices = np.flatnonzero(sequence)

    first_input_latency = (
        (
            first_activation
            - stimulus_start
            - input_indices[0]
        ) * dt

        if activated and len(input_indices)
        else np.nan
    )

    spikes_to_activation = (
        int(
            np.sum(
                input_spikes[:first_activation]
            )
        )

        if activated
        else 0
    )

    #measure retention
    retention_spikes = spikes[retention_start:]

    retention_activity = (
        np.sum(retention_spikes, axis=1) > 0
    )

    final_spikes = retention_spikes[
        -measurement_steps:
    ]

    final_activity = (
        np.sum(final_spikes, axis=1) > 0
    )

    final_rates = (
        np.sum(final_spikes, axis=0)
        / (measurement_steps * dt)
    )

    final_period = np.nan

    if np.any(final_activity):

        for period in range(1, 31):

            if np.array_equal(
                final_spikes[period:],
                final_spikes[:-period]
            ):

                final_period = period
                break

    persistent = int(
        np.all(final_activity)
        or (
            np.any(final_activity)
            and np.isfinite(final_period)
        )
    )

    padded_rates = np.full(3, np.nan)
    padded_rates[:n] = final_rates

    #measure activation before recurrent feedback
    analytical_first_activation = -1
    analytical_potential = 0.0

    for t in range(stimulus_start, total_steps):

        delayed_input = input_spikes[t - 1]

        analytical_potential = (
            analytical_potential
            + dt / tau
            * (
                -analytical_potential
                + resistance
                * activation_weight
                * delayed_input
            )
        )

        if analytical_potential >= threshold:

            analytical_first_activation = t
            break

    activation_timing_error = abs(
        first_activation
        - analytical_first_activation
    )

    return {
        "configuration":
            configuration_id(configuration),

        "candidate": candidate,
        "architecture": architecture,
        "neurons": n,
        "pathway": pathway,

        "recurrent_weight":
            recurrent_weight,

        "activation_weight":
            activation_weight,

        "total_activation_weight":
            float(np.sum(activation_vector)),

        "stimulus_steps":
            len(sequence),

        "stimulus_duration":
            len(sequence) * dt,

        "input_spike_count":
            int(np.sum(sequence)),

        "realized_input_rate":
            float(
                np.sum(sequence)
                / (len(sequence) * dt)
            ),

        "activated":
            activated,

        "activation_latency":
            activation_latency,

        "latency_from_first_input":
            first_input_latency,

        "input_spikes_to_activation":
            spikes_to_activation,

        "persistent":
            persistent,

        "temporary_activation":
            int(activated and not persistent),

        "retention_spike_count":
            int(np.sum(retention_spikes)),

        "retention_active_pct":
            100 * np.mean(retention_activity),

        "final_network_rate":
            float(np.sum(final_rates)),

        "final_m1_rate":
            padded_rates[0],

        "final_m2_rate":
            padded_rates[1],

        "final_m3_rate":
            padded_rates[2],

        "final_active_neurons":
            int(np.sum(final_rates > 0)),

        "final_period_steps":
            final_period,

        "exact_active_cycle":
            exact_active_cycle,

        "exact_cycle_period_steps":
            exact_cycle_period,

        "exact_cycle_start":
            exact_cycle_start,

        "longest_retention_silent_gap":
            longest_silent_gap(retention_activity),

        "maximum_potential":
            float(np.max(potentials)),

        "baseline_spikes":
            int(
                np.sum(
                    spikes[:stimulus_start]
                )
            ),

        "input_count_error":
            abs(
                int(np.sum(input_spikes))
                - int(np.sum(sequence))
            ),

        "activation_timing_error":
            activation_timing_error,

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "retention_external_current":
            maximum_retention_external,

        "maximum_individual_rate":
            float(np.max(final_rates))
    }


#construct controlled sequences
controlled_sequences = [
    (0, 1, regular_sequence(0, 1)),
    (1, 1, regular_sequence(1, 1))
]

for count in spike_counts:

    if count < 2:
        continue

    for interval in interval_steps:

        controlled_sequences.append(
            (
                count,
                interval,
                regular_sequence(count, interval)
            )
        )


#construct reference sequences
reference_sequences = []

for duration in reference_durations:

    for interval in reference_intervals:

        sequence = np.zeros(
            duration,
            dtype=np.int8
        )

        sequence[::interval] = 1

        reference_sequences.append(
            (duration, interval, sequence)
        )


#planned experiment sizes
planned_controlled = (
    len(configurations)
    * len(controlled_sequences)
)

planned_noise = (
    len(configurations)
    * len(noise_rates)
    * noise_repetitions
)

planned_reference = (
    len(configurations)
    * len(reference_sequences)
)

print("=" * 100)
print("FALSE MEMORY ACTIVATION")
print("=" * 100)

print("Configurations:", len(configurations))
print("Controlled trials:", planned_controlled)
print("Noise trials:", planned_noise)
print("Reference trials:", planned_reference)

print(
    "Total planned trials:",
    planned_controlled
    + planned_noise
    + planned_reference
)

controlled_results = []
noise_results = []
reference_results = []


#execute experiments
for index, configuration in enumerate(
    configurations,
    start=1
):

    config_id = configuration_id(configuration)

    print(
        f"\nRunning {index:02d}/"
        f"{len(configurations):02d} | "
        f"{config_id}",
        flush=True
    )

    #controlled disturbances
    for count, interval, sequence in (
        controlled_sequences
    ):

        result = run_trial(
            configuration,
            sequence
        )

        controlled_results.append({
            "disturbance_spike_count": count,
            "interval_steps": interval,
            "interval_seconds": interval * dt,
            **result
        })

    print("Controlled disturbances complete", flush=True)

    #random disturbances
    for rate in noise_rates:

        for repetition in range(noise_repetitions):

            sequence = noise_sequences[
                rate
            ][repetition]

            result = run_trial(
                configuration,
                sequence
            )

            noise_results.append({
                "noise_rate": rate,
                "repetition": repetition,
                **result
            })

        print(
            f"Noise rate {rate:.2f}Hz complete",
            flush=True
        )

    #reference stimuli
    for duration, interval, sequence in (
        reference_sequences
    ):

        result = run_trial(
            configuration,
            sequence
        )

        reference_results.append({
            "reference_duration_steps": duration,
            "reference_duration": duration * dt,
            "reference_interval_steps": interval,
            "reference_interval": interval * dt,
            "nominal_reference_rate": 1 / (interval * dt),
            **result
        })

    print("Reference stimuli complete", flush=True)

    #save progress after each configuration
    write_csv(
        output_dir / "false_activation_controlled.csv",
        controlled_results
    )

    write_csv(
        output_dir / "false_activation_noise.csv",
        noise_results
    )

    write_csv(
        output_dir / "false_activation_reference.csv",
        reference_results
    )


#safe mean utility
def finite_mean(values):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    return (
        float(np.mean(values))
        if len(values)
        else np.nan
    )


#summarize noise results
noise_summary = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    for rate in noise_rates:

        rows = [
            row for row in noise_results
            if (
                row["configuration"] == config_id
                and row["noise_rate"] == rate
            )
        ]

        persistent_rows = [
            row for row in rows
            if row["persistent"]
        ]

        noise_summary.append({
            "configuration": config_id,
            "noise_rate": rate,
            "trials": len(rows),

            "activated_trials":
                sum(r["activated"] for r in rows),

            "false_memory_trials":
                len(persistent_rows),

            "false_memory_pct":
                100 * len(persistent_rows) / len(rows),

            "temporary_activation_pct":
                100 * np.mean([
                    r["temporary_activation"]
                    for r in rows
                ]),

            "mean_realized_input_rate":
                finite_mean([
                    r["realized_input_rate"]
                    for r in rows
                ]),

            "mean_first_activation_latency":
                finite_mean([
                    r["activation_latency"]
                    for r in persistent_rows
                ]),

            "minimum_first_activation_latency":
                min(
                    [
                        r["activation_latency"]
                        for r in persistent_rows
                    ],
                    default=np.nan
                ),

            "mean_input_spikes_to_activation":
                finite_mean([
                    r["input_spikes_to_activation"]
                    for r in persistent_rows
                ]),

            "mean_final_network_rate":
                finite_mean([
                    r["final_network_rate"]
                    for r in persistent_rows
                ])
        })


#summarize reference stimuli
reference_summary = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    for duration in reference_durations:

        rows = [
            row for row in reference_results
            if (
                row["configuration"] == config_id
                and row["reference_duration_steps"]
                == duration
            )
        ]

        reference_summary.append({
            "configuration": config_id,
            "duration_steps": duration,
            "duration_seconds": duration * dt,
            "trials": len(rows),

            "activated_trials":
                sum(r["activated"] for r in rows),

            "persistent_trials":
                sum(r["persistent"] for r in rows),

            "reference_success_pct":
                100 * np.mean([
                    r["persistent"] for r in rows
                ]),

            "mean_first_activation_latency":
                finite_mean([
                    r["activation_latency"]
                    for r in rows
                    if r["persistent"]
                ]),

            "minimum_successful_nominal_rate":
                min(
                    [
                        r["nominal_reference_rate"]
                        for r in rows
                        if r["persistent"]
                    ],
                    default=np.nan
                )
        })


#configuration performance
performance = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    controlled = [
        row for row in controlled_results
        if row["configuration"] == config_id
    ]

    reference = [
        row for row in reference_results
        if row["configuration"] == config_id
    ]

    noise = [
        row for row in noise_summary
        if row["configuration"] == config_id
    ]

    two_spike_successes = [
        row for row in controlled
        if (
            row["disturbance_spike_count"] == 2
            and row["persistent"]
        )
    ]

    single_spike = next(
        row for row in controlled
        if row["disturbance_spike_count"] == 1
    )

    row = {
        "configuration": config_id,

        "single_spike_activation":
            single_spike["activated"],

        "single_spike_persistence":
            single_spike["persistent"],

        "maximum_two_spike_interval":
            max(
                [
                    r["interval_seconds"]
                    for r in two_spike_successes
                ],
                default=0.0
            ),

        "controlled_false_memory_trials":
            sum(r["persistent"] for r in controlled),

        "controlled_temporary_activation_trials":
            sum(
                r["temporary_activation"]
                for r in controlled
            ),

        "reference_success_pct":
            100 * np.mean([
                r["persistent"]
                for r in reference
            ])
    }

    for count in [2, 3, 4, 5]:

        successes = [
            r for r in controlled
            if (
                r["disturbance_spike_count"] == count
                and r["persistent"]
            )
        ]

        row[
            f"maximum_interval_{count}_spikes"
        ] = max(
            [
                r["interval_seconds"]
                for r in successes
            ],
            default=0.0
        )

    for item in noise:

        row[
            f"false_memory_{item['noise_rate']:g}hz_pct"
        ] = item["false_memory_pct"]

    for duration in reference_durations:

        rows = [
            r for r in reference
            if r["reference_duration_steps"] == duration
        ]

        row[
            f"reference_{duration}_steps_success_pct"
        ] = 100 * np.mean([
            r["persistent"] for r in rows
        ])

    performance.append(row)


#save summary files
write_csv(
    output_dir / "false_activation_noise_summary.csv",
    noise_summary
)

write_csv(
    output_dir / "false_activation_reference_summary.csv",
    reference_summary
)

write_csv(
    output_dir / "false_activation_performance.csv",
    performance
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

all_results = (
    controlled_results
    + noise_results
    + reference_results
)

validation_keys = [
    "baseline_spikes",
    "input_count_error",
    "activation_timing_error",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "retention_external_current"
]

for key in validation_keys:

    maximum = max(
        row[key] for row in all_results
    )

    print(f"Maximum {key}: {maximum:.12g}")

    assert maximum < 1e-9

zero_controls = [
    row for row in all_results
    if row["input_spike_count"] == 0
]

spontaneous_activation = sum(
    row["activated"] for row in zero_controls
)

spontaneous_persistence = sum(
    row["persistent"] for row in zero_controls
)

print("Zero-input trials:", len(zero_controls))
print("Spontaneous activation:", spontaneous_activation)
print("Spontaneous persistence:", spontaneous_persistence)

assert spontaneous_activation == 0
assert spontaneous_persistence == 0

cycle_discrepancies = sum(
    row["persistent"] != row["exact_active_cycle"]
    for row in all_results
)

print(
    "Persistence and exact cycle discrepancies:",
    cycle_discrepancies
)

assert cycle_discrepancies == 0

maximum_rate = max(
    row["maximum_individual_rate"]
    for row in all_results
)

print("Maximum individual rate:", maximum_rate)

assert maximum_rate <= maximum_frequency + 1e-9


#validate identical noise inputs across configurations
shared_noise_errors = 0

noise_input_lookup = {}

for row in noise_results:

    key = (
        row["noise_rate"],
        row["repetition"]
    )

    count = row["input_spike_count"]

    if key in noise_input_lookup:

        shared_noise_errors += int(
            count != noise_input_lookup[key]
        )

    else:

        noise_input_lookup[key] = count

print("Shared noise input errors:", shared_noise_errors)

assert shared_noise_errors == 0

assert len(controlled_results) == planned_controlled
assert len(noise_results) == planned_noise
assert len(reference_results) == planned_reference

assert len(noise_summary) == (
    len(configurations) * len(noise_rates)
)

assert len(reference_summary) == (
    len(configurations) * len(reference_durations)
)

assert len(performance) == len(configurations)

print("Controlled rows:", len(controlled_results))
print("Noise rows:", len(noise_results))
print("Reference rows:", len(reference_results))
print("Noise summary rows:", len(noise_summary))
print("Reference summary rows:", len(reference_summary))
print("Performance rows:", len(performance))

print("All numerical validation checks passed")


#controlled disturbance results
print("\n" + "=" * 100)
print("CONTROLLED DISTURBANCE PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        f"Single activation="
        f"{row['single_spike_activation']} | "
        f"Single memory="
        f"{row['single_spike_persistence']} | "
        f"Max interval 2 spikes="
        f"{row['maximum_interval_2_spikes']:.3f}s | "
        f"3 spikes="
        f"{row['maximum_interval_3_spikes']:.3f}s | "
        f"4 spikes="
        f"{row['maximum_interval_4_spikes']:.3f}s | "
        f"5 spikes="
        f"{row['maximum_interval_5_spikes']:.3f}s"
    )


#random noise results
print("\n" + "=" * 100)
print("RANDOM NOISE FALSE MEMORY PERCENTAGES")
print("=" * 100)

print(
    f"{'Configuration':22s} | "
    + " | ".join(
        f"{rate:6g}Hz"
        for rate in noise_rates
    )
)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        + " | ".join(
            f"{row[f'false_memory_{rate:g}hz_pct']:8.1f}"
            for rate in noise_rates
        )
    )


#reference results
print("\n" + "=" * 100)
print("REFERENCE STIMULUS SUCCESS")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        f"160ms="
        f"{row['reference_5_steps_success_pct']:.1f}% | "
        f"320ms="
        f"{row['reference_10_steps_success_pct']:.1f}% | "
        f"640ms="
        f"{row['reference_20_steps_success_pct']:.1f}% | "
        f"768ms="
        f"{row['reference_24_steps_success_pct']:.1f}% | "
        f"Overall="
        f"{row['reference_success_pct']:.1f}%"
    )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


labels = [
    configuration_id(configuration)
    for configuration in configurations
]

representative_configurations = [
    ("A1", "single", 2.25),
    ("A1", "single", 2.50),
    ("A1", "single", 2.75),
    ("A1", "single", 3.124),
    ("D1", "all", 2.50),
    ("D2", "single", 3.125),
    ("D3", "single", 2.50)
]


#graph 1 controlled disturbance boundaries
fig, ax = plt.subplots(figsize=(15, 7))

for count in [2, 3, 4, 5]:

    ax.plot(
        labels,
        [
            row[f"maximum_interval_{count}_spikes"]
            for row in performance
        ],
        marker="o",
        label=f"{count} input spikes"
    )

ax.tick_params(axis="x", rotation=90)

ax.set_ylabel(
    "Maximum interval establishing memory (s)"
)

ax.set_title(
    "Controlled false memory activation boundaries"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "01_controlled_activation_boundaries.png"
)


#graph 2 controlled disturbance outcomes
fig, axes = plt.subplots(
    2, 4,
    figsize=(19, 9)
)

for ax, configuration in zip(
    axes.flat,
    representative_configurations
):

    config_id = configuration_id(configuration)

    matrix = np.zeros(
        (4, len(interval_steps))
    )

    for i, count in enumerate([2, 3, 4, 5]):

        for j, interval in enumerate(interval_steps):

            row = next(
                r for r in controlled_results
                if (
                    r["configuration"] == config_id
                    and r["disturbance_spike_count"] == count
                    and r["interval_steps"] == interval
                )
            )

            matrix[i, j] = (
                2 if row["persistent"]
                else row["activated"]
            )

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=2
    )

    ax.set_xticks(
        range(len(interval_steps)),
        [
            round(interval * dt * 1000)
            for interval in interval_steps
        ],
        rotation=90
    )

    ax.set_yticks(
        range(4),
        [2, 3, 4, 5]
    )

    ax.set_title(config_id)
    ax.set_xlabel("Interval (ms)")
    ax.set_ylabel("Input spikes")

axes.flat[-1].axis("off")

colorbar = fig.colorbar(
    image,
    ax=axes.flat[-1],
    ticks=[0, 1, 2]
)

colorbar.ax.set_yticklabels([
    "Inactive",
    "Temporary",
    "Persistent"
])

save_graph(
    fig,
    "02_controlled_disturbance_outcomes.png"
)


#graph 3 random noise heatmap
matrix = np.asarray([
    [
        row[f"false_memory_{rate:g}hz_pct"]
        for rate in noise_rates
    ]
    for row in performance
])

fig, ax = plt.subplots(figsize=(12, 11))

image = ax.imshow(
    matrix,
    aspect="auto",
    vmin=0,
    vmax=100
)

ax.set_xticks(
    range(len(noise_rates)),
    noise_rates
)

ax.set_yticks(
    range(len(labels)),
    labels
)

ax.set_xlabel("Expected noise firing rate (Hz)")

ax.set_title(
    "False memory probability over 32 seconds"
)

fig.colorbar(
    image,
    ax=ax,
    label="False memory (%)"
)

save_graph(
    fig,
    "03_noise_false_memory_heatmap.png"
)


#graph 4 representative noise curves
fig, ax = plt.subplots(figsize=(11, 7))

for configuration in representative_configurations:

    config_id = configuration_id(configuration)

    rows = [
        row for row in noise_summary
        if row["configuration"] == config_id
    ]

    ax.plot(
        [r["noise_rate"] for r in rows],
        [r["false_memory_pct"] for r in rows],
        marker="o",
        label=config_id
    )

ax.set_xlabel("Expected noise firing rate (Hz)")
ax.set_ylabel("False memory (%)")

ax.set_title(
    "Sensitivity to random unwanted spikes"
)

ax.set_ylim(-2, 102)
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_noise_sensitivity_curves.png"
)


#graph 5 activation latency under noise
fig, ax = plt.subplots(figsize=(11, 7))

for configuration in representative_configurations:

    config_id = configuration_id(configuration)

    rows = [
        row for row in noise_summary
        if row["configuration"] == config_id
    ]

    ax.plot(
        [r["noise_rate"] for r in rows],
        [
            r["mean_first_activation_latency"]
            for r in rows
        ],
        marker="o",
        label=config_id
    )

ax.set_xlabel("Expected noise firing rate (Hz)")

ax.set_ylabel(
    "Mean first activation latency (s)"
)

ax.set_title(
    "First neural activation in false-memory trials"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_false_activation_latency.png"
)


#graph 6 reference success
fig, ax = plt.subplots(figsize=(15, 7))

for duration in reference_durations:

    ax.plot(
        labels,
        [
            row[
                f"reference_{duration}_steps_success_pct"
            ]
            for row in performance
        ],
        marker="o",
        label=f"{duration * dt * 1000:.0f}ms"
    )

ax.tick_params(axis="x", rotation=90)
ax.set_ylabel("Reference success (%)")
ax.set_ylim(-2, 102)

ax.set_title(
    "Memory activation from regular reference stimuli"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "06_reference_stimulus_success.png"
)


#graph 7 sensitivity tradeoff
fig, ax = plt.subplots(figsize=(11, 7))

for row in performance:

    ax.scatter(
        row["false_memory_1hz_pct"],
        row["reference_success_pct"]
    )

    ax.annotate(
        row["configuration"],
        (
            row["false_memory_1hz_pct"],
            row["reference_success_pct"]
        ),
        fontsize=7,
        xytext=(3, 3),
        textcoords="offset points"
    )

ax.set_xlabel(
    "False memory at 1Hz noise (%)"
)

ax.set_ylabel(
    "Reference stimulus success (%)"
)

ax.set_title(
    "Memory sensitivity and false activation tradeoff"
)

ax.set_xlim(-5, 105)
ax.set_ylim(-5, 105)
ax.grid(alpha=0.3)

save_graph(
    fig,
    "07_sensitivity_tradeoff.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
