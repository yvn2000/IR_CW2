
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
retention_steps = 9375
measurement_steps = 120

maximum_frequency = 1 / dt

checkpoint_steps = [
    32,
    160,
    320,
    1000,
    1875,
    3750,
    9375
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


#shortlisted configurations
configurations = [
    ("A1", "single", 2.25),
    ("A1", "single", 2.50),
    ("A1", "single", 2.75),

    ("A2", "single", 2.50),
    ("A3", "single", 2.50),

    ("B1", "single", 2.50),
    ("C1", "single", 2.50),

    ("D1", "all", 2.25),
    ("D1", "all", 2.50),
    ("D1", "all", 2.75),

    ("D2", "single", 3.125),
    ("D2", "single", 3.50),
    ("D2", "all", 2.50),

    ("D3", "single", 2.25),
    ("D3", "single", 2.50),
    ("D3", "single", 2.75),
    ("D3", "all", 2.50),

    ("D4", "single", 2.50),
    ("D5", "single", 2.50)
]


#input spike sequences
stimuli = {
    "no_input": [],

    "single_spike": [0],

    "two_consecutive": [0, 1],

    "two_interval_2": [0, 2],

    "two_interval_3": [0, 3],

    "two_interval_5": [0, 5],

    "three_interval_3": [0, 3, 6],

    "regular_fast": [0, 1, 2, 3, 4],

    "regular_moderate": [0, 2, 4, 6, 8],

    "irregular": [0, 1, 4, 6, 10],

    "two_bursts": [0, 1, 2, 10, 11, 12],

    "extended_train": list(range(0, 24, 2))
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


#configuration identifier
def configuration_id(
    candidate,
    pathway,
    activation_weight
):

    return (
        f"{candidate}_{pathway}_"
        f"{activation_weight:.3f}"
    )


#calculate longest population silence
def longest_silent_gap(activity):

    longest = 0
    current = 0

    for active in activity:

        if active:

            current = 0

        else:

            current += 1

            longest = max(
                longest,
                current
            )

    return longest


#measure repeating spike pattern
def find_spike_period(spikes):

    if not np.any(spikes):

        return np.nan

    maximum_period = min(
        30,
        len(spikes) // 3
    )

    for period in range(
        1,
        maximum_period + 1
    ):

        if np.array_equal(
            spikes[period:],
            spikes[:-period]
        ):

            return period

    return np.nan


#measure population synchronisation
def synchronisation_metrics(spikes):

    population_counts = np.sum(
        spikes,
        axis=1
    )

    active_steps = population_counts > 0

    n = spikes.shape[1]

    if np.any(active_steps):

        simultaneous_pct = (
            100 * np.mean(
                population_counts[
                    active_steps
                ] >= 2
            )
        )

        all_neurons_pct = (
            100 * np.mean(
                population_counts[
                    active_steps
                ] == n
            )
        )

    else:

        simultaneous_pct = np.nan
        all_neurons_pct = np.nan

    return (
        simultaneous_pct,
        all_neurons_pct
    )


#measure one retention checkpoint
def measure_checkpoint(
    spikes,
    potentials,
    checkpoint
):

    #use complete six-step blocks for rate measurement
    window_steps = min(
        measurement_steps,
        checkpoint
    )

    window_steps -= window_steps % 6

    start = checkpoint - window_steps

    window_spikes = spikes[
        start:checkpoint
    ]

    window_potentials = potentials[
        start:checkpoint
    ]

    population_counts = np.sum(
        window_spikes,
        axis=1
    )

    population_activity = (
        population_counts > 0
    )

    rates = (
        np.sum(
            window_spikes,
            axis=0
        )
        / (window_steps * dt)
    )

    padded_rates = np.full(3, np.nan)

    padded_rates[:len(rates)] = rates

    period = find_spike_period(
        window_spikes
    )

    continuous = int(
        np.all(population_activity)
    )

    periodic = int(
        np.isfinite(period)
        and np.any(population_activity)
    )

    simultaneous_pct, all_neurons_pct = (
        synchronisation_metrics(
            window_spikes
        )
    )

    return {
        "checkpoint_steps": checkpoint,

        "retention_time":
            checkpoint * dt,

        "measurement_window":
            window_steps * dt,

        "persistent":
            int(continuous or periodic),

        "continuous_persistence":
            continuous,

        "periodic_persistence":
            periodic,

        "population_active_pct":
            100 * np.mean(
                population_activity
            ),

        "network_rate":
            float(np.sum(rates)),

        "mean_neuron_rate":
            float(np.mean(rates)),

        "m1_rate": padded_rates[0],
        "m2_rate": padded_rates[1],
        "m3_rate": padded_rates[2],

        "active_neurons":
            int(np.sum(rates > 0)),

        "period_steps":
            period,

        "period_seconds":
            period * dt,

        "simultaneous_spike_pct":
            simultaneous_pct,

        "all_neurons_spiking_pct":
            all_neurons_pct,

        "longest_silent_gap":
            longest_silent_gap(
                population_activity
            ) * dt,

        "minimum_potential":
            float(
                np.min(window_potentials)
            ),

        "maximum_potential":
            float(
                np.max(window_potentials)
            ),

        "mean_potential":
            float(
                np.mean(window_potentials)
            ),

        "potential_std":
            float(
                np.std(window_potentials)
            ),

        "cumulative_retention_spikes":
            int(
                np.sum(
                    spikes[:checkpoint]
                )
            )
    }


#simulate long-duration retention
def run_trial(
    candidate,
    pathway,
    activation_weight,
    stimulus_name,
    return_trace=False
):

    architecture, n, recurrent_weight = (
        candidates[candidate]
    )

    config_id = configuration_id(
        candidate,
        pathway,
        activation_weight
    )

    W = build_matrix(
        architecture,
        n,
        recurrent_weight
    )

    activation_vector = np.zeros(n)

    if pathway == "single":

        activation_vector[0] = (
            activation_weight
        )

    elif pathway == "all":

        activation_vector[:] = (
            activation_weight
        )

    else:

        raise ValueError(
            f"Unknown pathway: {pathway}"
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

    stimulus_indices = np.asarray(
        stimuli[stimulus_name],
        dtype=int
    )

    stimulus_start = baseline_steps

    stimulus_steps = (
        int(stimulus_indices[-1]) + 1
        if len(stimulus_indices)
        else 1
    )

    stimulus_end = (
        stimulus_start + stimulus_steps
    )

    #include final delayed input before retention
    retention_start = stimulus_end + 1

    total_steps = (
        retention_start
        + retention_steps
    )

    input_spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    input_spikes[
        stimulus_start + stimulus_indices
    ] = 1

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

    #track exact recurrent states after stimulation
    seen_states = {}

    exact_cycle_period = np.nan
    exact_cycle_start = np.nan
    exact_cycle_active = 0

    cycle_found = False

    for t in range(total_steps):

        delayed_input = (
            input_spikes[t - 1]
            if t > 0
            else 0
        )

        activation_current = (
            activation_vector
            * delayed_input
        )

        recurrent_current = (
            W @ previous_spikes
        )

        total_current = (
            activation_current
            + recurrent_current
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

        reference_spikes = (
            expected_spikes.copy()
        )

        previous_spikes = (
            spikes[t].copy()
        )

        if t >= retention_start:

            maximum_retention_external = max(
                maximum_retention_external,
                float(
                    np.max(
                        np.abs(
                            activation_current
                        )
                    )
                )
            )

            #identify an exactly repeated complete neural state
            if not cycle_found:

                post_reset_potentials = (
                    np.where(
                        spikes[t] == 1,
                        reset_potential,
                        potentials[t]
                    )
                )

                state = (
                    tuple(
                        post_reset_potentials
                    ),
                    tuple(spikes[t])
                )

                if state in seen_states:

                    previous_t = (
                        seen_states[state]
                    )

                    exact_cycle_period = (
                        t - previous_t
                    )

                    exact_cycle_start = (
                        previous_t
                        - retention_start
                    ) * dt

                    exact_cycle_active = int(
                        np.any(
                            spikes[
                                previous_t + 1:t + 1
                            ]
                        )
                    )

                    cycle_found = True

                else:

                    seen_states[state] = t

    #measure initial activation
    population_activity = (
        np.sum(spikes, axis=1) > 0
    )

    active_indices = np.flatnonzero(
        population_activity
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

    retention_spikes = (
        spikes[retention_start:]
    )

    retention_potentials = (
        potentials[retention_start:]
    )

    retention_activity = (
        np.sum(
            retention_spikes,
            axis=1
        ) > 0
    )

    retention_active_indices = (
        np.flatnonzero(
            retention_activity
        )
    )

    #measure all retention checkpoints
    checkpoint_rows = []

    for checkpoint in checkpoint_steps:

        metrics = measure_checkpoint(
            retention_spikes,
            retention_potentials,
            checkpoint
        )

        checkpoint_rows.append({
            "configuration": config_id,
            "candidate": candidate,
            "pathway": pathway,
            "recurrent_weight": recurrent_weight,
            "activation_weight": activation_weight,
            "stimulus": stimulus_name,
            **metrics
        })

    first = checkpoint_rows[0]
    final = checkpoint_rows[-1]

    #compare stable windows from 5.12 seconds onwards
    stable_rows = checkpoint_rows[1:]

    stable_rates = np.asarray([
        row["network_rate"]
        for row in stable_rows
    ])

    stable_potential_means = np.asarray([
        row["mean_potential"]
        for row in stable_rows
    ])

    stable_active_counts = [
        row["active_neurons"]
        for row in stable_rows
    ]

    stable_population_activity = [
        row["population_active_pct"]
        for row in stable_rows
    ]

    rate_drift = float(
        np.max(
            np.abs(
                stable_rates
                - stable_rates[0]
            )
        )
    )

    potential_mean_drift = float(
        np.max(
            np.abs(
                stable_potential_means
                - stable_potential_means[0]
            )
        )
    )

    activity_drift = float(
        np.max(
            np.abs(
                np.asarray(
                    stable_population_activity
                )
                - stable_population_activity[0]
            )
        )
    )

    checkpoint_losses = sum(
        row["persistent"] == 0
        for row in checkpoint_rows
    )

    memory_loss = int(
        first["persistent"]
        and not final["persistent"]
    )

    #detect any persistent-to-inactive checkpoint transition
    checkpoint_transition_losses = sum(
        previous["persistent"] == 1
        and current["persistent"] == 0

        for previous, current in zip(
            checkpoint_rows[:-1],
            checkpoint_rows[1:]
        )
    )

    last_retention_activity = (
        (
            retention_active_indices[-1]
            + 1
        ) * dt
        if len(retention_active_indices)
        else np.nan
    )

    result = {
        "configuration": config_id,
        "candidate": candidate,
        "architecture": architecture,
        "neurons": n,
        "pathway": pathway,

        "recurrent_weight":
            recurrent_weight,

        "activation_weight":
            activation_weight,

        "total_activation_weight":
            float(
                np.sum(
                    activation_vector
                )
            ),

        "stimulus":
            stimulus_name,

        "input_spike_count":
            len(stimulus_indices),

        "activated":
            activated,

        "activation_latency":
            activation_latency,

        "incoming_spikes_to_activation":
            incoming_spikes_to_activation,

        "persistent_at_first_checkpoint":
            first["persistent"],

        "persistent_at_final_checkpoint":
            final["persistent"],

        "persistent_all_checkpoints":
            int(
                checkpoint_losses == 0
            ),

        "memory_loss":
            memory_loss,

        "checkpoint_transition_losses":
            checkpoint_transition_losses,

        "retention_spike_count":
            int(
                np.sum(retention_spikes)
            ),

        "retention_active_pct":
            100 * np.mean(
                retention_activity
            ),

        "last_retention_activity":
            last_retention_activity,

        "final_network_rate":
            final["network_rate"],

        "final_mean_neuron_rate":
            final["mean_neuron_rate"],

        "final_m1_rate":
            final["m1_rate"],

        "final_m2_rate":
            final["m2_rate"],

        "final_m3_rate":
            final["m3_rate"],

        "final_active_neurons":
            final["active_neurons"],

        "final_period_steps":
            final["period_steps"],

        "final_simultaneous_spike_pct":
            final["simultaneous_spike_pct"],

        "final_all_neurons_spiking_pct":
            final["all_neurons_spiking_pct"],

        "longest_retention_silent_gap":
            longest_silent_gap(
                retention_activity
            ) * dt,

        "network_rate_drift":
            rate_drift,

        "potential_mean_drift":
            potential_mean_drift,

        "population_activity_drift":
            activity_drift,

        "active_neuron_count_drift":
            max(stable_active_counts)
            - min(stable_active_counts),

        "exact_cycle_found":
            int(cycle_found),

        "exact_active_cycle":
            exact_cycle_active,

        "exact_cycle_period_steps":
            exact_cycle_period,

        "exact_cycle_start":
            exact_cycle_start,

        "baseline_spikes":
            int(
                np.sum(
                    spikes[:stimulus_start]
                )
            ),

        "input_count_error":
            abs(
                int(np.sum(input_spikes))
                - len(stimulus_indices)
            ),

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "retention_external_current":
            maximum_retention_external,

        "maximum_individual_rate":
            max(
                max(
                    row["m1_rate"],
                    row["m2_rate"]
                    if np.isfinite(row["m2_rate"])
                    else 0,
                    row["m3_rate"]
                    if np.isfinite(row["m3_rate"])
                    else 0
                )
                for row in checkpoint_rows
            )
    }

    if return_trace:

        trace = {
            "input_spikes": input_spikes,
            "spikes": spikes,
            "potentials": potentials,
            "stimulus_start": stimulus_start,
            "retention_start": retention_start
        }

        return (
            result,
            checkpoint_rows,
            trace
        )

    return result, checkpoint_rows


#execute experiment
results = []
checkpoint_results = []

planned_trials = (
    len(configurations)
    * len(stimuli)
)

print("=" * 100)
print("LONG-DURATION MEMORY RETENTION")
print("=" * 100)

print("Configurations:", len(configurations))
print("Stimuli:", len(stimuli))
print("Planned trials:", planned_trials)

print(
    "Retention duration:",
    retention_steps * dt
)

print(
    "Checkpoint times:",
    [step * dt for step in checkpoint_steps]
)

for index, configuration in enumerate(
    configurations,
    start=1
):

    config_id = configuration_id(
        *configuration
    )

    print(
        f"Running {index:02d}/"
        f"{len(configurations):02d} | "
        f"{config_id}",
        flush=True
    )

    for stimulus_name in stimuli:

        result, checkpoints = run_trial(
            *configuration,
            stimulus_name
        )

        results.append(result)

        checkpoint_results.extend(
            checkpoints
        )


#summarize each configuration
summary = []

for configuration in configurations:

    config_id = configuration_id(
        *configuration
    )

    rows = [
        row for row in results
        if row["configuration"] == config_id
    ]

    persistent_rows = [
        row for row in rows
        if row["persistent_at_final_checkpoint"]
    ]

    active_rows = [
        row for row in rows
        if row["activated"]
    ]

    genuine_rows = [
        row for row in rows
        if row["input_spike_count"] >= 2
    ]

    successful_genuine_rows = [
        row for row in genuine_rows
        if row["persistent_at_final_checkpoint"]
    ]

    single_row = next(
        row for row in rows
        if row["stimulus"] == "single_spike"
    )

    zero_row = next(
        row for row in rows
        if row["stimulus"] == "no_input"
    )

    final_rates = [
        row["final_network_rate"]
        for row in persistent_rows
    ]

    periods = [
        row["final_period_steps"]
        for row in persistent_rows
    ]

    summary.append({
        "configuration": config_id,
        "candidate": configuration[0],
        "pathway": configuration[1],
        "activation_weight": configuration[2],

        "trials":
            len(rows),

        "activated_trials":
            len(active_rows),

        "persistent_trials":
            len(persistent_rows),

        "multi_spike_trials":
            len(genuine_rows),

        "successful_multi_spike_trials":
            len(successful_genuine_rows),

        "multi_spike_success_pct":
            100 * len(successful_genuine_rows)
            / len(genuine_rows),

        "single_spike_activation":
            single_row["activated"],

        "single_spike_persistence":
            single_row[
                "persistent_at_final_checkpoint"
            ],

        "zero_input_activation":
            zero_row["activated"],

        "memory_losses":
            sum(
                row["memory_loss"]
                for row in rows
            ),

        "checkpoint_transition_losses":
            sum(
                row["checkpoint_transition_losses"]
                for row in rows
            ),

        "exact_active_cycles":
            sum(
                row["exact_active_cycle"]
                for row in persistent_rows
            ),

        "minimum_final_network_rate":
            min(final_rates, default=np.nan),

        "maximum_final_network_rate":
            max(final_rates, default=np.nan),

        "distinct_final_network_rates":
            len(
                set(
                    round(rate, 9)
                    for rate in final_rates
                )
            ),

        "minimum_period_steps":
            min(periods, default=np.nan),

        "maximum_period_steps":
            max(periods, default=np.nan),

        "maximum_network_rate_drift":
            max(
                [
                    row["network_rate_drift"]
                    for row in persistent_rows
                ],
                default=np.nan
            ),

        "maximum_potential_mean_drift":
            max(
                [
                    row["potential_mean_drift"]
                    for row in persistent_rows
                ],
                default=np.nan
            ),

        "maximum_population_activity_drift":
            max(
                [
                    row["population_activity_drift"]
                    for row in persistent_rows
                ],
                default=np.nan
            ),

        "maximum_active_neuron_count_drift":
            max(
                [
                    row["active_neuron_count_drift"]
                    for row in persistent_rows
                ],
                default=np.nan
            ),

        "maximum_retention_silent_gap":
            max(
                [
                    row["longest_retention_silent_gap"]
                    for row in persistent_rows
                ],
                default=np.nan
            )
    })


#compare regular stimuli against previous experiment
previous_path = (
    output_dir
    / "memory_activation_trials.csv"
)

comparison_rows = []

if previous_path.exists():

    with open(
        previous_path,
        newline=""
    ) as file:

        previous_rows = list(
            csv.DictReader(file)
        )

    previous_lookup = {
        (
            row["candidate"],
            row["pathway"],
            round(
                float(row["activation_weight"]),
                9
            ),
            int(row["input_spike_count"]),
            int(row["interval_steps"])
        ): row

        for row in previous_rows
    }

    for row in results:

        indices = stimuli[
            row["stimulus"]
        ]

        count = len(indices)

        if count <= 1:

            interval = 1

        else:

            differences = np.diff(indices)

            if not np.all(
                differences == differences[0]
            ):

                continue

            interval = int(differences[0])

        key = (
            row["candidate"],
            row["pathway"],
            round(
                row["activation_weight"],
                9
            ),
            count,
            interval
        )

        if key not in previous_lookup:

            continue

        previous = previous_lookup[key]

        previous_persistent = int(
            previous["persistent"]
        )

        previous_activated = int(
            previous["activated"]
        )

        checkpoint = next(
            item
            for item in checkpoint_results
            if (
                item["configuration"]
                == row["configuration"]

                and item["stimulus"]
                == row["stimulus"]

                and item["checkpoint_steps"]
                == 320
            )
        )

        comparison_rows.append({
            "configuration":
                row["configuration"],

            "stimulus":
                row["stimulus"],

            "input_spike_count":
                count,

            "interval_steps":
                interval,

            "previous_activated":
                previous_activated,

            "current_activated":
                row["activated"],

            "activation_error":
                abs(
                    previous_activated
                    - row["activated"]
                ),

            "previous_persistent":
                previous_persistent,

            "current_persistent_at_10_24s":
                checkpoint["persistent"],

            "persistence_error":
                abs(
                    previous_persistent
                    - checkpoint["persistent"]
                ),

            "previous_network_rate":
                float(
                    previous["steady_network_rate"]
                ),

            "current_network_rate_at_10_24s":
                checkpoint["network_rate"],

            "network_rate_error":
                abs(
                    float(
                        previous["steady_network_rate"]
                    )
                    - checkpoint["network_rate"]
                )
        })


#save csv files
write_csv(
    output_dir / "memory_retention_trials.csv",
    results
)

write_csv(
    output_dir / "memory_retention_checkpoints.csv",
    checkpoint_results
)

write_csv(
    output_dir / "memory_retention_summary.csv",
    summary
)

if comparison_rows:

    write_csv(
        output_dir / "memory_retention_previous_comparison.csv",
        comparison_rows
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
    "retention_external_current"
]

for key in validation_keys:

    maximum = max(
        row[key]
        for row in results
    )

    print(
        f"Maximum {key}: "
        f"{maximum:.12g}"
    )

    assert maximum < 1e-9

zero_rows = [
    row for row in results
    if row["stimulus"] == "no_input"
]

spontaneous_activations = sum(
    row["activated"]
    for row in zero_rows
)

spontaneous_persistence = sum(
    row["persistent_at_final_checkpoint"]
    for row in zero_rows
)

maximum_rate = max(
    row["maximum_individual_rate"]
    for row in results
)

print("Zero-input controls:", len(zero_rows))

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
    maximum_rate
)

assert spontaneous_activations == 0
assert spontaneous_persistence == 0

assert maximum_rate <= (
    maximum_frequency + 1e-9
)

assert len(results) == planned_trials

assert len(checkpoint_results) == (
    planned_trials
    * len(checkpoint_steps)
)

assert len(summary) == len(configurations)

if comparison_rows:

    print(
        "Previous experiment comparisons:",
        len(comparison_rows)
    )

    for key in [
        "activation_error",
        "persistence_error",
        "network_rate_error"
    ]:

        maximum = max(
            row[key]
            for row in comparison_rows
        )

        print(
            f"Previous maximum {key}: "
            f"{maximum:.12g}"
        )

        assert maximum < 1e-9

else:

    print(
        "Previous experiment comparison unavailable"
    )

print("Trial rows:", len(results))

print(
    "Checkpoint rows:",
    len(checkpoint_results)
)

print("Summary rows:", len(summary))

print("All numerical validation checks passed")


#overall results
persistent_rows = [
    row for row in results
    if row["persistent_at_final_checkpoint"]
]

print("\n" + "=" * 100)
print("OVERALL RETENTION RESULTS")
print("=" * 100)

print(
    "Initially activated trials:",
    sum(row["activated"] for row in results)
)

print(
    "Persistent at first checkpoint:",
    sum(
        row["persistent_at_first_checkpoint"]
        for row in results
    )
)

print(
    "Persistent at final checkpoint:",
    len(persistent_rows)
)

print(
    "Persistent at all checkpoints:",
    sum(
        row["persistent_all_checkpoints"]
        for row in results
    )
)

print(
    "Memory losses:",
    sum(row["memory_loss"] for row in results)
)

print(
    "Checkpoint transition losses:",
    sum(
        row["checkpoint_transition_losses"]
        for row in results
    )
)

print(
    "Exact active cycles:",
    sum(
        row["exact_active_cycle"]
        for row in persistent_rows
    )
)

for key in [
    "network_rate_drift",
    "potential_mean_drift",
    "population_activity_drift",
    "active_neuron_count_drift"
]:

    print(
        f"Maximum persistent {key}: "
        f"{max([r[key] for r in persistent_rows], default=np.nan):.12g}"
    )


#configuration results
print("\n" + "=" * 100)
print("CONFIGURATION PERFORMANCE")
print("=" * 100)

for row in summary:

    print(
        f"{row['configuration']:22s} | "
        f"Multi-spike success="
        f"{row['successful_multi_spike_trials']}"
        f"/{row['multi_spike_trials']} | "
        f"Single-spike memory="
        f"{row['single_spike_persistence']} | "
        f"Losses={row['memory_losses']} | "
        f"Rate="
        f"{row['minimum_final_network_rate']:.3f}"
        f"-{row['maximum_final_network_rate']:.3f}Hz | "
        f"Distinct rates="
        f"{row['distinct_final_network_rates']} | "
        f"Rate drift="
        f"{row['maximum_network_rate_drift']:.9f} | "
        f"Active cycles="
        f"{row['exact_active_cycles']}"
        f"/{row['persistent_trials']}"
    )


#representative stimulus results
print("\n" + "=" * 100)
print("REPRESENTATIVE STIMULUS RESULTS")
print("=" * 100)

representative_configurations = [
    ("A1", "single", 2.50),
    ("B1", "single", 2.50),
    ("C1", "single", 2.50),
    ("D1", "all", 2.50),
    ("D2", "single", 3.125),
    ("D3", "single", 2.50)
]

for configuration in representative_configurations:

    config_id = configuration_id(
        *configuration
    )

    print(f"\n{config_id}")

    rows = [
        row for row in results
        if row["configuration"] == config_id
    ]

    for row in rows:

        print(
            f"{row['stimulus']:20s} | "
            f"Activated={row['activated']} | "
            f"Persistent="
            f"{row['persistent_at_final_checkpoint']} | "
            f"Rate={row['final_network_rate']:.3f}Hz | "
            f"Period={row['final_period_steps']} | "
            f"Active neurons="
            f"{row['final_active_neurons']} | "
            f"Exact active cycle="
            f"{row['exact_active_cycle']} | "
            f"Cycle start="
            f"{row['exact_cycle_start']:.3f}s"
        )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


configuration_labels = [
    configuration_id(*configuration)
    for configuration in configurations
]

stimulus_labels = list(stimuli.keys())

result_lookup = {
    (
        row["configuration"],
        row["stimulus"]
    ): row

    for row in results
}


#graph 1 persistent activation matrix
matrix = np.zeros(
    (
        len(configuration_labels),
        len(stimulus_labels)
    )
)

for i, config_id in enumerate(
    configuration_labels
):

    for j, stimulus_name in enumerate(
        stimulus_labels
    ):

        row = result_lookup[
            config_id,
            stimulus_name
        ]

        matrix[i, j] = (
            2
            if row["persistent_at_final_checkpoint"]
            else row["activated"]
        )

fig, ax = plt.subplots(
    figsize=(15, 10)
)

image = ax.imshow(
    matrix,
    aspect="auto",
    vmin=0,
    vmax=2
)

ax.set_xticks(
    range(len(stimulus_labels)),
    stimulus_labels,
    rotation=45,
    ha="right"
)

ax.set_yticks(
    range(len(configuration_labels)),
    configuration_labels
)

colorbar = fig.colorbar(
    image,
    ax=ax,
    ticks=[0, 1, 2]
)

colorbar.ax.set_yticklabels([
    "Inactive",
    "Temporary activation",
    "Persistent"
])

ax.set_title(
    "Memory retention after 300 seconds"
)

save_graph(
    fig,
    "01_retention_outcomes.png"
)


#graph 2 network firing rates over time
fig, ax = plt.subplots(
    figsize=(11, 6)
)

for configuration in representative_configurations:

    config_id = configuration_id(
        *configuration
    )

    rows = [
        row for row in checkpoint_results
        if (
            row["configuration"] == config_id
            and row["stimulus"] == "extended_train"
        )
    ]

    ax.plot(
        [
            row["retention_time"]
            for row in rows
        ],
        [
            row["network_rate"]
            for row in rows
        ],
        marker="o",
        label=config_id
    )

ax.set_xscale("log")

ax.set_xlabel("Retention time (s)")
ax.set_ylabel("Network firing rate (Hz)")

ax.set_title(
    "Long-duration firing rate stability"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "02_firing_rate_stability.png"
)


#graph 3 firing rate dependence on stimulus
fig, ax = plt.subplots(
    figsize=(15, 6)
)

for configuration in representative_configurations:

    config_id = configuration_id(
        *configuration
    )

    rates = []

    for stimulus_name in stimulus_labels:

        row = result_lookup[
            config_id,
            stimulus_name
        ]

        rates.append(
            row["final_network_rate"]
            if row["persistent_at_final_checkpoint"]
            else np.nan
        )

    ax.plot(
        stimulus_labels,
        rates,
        marker="o",
        label=config_id
    )

ax.tick_params(
    axis="x",
    rotation=45
)

ax.set_ylabel("Final network firing rate (Hz)")

ax.set_title(
    "Effect of activation sequence on retained firing rate"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "03_stimulus_dependent_firing_rates.png"
)


#graph 4 exact recurrent cycle periods
fig, ax = plt.subplots(
    figsize=(15, 6)
)

for configuration in representative_configurations:

    config_id = configuration_id(
        *configuration
    )

    periods = []

    for stimulus_name in stimulus_labels:

        row = result_lookup[
            config_id,
            stimulus_name
        ]

        periods.append(
            row["exact_cycle_period_steps"] * dt
            if row["exact_active_cycle"]
            else np.nan
        )

    ax.plot(
        stimulus_labels,
        periods,
        marker="o",
        label=config_id
    )

ax.tick_params(
    axis="x",
    rotation=45
)

ax.set_ylabel("Exact neural cycle period (s)")

ax.set_title(
    "Recurrent state cycle periods"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_exact_cycle_periods.png"
)


#graph 5 retained membrane potential stability
fig, ax = plt.subplots(
    figsize=(11, 6)
)

for configuration in representative_configurations:

    config_id = configuration_id(
        *configuration
    )

    rows = [
        row for row in checkpoint_results
        if (
            row["configuration"] == config_id
            and row["stimulus"] == "extended_train"
        )
    ]

    ax.plot(
        [
            row["retention_time"]
            for row in rows
        ],
        [
            row["mean_potential"]
            for row in rows
        ],
        marker="o",
        label=config_id
    )

ax.set_xscale("log")

ax.set_xlabel("Retention time (s)")
ax.set_ylabel("Mean pre-reset membrane potential")

ax.set_title(
    "Long-duration membrane potential stability"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_membrane_potential_stability.png"
)


#graph 6 early and late neural activity
fig, axes = plt.subplots(
    len(representative_configurations),
    2,
    figsize=(14, 15)
)

for row_index, configuration in enumerate(
    representative_configurations
):

    result, checkpoints, trace = run_trial(
        *configuration,
        "extended_train",
        return_trace=True
    )

    config_id = result["configuration"]

    retention = trace["retention_start"]

    total_steps = len(trace["spikes"])

    windows = [
        (
            retention,
            retention + 30,
            "Early retention"
        ),
        (
            total_steps - 30,
            total_steps,
            "Late retention"
        )
    ]

    for column, (start, end, label) in enumerate(
        windows
    ):

        ax = axes[row_index, column]

        for neuron_index in range(
            result["neurons"]
        ):

            indices = np.flatnonzero(
                trace["spikes"][
                    start:end,
                    neuron_index
                ]
            )

            times = (
                indices
                + start
                - retention
            ) * dt

            ax.vlines(
                times,
                neuron_index + 0.65,
                neuron_index + 1.35
            )

        ax.set_yticks(
            range(
                1,
                result["neurons"] + 1
            ),
            [
                f"M{i + 1}"
                for i in range(
                    result["neurons"]
                )
            ]
        )

        ax.set_xlim(
            (start - retention) * dt,
            (end - retention) * dt
        )

        ax.set_ylim(
            0.5,
            result["neurons"] + 0.5
        )

        ax.set_title(
            f"{config_id} — {label}"
        )

        ax.set_xlabel(
            "Retention time (s)"
        )

        ax.grid(alpha=0.2)

save_graph(
    fig,
    "06_early_late_spike_rasters.png"
)


#graph 7 configuration success and stability
fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 10)
)

axes[0].bar(
    configuration_labels,
    [
        row["multi_spike_success_pct"]
        for row in summary
    ]
)

axes[0].set_ylabel(
    "Multi-spike retention success (%)"
)

axes[0].set_ylim(0, 105)

axes[0].set_title(
    "Long-duration retention across configurations"
)

axes[1].bar(
    configuration_labels,
    [
        row["maximum_network_rate_drift"]
        for row in summary
    ]
)

axes[1].set_ylabel(
    "Maximum network rate drift (Hz)"
)

axes[1].set_title(
    "Firing rate stability after successful activation"
)

for ax in axes:

    ax.tick_params(
        axis="x",
        rotation=90
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

save_graph(
    fig,
    "07_configuration_performance.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
