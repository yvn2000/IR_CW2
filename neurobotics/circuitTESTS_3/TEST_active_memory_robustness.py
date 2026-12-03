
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


#neural parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

alpha = dt / tau
maximum_frequency = 1 / dt


#experimental parameters
baseline_steps = 20
activation_steps = 10
retention_steps = 60
recovery_steps = 120
measurement_steps = 60

onset_offsets = [0, 1, 2]

inhibition_magnitudes = [
    0, 0.125, 0.25, 0.375,
    0.5, 0.75, 1, 1.5,
    2, 2.5, 3, 3.5, 4, 6, 8
]

disturbance_durations = [
    1, 2, 3, 5, 10, 20, 50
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


#configurations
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


#representative configurations
representative_ids = [
    "A1_single_2.500",
    "A2_single_2.500",
    "A3_single_2.500",
    "B1_single_2.500",
    "C1_single_2.500",
    "D1_all_2.500",
    "D2_single_3.125",
    "D2_all_2.500",
    "D3_single_2.500",
    "D4_single_2.500",
    "D5_single_2.500"
]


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


#recurrent matrix
def build_matrix(architecture, n, weight):

    W = [[0.0] * n for _ in range(n)]

    if architecture == "self_recurrent":

        W[0][0] = weight

    elif architecture in [
        "two_neuron_loop",
        "three_neuron_ring"
    ]:

        for source in range(n):

            destination = (source + 1) % n

            W[destination][source] = weight

    elif architecture == "fully_connected":

        for i in range(n):

            for j in range(n):

                if i != j:

                    W[i][j] = weight

    return W


#disturbance targets
def get_targets(n):

    if n == 1:

        return [("all", (0,))]

    targets = [
        (f"M{i + 1}", (i,))
        for i in range(n)
    ]

    targets.append(
        ("all", tuple(range(n)))
    )

    return targets


#calculate firing rates
def firing_rates(spikes):

    return np.mean(spikes, axis=0) / dt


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


#safe mean
def finite_mean(values):

    values = [
        value for value in values
        if np.isfinite(value)
    ]

    return (
        float(np.mean(values))
        if values
        else np.nan
    )


#simulate one disturbance trial
def run_trial(
    configuration,
    disturbance_type,
    target_name,
    target_indices,
    magnitude,
    duration,
    offset,
    save_trace=False
):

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

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(n)
    ]

    activation_vector = [
        activation_weight
        if pathway == "all" or i == 0
        else 0.0
        for i in range(n)
    ]

    target_mask = [
        i in target_indices
        for i in range(n)
    ]

    activation_start = baseline_steps

    activation_end = (
        activation_start + activation_steps
    )

    disturbance_start = (
        activation_end
        + retention_steps
        + offset
    )

    disturbance_end = (
        disturbance_start + duration
    )

    total_steps = (
        disturbance_end + recovery_steps
    )

    spikes = np.zeros(
        (total_steps, n),
        dtype=np.int8
    )

    potentials = (
        np.zeros((total_steps, n))
        if save_trace
        else None
    )

    previous_spikes = [0] * n

    reference_spikes = [0] * n
    reference_potentials = [0.0] * n

    maximum_potential_error = 0.0
    maximum_current_error = 0.0

    spike_mismatches = 0

    dropped_spike_count = 0
    disturbed_neuron_steps = 0

    maximum_unintended_inhibition = 0.0
    maximum_post_activation_input = 0.0

    seen_states = {}

    exact_active_cycle = 0
    exact_cycle_period = np.nan
    exact_cycle_start = np.nan

    cycle_found = False

    for t in range(total_steps):

        #one timestep delay for activation spikes
        activation_active = (
            activation_start <= t - 1
            < activation_end
        )

        disturbance_active = (
            disturbance_start <= t
            < disturbance_end
        )

        transmitted = previous_spikes.copy()

        reference_transmitted = (
            reference_spikes.copy()
        )

        #block recurrent transmission
        if (
            disturbance_active
            and disturbance_type == "drop"
        ):

            for j in range(n):

                if target_mask[j]:

                    dropped_spike_count += (
                        transmitted[j]
                    )

                    transmitted[j] = 0

                    reference_transmitted[j] = 0

        next_spikes = [0] * n
        next_reference_spikes = [0] * n

        post_reset_state = [0.0] * n

        for i in range(n):

            external_current = (
                activation_vector[i]
                if activation_active
                else 0.0
            )

            inhibitory_current = 0.0

            if (
                disturbance_active
                and disturbance_type == "inhibition"
                and target_mask[i]
            ):

                inhibitory_current = -magnitude

            if disturbance_active and target_mask[i]:

                disturbed_neuron_steps += 1

            recurrent_current = sum(
                W[i][j] * transmitted[j]
                for j in range(n)
            )

            total_current = (
                external_current
                + recurrent_current
                + inhibitory_current
            )

            spike, potential = neurons[i].step(
                total_current,
                dt
            )

            spike = int(spike)

            next_spikes[i] = spike
            spikes[t, i] = spike

            if save_trace:

                potentials[t, i] = potential

            post_reset_state[i] = (
                reset_potential
                if spike
                else potential
            )

            #independent scalar reference
            reference_current = external_current

            for j in range(n):

                reference_current += (
                    W[i][j]
                    * reference_transmitted[j]
                )

            reference_current += (
                inhibitory_current
            )

            previous_v = reference_potentials[i]

            expected_v = (
                previous_v
                + alpha
                * (
                    -previous_v
                    + resistance
                    * reference_current
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            maximum_current_error = max(
                maximum_current_error,
                abs(total_current - reference_current)
            )

            maximum_potential_error = max(
                maximum_potential_error,
                abs(potential - expected_v)
            )

            spike_mismatches += int(
                spike != expected_spike
            )

            next_reference_spikes[i] = (
                expected_spike
            )

            reference_potentials[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

            #validate disturbance targeting
            if (
                not disturbance_active
                or not target_mask[i]
            ):

                maximum_unintended_inhibition = max(
                    maximum_unintended_inhibition,
                    abs(inhibitory_current)
                )

            if t >= activation_end + 1:

                maximum_post_activation_input = max(
                    maximum_post_activation_input,
                    abs(external_current)
                )

        previous_spikes = next_spikes

        reference_spikes = (
            next_reference_spikes
        )

        #detect exact recovery cycles
        if (
            t >= disturbance_end
            and not cycle_found
        ):

            state = (
                tuple(post_reset_state),
                tuple(next_spikes)
            )

            if state in seen_states:

                previous_t = seen_states[state]

                exact_cycle_period = (
                    t - previous_t
                )

                exact_cycle_start = (
                    previous_t - disturbance_end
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

    #measure pre-disturbance activity
    pre_spikes = spikes[
        disturbance_start - measurement_steps:
        disturbance_start
    ]

    pre_rates = firing_rates(pre_spikes)

    pre_network_rate = float(
        np.sum(pre_rates)
    )

    pre_active_neurons = int(
        np.sum(pre_rates > 0)
    )

    pre_activity = (
        np.sum(pre_spikes, axis=1) > 0
    )

    established_memory = int(
        np.all(pre_activity)
    )

    #measure activity during disturbance
    disturbance_spikes = spikes[
        disturbance_start:disturbance_end
    ]

    disturbance_activity = (
        np.sum(
            disturbance_spikes,
            axis=1
        ) > 0
    )

    disturbance_rates = firing_rates(
        disturbance_spikes
    )

    disturbance_network_rate = float(
        np.sum(disturbance_rates)
    )

    #measure post-disturbance activity
    recovery_spikes = spikes[
        disturbance_end:
    ]

    recovery_activity = (
        np.sum(
            recovery_spikes,
            axis=1
        ) > 0
    )

    final_spikes = recovery_spikes[
        -measurement_steps:
    ]

    final_rates = firing_rates(final_spikes)

    final_network_rate = float(
        np.sum(final_rates)
    )

    final_active_neurons = int(
        np.sum(final_rates > 0)
    )

    final_activity = (
        np.sum(final_spikes, axis=1) > 0
    )

    #classify memory outcome
    survived = int(
        established_memory
        and exact_active_cycle
    )

    rate_restored = int(
        survived
        and abs(
            final_network_rate
            - pre_network_rate
        ) < 1e-9
    )

    population_restored = int(
        survived
        and np.allclose(
            final_rates,
            pre_rates,
            atol=1e-9,
            rtol=0
        )
    )

    uninterrupted = int(
        survived
        and np.all(disturbance_activity)
        and np.all(recovery_activity)
    )

    if not established_memory:

        outcome = "initialization_failure"

    elif not survived:

        outcome = "memory_lost"

    elif not population_restored:

        outcome = "survived_altered"

    elif uninterrupted:

        outcome = "uninterrupted"

    else:

        outcome = "recovered"

    recovery_indices = np.flatnonzero(
        recovery_activity
    )

    first_recovery_spike = (
        (int(recovery_indices[0]) + 1) * dt
        if len(recovery_indices)
        else np.nan
    )

    combined_activity = np.concatenate([
        disturbance_activity,
        recovery_activity
    ])

    padded_pre = np.full(3, np.nan)
    padded_final = np.full(3, np.nan)

    padded_pre[:n] = pre_rates
    padded_final[:n] = final_rates

    result = {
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

        "disturbance_type":
            disturbance_type,

        "target":
            target_name,

        "target_neuron_count":
            len(target_indices),

        "magnitude":
            magnitude,

        "duration_steps":
            duration,

        "duration_seconds":
            duration * dt,

        "onset_offset":
            offset,

        "total_steps":
            total_steps,

        "established_memory":
            established_memory,

        "pre_network_rate":
            pre_network_rate,

        "pre_active_neurons":
            pre_active_neurons,

        "pre_m1_rate":
            padded_pre[0],

        "pre_m2_rate":
            padded_pre[1],

        "pre_m3_rate":
            padded_pre[2],

        "disturbance_network_rate":
            disturbance_network_rate,

        "disturbance_active_pct":
            100 * np.mean(disturbance_activity),

        "dropped_spike_count":
            dropped_spike_count,

        "survived":
            survived,

        "memory_lost":
            int(established_memory and not survived),

        "uninterrupted":
            uninterrupted,

        "rate_restored":
            rate_restored,

        "population_restored":
            population_restored,

        "outcome":
            outcome,

        "final_network_rate":
            final_network_rate,

        "final_active_neurons":
            final_active_neurons,

        "final_m1_rate":
            padded_final[0],

        "final_m2_rate":
            padded_final[1],

        "final_m3_rate":
            padded_final[2],

        "rate_retention_pct":
            (
                100 * final_network_rate
                / pre_network_rate

                if pre_network_rate > 0
                else np.nan
            ),

        "first_recovery_spike":
            first_recovery_spike,

        "exact_active_cycle":
            exact_active_cycle,

        "exact_cycle_period_steps":
            exact_cycle_period,

        "exact_cycle_start":
            exact_cycle_start,

        "longest_silent_gap":
            longest_silent_gap(combined_activity),

        "final_active_pct":
            100 * np.mean(final_activity),

        "baseline_spikes":
            int(np.sum(spikes[:baseline_steps])),

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "unintended_inhibition":
            maximum_unintended_inhibition,

        "post_activation_input":
            maximum_post_activation_input,

        "target_duration_error":
            abs(
                disturbed_neuron_steps
                - duration * len(target_indices)
            ),

        "maximum_individual_rate":
            float(
                max(
                    np.max(pre_rates),
                    np.max(final_rates),
                    np.max(disturbance_rates)
                )
            )
    }

    trace = None

    if save_trace:

        trace = {
            "time":
                (
                    np.arange(total_steps)
                    - disturbance_start
                ) * dt,

            "spikes":
                spikes,

            "potentials":
                potentials,

            "duration":
                duration * dt,

            "neurons":
                n
        }

    return result, trace


#construct trial plan
trial_plan = []

for configuration in configurations:

    candidate = configuration[0]

    n = candidates[candidate][1]

    for target_name, target_indices in get_targets(n):

        for duration in disturbance_durations:

            for offset in onset_offsets:

                for magnitude in inhibition_magnitudes:

                    trial_plan.append((
                        configuration,
                        "inhibition",
                        target_name,
                        target_indices,
                        magnitude,
                        duration,
                        offset
                    ))

                trial_plan.append((
                    configuration,
                    "drop",
                    target_name,
                    target_indices,
                    0.0,
                    duration,
                    offset
                ))


#calculate planned workload
planned_timesteps = sum(
    baseline_steps
    + activation_steps
    + retention_steps
    + trial[5]
    + trial[6]
    + recovery_steps

    for trial in trial_plan
)

print("=" * 100)
print("ACTIVE MEMORY DISTURBANCE TOLERANCE")
print("=" * 100)

print("Configurations:", len(configurations))
print("Planned trials:", len(trial_plan))
print("Planned timesteps:", planned_timesteps)


#execute trials
results = []
traces = {}

previous_config = None

for index, trial in enumerate(
    trial_plan,
    start=1
):

    (
        configuration,
        disturbance_type,
        target_name,
        target_indices,
        magnitude,
        duration,
        offset
    ) = trial

    config_id = configuration_id(configuration)

    if config_id != previous_config:

        print(
            f"Running {config_id} | "
            f"Trial {index}/{len(trial_plan)}",
            flush=True
        )

        previous_config = config_id

    save_trace = (
        config_id in representative_ids
        and duration == 10
        and offset == 0
        and target_name in ["M1", "all"]
        and (
            disturbance_type == "drop"
            or magnitude == 2.0
        )
    )

    result, trace = run_trial(
        *trial,
        save_trace=save_trace
    )

    results.append(result)

    if trace is not None:

        trace_key = (
            config_id,
            disturbance_type,
            target_name
        )

        traces[trace_key] = trace


#save raw results
write_csv(
    output_dir / "active_memory_trials.csv",
    results
)


#group trials for summaries
groups = {}

for row in results:

    key = (
        row["configuration"],
        row["disturbance_type"],
        row["target"],
        row["magnitude"],
        row["duration_steps"]
    )

    groups.setdefault(key, []).append(row)


#summarize phase robustness
summary = []

for key, rows in groups.items():

    first = rows[0]

    surviving_rows = [
        row for row in rows
        if row["survived"]
    ]

    summary.append({
        "configuration":
            first["configuration"],

        "candidate":
            first["candidate"],

        "disturbance_type":
            first["disturbance_type"],

        "target":
            first["target"],

        "magnitude":
            first["magnitude"],

        "duration_steps":
            first["duration_steps"],

        "duration_seconds":
            first["duration_seconds"],

        "trials":
            len(rows),

        "surviving_trials":
            len(surviving_rows),

        "survival_pct":
            100 * np.mean([
                row["survived"]
                for row in rows
            ]),

        "robust_survival":
            int(
                all(
                    row["survived"]
                    for row in rows
                )
            ),

        "phase_sensitive":
            int(
                0 < len(surviving_rows)
                < len(rows)
            ),

        "uninterrupted_pct":
            100 * np.mean([
                row["uninterrupted"]
                for row in rows
            ]),

        "population_restored_pct":
            100 * np.mean([
                row["population_restored"]
                for row in rows
            ]),

        "mean_rate_retention_pct":
            finite_mean([
                row["rate_retention_pct"]
                for row in rows
            ]),

        "mean_disturbance_network_rate":
            finite_mean([
                row["disturbance_network_rate"]
                for row in rows
            ]),

        "mean_cycle_recovery_time":
            finite_mean([
                row["exact_cycle_start"]
                for row in surviving_rows
            ]),

        "maximum_cycle_recovery_time":
            max(
                [
                    row["exact_cycle_start"]
                    for row in surviving_rows
                ],
                default=np.nan
            ),

        "maximum_silent_gap":
            max(
                row["longest_silent_gap"]
                for row in rows
            )
    })


write_csv(
    output_dir / "active_memory_summary.csv",
    summary
)


#configuration performance
performance = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    config_rows = [
        row for row in results
        if row["configuration"] == config_id
    ]

    config_summary = [
        row for row in summary
        if row["configuration"] == config_id
    ]

    row = {
        "configuration": config_id,
        "neurons": config_rows[0]["neurons"]
    }

    for disturbance_type in ["inhibition", "drop"]:

        for scope in ["individual", "all"]:

            def matches_scope(item):

                if scope == "all":

                    return item["target"] == "all"

                return (
                    item["target"] != "all"
                    or config_rows[0]["neurons"] == 1
                )

            selected = [
                item for item in config_rows
                if (
                    item["disturbance_type"]
                    == disturbance_type

                    and matches_scope(item)

                    and (
                        disturbance_type == "drop"
                        or item["magnitude"] > 0
                    )
                )
            ]

            prefix = f"{disturbance_type}_{scope}"

            row[f"{prefix}_trials"] = len(selected)

            row[f"{prefix}_survival_pct"] = (
                100 * finite_mean([
                    item["survived"]
                    for item in selected
                ])
            )

            row[f"{prefix}_restoration_pct"] = (
                100 * finite_mean([
                    item["population_restored"]
                    for item in selected
                ])
            )

            row[f"{prefix}_uninterrupted_pct"] = (
                100 * finite_mean([
                    item["uninterrupted"]
                    for item in selected
                ])
            )

            #find strongest inhibition survived at every duration
            if disturbance_type == "inhibition":

                robust_magnitudes = []

                for magnitude in inhibition_magnitudes:

                    selected_summary = [
                        item for item in config_summary
                        if (
                            item["disturbance_type"]
                            == disturbance_type

                            and matches_scope(item)

                            and item["magnitude"]
                            == magnitude
                        )
                    ]

                    if (
                        selected_summary
                        and all(
                            item["robust_survival"]
                            for item in selected_summary
                        )
                    ):

                        robust_magnitudes.append(
                            magnitude
                        )

                row[
                    f"{prefix}_maximum_robust_magnitude"
                ] = max(
                    robust_magnitudes,
                    default=0.0
                )

            #find longest dropped transmission survived
            else:

                robust_durations = []

                for duration in disturbance_durations:

                    selected_summary = [
                        item for item in config_summary
                        if (
                            item["disturbance_type"]
                            == disturbance_type

                            and matches_scope(item)

                            and item["duration_steps"]
                            == duration
                        )
                    ]

                    if (
                        selected_summary
                        and all(
                            item["robust_survival"]
                            for item in selected_summary
                        )
                    ):

                        robust_durations.append(
                            duration * dt
                        )

                row[
                    f"{prefix}_maximum_robust_duration"
                ] = max(
                    robust_durations,
                    default=0.0
                )

    row["phase_sensitive_conditions"] = sum(
        item["phase_sensitive"]
        for item in config_summary
    )

    row["altered_survival_trials"] = sum(
        item["outcome"] == "survived_altered"
        for item in config_rows
    )

    row["maximum_cycle_recovery_time"] = max(
        [
            item["exact_cycle_start"]
            for item in config_rows
            if item["survived"]
        ],
        default=np.nan
    )

    performance.append(row)


write_csv(
    output_dir / "active_memory_performance.csv",
    performance
)


#validate results
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

validation_keys = [
    "baseline_spikes",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "unintended_inhibition",
    "post_activation_input",
    "target_duration_error"
]

for key in validation_keys:

    maximum = max(
        row[key]
        for row in results
    )

    print(f"Maximum {key}: {maximum:.12g}")

    assert maximum < 1e-9


initialization_failures = sum(
    not row["established_memory"]
    for row in results
)

print(
    "Memory initialization failures:",
    initialization_failures
)

assert initialization_failures == 0


#zero inhibition controls
controls = [
    row for row in results
    if (
        row["disturbance_type"] == "inhibition"
        and row["magnitude"] == 0
    )
]

control_failures = sum(
    not row["survived"]
    or not row["population_restored"]
    or not row["uninterrupted"]

    for row in controls
)

print("Zero-inhibition controls:", len(controls))
print("Control failures:", control_failures)

assert control_failures == 0


#validate outcome consistency
outcome_errors = sum(
    row["survived"] + row["memory_lost"] != 1
    for row in results
)

print("Outcome errors:", outcome_errors)

assert outcome_errors == 0


#validate self-recurrent inhibition predictions
self_recurrent_errors = 0

for row in results:

    if (
        row["architecture"] == "self_recurrent"
        and row["disturbance_type"] == "inhibition"
    ):

        expected_potential = (
            alpha
            * (
                row["recurrent_weight"]
                - row["magnitude"]
            )
        )

        predicted_survival = int(
            expected_potential >= threshold
        )

        self_recurrent_errors += int(
            row["survived"]
            != predicted_survival
        )

print(
    "Self-recurrent prediction errors:",
    self_recurrent_errors
)

assert self_recurrent_errors == 0


#validate single-neuron transmission drops
self_drop_errors = sum(
    row["survived"]

    for row in results

    if (
        row["architecture"] == "self_recurrent"
        and row["disturbance_type"] == "drop"
    )
)

print(
    "Self-recurrent drop prediction errors:",
    self_drop_errors
)

assert self_drop_errors == 0


maximum_rate = max(
    row["maximum_individual_rate"]
    for row in results
)

print("Maximum individual rate:", maximum_rate)

assert maximum_rate <= maximum_frequency + 1e-9

assert len(results) == len(trial_plan)

assert all(
    row["trials"] == len(onset_offsets)
    for row in summary
)

print("Trial rows:", len(results))
print("Summary rows:", len(summary))
print("Performance rows:", len(performance))

print("All validation checks passed")


#overall outcomes
print("\n" + "=" * 100)
print("OVERALL OUTCOMES")
print("=" * 100)

for outcome in [
    "uninterrupted",
    "recovered",
    "survived_altered",
    "memory_lost"
]:

    count = sum(
        row["outcome"] == outcome
        for row in results
    )

    print(f"{outcome}: {count}")


#inhibition performance
print("\n" + "=" * 100)
print("INHIBITION PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        f"Individual survival="
        f"{row['inhibition_individual_survival_pct']:.2f}% | "
        f"All survival="
        f"{row['inhibition_all_survival_pct']:.2f}% | "
        f"Individual max="
        f"{row['inhibition_individual_maximum_robust_magnitude']:.3f} | "
        f"All max="
        f"{row['inhibition_all_maximum_robust_magnitude']:.3f}"
    )


#dropped transmission performance
print("\n" + "=" * 100)
print("DROPPED TRANSMISSION PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        f"Individual survival="
        f"{row['drop_individual_survival_pct']:.2f}% | "
        f"All survival="
        f"{row['drop_all_survival_pct']:.2f}% | "
        f"Individual max="
        f"{row['drop_individual_maximum_robust_duration']:.3f}s | "
        f"All max="
        f"{row['drop_all_maximum_robust_duration']:.3f}s"
    )


#recovery performance
print("\n" + "=" * 100)
print("RECOVERY PERFORMANCE")
print("=" * 100)

for row in performance:

    print(
        f"{row['configuration']:22s} | "
        f"Phase-sensitive="
        f"{row['phase_sensitive_conditions']} | "
        f"Altered survival="
        f"{row['altered_survival_trials']} | "
        f"Max cycle recovery="
        f"{row['maximum_cycle_recovery_time']:.3f}s"
    )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 inhibition survival comparison
labels = [
    row["configuration"]
    for row in performance
]

x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(16, 7))

ax.bar(
    x - 0.2,
    [
        row["inhibition_individual_survival_pct"]
        for row in performance
    ],
    width=0.4,
    label="Individual neuron"
)

ax.bar(
    x + 0.2,
    [
        row["inhibition_all_survival_pct"]
        for row in performance
    ],
    width=0.4,
    label="Entire population"
)

ax.set_xticks(x, labels, rotation=90)
ax.set_ylabel("Memory survival (%)")
ax.set_ylim(0, 105)
ax.set_title("Memory survival under temporary inhibition")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "01_inhibition_survival.png"
)


#graph 2 robust inhibition magnitude
fig, ax = plt.subplots(figsize=(16, 7))

ax.bar(
    x - 0.2,
    [
        row[
            "inhibition_individual_maximum_robust_magnitude"
        ]
        for row in performance
    ],
    width=0.4,
    label="Individual neuron"
)

ax.bar(
    x + 0.2,
    [
        row[
            "inhibition_all_maximum_robust_magnitude"
        ]
        for row in performance
    ],
    width=0.4,
    label="Entire population"
)

ax.set_xticks(x, labels, rotation=90)
ax.set_ylabel("Maximum tested robust inhibition")
ax.set_title("Robust inhibition tolerance")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "02_robust_inhibition.png"
)


#graph 3 dropped transmission survival
fig, ax = plt.subplots(figsize=(16, 7))

ax.bar(
    x - 0.2,
    [
        row["drop_individual_survival_pct"]
        for row in performance
    ],
    width=0.4,
    label="Individual neuron"
)

ax.bar(
    x + 0.2,
    [
        row["drop_all_survival_pct"]
        for row in performance
    ],
    width=0.4,
    label="Entire population"
)

ax.set_xticks(x, labels, rotation=90)
ax.set_ylabel("Memory survival (%)")
ax.set_ylim(0, 105)
ax.set_title("Memory survival under dropped transmission")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "03_dropped_transmission_survival.png"
)


#graph 4 inhibition survival heatmaps
heatmap_ids = [
    "A1_single_2.500",
    "D1_all_2.500",
    "D2_all_2.500",
    "D3_single_2.500"
]

fig, axes = plt.subplots(
    2, 4,
    figsize=(19, 10)
)

for column, config_id in enumerate(heatmap_ids):

    for row_index, scope in enumerate([
        "individual",
        "all"
    ]):

        ax = axes[row_index, column]

        matrix = np.zeros((
            len(inhibition_magnitudes),
            len(disturbance_durations)
        ))

        for i, magnitude in enumerate(
            inhibition_magnitudes
        ):

            for j, duration in enumerate(
                disturbance_durations
            ):

                selected = [
                    item for item in summary

                    if (
                        item["configuration"]
                        == config_id

                        and item["disturbance_type"]
                        == "inhibition"

                        and item["magnitude"]
                        == magnitude

                        and item["duration_steps"]
                        == duration

                        and (
                            (
                                scope == "all"
                                and item["target"] == "all"
                            )

                            or (
                                scope == "individual"
                                and (
                                    item["target"] != "all"
                                    or config_id.startswith("A")
                                )
                            )
                        )
                    )
                ]

                matrix[i, j] = min(
                    [
                        item["survival_pct"]
                        for item in selected
                    ],
                    default=np.nan
                )

        image = ax.imshow(
            matrix,
            aspect="auto",
            vmin=0,
            vmax=100
        )

        ax.set_xticks(
            range(len(disturbance_durations)),
            [
                round(duration * dt * 1000)
                for duration in disturbance_durations
            ],
            rotation=90
        )

        ax.set_yticks(
            range(len(inhibition_magnitudes)),
            inhibition_magnitudes
        )

        ax.set_title(
            f"{config_id}\n{scope}"
        )

        ax.set_xlabel("Duration (ms)")
        ax.set_ylabel("Inhibition magnitude")

        fig.colorbar(
            image,
            ax=ax,
            label="Worst-target survival (%)"
        )

save_graph(
    fig,
    "04_inhibition_survival_heatmaps.png"
)


#graph 5 representative spike traces
trace_ids = [
    "A1_single_2.500",
    "D1_all_2.500",
    "D2_all_2.500",
    "D3_single_2.500"
]

fig, axes = plt.subplots(
    len(trace_ids),
    2,
    figsize=(15, 11),
    squeeze=False
)

for row_index, config_id in enumerate(trace_ids):

    for column, disturbance_type in enumerate([
        "inhibition",
        "drop"
    ]):

        ax = axes[row_index, column]

        target = (
            "all"
            if config_id.startswith("A")
            else "M1"
        )

        trace = traces[(
            config_id,
            disturbance_type,
            target
        )]

        for neuron in range(trace["neurons"]):

            times = trace["time"][
                trace["spikes"][:, neuron] == 1
            ]

            ax.eventplot(
                times,
                lineoffsets=neuron + 1,
                linelengths=0.7
            )

        ax.axvspan(
            0,
            trace["duration"],
            alpha=0.2,
            label="Disturbance"
        )

        ax.set_xlim(-0.32, 1.28)

        ax.set_yticks(
            range(1, trace["neurons"] + 1),
            [
                f"M{i + 1}"
                for i in range(trace["neurons"])
            ]
        )

        ax.set_title(
            f"{config_id} | {disturbance_type}"
        )

        ax.set_xlabel("Time relative to disturbance (s)")

save_graph(
    fig,
    "05_representative_spike_traces.png"
)


#graph 6 population restoration
fig, ax = plt.subplots(figsize=(16, 7))

ax.bar(
    x - 0.2,
    [
        row["inhibition_individual_restoration_pct"]
        for row in performance
    ],
    width=0.4,
    label="Individual inhibition"
)

ax.bar(
    x + 0.2,
    [
        row["drop_individual_restoration_pct"]
        for row in performance
    ],
    width=0.4,
    label="Individual transmission drop"
)

ax.set_xticks(x, labels, rotation=90)
ax.set_ylabel("Original population activity restored (%)")
ax.set_ylim(0, 105)
ax.set_title("Restoration of original memory activity")
ax.legend()
ax.grid(axis="y", alpha=0.3)

save_graph(
    fig,
    "06_population_restoration.png"
)


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
