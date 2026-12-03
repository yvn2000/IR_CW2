
import csv
import sys
from pathlib import Path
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
retention_steps = 40
observation_steps = 120
measurement_steps = 60

reset_currents = [
    0, 1.22, 1.35, 1.65, 2.0, 3.25
]

reset_weights = [
    0, 0.125, 0.25, 0.5, 1, 2, 3,
    3.25, 3.375, 3.5, 3.875, 4,
    4.5, 4.875, 5, 6, 8, 10
]

reset_durations = [
    1, 2, 3, 5, 10, 20
]

reactivation_delays = [
    0, 1, 2, 3, 5, 10, 20, 40
]

reactivation_counts = [
    2, 3, 5, 10
]

reactivation_intervals = [
    1, 2, 3
]


#candidate definitions
configurations = [
    ("A1", 1, 3.25, 2.50),
    ("D3", 3, 3.25, 2.25),
    ("D3", 3, 3.25, 2.50),
    ("D3", 3, 3.25, 2.75),
    ("D4", 3, 3.50, 2.50),
    ("D5", 3, 4.00, 2.50)
]


#configuration identifier
def configuration_id(configuration):

    candidate, n, recurrent_weight, activation_weight = (
        configuration
    )

    return f"{candidate}_single_{activation_weight:.3f}"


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


#construct recurrent connections
def build_matrix(n, weight):

    if n == 1:

        return [[weight]]

    return [
        [
            weight if i != j else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]


#simulate reset and optional reactivation
def run_trial(
    configuration,
    reset_current,
    reset_weight,
    reset_duration,
    reactivation_delay=None,
    reactivation_count=10,
    reactivation_interval=1,
    save_trace=False
):

    candidate, n, recurrent_weight, activation_weight = (
        configuration
    )

    W = build_matrix(n, recurrent_weight)

    #the final neuron is the reset neuron
    reset_index = n

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(n + 1)
    ]

    activation_start = baseline_steps

    activation_end = (
        activation_start + activation_steps
    )

    reset_start = (
        activation_end + retention_steps
    )

    reset_end = reset_start + reset_duration

    #allow the final reset spike to propagate
    reset_effect_end = reset_end + 1

    reactivation_start = None
    reactivation_end = None

    if reactivation_delay is not None:

        reactivation_start = (
            reset_effect_end
            + reactivation_delay
        )

        reactivation_end = (
            reactivation_start
            + (reactivation_count - 1)
            * reactivation_interval
            + 1
        )

        total_steps = (
            reactivation_end
            + 1
            + observation_steps
        )

    else:

        total_steps = (
            reset_effect_end
            + observation_steps
        )

    marker_spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    marker_spikes[
        activation_start:activation_end
    ] = 1

    if reactivation_start is not None:

        marker_spikes[
            reactivation_start:reactivation_end:
            reactivation_interval
        ] = 1

    spikes = np.zeros(
        (total_steps, n + 1),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, n + 1)
    )

    post_reset_potentials = np.zeros(
        (total_steps, n + 1)
    )

    previous_spikes = [0] * (n + 1)

    reference_spikes = [0] * (n + 1)

    reference_potentials = [0.0] * (n + 1)

    potential_error = 0.0
    current_error = 0.0
    spike_mismatches = 0

    unintended_reset_current = 0.0
    unintended_marker_current = 0.0

    for t in range(total_steps):

        marker_input = (
            int(marker_spikes[t - 1])
            if t > 0
            else 0
        )

        reset_active = (
            reset_start <= t < reset_end
        )

        next_spikes = [0] * (n + 1)
        next_reference_spikes = [0] * (n + 1)

        for i in range(n + 1):

            if i == reset_index:

                current = (
                    reset_current
                    if reset_active
                    else 0.0
                )

                reference_current = current

                if not reset_active:

                    unintended_reset_current = max(
                        unintended_reset_current,
                        abs(current)
                    )

            else:

                marker_current = (
                    activation_weight * marker_input
                    if i == 0
                    else 0.0
                )

                recurrent_current = sum(
                    W[i][j] * previous_spikes[j]
                    for j in range(n)
                )

                inhibitory_current = (
                    -reset_weight
                    * previous_spikes[reset_index]
                )

                current = (
                    marker_current
                    + recurrent_current
                    + inhibitory_current
                )

                reference_current = marker_current

                for j in range(n):

                    reference_current += (
                        W[i][j]
                        * reference_spikes[j]
                    )

                reference_current -= (
                    reset_weight
                    * reference_spikes[reset_index]
                )

                if marker_input == 0 or i != 0:

                    unintended_marker_current = max(
                        unintended_marker_current,
                        abs(marker_current)
                    )

            spike, potential = neurons[i].step(
                current,
                dt
            )

            spike = int(spike)

            spikes[t, i] = spike
            potentials[t, i] = potential

            next_spikes[i] = spike

            post_reset_potentials[t, i] = (
                reset_potential
                if spike
                else potential
            )

            #independent scalar reference
            previous_v = reference_potentials[i]

            expected_v = (
                previous_v
                + alpha
                * (
                    -previous_v
                    + resistance * reference_current
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            potential_error = max(
                potential_error,
                abs(potential - expected_v)
            )

            current_error = max(
                current_error,
                abs(current - reference_current)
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

        previous_spikes = next_spikes
        reference_spikes = next_reference_spikes

    #separate memory and reset activity
    memory_spikes = spikes[:, :n]

    reset_spikes = spikes[:, reset_index]

    memory_activity = (
        np.sum(memory_spikes, axis=1) > 0
    )

    pre_spikes = memory_spikes[
        reset_start - 20:reset_start
    ]

    pre_rates = (
        np.mean(pre_spikes, axis=0) / dt
    )

    established_memory = int(
        np.all(
            np.sum(pre_spikes, axis=1) > 0
        )
    )

    reset_indices = np.flatnonzero(
        reset_spikes[reset_start:reset_end]
    )

    reset_spike_count = len(reset_indices)

    first_reset_latency = (
        (reset_indices[0] + 1) * dt
        if reset_spike_count
        else np.nan
    )

    #find first silent population timestep
    silence_indices = np.flatnonzero(
        ~memory_activity[
            reset_start:reset_effect_end
        ]
    )

    first_silence_latency = (
        (silence_indices[0] + 1) * dt
        if len(silence_indices)
        else np.nan
    )

    #measure final activity
    final_spikes = memory_spikes[
        -measurement_steps:
    ]

    final_rates = (
        np.mean(final_spikes, axis=0) / dt
    )

    final_network_rate = float(
        np.sum(final_rates)
    )

    #check exact active recurrent cycles
    seen_states = {}

    exact_active_cycle = 0
    cycle_period = np.nan

    cycle_start = (
        reactivation_end + 1
        if reactivation_end is not None
        else reset_effect_end
    )

    for t in range(cycle_start, total_steps):

        state = (
            tuple(post_reset_potentials[t, :n]),
            tuple(spikes[t, :n])
        )

        if state in seen_states:

            previous_t = seen_states[state]

            cycle_period = t - previous_t

            exact_active_cycle = int(
                np.any(
                    memory_spikes[
                        previous_t + 1:t + 1
                    ]
                )
            )

            break

        seen_states[state] = t

    #verify reset before another marker arrives
    if reactivation_start is None:

        reset_check_end = total_steps

    else:

        #include the source spike timestep
        #before its delayed input reaches memory
        reset_check_end = reactivation_start + 1

    reset_check = memory_spikes[
        reset_effect_end - 1:reset_check_end
    ]

    reset_check_potentials = post_reset_potentials[
        reset_check_end - 1,
        :n
    ]

    #silent subthreshold neurons cannot restart
    #without further external excitation
    reset_success = int(
        established_memory
        and not np.any(reset_check)
        and np.all(
            reset_check_potentials < threshold
        )
    )

    #measure residual inhibition
    minimum_memory_potential = float(
        np.min(
            post_reset_potentials[
                reset_start:reset_effect_end,
                :n
            ]
        )
    )

    potential_after_reset = float(
        np.min(
            post_reset_potentials[
                reset_effect_end - 1,
                :n
            ]
        )
    )

    final_maximum_absolute_potential = float(
        np.max(
            np.abs(
                post_reset_potentials[-1, :n]
            )
        )
    )

    reactivation_success = np.nan
    reactivation_latency = np.nan
    reactivation_input_spikes = np.nan
    potential_before_reactivation = np.nan
    original_rates_restored = np.nan

    if reactivation_start is not None:

        potential_before_reactivation = float(
            post_reset_potentials[
                reactivation_start,
                0
            ]
        )

        new_activity = np.flatnonzero(
            memory_activity[
                reactivation_start + 1:
            ]
        )

        if len(new_activity):

            first_new_spike = (
                reactivation_start
                + 1
                + new_activity[0]
            )

            reactivation_latency = (
                first_new_spike
                - reactivation_start
            ) * dt

            reactivation_input_spikes = int(
                np.sum(
                    marker_spikes[
                        reactivation_start:
                        first_new_spike
                    ]
                )
            )

        reactivation_success = int(
            reset_success
            and exact_active_cycle
        )

        original_rates_restored = int(
            reactivation_success
            and np.allclose(
                pre_rates,
                final_rates,
                atol=1e-9,
                rtol=0
            )
        )

    result = {
        "configuration":
            configuration_id(configuration),

        "candidate": candidate,
        "neurons": n,

        "recurrent_weight":
            recurrent_weight,

        "activation_weight":
            activation_weight,

        "reset_current":
            reset_current,

        "reset_weight":
            reset_weight,

        "reset_duration_steps":
            reset_duration,

        "reset_duration_seconds":
            reset_duration * dt,

        "total_steps":
            total_steps,

        "established_memory":
            established_memory,

        "pre_network_rate":
            float(np.sum(pre_rates)),

        "reset_spike_count":
            reset_spike_count,

        "reset_stimulus_rate":
            reset_spike_count
            / (reset_duration * dt),

        "first_reset_latency":
            first_reset_latency,

        "first_silence_latency":
            first_silence_latency,

        "reset_success":
            reset_success,

        "minimum_memory_potential":
            minimum_memory_potential,

        "potential_after_reset":
            potential_after_reset,

        "final_maximum_absolute_potential":
            final_maximum_absolute_potential,

        "final_network_rate":
            final_network_rate,

        "exact_active_cycle":
            exact_active_cycle,

        "cycle_period_steps":
            cycle_period,

        "reactivation_delay_steps":
            reactivation_delay,

        "reactivation_delay_seconds":
            (
                reactivation_delay * dt
                if reactivation_delay is not None
                else np.nan
            ),

        "reactivation_count":
            reactivation_count
            if reactivation_start is not None
            else 0,

        "reactivation_interval_steps":
            reactivation_interval
            if reactivation_start is not None
            else 0,

        "reactivation_success":
            reactivation_success,

        "reactivation_latency":
            reactivation_latency,

        "reactivation_input_spikes":
            reactivation_input_spikes,

        "potential_before_reactivation":
            potential_before_reactivation,

        "original_rates_restored":
            original_rates_restored,

        "baseline_spikes":
            int(np.sum(spikes[:baseline_steps])),

        "potential_error":
            potential_error,

        "current_error":
            current_error,

        "spike_mismatches":
            spike_mismatches,

        "unintended_reset_current":
            unintended_reset_current,

        "unintended_marker_current":
            unintended_marker_current,

        "reset_spikes_outside_stimulus":
            int(
                np.sum(reset_spikes[:reset_start])
                + np.sum(reset_spikes[reset_end:])
            ),

        "maximum_individual_rate":
            float(
                max(
                    np.max(pre_rates),
                    np.max(final_rates),
                    reset_spike_count
                    / (reset_duration * dt)
                )
            )
    }

    trace = None

    if save_trace:

        trace = {
            "time":
                (np.arange(total_steps) - reset_start)
                * dt,

            "spikes":
                spikes,

            "potentials":
                potentials,

            "marker_spikes":
                marker_spikes,

            "reset_duration":
                reset_duration * dt,

            "reactivation_time":
                (
                    (reactivation_start - reset_start)
                    * dt
                    if reactivation_start is not None
                    else np.nan
                ),

            "neurons":
                n
        }

    return result, trace


#experiment a
print("=" * 100)
print("NEURAL MEMORY RESET")
print("=" * 100)

planned_reset_trials = (
    len(configurations)
    * len(reset_currents)
    * len(reset_weights)
    * len(reset_durations)
)

print("Configurations:", len(configurations))
print("Planned reset trials:", planned_reset_trials)

reset_results = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    print(
        f"Experiment A | {config_id}",
        flush=True
    )

    for current in reset_currents:

        for weight in reset_weights:

            for duration in reset_durations:

                result, _ = run_trial(
                    configuration,
                    current,
                    weight,
                    duration
                )

                reset_results.append(result)

write_csv(
    "memory_reset_trials.csv",
    reset_results
)


#summarize minimum successful reset duration
groups = defaultdict(list)

for row in reset_results:

    key = (
        row["configuration"],
        row["reset_current"],
        row["reset_weight"]
    )

    groups[key].append(row)

reset_summary = []

for key, rows in groups.items():

    successful = [
        row for row in rows
        if row["reset_success"]
    ]

    fastest = min(
        successful,
        key=lambda row: row["reset_duration_steps"],
        default=None
    )

    reset_summary.append({
        "configuration": key[0],
        "reset_current": key[1],
        "reset_weight": key[2],

        "trials": len(rows),

        "successful_trials":
            len(successful),

        "success_pct":
            100 * len(successful) / len(rows),

        "minimum_successful_duration_steps":
            (
                fastest["reset_duration_steps"]
                if fastest is not None
                else np.nan
            ),

        "minimum_successful_duration":
            (
                fastest["reset_duration_seconds"]
                if fastest is not None
                else np.nan
            ),

        "minimum_reset_spikes":
            min(
                [
                    row["reset_spike_count"]
                    for row in successful
                ],
                default=np.nan
            ),

        "fastest_reset_latency":
            min(
                [
                    row["first_silence_latency"]
                    for row in successful
                ],
                default=np.nan
            ),

        "least_negative_post_reset_potential":
            max(
                [
                    row["potential_after_reset"]
                    for row in successful
                ],
                default=np.nan
            )
    })

write_csv(
    "memory_reset_summary.csv",
    reset_summary
)


#select representative successful reset parameters
selected_resets = []

for configuration in configurations:

    config_id = configuration_id(configuration)

    successful = [
        row for row in reset_results
        if (
            row["configuration"] == config_id
            and row["reset_success"]
        )
    ]

    if not successful:

        raise RuntimeError(
            f"No successful reset for {config_id}"
        )

    #smallest effective weight
    weakest = min(
        successful,
        key=lambda row: (
            row["reset_weight"],
            row["reset_duration_steps"],
            -row["reset_current"]
        )
    )

    #shortest effective stimulus
    fastest = min(
        successful,
        key=lambda row: (
            row["reset_duration_steps"],
            row["reset_weight"],
            -row["reset_current"]
        )
    )

    #strong reset using a short stimulus
    strong_short = min(
        [
            row for row in successful
            if row["reset_weight"] == max(reset_weights)
        ],
        key=lambda row: (
            row["reset_duration_steps"],
            -row["reset_current"]
        )
    )

    #strong reset using a prolonged stimulus
    strong_long = max(
        successful,
        key=lambda row: (
            row["reset_weight"],
            row["reset_duration_steps"],
            row["reset_current"]
        )
    )

    #include a slower reset neuron
    slow_reset = min(
        successful,
        key=lambda row: (
            row["reset_current"],
            row["reset_weight"],
            row["reset_duration_steps"]
        )
    )

    unique = {}

    for label, row in [
        ("weakest", weakest),
        ("fastest", fastest),
        ("strong_short", strong_short),
        ("strong_long", strong_long),
        ("slow_reset", slow_reset)
    ]:

        key = (
            row["reset_current"],
            row["reset_weight"],
            row["reset_duration_steps"]
        )

        if key in unique:

            unique[key]["selection"] += f"+{label}"

        else:

            unique[key] = {
                "configuration": config_id,
                "selection": label,
                "reset_current": key[0],
                "reset_weight": key[1],
                "reset_duration_steps": key[2]
            }

    selected_resets.extend(unique.values())

write_csv(
    "memory_reset_selected.csv",
    selected_resets
)


#experiment b
configuration_lookup = {
    configuration_id(configuration): configuration
    for configuration in configurations
}

reactivation_results = []
traces = {}

planned_reactivation_trials = (
    len(selected_resets)
    * len(reactivation_delays)
    * len(reactivation_counts)
    * len(reactivation_intervals)
)

print("\nSelected reset settings:", len(selected_resets))

print(
    "Planned reactivation trials:",
    planned_reactivation_trials
)

for setting in selected_resets:

    config_id = setting["configuration"]

    configuration = configuration_lookup[config_id]

    print(
        f"Experiment B | {config_id} | "
        f"{setting['selection']}",
        flush=True
    )

    for delay in reactivation_delays:

        for count in reactivation_counts:

            for interval in reactivation_intervals:

                save_trace = (
                    config_id == "D3_single_2.500"
                    and delay == 0
                    and count == 10
                    and interval == 1
                )

                result, trace = run_trial(
                    configuration,
                    setting["reset_current"],
                    setting["reset_weight"],
                    setting["reset_duration_steps"],
                    reactivation_delay=delay,
                    reactivation_count=count,
                    reactivation_interval=interval,
                    save_trace=save_trace
                )

                reactivation_results.append({
                    "selection":
                        setting["selection"],
                    **result
                })

                if trace is not None:

                    traces[setting["selection"]] = trace

write_csv(
    "memory_reactivation_trials.csv",
    reactivation_results
)


#summarize reactivation
reactivation_groups = defaultdict(list)

for row in reactivation_results:

    key = (
        row["configuration"],
        row["selection"],
        row["reactivation_delay_steps"]
    )

    reactivation_groups[key].append(row)

reactivation_summary = []

for key, rows in reactivation_groups.items():

    successful = [
        row for row in rows
        if row["reactivation_success"]
    ]

    strong_reference = [
        row for row in rows
        if (
            row["reactivation_count"] == 10
            and row["reactivation_interval_steps"] == 1
        )
    ][0]

    reactivation_summary.append({
        "configuration": key[0],
        "selection": key[1],
        "delay_steps": key[2],
        "delay_seconds": key[2] * dt,

        "trials": len(rows),

        "successful_trials":
            len(successful),

        "reactivation_success_pct":
            100 * len(successful) / len(rows),

        "original_rates_restored_pct":
            100 * np.mean([
                row["original_rates_restored"]
                for row in rows
            ]),

        "minimum_successful_spike_count":
            min(
                [
                    row["reactivation_count"]
                    for row in successful
                ],
                default=np.nan
            ),

        "mean_successful_latency":
            (
                float(np.mean([
                    row["reactivation_latency"]
                    for row in successful
                ]))
                if successful
                else np.nan
            ),

        "strong_reference_success":
            strong_reference["reactivation_success"],

        "strong_reference_latency":
            strong_reference["reactivation_latency"],

        "potential_before_reactivation":
            strong_reference[
                "potential_before_reactivation"
            ]
    })

write_csv(
    "memory_reactivation_summary.csv",
    reactivation_summary
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

all_results = (
    reset_results + reactivation_results
)

validation_keys = [
    "baseline_spikes",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "unintended_reset_current",
    "unintended_marker_current",
    "reset_spikes_outside_stimulus"
]

for key in validation_keys:

    maximum = max(
        row[key] for row in all_results
    )

    print(f"Maximum {key}: {maximum:.12g}")

    assert maximum < 1e-9

initialization_failures = sum(
    not row["established_memory"]
    for row in all_results
)

print(
    "Memory initialization failures:",
    initialization_failures
)

assert initialization_failures == 0


#validate zero reset controls
controls = [
    row for row in reset_results
    if (
        row["reset_current"] == 0
        or row["reset_weight"] == 0
    )
]

control_failures = sum(
    row["reset_success"]
    or not row["exact_active_cycle"]
    for row in controls
)

print("Zero reset controls:", len(controls))
print("Control failures:", control_failures)

assert control_failures == 0


#validate theoretical reset boundaries
theoretical_errors = 0
boundary_cases = 0

for row in reset_results:

    if row["reset_spike_count"] == 0:

        predicted_reset = 0

    else:

        incoming_connections = (
            1 if row["neurons"] == 1
            else row["neurons"] - 1
        )

        predicted_potential = alpha * (
            incoming_connections
            * row["recurrent_weight"]
            - row["reset_weight"]
        )

        #exclude exact threshold rounding cases
        if abs(
            predicted_potential - threshold
        ) < 1e-12:

            boundary_cases += 1
            continue

        predicted_reset = int(
            predicted_potential < threshold
        )

    theoretical_errors += int(
        predicted_reset != row["reset_success"]
    )

print("Exact threshold boundary cases:", boundary_cases)

print(
    "Theoretical reset prediction errors:",
    theoretical_errors
)

assert theoretical_errors == 0


#verify that erased memory remains inactive
reset_cycle_errors = sum(
    row["reset_success"]
    and (
        row["exact_active_cycle"]
        or row["final_network_rate"] > 0
    )
    for row in reset_results
)

print("Reset persistence errors:", reset_cycle_errors)

assert reset_cycle_errors == 0


#verify reset before reactivation
reactivation_reset_failures = sum(
    not row["reset_success"]
    for row in reactivation_results
)

print(
    "Reset failures before reactivation:",
    reactivation_reset_failures
)

assert reactivation_reset_failures == 0


#validate maximum firing rate
maximum_rate = max(
    row["maximum_individual_rate"]
    for row in all_results
)

print("Maximum individual rate:", maximum_rate)

assert maximum_rate <= maximum_frequency + 1e-9

assert len(reset_results) == planned_reset_trials

assert len(reactivation_results) == (
    planned_reactivation_trials
)

assert len(reset_summary) == (
    len(configurations)
    * len(reset_currents)
    * len(reset_weights)
)

assert len(reactivation_summary) == (
    len(selected_resets)
    * len(reactivation_delays)
)

print("Reset trial rows:", len(reset_results))
print("Reset summary rows:", len(reset_summary))
print("Selected reset rows:", len(selected_resets))

print(
    "Reactivation trial rows:",
    len(reactivation_results)
)

print(
    "Reactivation summary rows:",
    len(reactivation_summary)
)

print(
    "Total simulated timesteps:",
    sum(row["total_steps"] for row in all_results)
)

print("All validation checks passed")


#report minimum reset parameters
print("\n" + "=" * 100)
print("RESET PERFORMANCE")
print("=" * 100)

for configuration in configurations:

    config_id = configuration_id(configuration)

    rows = [
        row for row in reset_results
        if row["configuration"] == config_id
    ]

    successful = [
        row for row in rows
        if row["reset_success"]
    ]

    print(f"\n{config_id}")

    print(
        f"Successful reset trials: "
        f"{len(successful)}/{len(rows)}"
    )

    for current in reset_currents:

        current_rows = [
            row for row in successful
            if row["reset_current"] == current
        ]

        if not current_rows:

            print(
                f"Current={current:.2f} | "
                "No successful reset"
            )

            continue

        weakest = min(
            current_rows,
            key=lambda row: (
                row["reset_weight"],
                row["reset_duration_steps"]
            )
        )

        print(
            f"Current={current:.2f} | "
            f"Minimum weight="
            f"{weakest['reset_weight']:.3f} | "
            f"Minimum duration at weight="
            f"{weakest['reset_duration_seconds']:.3f}s | "
            f"Reset spikes="
            f"{weakest['reset_spike_count']}"
        )


#report selected settings and reactivation
print("\n" + "=" * 100)
print("REACTIVATION PERFORMANCE")
print("=" * 100)

for setting in selected_resets:

    config_id = setting["configuration"]
    selection = setting["selection"]

    rows = [
        row for row in reactivation_summary
        if (
            row["configuration"] == config_id
            and row["selection"] == selection
        )
    ]

    print(
        f"\n{config_id} | {selection} | "
        f"Current={setting['reset_current']:.2f} | "
        f"Weight={setting['reset_weight']:.3f} | "
        f"Duration="
        f"{setting['reset_duration_steps'] * dt:.3f}s"
    )

    for row in rows:

        print(
            f"Delay={row['delay_seconds']:.3f}s | "
            f"Success="
            f"{row['reactivation_success_pct']:.2f}% | "
            f"Restoration="
            f"{row['original_rates_restored_pct']:.2f}% | "
            f"Strong reference="
            f"{row['strong_reference_success']:.0f} | "
            f"Latency="
            f"{row['strong_reference_latency']:.3f}s | "
            f"Initial V="
            f"{row['potential_before_reactivation']:.4f}"
        )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 minimum reset weights
fig, ax = plt.subplots(figsize=(11, 7))

for configuration in configurations:

    config_id = configuration_id(configuration)

    minimum_weights = []

    for current in reset_currents:

        weights = [
            row["reset_weight"]
            for row in reset_results
            if (
                row["configuration"] == config_id
                and row["reset_current"] == current
                and row["reset_success"]
            )
        ]

        minimum_weights.append(
            min(weights, default=np.nan)
        )

    ax.plot(
        reset_currents,
        minimum_weights,
        marker="o",
        label=config_id
    )

ax.set_xlabel("Reset neuron input current")
ax.set_ylabel("Minimum successful reset weight")
ax.set_title("Minimum tested inhibitory reset weights")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "01_minimum_reset_weights.png"
)


#graph 2 minimum reset duration heatmaps
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for ax, configuration in zip(
    axes.flat,
    configurations
):

    config_id = configuration_id(configuration)

    matrix = np.full(
        (len(reset_weights), len(reset_currents)),
        np.nan
    )

    for i, weight in enumerate(reset_weights):

        for j, current in enumerate(reset_currents):

            row = next(
                row for row in reset_summary
                if (
                    row["configuration"] == config_id
                    and row["reset_current"] == current
                    and row["reset_weight"] == weight
                )
            )

            matrix[i, j] = (
                row["minimum_successful_duration"]
                * 1000
            )

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=32,
        vmax=640
    )

    ax.set_xticks(
        range(len(reset_currents)),
        reset_currents
    )

    ax.set_yticks(
        range(len(reset_weights)),
        reset_weights
    )

    ax.set_xlabel("Reset input current")
    ax.set_ylabel("Inhibitory weight")
    ax.set_title(config_id)

    fig.colorbar(
        image,
        ax=ax,
        label="Minimum stimulus duration (ms)"
    )

save_graph(
    fig,
    "02_minimum_reset_durations.png"
)


#graph 3 residual membrane inhibition
fig, ax = plt.subplots(figsize=(11, 7))

for configuration in configurations:

    config_id = configuration_id(configuration)

    rows = [
        row for row in reset_results
        if (
            row["configuration"] == config_id
            and row["reset_current"] == 3.25
            and row["reset_duration_steps"] == 20
            and row["reset_success"]
        )
    ]

    rows.sort(
        key=lambda row: row["reset_weight"]
    )

    ax.plot(
        [row["reset_weight"] for row in rows],
        [
            row["potential_after_reset"]
            for row in rows
        ],
        marker="o",
        label=config_id
    )

ax.set_xlabel("Reset inhibitory weight")
ax.set_ylabel("Minimum post-reset membrane potential")

ax.set_title(
    "Residual inhibition after prolonged reset"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "03_residual_inhibition.png"
)


#graph 4 reactivation success
fig, ax = plt.subplots(figsize=(12, 7))

for setting in selected_resets:

    if setting["configuration"] != "D3_single_2.500":

        continue

    rows = [
        row for row in reactivation_summary
        if (
            row["configuration"]
            == setting["configuration"]
            and row["selection"]
            == setting["selection"]
        )
    ]

    ax.plot(
        [row["delay_seconds"] for row in rows],
        [
            row["reactivation_success_pct"]
            for row in rows
        ],
        marker="o",
        label=setting["selection"]
    )

ax.set_xlabel("Delay before reactivation (s)")
ax.set_ylabel("Reactivation success (%)")
ax.set_ylim(-2, 102)
ax.set_title("D3 memory reactivation following reset")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_reactivation_success.png"
)


#graph 5 reactivation latency
fig, ax = plt.subplots(figsize=(12, 7))

for setting in selected_resets:

    if setting["configuration"] != "D3_single_2.500":

        continue

    rows = [
        row for row in reactivation_summary
        if (
            row["configuration"]
            == setting["configuration"]
            and row["selection"]
            == setting["selection"]
        )
    ]

    ax.plot(
        [row["delay_seconds"] for row in rows],
        [
            row["strong_reference_latency"]
            for row in rows
        ],
        marker="o",
        label=setting["selection"]
    )

ax.set_xlabel("Delay before reactivation (s)")
ax.set_ylabel("First reactivation spike latency (s)")

ax.set_title(
    "Reactivation latency for ten consecutive spikes"
)

ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "05_reactivation_latency.png"
)


#graph 6 representative neural traces
if traces:

    fig, axes = plt.subplots(
        len(traces),
        2,
        figsize=(15, 3.5 * len(traces)),
        squeeze=False
    )

    for row_index, (label, trace) in enumerate(
        traces.items()
    ):

        spike_ax = axes[row_index, 0]
        potential_ax = axes[row_index, 1]

        n = trace["neurons"]

        for i in range(n + 1):

            times = trace["time"][
                trace["spikes"][:, i] == 1
            ]

            spike_ax.eventplot(
                times,
                lineoffsets=i + 1,
                linelengths=0.7
            )

            potential_ax.plot(
                trace["time"],
                trace["potentials"][:, i],
                label=(
                    f"M{i + 1}"
                    if i < n
                    else "RESET"
                )
            )

        marker_times = trace["time"][
            trace["marker_spikes"] == 1
        ]

        spike_ax.eventplot(
            marker_times,
            lineoffsets=0,
            linelengths=0.7
        )

        spike_ax.set_yticks(
            range(n + 2),
            ["Marker"]
            + [f"M{i + 1}" for i in range(n)]
            + ["RESET"]
        )

        for ax in [spike_ax, potential_ax]:

            ax.axvspan(
                0,
                trace["reset_duration"],
                alpha=0.2
            )

            ax.axvline(
                trace["reactivation_time"],
                linestyle="--",
                alpha=0.6
            )

            ax.set_xlim(
                -0.32,
                trace["reactivation_time"] + 0.8
            )

            ax.set_xlabel(
                "Time relative to reset stimulus (s)"
            )

        potential_ax.axhline(
            threshold,
            linestyle=":",
            label="Threshold"
        )

        spike_ax.set_title(f"{label} | spikes")
        potential_ax.set_title(f"{label} | potentials")
        potential_ax.legend()

    save_graph(
        fig,
        "06_reset_reactivation_traces.png"
    )


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
