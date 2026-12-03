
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

total_steps = (
    baseline_steps
    + activation_steps
    + retention_steps
)

activation_index = baseline_steps

retention_start = (
    baseline_steps + activation_steps
)

critical_weight = (
    threshold * tau
    / (dt * resistance)
)

recurrent_weights = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    2.75,
    3.0,
    3.1,
    3.12,
    3.124,
    3.124999,
    3.125,
    3.125001,
    3.126,
    3.13,
    3.15,
    3.25,
    3.5,
    4.0,
    5.0,
    8.0
]

activation_conditions = {
    "no_activation": 0.0,
    "subthreshold": 2.5,
    "single_spike": 3.25
}


#csv utility
def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#simulate self-recurrent neuron
def run_trial(
    recurrent_weight,
    condition,
    return_trace=False
):

    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    external_current = np.zeros(total_steps)

    external_current[activation_index] = (
        activation_conditions[condition]
    )

    recurrent_current = np.zeros(total_steps)
    total_current = np.zeros(total_steps)

    spikes = np.zeros(
        total_steps,
        dtype=np.int8
    )

    potentials = np.zeros(total_steps)

    post_reset_potentials = np.zeros(
        total_steps
    )

    previous_spike = 0

    reference_potential = reset_potential
    reference_spike = 0

    maximum_potential_error = 0.0
    maximum_current_error = 0.0
    spike_mismatches = 0

    for t in range(total_steps):

        #use previous timestep spike for recurrence
        recurrent_current[t] = (
            recurrent_weight * previous_spike
        )

        total_current[t] = (
            external_current[t]
            + recurrent_current[t]
        )

        spike, potential = neuron.step(
            float(total_current[t]),
            dt
        )

        spikes[t] = int(spike)
        potentials[t] = potential

        post_reset_potentials[t] = (
            reset_potential
            if spike
            else potential
        )

        #independently calculate expected dynamics
        reference_current = (
            external_current[t]
            + recurrent_weight * reference_spike
        )

        reference_pre_reset = (
            reference_potential
            + dt / tau
            * (
                -reference_potential
                + resistance * reference_current
            )
        )

        expected_spike = int(
            reference_pre_reset >= threshold
        )

        maximum_current_error = max(
            maximum_current_error,
            abs(
                total_current[t]
                - reference_current
            )
        )

        maximum_potential_error = max(
            maximum_potential_error,
            abs(
                potential
                - reference_pre_reset
            )
        )

        spike_mismatches += int(
            int(spike) != expected_spike
        )

        reference_potential = (
            reset_potential
            if expected_spike
            else reference_pre_reset
        )

        reference_spike = expected_spike
        previous_spike = int(spike)

    #separate experimental stages
    baseline_spikes = int(
        np.sum(spikes[:activation_index])
    )

    activation_spikes = int(
        spikes[activation_index]
    )

    retention_spikes = spikes[
        retention_start:
    ]

    retention_count = int(
        np.sum(retention_spikes)
    )

    final_window_spikes = int(
        np.sum(spikes[-100:])
    )

    retention_rate = (
        retention_count
        / (retention_steps * dt)
    )

    final_rate = (
        final_window_spikes
        / (100 * dt)
    )

    #measure consecutive persistent firing
    consecutive_steps = 0

    for spike in retention_spikes:

        if spike == 1:

            consecutive_steps += 1

        else:

            break

    persistent = int(
        consecutive_steps == retention_steps
    )

    #theoretical predictions
    expected_activation = int(
        dt / tau
        * resistance
        * activation_conditions[condition]
        >= threshold
    )

    expected_persistence = int(
        expected_activation == 1
        and recurrent_weight >= critical_weight
    )

    expected_retention_count = (
        retention_steps
        if expected_persistence
        else 0
    )

    retention_indices = np.flatnonzero(
        retention_spikes
    )

    last_retention_spike_time = (
        (retention_indices[-1] + 1) * dt
        if len(retention_indices)
        else np.nan
    )

    #verify one-step recurrence
    expected_recurrent_current = np.zeros(
        total_steps
    )

    expected_recurrent_current[1:] = (
        recurrent_weight * spikes[:-1]
    )

    delay_error = np.max(
        np.abs(
            recurrent_current
            - expected_recurrent_current
        )
    )

    result = {
        "condition": condition,

        "recurrent_weight":
            recurrent_weight,

        "activation_current":
            activation_conditions[condition],

        "activation_potential":
            potentials[activation_index],

        "first_recurrent_potential":
            potentials[retention_start],

        "baseline_spikes":
            baseline_spikes,

        "activation_spikes":
            activation_spikes,

        "retention_spikes":
            retention_count,

        "retention_rate":
            retention_rate,

        "final_rate":
            final_rate,

        "consecutive_retention_steps":
            consecutive_steps,

        "consecutive_retention_duration":
            consecutive_steps * dt,

        "last_retention_spike_time":
            last_retention_spike_time,

        "persistent":
            persistent,

        "final_potential":
            post_reset_potentials[-1],

        "maximum_potential":
            np.max(potentials),

        "maximum_recurrent_current":
            np.max(recurrent_current),

        "expected_activation":
            expected_activation,

        "expected_persistence":
            expected_persistence,

        "expected_retention_count":
            expected_retention_count,

        "activation_error":
            abs(
                activation_spikes
                - expected_activation
            ),

        "persistence_error":
            abs(
                persistent
                - expected_persistence
            ),

        "retention_count_error":
            abs(
                retention_count
                - expected_retention_count
            ),

        "potential_error":
            maximum_potential_error,

        "current_error":
            maximum_current_error,

        "spike_mismatches":
            spike_mismatches,

        "delay_error":
            delay_error
    }

    if return_trace:

        trace = {
            "external_current":
                external_current,

            "recurrent_current":
                recurrent_current,

            "total_current":
                total_current,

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
print("SELF-RECURRENT EXCITATION")
print("=" * 100)

print("Timestep:", dt)
print("Membrane time constant:", tau)
print("Theoretical critical weight:", critical_weight)
print("Recurrent weights:", len(recurrent_weights))
print("Activation conditions:", len(activation_conditions))
print("Retention duration:", retention_steps * dt)

print(
    "Planned trials:",
    len(recurrent_weights)
    * len(activation_conditions)
)

for condition in activation_conditions:

    for weight in recurrent_weights:

        results.append(
            run_trial(
                weight,
                condition
            )
        )


#save trial results
write_csv(
    output_dir / "self_recurrent_excitation_trials.csv",
    results
)


#summarize each activation condition
summary = []

for condition in activation_conditions:

    rows = [
        row for row in results
        if row["condition"] == condition
    ]

    persistent_rows = [
        row for row in rows
        if row["persistent"]
    ]

    summary.append({
        "condition": condition,

        "trials":
            len(rows),

        "activated_trials":
            sum(
                row["activation_spikes"]
                for row in rows
            ),

        "persistent_trials":
            len(persistent_rows),

        "minimum_persistent_weight":
            min(
                row["recurrent_weight"]
                for row in persistent_rows
            )
            if persistent_rows
            else np.nan,

        "maximum_retention_rate":
            max(
                row["retention_rate"]
                for row in rows
            ),

        "maximum_retention_duration":
            max(
                row["consecutive_retention_duration"]
                for row in rows
            ),

        "maximum_baseline_spikes":
            max(
                row["baseline_spikes"]
                for row in rows
            )
    })

write_csv(
    output_dir / "self_recurrent_excitation_summary.csv",
    summary
)


#validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

validation_keys = [
    "activation_error",
    "persistence_error",
    "retention_count_error",
    "potential_error",
    "current_error",
    "spike_mismatches",
    "delay_error",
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

spontaneous_retention_spikes = sum(
    row["retention_spikes"]
    for row in results
    if row["condition"] == "no_activation"
)

subthreshold_retention_spikes = sum(
    row["retention_spikes"]
    for row in results
    if row["condition"] == "subthreshold"
)

print(
    "Spontaneous retention spikes:",
    spontaneous_retention_spikes
)

print(
    "Subthreshold retention spikes:",
    subthreshold_retention_spikes
)

print("Trial rows:", len(results))
print("Summary rows:", len(summary))

assert len(results) == 66
assert len(summary) == 3

assert spontaneous_retention_spikes == 0
assert subthreshold_retention_spikes == 0

#allow boundary discrepancies to be investigated
numerical_keys = [
    "potential_error",
    "current_error",
    "spike_mismatches",
    "delay_error",
    "baseline_spikes"
]

for key in numerical_keys:

    assert validation[key] < 1e-9

prediction_failures = [
    row for row in results
    if (
        row["activation_error"] > 0
        or row["persistence_error"] > 0
        or row["retention_count_error"] > 0
    )
]

print(
    "Theoretical prediction discrepancies:",
    len(prediction_failures)
)

for row in prediction_failures:

    print(
        row["condition"],
        row["recurrent_weight"],
        row["expected_persistence"],
        row["persistent"]
    )

if not prediction_failures:

    print("All validation checks passed")

else:

    print(
        "Numerical validation passed, "
        "theoretical boundary requires investigation"
    )


#console summary
print("\n" + "=" * 100)
print("ACTIVATION CONDITION SUMMARY")
print("=" * 100)

for row in summary:

    print()

    for key, value in row.items():

        print(f"{key}: {value}")


print("\n" + "=" * 100)
print("SINGLE-SPIKE ACTIVATION RESULTS")
print("=" * 100)

single_spike_results = [
    row for row in results
    if row["condition"] == "single_spike"
]

for row in single_spike_results:

    print(
        f"W={row['recurrent_weight']:.6f} | "
        f"First recurrent V="
        f"{row['first_recurrent_potential']:.9f} | "
        f"Retention spikes="
        f"{row['retention_spikes']:4d} | "
        f"Rate={row['retention_rate']:.3f}Hz | "
        f"Duration="
        f"{row['consecutive_retention_duration']:.3f}s | "
        f"Persistent={row['persistent']}"
    )


#graph utility
def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


#graph 1 recurrent weight against firing rate
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for condition in activation_conditions:

    rows = [
        row for row in results
        if row["condition"] == condition
    ]

    ax.plot(
        [
            row["recurrent_weight"]
            for row in rows
        ],
        [
            row["retention_rate"]
            for row in rows
        ],
        marker="o",
        label=condition
    )

ax.axvline(
    critical_weight,
    linestyle="--",
    label="Theoretical critical weight"
)

ax.set_xlabel("Recurrent weight")
ax.set_ylabel("Retention firing rate (Hz)")
ax.set_title("Self-recurrent excitation and persistent firing")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "01_recurrent_firing_rate.png"
)


#graph 2 theoretical threshold comparison
fig, ax = plt.subplots(
    figsize=(10, 5)
)

weights = np.array(recurrent_weights)

theoretical_potentials = (
    dt / tau
    * resistance
    * weights
)

ax.plot(
    weights,
    theoretical_potentials,
    label="Theoretical potential"
)

ax.scatter(
    weights,
    [
        row["first_recurrent_potential"]
        for row in single_spike_results
    ],
    marker="x",
    label="Simulated potential"
)

ax.axhline(
    threshold,
    linestyle="--",
    label="Firing threshold"
)

ax.axvline(
    critical_weight,
    linestyle=":",
    label="Critical recurrent weight"
)

ax.set_xlabel("Recurrent weight")
ax.set_ylabel("First recurrent membrane potential")
ax.set_title("Theoretical and simulated recurrent excitation")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "02_recurrent_threshold.png"
)


#graph 3 activation and retention traces
representative_weights = [
    3.0,
    3.125,
    3.5
]

fig, axes = plt.subplots(
    3,
    1,
    figsize=(12, 9),
    sharex=True
)

time = (
    np.arange(total_steps)
    - activation_index
) * dt

display_mask = (
    (time >= -0.32)
    & (time <= 1.6)
)

for ax, weight in zip(
    axes,
    representative_weights
):

    _, trace = run_trial(
        weight,
        "single_spike",
        return_trace=True
    )

    ax.plot(
        time[display_mask],
        trace["potentials"][display_mask],
        label="Pre-reset potential"
    )

    ax.axhline(
        threshold,
        linestyle="--",
        label="Threshold"
    )

    spike_times = time[
        (trace["spikes"] == 1)
        & display_mask
    ]

    ax.scatter(
        spike_times,
        np.full(
            len(spike_times),
            -0.1
        ),
        marker="|",
        label="Output spikes"
    )

    ax.axvspan(
        0,
        dt,
        alpha=0.15,
        label="External activation"
    )

    ax.set_title(
        f"Recurrent weight = {weight}"
    )

    ax.set_ylabel("Potential")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

axes[-1].set_xlabel(
    "Time relative to activation (s)"
)

save_graph(
    fig,
    "03_recurrent_activity_traces.png"
)


#graph 4 activation dependence
fig, ax = plt.subplots(
    figsize=(10, 5)
)

for condition in activation_conditions:

    rows = [
        row for row in results
        if row["condition"] == condition
    ]

    ax.plot(
        [
            row["recurrent_weight"]
            for row in rows
        ],
        [
            row["consecutive_retention_duration"]
            for row in rows
        ],
        marker="o",
        label=condition
    )

ax.axvline(
    critical_weight,
    linestyle="--",
    label="Critical recurrent weight"
)

ax.set_xlabel("Recurrent weight")
ax.set_ylabel("Persistent firing duration (s)")
ax.set_title("Dependence of memory retention on activation")
ax.legend()
ax.grid(alpha=0.3)

save_graph(
    fig,
    "04_activation_dependence.png"
)

print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)

print("CSV files saved to:", output_dir)
print("Graphs saved to:", graph_dir)

plt.show()
