import sys
import numpy as np
import matplotlib.pyplot as plt
import csv

from pathlib import Path
from itertools import product


script_path = Path(__file__).resolve()
sys.path.insert(0, str(script_path.parent.parent))

from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


#simulation parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

window_steps = 10
reference_frequency = 1 / dt
max_velocity = 6.28

drive_current = 3.25
drive_weight = 2.0

baseline_steps = 200
competition_steps = 200
recovery_steps = 200
measurement_steps = 100

tolerance = 1e-10
baseline_velocity = 3.14

currents = [0.0, 1.22, 1.35, 1.65, 2.0, 3.25]
phase_offsets = list(range(10))

competition_weights = [
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 2.0,
    2.5, 3.0, 4.0, 6.0, 8.0
]

architectures = {
    "FI": {
        "inhibition": 1.25,
        "forward_excitation": 0.0,
        "reverse_excitation": 0.0
    },
    "FE": {
        "inhibition": 0.0,
        "forward_excitation": 1.25,
        "reverse_excitation": 0.0
    },
    "RE": {
        "inhibition": 0.0,
        "forward_excitation": 0.0,
        "reverse_excitation": 3.25
    },
    "CT": {
        "inhibition": 1.25,
        "forward_excitation": 0.0,
        "reverse_excitation": 2.5
    }
}

#neuron indices
DRIVE = 0
TURN_L = 1
TURN_R = 2
LF = 3
LR = 4
RF = 5
RR = 6

neuron_names = [
    "drive",
    "turn_l",
    "turn_r",
    "lf",
    "lr",
    "rf",
    "rr"
]

neuron_count = len(neuron_names)

graph_dir = script_path.parent / f"GRAPHS_{script_path.stem}"
graph_dir.mkdir(parents=True, exist_ok=True)


def create_weights(architecture, competition_weight=0.0):

    parameters = architectures[architecture]

    weights = np.zeros(
        (neuron_count, neuron_count),
        dtype=float
    )

    #tonic forward excitation
    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    #selective forward inhibition
    weights[LF, TURN_L] = -parameters["inhibition"]
    weights[RF, TURN_R] = -parameters["inhibition"]

    #contralateral forward excitation
    weights[RF, TURN_L] = parameters["forward_excitation"]
    weights[LF, TURN_R] = parameters["forward_excitation"]

    #ipsilateral reverse excitation
    weights[LR, TURN_L] = parameters["reverse_excitation"]
    weights[RR, TURN_R] = parameters["reverse_excitation"]

    #mutual directional inhibition
    weights[TURN_L, TURN_R] = -competition_weight
    weights[TURN_R, TURN_L] = -competition_weight

    return weights

def expected_turn_spikes(current, steps):

    potential = reset_potential
    spike_count = 0

    for _ in range(steps):

        potential += (
            dt / tau
        ) * (
            resistance * current - potential
        )

        if potential >= threshold:
            spike_count += 1
            potential = reset_potential

    return spike_count


def first_latency(condition):

    indices = np.flatnonzero(condition)

    if len(indices) == 0:
        return np.nan

    return (indices[0] + 1) * dt


def sustained_latency(condition):

    if len(condition) == 0 or not condition[-1]:
        return np.nan

    false_indices = np.flatnonzero(~condition)

    if len(false_indices) == 0:
        return dt

    return (false_indices[-1] + 2) * dt


def safe_ratio(numerator, denominator):

    if abs(denominator) <= tolerance:
        return np.nan

    return numerator / denominator


def run_trial(
    architecture,
    current_l,
    current_r,
    offset,
    competition_weight=0.0
):

    weights = create_weights(
        architecture,
        competition_weight
    )

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(neuron_count)
    ]

    decoder = BidirectionalMotorDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=reference_frequency,
        max_velocity=max_velocity
    )

    baseline_end = baseline_steps + offset
    competition_end = baseline_end + competition_steps
    total_steps = competition_end + recovery_steps

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=int
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    total_currents = np.zeros(
        (total_steps, neuron_count)
    )

    external_currents = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros((total_steps, 2))
    activations = np.zeros((total_steps, 4))

    previous_spikes = np.zeros(neuron_count)

    #continuous simulation without phase resets
    for t in range(total_steps):

        external = np.zeros(neuron_count)
        external[DRIVE] = drive_current

        if baseline_end <= t < competition_end:

            external[TURN_L] = current_l
            external[TURN_R] = current_r

        synaptic_currents = weights @ previous_spikes

        current = external + synaptic_currents

        new_spikes = np.zeros(
            neuron_count,
            dtype=int
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                current[i],
                dt
            )

            new_spikes[i] = int(spike)
            potentials[t, i] = potential

        left_velocity, right_velocity, diagnostics = (
            decoder.step(
                int(new_spikes[LF]),
                int(new_spikes[LR]),
                int(new_spikes[RF]),
                int(new_spikes[RR])
            )
        )

        spikes[t] = new_spikes
        total_currents[t] = current
        external_currents[t] = external

        velocities[t] = [
            left_velocity,
            right_velocity
        ]

        activations[t] = [
            diagnostics["lf_activation"],
            diagnostics["lr_activation"],
            diagnostics["rf_activation"],
            diagnostics["rr_activation"]
        ]

        previous_spikes = new_spikes.copy()

    steering = velocities[:, 1] - velocities[:, 0]

    forward = (
        velocities[:, 0] + velocities[:, 1]
    ) / 2

    baseline_slice = slice(
        baseline_end - measurement_steps,
        baseline_end
    )

    competition_slice = slice(
        competition_end - measurement_steps,
        competition_end
    )

    recovery_slice = slice(
        total_steps - measurement_steps,
        total_steps
    )

    full_competition_slice = slice(
        baseline_end,
        competition_end
    )

    full_recovery_slice = slice(
        competition_end,
        total_steps
    )

    full_response_slice = slice(
        baseline_end,
        total_steps
    )

    steady_velocity = velocities[competition_slice]
    steady_steering = steering[competition_slice]
    steady_forward = forward[competition_slice]

    steady_spikes = spikes[competition_slice]
    steady_activations = activations[competition_slice]

    firing_rates = (
        np.mean(steady_spikes, axis=0) / dt
    )

    turn_l_rate = firing_rates[TURN_L]
    turn_r_rate = firing_rates[TURN_R]

    neural_dominance = safe_ratio(
        turn_l_rate - turn_r_rate,
        turn_l_rate + turn_r_rate
    )

    mean_steering = np.mean(steady_steering)
    mean_forward = np.mean(steady_forward)

    expected_direction = int(
        np.sign(current_l - current_r)
    )

    actual_direction = (
        0
        if abs(mean_steering) <= tolerance
        else int(np.sign(mean_steering))
    )

    if expected_direction == 0:

        correct_direction = np.nan
        wrong_direction = np.nan
        equal_input_symmetry = int(
            actual_direction == 0
        )

    else:

        correct_direction = int(
            actual_direction == expected_direction
        )

        wrong_direction = int(
            actual_direction == -expected_direction
        )

        equal_input_symmetry = np.nan

    #instantaneous movement classifications
    forward_percentage = 100 * np.mean(
        steady_forward > tolerance
    )

    backward_percentage = 100 * np.mean(
        steady_forward < -tolerance
    )

    zero_longitudinal_percentage = 100 * np.mean(
        np.abs(steady_forward) <= tolerance
    )

    stationary_percentage = 100 * np.mean(
        np.all(
            np.abs(steady_velocity) <= tolerance,
            axis=1
        )
    )

    rotation_percentage = 100 * np.mean(
        (np.abs(steady_forward) <= tolerance)
        & (np.abs(steady_steering) > tolerance)
    )

    left_steering_percentage = 100 * np.mean(
        steady_steering > tolerance
    )

    right_steering_percentage = 100 * np.mean(
        steady_steering < -tolerance
    )

    neutral_steering_percentage = 100 * np.mean(
        np.abs(steady_steering) <= tolerance
    )

    #motor activation overlap
    left_overlap = np.minimum(
        activations[:, 0],
        activations[:, 1]
    )

    right_overlap = np.minimum(
        activations[:, 2],
        activations[:, 3]
    )

    steady_overlap = (
        left_overlap[competition_slice]
        + right_overlap[competition_slice]
    )

    left_activity = (
        steady_activations[:, 0]
        + steady_activations[:, 1]
    )

    right_activity = (
        steady_activations[:, 2]
        + steady_activations[:, 3]
    )

    motor_utilisation = 100 * safe_ratio(
        np.sum(
            np.abs(
                steady_activations[:, 0]
                - steady_activations[:, 1]
            )
            + np.abs(
                steady_activations[:, 2]
                - steady_activations[:, 3]
            )
        ),
        np.sum(left_activity + right_activity)
    )

    #recovery measurements
    recovery_velocity = velocities[
        full_recovery_slice
    ]

    practical_recovery_condition = np.all(
        np.abs(
            recovery_velocity - baseline_velocity
        ) <= 0.1 * baseline_velocity,
        axis=1
    )

    exact_recovery_condition = np.all(
        np.abs(
            recovery_velocity - baseline_velocity
        ) <= tolerance,
        axis=1
    )

    practical_recovery = sustained_latency(
        practical_recovery_condition
    )

    exact_recovery = sustained_latency(
        exact_recovery_condition
    )

    response_steering = steering[
        full_response_slice
    ]

    response_forward = forward[
        full_response_slice
    ]

    competition_steering = steering[
        full_competition_slice
    ]

    recovery_steering = steering[
        full_recovery_slice
    ]

    #validation measurements
    reconstructed_velocities = max_velocity * np.column_stack(
        (
            activations[:, 0] - activations[:, 1],
            activations[:, 2] - activations[:, 3]
        )
    )

    decoder_error = np.max(
        np.abs(
            reconstructed_velocities - velocities
        )
    )

    baseline_error = np.max(
        np.abs(
            velocities[baseline_slice]
            - baseline_velocity
        )
    )

    final_recovery_error = np.max(
        np.abs(
            velocities[recovery_slice]
            - baseline_velocity
        )
    )

    turn_l_spike_count = int(
        np.sum(
            spikes[full_competition_slice, TURN_L]
        )
    )

    turn_r_spike_count = int(
        np.sum(
            spikes[full_competition_slice, TURN_R]
        )
    )

    expected_l_count = expected_turn_spikes(
        current_l,
        competition_steps
    )

    expected_r_count = expected_turn_spikes(
        current_r,
        competition_steps
    )

    reverse_inactive = (
        architectures[architecture][
            "reverse_excitation"
        ] == 0
    )

    inactive_reverse_spikes = (
        int(np.sum(spikes[:, [LR, RR]]))
        if reverse_inactive
        else 0
    )

    row = {
        "architecture": architecture,
        "current_l": current_l,
        "current_r": current_r,
        "phase_offset": offset,

        "expected_direction": expected_direction,
        "actual_direction": actual_direction,
        "correct_direction": correct_direction,
        "wrong_direction": wrong_direction,
        "equal_input_symmetry": equal_input_symmetry,

        "turn_l_spike_count": turn_l_spike_count,
        "turn_r_spike_count": turn_r_spike_count,

        "neural_dominance": neural_dominance,

        "simultaneous_turn_spike_percentage":
            100 * np.mean(
                (steady_spikes[:, TURN_L] == 1)
                & (steady_spikes[:, TURN_R] == 1)
            ),

        "mean_left_velocity":
            np.mean(steady_velocity[:, 0]),

        "mean_right_velocity":
            np.mean(steady_velocity[:, 1]),

        "left_velocity_std":
            np.std(steady_velocity[:, 0]),

        "right_velocity_std":
            np.std(steady_velocity[:, 1]),

        "mean_steering": mean_steering,
        "steering_std": np.std(steady_steering),

        "mean_forward": mean_forward,
        "forward_std": np.std(steady_forward),

        "forward_percentage": forward_percentage,
        "backward_percentage": backward_percentage,

        "zero_longitudinal_percentage":
            zero_longitudinal_percentage,

        "stationary_percentage":
            stationary_percentage,

        "rotation_percentage":
            rotation_percentage,

        "left_steering_percentage":
            left_steering_percentage,

        "right_steering_percentage":
            right_steering_percentage,

        "neutral_steering_percentage":
            neutral_steering_percentage,

        "mean_motor_overlap":
            np.mean(steady_overlap),

        "motor_utilisation":
            motor_utilisation,

        "response_overlap_integral":
            np.sum(
                left_overlap[full_response_slice]
                + right_overlap[full_response_slice]
            ) * dt,

        "first_steering_latency":
            first_latency(
                np.abs(response_steering) > tolerance
            ),

        "first_forward_change_latency":
            first_latency(
                np.abs(
                    response_forward - baseline_velocity
                ) > tolerance
            ),

        "practical_recovery_latency":
            practical_recovery,

        "exact_recovery_latency":
            exact_recovery,

        "competition_signed_steering_area":
            np.sum(competition_steering) * dt,

        "competition_absolute_steering_area":
            np.sum(np.abs(competition_steering)) * dt,

        "recovery_signed_steering_area":
            np.sum(recovery_steering) * dt,

        "recovery_absolute_steering_area":
            np.sum(np.abs(recovery_steering)) * dt,

        "total_signed_steering_area":
            np.sum(response_steering) * dt,

        "total_absolute_steering_area":
            np.sum(np.abs(response_steering)) * dt,

        "total_forward_deficit":
            np.sum(
                baseline_velocity - response_forward
            ) * dt,

        "baseline_error": baseline_error,

        "final_recovery_error":
            final_recovery_error,

        "decoder_error": decoder_error,

        "turn_l_spike_count_error":
            abs(turn_l_spike_count - expected_l_count),

        "turn_r_spike_count_error":
            abs(turn_r_spike_count - expected_r_count),

        "drive_mismatches":
            int(np.sum(spikes[:, DRIVE] != 1)),

        "inactive_reverse_spikes":
            inactive_reverse_spikes,

        "minimum_velocity":
            np.min(velocities),

        "maximum_velocity":
            np.max(velocities)
    }

    #record firing rates of every neuron
    for i, name in enumerate(neuron_names):

        row[f"{name}_rate"] = firing_rates[i]

    trace = {
        "time": (
            np.arange(total_steps) - baseline_end
        ) * dt,

        "spikes": spikes,
        "potentials": potentials,
        "currents": total_currents,
        "external_currents": external_currents,
        "velocities": velocities,
        "activations": activations,
        "steering": steering,
        "forward": forward,
        "baseline_end": baseline_end,
        "competition_end": competition_end
    }

    return row, trace


def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows):

    groups = {}

    for row in rows:

        key = (
            row["architecture"],
            row["current_l"],
            row["current_r"]
        )

        groups.setdefault(key, []).append(row)

    summaries = []

    excluded = {
        "architecture",
        "current_l",
        "current_r",
        "phase_offset"
    }

    for key, group in groups.items():

        architecture, current_l, current_r = key

        summary = {
            "architecture": architecture,
            "current_l": current_l,
            "current_r": current_r,
            "trial_count": len(group)
        }

        for metric in group[0]:

            if metric in excluded:
                continue

            values = np.array(
                [row[metric] for row in group],
                dtype=float
            )

            valid = values[np.isfinite(values)]

            if len(valid) == 0:

                mean = std = minimum = maximum = np.nan

            else:

                mean = np.mean(valid)
                std = np.std(valid)
                minimum = np.min(valid)
                maximum = np.max(valid)

            summary[f"mean_{metric}"] = mean
            summary[f"std_{metric}"] = std
            summary[f"min_{metric}"] = minimum
            summary[f"max_{metric}"] = maximum

        summary["steering_phase_spread"] = (
            summary["max_mean_steering"]
            - summary["min_mean_steering"]
        )

        summary["forward_phase_spread"] = (
            summary["max_mean_forward"]
            - summary["min_mean_forward"]
        )

        summaries.append(summary)

    return summaries



#mutual inhibition experiment
rows = []
row_lookup = {}
trace_lookup = {}

expected_trials = (
    len(architectures)
    * len(currents) ** 2
    * len(competition_weights)
    * len(phase_offsets)
)

print("=" * 110)
print("MUTUAL DIRECTIONAL INHIBITION")
print("=" * 110)
print(f"Expected trials: {expected_trials}")


def get_neural_outcome(rate_l, rate_r):

    active_l = rate_l > tolerance
    active_r = rate_r > tolerance

    if not active_l and not active_r:
        return "inactive"

    if active_l and not active_r:
        return "left_only"

    if active_r and not active_l:
        return "right_only"

    if abs(rate_l - rate_r) <= tolerance:
        return "equal_activity"

    if rate_l > rate_r:
        return "left_dominant"

    return "right_dominant"


def add_competition_metrics(
    row,
    trace,
    competition_weight
):

    row["competition_weight"] = competition_weight

    current_l = row["current_l"]
    current_r = row["current_r"]

    rate_l = row["turn_l_rate"]
    rate_r = row["turn_r_rate"]

    expected_direction = row["expected_direction"]

    #classify steady neural competition
    outcome = get_neural_outcome(rate_l, rate_r)

    row["neural_outcome"] = outcome

    row["left_only"] = int(outcome == "left_only")
    row["right_only"] = int(outcome == "right_only")

    row["left_dominant"] = int(
        outcome == "left_dominant"
    )

    row["right_dominant"] = int(
        outcome == "right_dominant"
    )

    row["equal_activity"] = int(
        outcome == "equal_activity"
    )

    row["both_inactive"] = int(
        outcome == "inactive"
    )

    row["both_active"] = int(
        rate_l > tolerance
        and rate_r > tolerance
    )

    row["winner_takes_all"] = int(
        outcome in ["left_only", "right_only"]
    )

    #evaluate competition only for bilateral unequal inputs
    bilateral_unequal = (
        current_l > 0
        and current_r > 0
        and expected_direction != 0
    )

    row["bilateral_unequal"] = int(
        bilateral_unequal
    )

    if bilateral_unequal:

        if expected_direction > 0:

            winner_rate = rate_l
            loser_rate = rate_r

        else:

            winner_rate = rate_r
            loser_rate = rate_l

        row["stronger_input_rate"] = winner_rate
        row["weaker_input_rate"] = loser_rate

        row["correct_neural_dominance"] = int(
            winner_rate > loser_rate + tolerance
        )

        row["wrong_neural_dominance"] = int(
            loser_rate > winner_rate + tolerance
        )

        row["correct_wta"] = int(
            winner_rate > tolerance
            and loser_rate <= tolerance
        )

        row["wrong_wta"] = int(
            loser_rate > tolerance
            and winner_rate <= tolerance
        )

    else:

        row["stronger_input_rate"] = np.nan
        row["weaker_input_rate"] = np.nan
        row["correct_neural_dominance"] = np.nan
        row["wrong_neural_dominance"] = np.nan
        row["correct_wta"] = np.nan
        row["wrong_wta"] = np.nan

    #measure neural activity during competition
    start = trace["baseline_end"]
    end = trace["competition_end"]

    steady_slice = slice(
        end - measurement_steps,
        end
    )

    steady_spikes = trace["spikes"][
        steady_slice
    ]

    left_spikes = steady_spikes[:, TURN_L]
    right_spikes = steady_spikes[:, TURN_R]

    row["exclusive_left_percentage"] = (
        100 * np.mean(
            (left_spikes == 1)
            & (right_spikes == 0)
        )
    )

    row["exclusive_right_percentage"] = (
        100 * np.mean(
            (left_spikes == 0)
            & (right_spikes == 1)
        )
    )

    row["neither_turn_spike_percentage"] = (
        100 * np.mean(
            (left_spikes == 0)
            & (right_spikes == 0)
        )
    )

    #measure instantaneous steering agreement
    steady_steering = trace["steering"][
        steady_slice
    ]

    if expected_direction != 0:

        directed_steering = (
            expected_direction * steady_steering
        )

        row["correct_steering_percentage"] = (
            100 * np.mean(
                directed_steering > tolerance
            )
        )

        row["wrong_steering_percentage"] = (
            100 * np.mean(
                directed_steering < -tolerance
            )
        )

    else:

        row["correct_steering_percentage"] = np.nan
        row["wrong_steering_percentage"] = np.nan

    #measure directional symmetry
    if current_l == current_r:

        row["equal_input_spike_error"] = np.max(
            np.abs(
                trace["spikes"][:, TURN_L]
                - trace["spikes"][:, TURN_R]
            )
        )

        row["equal_input_steering_error"] = np.max(
            np.abs(trace["steering"])
        )

    else:

        row["equal_input_spike_error"] = np.nan
        row["equal_input_steering_error"] = np.nan

    #measure neural recovery
    recovery_spikes = trace["spikes"][
        end:, [TURN_L, TURN_R]
    ]

    row["turn_neural_recovery_latency"] = (
        sustained_latency(
            np.all(recovery_spikes == 0, axis=1)
        )
    )

    row["post_stimulus_turn_spikes"] = int(
        np.sum(recovery_spikes)
    )

    #measure membrane suppression
    competition_potentials = trace["potentials"][
        start:end
    ]

    row["minimum_turn_l_potential"] = np.min(
        competition_potentials[:, TURN_L]
    )

    row["minimum_turn_r_potential"] = np.min(
        competition_potentials[:, TURN_R]
    )

    #measure negative longitudinal commands
    competition_forward = trace["forward"][
        start:end
    ]

    row["competition_backward_area"] = (
        np.sum(
            np.maximum(-competition_forward, 0)
        ) * dt
    )

    return row


#run parameter sweep
for architecture in architectures:

    print(f"\nRunning {architecture}")

    for competition_weight in competition_weights:

        for current_l, current_r, offset in product(
            currents,
            currents,
            phase_offsets
        ):

            row, trace = run_trial(
                architecture,
                current_l,
                current_r,
                offset,
                competition_weight
            )

            row = add_competition_metrics(
                row,
                trace,
                competition_weight
            )

            key = (
                architecture,
                competition_weight,
                current_l,
                current_r,
                offset
            )

            reference_key = (
                architecture,
                0.0,
                current_l,
                current_r,
                offset
            )

            #compare against independent directional activation
            reference = (
                row
                if competition_weight == 0
                else row_lookup[reference_key]
            )

            reference_l = reference["turn_l_rate"]
            reference_r = reference["turn_r_rate"]

            rate_l = row["turn_l_rate"]
            rate_r = row["turn_r_rate"]

            row["left_rate_suppression"] = (
                100 * safe_ratio(
                    reference_l - rate_l,
                    reference_l
                )
            )

            row["right_rate_suppression"] = (
                100 * safe_ratio(
                    reference_r - rate_r,
                    reference_r
                )
            )

            row["total_rate_suppression"] = (
                100 * safe_ratio(
                    reference_l + reference_r
                    - rate_l - rate_r,
                    reference_l + reference_r
                )
            )

            row["steering_change"] = (
                row["mean_steering"]
                - reference["mean_steering"]
            )

            row["forward_change"] = (
                row["mean_forward"]
                - reference["mean_forward"]
            )

            row["backward_percentage_change"] = (
                row["backward_percentage"]
                - reference["backward_percentage"]
            )

            row["stationary_percentage_change"] = (
                row["stationary_percentage"]
                - reference["stationary_percentage"]
            )

            row["recovery_latency_change"] = (
                row["exact_recovery_latency"]
                - reference["exact_recovery_latency"]
            )

            if row["bilateral_unequal"]:

                direction = row["expected_direction"]

                if direction > 0:

                    reference_winner = reference_l
                    reference_loser = reference_r

                else:

                    reference_winner = reference_r
                    reference_loser = reference_l

                row["stronger_input_retention"] = (
                    100 * safe_ratio(
                        row["stronger_input_rate"],
                        reference_winner
                    )
                )

                row["weaker_input_suppression"] = (
                    100 * safe_ratio(
                        reference_loser
                        - row["weaker_input_rate"],
                        reference_loser
                    )
                )

                row["directed_steering_change"] = (
                    direction * row["steering_change"]
                )

            else:

                row["stronger_input_retention"] = np.nan
                row["weaker_input_suppression"] = np.nan
                row["directed_steering_change"] = np.nan

            #validate unilateral and control responses
            if current_l == 0 or current_r == 0:

                row["unilateral_steering_error"] = abs(
                    row["mean_steering"]
                    - reference["mean_steering"]
                )

                row["unilateral_forward_error"] = abs(
                    row["mean_forward"]
                    - reference["mean_forward"]
                )

                row["unilateral_neural_error"] = max(
                    abs(rate_l - reference_l),
                    abs(rate_r - reference_r)
                )

            else:

                row["unilateral_steering_error"] = np.nan
                row["unilateral_forward_error"] = np.nan
                row["unilateral_neural_error"] = np.nan

            #validate mirrored responses without retaining all traces
            mirror_key = (
                architecture,
                competition_weight,
                current_r,
                current_l,
                offset
            )

            mirror_indices = [
                DRIVE,
                TURN_R,
                TURN_L,
                RF,
                RR,
                LF,
                LR
            ]

            if current_l == current_r:

                velocity_error = np.max(
                    np.abs(
                        trace["velocities"]
                        - trace["velocities"][:, ::-1]
                    )
                )

                spike_error = np.max(
                    np.abs(
                        trace["spikes"]
                        - trace["spikes"][:, mirror_indices]
                    )
                )

                row["mirrored_velocity_trace_error"] = (
                    velocity_error
                )

                row["mirrored_spike_trace_error"] = (
                    spike_error
                )

            elif mirror_key in trace_lookup:

                mirror_trace = trace_lookup.pop(
                    mirror_key
                )

                velocity_error = np.max(
                    np.abs(
                        trace["velocities"]
                        - mirror_trace["velocities"][:, ::-1]
                    )
                )

                spike_error = np.max(
                    np.abs(
                        trace["spikes"]
                        - mirror_trace["spikes"][:, mirror_indices]
                    )
                )

                row["mirrored_velocity_trace_error"] = (
                    velocity_error
                )

                row["mirrored_spike_trace_error"] = (
                    spike_error
                )

                row_lookup[mirror_key][
                    "mirrored_velocity_trace_error"
                ] = velocity_error

                row_lookup[mirror_key][
                    "mirrored_spike_trace_error"
                ] = spike_error

            else:

                trace_lookup[key] = {
                    "velocities": trace["velocities"],
                    "spikes": trace["spikes"]
                }

                row["mirrored_velocity_trace_error"] = np.nan
                row["mirrored_spike_trace_error"] = np.nan

            rows.append(row)
            row_lookup[key] = row

        print(
            f"  Weight={competition_weight:5.2f} | "
            f"Completed={len(rows)}/{expected_trials}"
        )


#compare zero inhibition against experiment 6a
reference_path = (
    script_path.parent
    / "independent_directional_trials.csv"
)

reference_metrics = [
    "mean_left_velocity",
    "mean_right_velocity",
    "mean_steering",
    "mean_forward",
    "turn_l_rate",
    "turn_r_rate",
    "exact_recovery_latency",
    "mean_motor_overlap"
]

reference_errors = []

if reference_path.exists():

    with open(reference_path, newline="") as file:

        for previous in csv.DictReader(file):

            key = (
                previous["architecture"],
                0.0,
                float(previous["current_l"]),
                float(previous["current_r"]),
                int(previous["phase_offset"])
            )

            current = row_lookup[key]

            for metric in reference_metrics:

                old_value = float(previous[metric])
                new_value = float(current[metric])

                if np.isnan(old_value) and np.isnan(new_value):
                    error = 0.0

                elif not (
                    np.isfinite(old_value)
                    and np.isfinite(new_value)
                ):
                    error = np.inf

                else:
                    error = abs(old_value - new_value)

                reference_errors.append(error)

    print(
        "\nExperiment 6A reference comparisons:",
        len(reference_errors)
    )

    print(
        "Maximum experiment 6A reference error:",
        max(reference_errors, default=np.nan)
    )

else:

    print(
        "\nExperiment 6A CSV not found"
        "\nExternal reference validation skipped"
    )


#aggregate trials by architecture and competition weight
groups = {}

for row in rows:

    key = (
        row["architecture"],
        row["competition_weight"],
        row["current_l"],
        row["current_r"]
    )

    groups.setdefault(key, []).append(row)

summaries = []

excluded = {
    "architecture",
    "competition_weight",
    "current_l",
    "current_r",
    "phase_offset",
    "neural_outcome"
}

for key, group in groups.items():

    architecture, weight, current_l, current_r = key

    summary = {
        "architecture": architecture,
        "competition_weight": weight,
        "current_l": current_l,
        "current_r": current_r,
        "trial_count": len(group)
    }

    for metric in group[0]:

        if metric in excluded:
            continue

        values = np.array(
            [row[metric] for row in group],
            dtype=float
        )

        valid = values[np.isfinite(values)]

        summary[f"mean_{metric}"] = (
            np.mean(valid)
            if len(valid)
            else np.nan
        )

        summary[f"std_{metric}"] = (
            np.std(valid)
            if len(valid)
            else np.nan
        )

        summary[f"min_{metric}"] = (
            np.min(valid)
            if len(valid)
            else np.nan
        )

        summary[f"max_{metric}"] = (
            np.max(valid)
            if len(valid)
            else np.nan
        )

    summary["steering_phase_spread"] = (
        summary["max_mean_steering"]
        - summary["min_mean_steering"]
    )

    summary["forward_phase_spread"] = (
        summary["max_mean_forward"]
        - summary["min_mean_forward"]
    )

    summary["recovery_success_percentage"] = (
        100 * np.mean([
            np.isfinite(
                row["exact_recovery_latency"]
            )
            for row in group
        ])
    )

    summaries.append(summary)

summary_lookup = {
    (
        row["architecture"],
        row["competition_weight"],
        row["current_l"],
        row["current_r"]
    ): row
    for row in summaries
}


#aggregate overall competition performance
def finite_mean(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    return (
        np.mean(values)
        if len(values)
        else np.nan
    )


def finite_max(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    return (
        np.max(values)
        if len(values)
        else np.nan
    )


performance = []

for architecture in architectures:

    for weight in competition_weights:

        selected = [
            row for row in rows
            if row["architecture"] == architecture
            and row["competition_weight"] == weight
        ]

        bilateral = [
            row for row in selected
            if row["bilateral_unequal"]
        ]

        equal = [
            row for row in selected
            if row["current_l"] == row["current_r"]
            and row["current_l"] > 0
        ]

        strong_equal = [
            row for row in equal
            if row["current_l"] == 3.25
        ]

        selected_summaries = [
            row for row in summaries
            if row["architecture"] == architecture
            and row["competition_weight"] == weight
            and row["current_l"] > 0
            and row["current_r"] > 0
            and row["current_l"] != row["current_r"]
        ]

        result = {
            "architecture": architecture,
            "competition_weight": weight,
            "bilateral_trials": len(bilateral),

            "correct_direction_percentage":
                100 * finite_mean([
                    row["correct_direction"]
                    for row in bilateral
                ]),

            "wrong_direction_percentage":
                100 * finite_mean([
                    row["wrong_direction"]
                    for row in bilateral
                ]),

            "neutral_direction_percentage":
                100 * np.mean([
                    row["actual_direction"] == 0
                    for row in bilateral
                ]),

            "correct_neural_dominance_percentage":
                100 * finite_mean([
                    row["correct_neural_dominance"]
                    for row in bilateral
                ]),

            "wrong_neural_dominance_percentage":
                100 * finite_mean([
                    row["wrong_neural_dominance"]
                    for row in bilateral
                ]),

            "correct_wta_percentage":
                100 * finite_mean([
                    row["correct_wta"]
                    for row in bilateral
                ]),

            "wrong_wta_percentage":
                100 * finite_mean([
                    row["wrong_wta"]
                    for row in bilateral
                ]),

            "robust_correct_configurations":
                sum(
                    row["mean_correct_direction"] == 1
                    for row in selected_summaries
                ),

            "robust_wta_configurations":
                sum(
                    row["mean_correct_wta"] == 1
                    for row in selected_summaries
                ),

            "mean_stronger_input_retention":
                finite_mean([
                    row["stronger_input_retention"]
                    for row in bilateral
                ]),

            "mean_weaker_input_suppression":
                finite_mean([
                    row["weaker_input_suppression"]
                    for row in bilateral
                ]),

            "mean_directed_steering":
                finite_mean([
                    row["expected_direction"]
                    * row["mean_steering"]
                    for row in bilateral
                ]),

            "mean_directed_steering_change":
                finite_mean([
                    row["directed_steering_change"]
                    for row in bilateral
                ]),

            "mean_correct_steering_samples":
                finite_mean([
                    row["correct_steering_percentage"]
                    for row in bilateral
                ]),

            "mean_wrong_steering_samples":
                finite_mean([
                    row["wrong_steering_percentage"]
                    for row in bilateral
                ]),

            "mean_equal_forward":
                finite_mean([
                    row["mean_forward"]
                    for row in equal
                ]),

            "mean_equal_backward_percentage":
                finite_mean([
                    row["backward_percentage"]
                    for row in equal
                ]),

            "mean_equal_stationary_percentage":
                finite_mean([
                    row["stationary_percentage"]
                    for row in equal
                ]),

            "strong_equal_forward":
                finite_mean([
                    row["mean_forward"]
                    for row in strong_equal
                ]),

            "strong_equal_forward_std":
                finite_mean([
                    row["forward_std"]
                    for row in strong_equal
                ]),

            "strong_equal_turn_rate":
                finite_mean([
                    row["turn_l_rate"]
                    for row in strong_equal
                ]),

            "strong_equal_backward_percentage":
                finite_mean([
                    row["backward_percentage"]
                    for row in strong_equal
                ]),

            "strong_equal_stationary_percentage":
                finite_mean([
                    row["stationary_percentage"]
                    for row in strong_equal
                ]),

            "worst_recovery_latency":
                finite_max([
                    row["exact_recovery_latency"]
                    for row in selected
                ]),

            "failed_recoveries":
                sum(
                    not np.isfinite(
                        row["exact_recovery_latency"]
                    )
                    for row in selected
                ),

            "maximum_phase_spread":
                finite_max([
                    row["steering_phase_spread"]
                    for row in selected_summaries
                ])
        }

        performance.append(result)


#save csv files
trials_path = (
    script_path.parent
    / "mutual_inhibition_trials.csv"
)

summary_path = (
    script_path.parent
    / "mutual_inhibition_summary.csv"
)

performance_path = (
    script_path.parent
    / "mutual_inhibition_performance.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print(f"Total trials: {len(rows)}")
print(f"Summary configurations: {len(summaries)}")
print(f"Performance configurations: {len(performance)}")
print(f"Unmatched mirrored traces: {len(trace_lookup)}")

print(
    "Control trials:",
    sum(
        row["current_l"] == 0
        and row["current_r"] == 0
        for row in rows
    )
)

validation_metrics = [
    "baseline_error",
    "final_recovery_error",
    "decoder_error",
    "unilateral_steering_error",
    "unilateral_forward_error",
    "unilateral_neural_error",
    "equal_input_spike_error",
    "equal_input_steering_error",
    "mirrored_velocity_trace_error",
    "mirrored_spike_trace_error"
]

for metric in validation_metrics:

    maximum = finite_max([
        row[metric] for row in rows
    ])

    print(f"Maximum {metric}: {maximum}")

print(
    "Missing mirrored velocity validations:",
    sum(
        not np.isfinite(
            row["mirrored_velocity_trace_error"]
        )
        for row in rows
    )
)

print(
    "Total drive mismatches:",
    sum(row["drive_mismatches"] for row in rows)
)

print(
    "Total inactive reverse spikes:",
    sum(row["inactive_reverse_spikes"] for row in rows)
)

print(
    "Minimum velocity:",
    min(row["minimum_velocity"] for row in rows)
)

print(
    "Maximum velocity:",
    max(row["maximum_velocity"] for row in rows)
)

print(
    "Failed practical recoveries:",
    sum(
        not np.isfinite(
            row["practical_recovery_latency"]
        )
        for row in rows
    )
)

print(
    "Failed exact recoveries:",
    sum(
        not np.isfinite(
            row["exact_recovery_latency"]
        )
        for row in rows
    )
)


#report bilateral unequal competition
print("\n" + "=" * 110)
print("BILATERAL UNEQUAL INPUT PERFORMANCE")
print("=" * 110)

for architecture in architectures:

    print(f"\n{architecture}")

    for row in performance:

        if row["architecture"] != architecture:
            continue

        print(
            f"W={row['competition_weight']:5.2f} | "
            f"Correct={row['correct_direction_percentage']:6.1f}% | "
            f"Wrong={row['wrong_direction_percentage']:6.1f}% | "
            f"Neutral={row['neutral_direction_percentage']:6.1f}% | "
            f"WTA={row['correct_wta_percentage']:6.1f}% | "
            f"Wrong WTA={row['wrong_wta_percentage']:5.1f}% | "
            f"Retention={row['mean_stronger_input_retention']:6.1f}% | "
            f"Suppression={row['mean_weaker_input_suppression']:6.1f}% | "
            f"Steering={row['mean_directed_steering']:6.3f} | "
            f"Recovery={row['worst_recovery_latency']:.3f}s"
        )


#report strongest equal stimulation
print("\n" + "=" * 110)
print("MAXIMUM EQUAL STIMULATION")
print("=" * 110)

for architecture in architectures:

    print(f"\n{architecture}")

    for row in performance:

        if row["architecture"] != architecture:
            continue

        print(
            f"W={row['competition_weight']:5.2f} | "
            f"TURN rate={row['strong_equal_turn_rate']:6.3f}Hz | "
            f"Forward={row['strong_equal_forward']:7.3f} | "
            f"Std={row['strong_equal_forward_std']:6.3f} | "
            f"Stationary={row['strong_equal_stationary_percentage']:6.1f}% | "
            f"Backward={row['strong_equal_backward_percentage']:6.1f}%"
        )


#report best tested competition configurations
print("\n" + "=" * 110)
print("BEST TESTED COMPETITION WEIGHTS")
print("=" * 110)

for architecture in architectures:

    selected = [
        row for row in performance
        if row["architecture"] == architecture
        and row["competition_weight"] > 0
        and row["failed_recoveries"] == 0
    ]

    #rank directional correctness before neural competition
    selected.sort(
        key=lambda row: (
            -row["correct_direction_percentage"],
            row["wrong_direction_percentage"],
            -row["correct_wta_percentage"],
            -row["mean_stronger_input_retention"],
            row["worst_recovery_latency"],
            row["competition_weight"]
        )
    )

    print(f"\n{architecture}")

    for row in selected[:5]:

        print(
            f"W={row['competition_weight']:5.2f} | "
            f"Correct={row['correct_direction_percentage']:6.1f}% | "
            f"WTA={row['correct_wta_percentage']:6.1f}% | "
            f"Robust WTA={row['robust_wta_configurations']}/20 | "
            f"Retention={row['mean_stronger_input_retention']:6.1f}% | "
            f"Suppression={row['mean_weaker_input_suppression']:6.1f}% | "
            f"Recovery={row['worst_recovery_latency']:.3f}s"
        )


#graph helper
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_performance(ax, metric, ylabel):

    for architecture in architectures:

        selected = [
            row for row in performance
            if row["architecture"] == architecture
        ]

        ax.plot(
            [row["competition_weight"] for row in selected],
            [row[metric] for row in selected],
            marker="o",
            label=architecture
        )

    ax.set_xlabel("Mutual inhibitory magnitude")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


#graph 1 directional correctness
fig, axes = plt.subplots(3, 1, figsize=(11, 12))

plot_performance(
    axes[0],
    "correct_direction_percentage",
    "Correct direction (%)"
)

plot_performance(
    axes[1],
    "wrong_direction_percentage",
    "Wrong direction (%)"
)

plot_performance(
    axes[2],
    "neutral_direction_percentage",
    "Neutral direction (%)"
)

save_figure(fig, "01_directional_agreement.png")


#graph 2 winner takes all
fig, axes = plt.subplots(2, 1, figsize=(11, 8))

plot_performance(
    axes[0],
    "correct_wta_percentage",
    "Correct winner takes all (%)"
)

plot_performance(
    axes[1],
    "wrong_wta_percentage",
    "Incorrect winner takes all (%)"
)

save_figure(fig, "02_winner_takes_all.png")


#graph 3 stronger and weaker neural activity
fig, axes = plt.subplots(2, 1, figsize=(11, 8))

plot_performance(
    axes[0],
    "mean_stronger_input_retention",
    "Stronger input rate retained (%)"
)

plot_performance(
    axes[1],
    "mean_weaker_input_suppression",
    "Weaker input rate suppressed (%)"
)

save_figure(fig, "03_neural_competition.png")


#graph 4 steering strength
fig, axes = plt.subplots(2, 1, figsize=(11, 8))

plot_performance(
    axes[0],
    "mean_directed_steering",
    "Directed steering (rad/s)"
)

plot_performance(
    axes[1],
    "mean_directed_steering_change",
    "Change from independent steering (rad/s)"
)

save_figure(fig, "04_steering_strength.png")


#graph 5 equal input behaviour
fig, axes = plt.subplots(3, 1, figsize=(11, 12))

plot_performance(
    axes[0],
    "strong_equal_forward",
    "Mean forward velocity (rad/s)"
)

plot_performance(
    axes[1],
    "strong_equal_forward_std",
    "Forward velocity standard deviation"
)

plot_performance(
    axes[2],
    "strong_equal_turn_rate",
    "TURN firing rate (Hz)"
)

axes[0].axhline(
    0,
    color="black",
    linestyle="--"
)

save_figure(fig, "05_equal_input_behaviour.png")


#graph 6 recovery and phase sensitivity
fig, axes = plt.subplots(2, 1, figsize=(11, 8))

plot_performance(
    axes[0],
    "worst_recovery_latency",
    "Worst recovery latency (s)"
)

plot_performance(
    axes[1],
    "maximum_phase_spread",
    "Maximum steering phase spread (rad/s)"
)

save_figure(fig, "06_recovery_and_phase.png")


#graph 7 directional competition heatmaps
selected_weights = [0.0, 1.0, 2.5, 6.0]

fig, axes = plt.subplots(
    4,
    4,
    figsize=(18, 16),
    constrained_layout=True
)

for i, architecture in enumerate(architectures):

    for j, weight in enumerate(selected_weights):

        matrix = np.array([
            [
                summary_lookup[
                    (
                        architecture,
                        weight,
                        current_l,
                        current_r
                    )
                ]["mean_mean_steering"]

                for current_r in currents
            ]

            for current_l in currents
        ])

        ax = axes[i, j]

        image = ax.imshow(
            matrix,
            origin="lower",
            cmap="coolwarm",
            vmin=-6.28,
            vmax=6.28
        )

        ax.set_title(
            f"{architecture}, W={weight}"
        )

        ax.set_xticks(range(len(currents)))
        ax.set_yticks(range(len(currents)))

        ax.set_xticklabels(currents)
        ax.set_yticklabels(currents)

        ax.set_xlabel("TURN_R current")
        ax.set_ylabel("TURN_L current")

        for r in range(len(currents)):

            for c in range(len(currents)):

                ax.text(
                    c,
                    r,
                    f"{matrix[r, c]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7
                )

fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    label="Steering (rad/s)",
    shrink=0.8
)

fig.savefig(
    graph_dir / "07_steering_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)


#graph 8 representative neural and motor responses
representative_conditions = [
    (0.0, 2.0, 1.65),
    (1.0, 2.0, 1.65),
    (4.0, 2.0, 1.65),
    (4.0, 3.25, 3.25)
]

fig, axes = plt.subplots(
    4,
    3,
    figsize=(17, 14)
)

for i, condition in enumerate(
    representative_conditions
):

    weight, current_l, current_r = condition

    _, trace = run_trial(
        "CT",
        current_l,
        current_r,
        0,
        weight
    )

    time = trace["time"]

    axes[i, 0].plot(
        time,
        trace["potentials"][:, TURN_L],
        label="TURN_L"
    )

    axes[i, 0].plot(
        time,
        trace["potentials"][:, TURN_R],
        label="TURN_R"
    )

    axes[i, 0].axhline(
        threshold,
        color="black",
        linestyle="--"
    )

    left_times = time[
        trace["spikes"][:, TURN_L] == 1
    ]

    right_times = time[
        trace["spikes"][:, TURN_R] == 1
    ]

    axes[i, 1].eventplot(
        [left_times, right_times],
        lineoffsets=[1, 0],
        colors=["tab:blue", "tab:orange"]
    )

    axes[i, 1].set_yticks([0, 1])
    axes[i, 1].set_yticklabels(
        ["TURN_R", "TURN_L"]
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][:, 0],
        label="Left wheel"
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][:, 1],
        label="Right wheel"
    )

    axes[i, 0].set_title(
        f"W={weight}, L={current_l}, R={current_r}"
    )

    axes[i, 1].set_title("TURN spike trains")
    axes[i, 2].set_title("Wheel velocities")

    axes[i, 0].set_ylabel("Membrane potential")
    axes[i, 2].set_ylabel("Velocity (rad/s)")

    for ax in axes[i]:

        ax.axvspan(
            0,
            competition_steps * dt,
            alpha=0.1
        )

        ax.set_xlim(-0.3, 1.5)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)

    axes[i, 0].legend()
    axes[i, 2].legend()

save_figure(fig, "08_representative_responses.png")


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
