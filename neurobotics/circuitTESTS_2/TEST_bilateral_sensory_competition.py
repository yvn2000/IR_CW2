
import sys
import csv
from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#paths
script_path = Path(__file__).resolve()

sys.path.insert(
    0,
    str(script_path.parent.parent)
)

from LIF_neuron import LIFNeuron
from SlidingWindowDecoder import SlidingWindowDecoder

graph_dir = (
    script_path.parent
    / f"GRAPHS_{script_path.stem}"
)

graph_dir.mkdir(parents=True, exist_ok=True)


#neural parameters
dt = 0.032
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0
max_neural_frequency = 1 / dt

drive_current = 3.25
drive_weight = 2.0
motor_inhibition = 1.25

window_steps = 10
max_velocity = 6.28
baseline_velocity = 3.14

tolerance = 1e-9
steering_tolerance = 0.314


#experimental parameters
configurations = {
    "A_equal_1.5": (1.5, 1.5, 1.5),
    "B_equal_2.0": (2.0, 2.0, 2.0),
    "C_equal_2.25": (2.25, 2.25, 2.25),
    "D_equal_2.5": (2.5, 2.5, 2.5),
    "E_front_2.0": (2.5, 2.0, 1.5),
    "F_side_2.0": (1.5, 2.0, 2.5),
    "G_side_2.5": (1.875, 2.5, 3.125)
}

competition_weights = [
    0.0, 0.5, 1.0, 1.5, 2.0,
    2.5, 3.0, 4.0, 6.0, 8.0
]

profiles = {
    "clear": (0.0, 0.0, 0.0),
    "background": (0.1, 0.1, 0.1),
    "front_moderate": (0.5, 0.0, 0.0),
    "front_maximum": (1.0, 0.0, 0.0),
    "diagonal_moderate": (0.0, 0.5, 0.0),
    "side_moderate": (0.0, 0.0, 0.5),
    "side_maximum": (0.0, 0.0, 1.0),
    "front_obstacle": (1.0, 0.5, 0.1),
    "side_obstacle": (0.1, 0.5, 1.0),
    "uniform_weak": (0.25, 0.25, 0.25),
    "uniform_moderate": (0.5, 0.5, 0.5),
    "uniform_maximum": (1.0, 1.0, 1.0)
}


#encoder phases ordered front diagonal side
zero_phase = (0.0, 0.0, 0.0)
phase_a = (0.0, 1/3, 2/3)
phase_b = (2/3, 1/3, 0.0)

phase_arrangements = {
    "synchronous": (zero_phase, zero_phase),
    "matched_staggered": (phase_a, phase_a),
    "staggered_ab": (phase_a, phase_b),
    "staggered_ba": (phase_b, phase_a),
    "mixed_za": (zero_phase, phase_a),
    "mixed_az": (phase_a, zero_phase)
}

mirror_phases = {
    "synchronous": "synchronous",
    "matched_staggered": "matched_staggered",
    "staggered_ab": "staggered_ba",
    "staggered_ba": "staggered_ab",
    "mixed_za": "mixed_az",
    "mixed_az": "mixed_za"
}


#simulation phases
baseline_steps = 100
settling_steps = 160
measurement_steps = 320
recovery_steps = 100

stimulus_steps = (
    settling_steps + measurement_steps
)

stimulus_start = baseline_steps

stimulus_end = (
    stimulus_start + stimulus_steps
)

total_steps = (
    stimulus_end + recovery_steps
)

measurement_duration = (
    measurement_steps * dt
)

steady = slice(
    stimulus_start + settling_steps,
    stimulus_end
)


#neuron indices
DRIVE = 0
TURN_L = 1
TURN_R = 2
LF = 3
RF = 4

neuron_count = 5


#utility functions
def finite_mean(values):

    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]

    return (
        np.mean(valid)
        if len(valid) > 0
        else np.nan
    )


def finite_max(values):

    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]

    return (
        np.max(valid)
        if len(valid) > 0
        else np.nan
    )


def direction(value, threshold_value):

    if value > threshold_value:
        return 1

    if value < -threshold_value:
        return -1

    return 0


def write_csv(path, rows):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def sustained_latency(condition, minimum_steps=10):

    condition = np.asarray(condition, dtype=bool)

    for i in range(
        len(condition) - minimum_steps + 1
    ):

        if np.all(condition[i:]):

            return (i + 1) * dt

    return np.nan


def first_latency(condition):

    indices = np.flatnonzero(condition)

    return (
        (indices[0] + 1) * dt
        if len(indices) > 0
        else np.nan
    )


#generate deterministic sensory spike trains
def generate_sensory_spikes(
    profile_name,
    initial_phases
):

    inputs = np.asarray(
        profiles[profile_name],
        dtype=float
    )

    phases = np.asarray(
        initial_phases,
        dtype=float
    ).copy()

    increments = (
        inputs * max_frequency * dt
    )

    spikes = np.zeros(
        (total_steps, 3),
        dtype=np.int8
    )

    for t in range(
        stimulus_start,
        stimulus_end
    ):

        phases += increments

        fired = phases >= 1.0 - 1e-12

        spikes[t] = fired

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    return spikes


#precompute sensory inputs
unique_phases = {
    phase
    for arrangement in phase_arrangements.values()
    for phase in arrangement
}

sensory_cache = {}

for profile_name, phases in product(
    profiles,
    unique_phases
):

    sensory_cache[
        (profile_name, phases)
    ] = generate_sensory_spikes(
        profile_name,
        phases
    )


#precompute weighted sensory currents
current_cache = {}

for configuration, weights in configurations.items():

    weights = np.asarray(weights)

    for key, spikes in sensory_cache.items():

        delayed = np.zeros_like(spikes)

        delayed[1:] = spikes[:-1]

        current_cache[
            (configuration, *key)
        ] = delayed @ weights


#create recurrent weight matrix
def create_weights(competition_weight):

    weights = np.zeros(
        (neuron_count, neuron_count)
    )

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    weights[LF, TURN_L] = -motor_inhibition
    weights[RF, TURN_R] = -motor_inhibition

    weights[TURN_L, TURN_R] = -competition_weight
    weights[TURN_R, TURN_L] = -competition_weight

    return weights


weight_matrices = {
    weight: create_weights(weight)
    for weight in competition_weights
}


#simulate bilateral competition
def run_trial(
    configuration,
    competition_weight,
    right_profile,
    left_profile,
    phase_name,
    return_trace=False
):

    right_phase, left_phase = (
        phase_arrangements[phase_name]
    )

    right_spikes = sensory_cache[
        (right_profile, right_phase)
    ]

    left_spikes = sensory_cache[
        (left_profile, left_phase)
    ]

    right_current = current_cache[
        (
            configuration,
            right_profile,
            right_phase
        )
    ]

    left_current = current_cache[
        (
            configuration,
            left_profile,
            left_phase
        )
    ]

    weights = weight_matrices[
        competition_weight
    ]

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )

        for _ in range(neuron_count)
    ]

    left_decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=max_neural_frequency,
        max_velocity=max_velocity
    )

    right_decoder = SlidingWindowDecoder(
        window_steps=window_steps,
        dt=dt,
        reference_frequency=max_neural_frequency,
        max_velocity=max_velocity
    )

    spikes = np.zeros(
        (total_steps, neuron_count),
        dtype=np.int8
    )

    potentials = np.zeros(
        (total_steps, neuron_count)
    )

    velocities = np.zeros(
        (total_steps, 2)
    )

    previous_spikes = np.zeros(
        neuron_count,
        dtype=np.int8
    )

    external_current = np.zeros(
        neuron_count
    )

    external_current[DRIVE] = drive_current

    for t in range(total_steps):

        external_current[TURN_L] = (
            right_current[t]
        )

        external_current[TURN_R] = (
            left_current[t]
        )

        currents = (
            external_current
            + weights @ previous_spikes
        )

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                currents[i],
                dt
            )

            spikes[t, i] = int(spike)
            potentials[t, i] = potential

        left_velocity, _, _ = (
            left_decoder.step(
                int(spikes[t, LF])
            )
        )

        right_velocity, _, _ = (
            right_decoder.step(
                int(spikes[t, RF])
            )
        )

        velocities[t] = (
            left_velocity,
            right_velocity
        )

        previous_spikes = spikes[t].copy()

    #calculate wheel behaviour
    steering = (
        velocities[:, 1]
        - velocities[:, 0]
    )

    forward = np.mean(
        velocities,
        axis=1
    )

    steady_steering = steering[steady]
    steady_forward = forward[steady]

    mean_steering = np.mean(
        steady_steering
    )

    rates = (
        np.sum(spikes[steady], axis=0)
        / measurement_duration
    )

    right_inputs = np.asarray(
        profiles[right_profile]
    )

    left_inputs = np.asarray(
        profiles[left_profile]
    )

    right_active = np.any(
        right_inputs > 0
    )

    left_active = np.any(
        left_inputs > 0
    )

    unilateral = (
        right_active != left_active
    )

    equal_inputs = np.array_equal(
        right_inputs,
        left_inputs
    )

    #identify unambiguous intensity comparisons
    right_stronger = (
        np.all(right_inputs >= left_inputs)
        and np.any(right_inputs > left_inputs)
    )

    left_stronger = (
        np.all(left_inputs >= right_inputs)
        and np.any(left_inputs > right_inputs)
    )

    expected_direction = (
        1 if right_stronger
        else -1 if left_stronger
        else 0
    )

    matched_profile = False

    if right_active and left_active:

        right_shape = (
            right_inputs / np.max(right_inputs)
        )

        left_shape = (
            left_inputs / np.max(left_inputs)
        )

        matched_profile = (
            np.allclose(
                right_shape,
                left_shape,
                atol=tolerance,
                rtol=0
            )
            and not equal_inputs
        )

    actual_direction = direction(
        mean_steering,
        steering_tolerance
    )

    neural_direction = direction(
        rates[TURN_L] - rates[TURN_R],
        tolerance
    )

    #measure direction correctness
    if expected_direction != 0:

        directed_steering = (
            expected_direction
            * steady_steering
        )

        correct_percentage = (
            100 * np.mean(
                directed_steering
                > steering_tolerance
            )
        )

        wrong_percentage = (
            100 * np.mean(
                directed_steering
                < -steering_tolerance
            )
        )

        steering_latency = first_latency(
            expected_direction
            * steering[
                stimulus_start:stimulus_end
            ]
            > steering_tolerance
        )

        correct_direction = int(
            actual_direction
            == expected_direction
        )

        wrong_direction = int(
            actual_direction
            == -expected_direction
        )

    else:

        correct_percentage = np.nan
        wrong_percentage = np.nan
        steering_latency = np.nan
        correct_direction = np.nan
        wrong_direction = np.nan

    #measure winner-take-all behaviour
    left_only = (
        rates[TURN_L] > 0
        and rates[TURN_R] == 0
    )

    right_only = (
        rates[TURN_R] > 0
        and rates[TURN_L] == 0
    )

    winner_take_all = int(
        left_only or right_only
    )

    correct_wta = (
        int(
            (left_only and expected_direction == 1)
            or
            (right_only and expected_direction == -1)
        )

        if expected_direction != 0
        else np.nan
    )

    #measure recovery
    recovery_velocities = (
        velocities[stimulus_end:]
    )

    recovery_error = np.max(
        np.abs(
            recovery_velocities
            - baseline_velocity
        ),
        axis=1
    )

    practical_recovery = sustained_latency(
        recovery_error <= steering_tolerance
    )

    exact_recovery = sustained_latency(
        recovery_error <= tolerance
    )

    #validate sliding-window decoding
    kernel = np.ones(window_steps)

    reference_left = (
        np.convolve(
            spikes[:, LF],
            kernel,
            mode="full"
        )[:total_steps]
        * max_velocity
        / window_steps
    )

    reference_right = (
        np.convolve(
            spikes[:, RF],
            kernel,
            mode="full"
        )[:total_steps]
        * max_velocity
        / window_steps
    )

    decoder_error = max(
        np.max(
            np.abs(
                velocities[:, 0]
                - reference_left
            )
        ),
        np.max(
            np.abs(
                velocities[:, 1]
                - reference_right
            )
        )
    )

    #validate synchronous neural dynamics
    previous = np.zeros_like(spikes)
    previous[1:] = spikes[:-1]

    reference_currents = (
        previous @ weights.T
    )

    reference_currents[:, DRIVE] += (
        drive_current
    )

    reference_currents[:, TURN_L] += (
        right_current
    )

    reference_currents[:, TURN_R] += (
        left_current
    )

    previous_potentials = np.zeros_like(
        potentials
    )

    previous_potentials[1:] = np.where(
        spikes[:-1] == 1,
        reset_potential,
        potentials[:-1]
    )

    reference_potentials = (
        previous_potentials
        + (dt / tau)
        * (
            resistance * reference_currents
            - previous_potentials
        )
    )

    potential_error = np.max(
        np.abs(
            potentials
            - reference_potentials
        )
    )

    spike_mismatches = np.count_nonzero(
        spikes
        != (potentials >= threshold)
    )

    #measure sensory encoding accuracy
    right_rates = (
        np.sum(right_spikes[steady], axis=0)
        / measurement_duration
    )

    left_rates = (
        np.sum(left_spikes[steady], axis=0)
        / measurement_duration
    )

    encoding_error = max(
        np.max(
            np.abs(
                right_rates
                - right_inputs * max_frequency
            )
        ),
        np.max(
            np.abs(
                left_rates
                - left_inputs * max_frequency
            )
        )
    )

    row = {
        "configuration": configuration,
        "competition_weight": competition_weight,

        "right_profile": right_profile,
        "left_profile": left_profile,
        "phase": phase_name,

        "right_front": right_inputs[0],
        "right_diagonal": right_inputs[1],
        "right_side": right_inputs[2],

        "left_front": left_inputs[0],
        "left_diagonal": left_inputs[1],
        "left_side": left_inputs[2],

        "right_intensity": np.sum(right_inputs),
        "left_intensity": np.sum(left_inputs),

        "unilateral": int(unilateral),
        "equal_inputs": int(equal_inputs),
        "matched_profile": int(matched_profile),

        "expected_direction": expected_direction,
        "actual_direction": actual_direction,
        "neural_direction": neural_direction,

        "drive_rate": rates[DRIVE],
        "turn_l_rate": rates[TURN_L],
        "turn_r_rate": rates[TURN_R],
        "lf_rate": rates[LF],
        "rf_rate": rates[RF],

        "mean_right_sensory_current":
            np.mean(right_current[steady]),

        "mean_left_sensory_current":
            np.mean(left_current[steady]),

        "mean_left_velocity":
            np.mean(velocities[steady, 0]),

        "mean_right_velocity":
            np.mean(velocities[steady, 1]),

        "mean_forward":
            np.mean(steady_forward),

        "mean_steering": mean_steering,

        "mean_absolute_steering":
            np.mean(np.abs(steady_steering)),

        "steering_std":
            np.std(steady_steering),

        "forward_std":
            np.std(steady_forward),

        "stationary_percentage":
            100 * np.mean(
                np.max(
                    np.abs(velocities[steady]),
                    axis=1
                ) <= tolerance
            ),

        "slow_forward_percentage":
            100 * np.mean(
                steady_forward
                < baseline_velocity * 0.5
            ),

        "left_steering_percentage":
            100 * np.mean(
                steady_steering
                > steering_tolerance
            ),

        "right_steering_percentage":
            100 * np.mean(
                steady_steering
                < -steering_tolerance
            ),

        "neutral_steering_percentage":
            100 * np.mean(
                np.abs(steady_steering)
                <= steering_tolerance
            ),

        "correct_direction": correct_direction,
        "wrong_direction": wrong_direction,

        "instantaneous_correct_percentage":
            correct_percentage,

        "instantaneous_wrong_percentage":
            wrong_percentage,

        "winner_take_all": winner_take_all,
        "correct_wta": correct_wta,

        "simultaneous_turn_spikes_percentage":
            100 * np.mean(
                (spikes[steady, TURN_L] == 1)
                & (spikes[steady, TURN_R] == 1)
            ),

        "minimum_turn_potential":
            np.min(
                potentials[:, [TURN_L, TURN_R]]
            ),

        "steering_latency": steering_latency,

        "practical_recovery_latency":
            practical_recovery,

        "exact_recovery_latency":
            exact_recovery,

        "post_stimulus_turn_spikes":
            np.sum(
                spikes[
                    stimulus_end:,
                    [TURN_L, TURN_R]
                ]
            ),

        "post_stimulus_steering_area":
            np.sum(
                np.abs(steering[stimulus_end:])
            ) * dt,

        "maximum_encoding_error":
            encoding_error,

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "decoder_error":
            decoder_error,

        "baseline_error":
            np.max(
                np.abs(
                    velocities[
                        baseline_steps - 20:
                        baseline_steps
                    ]
                    - baseline_velocity
                )
            ),

        "final_recovery_error":
            np.max(
                np.abs(
                    velocities[-20:]
                    - baseline_velocity
                )
            ),

        "minimum_velocity":
            np.min(velocities),

        "maximum_velocity":
            np.max(velocities)
    }

    if return_trace:

        trace = {
            "time":
                (np.arange(total_steps) + 1) * dt,

            "right_spikes": right_spikes,
            "left_spikes": left_spikes,
            "spikes": spikes,
            "potentials": potentials,
            "velocities": velocities,
            "steering": steering,
            "forward": forward
        }

        return row, trace

    return row


#run all experimental configurations
rows = []
lookup = {}

expected_trials = (
    len(configurations)
    * len(competition_weights)
    * len(profiles) ** 2
    * len(phase_arrangements)
)

print("=" * 110)
print("BILATERAL SENSORY COMPETITION")
print("=" * 110)

print("Expected trials:", expected_trials)
print("Steps per trial:", total_steps)
print("Measurement duration:", measurement_duration)

for configuration in configurations:

    print(f"\nRunning {configuration}")

    for competition_weight in competition_weights:

        for right_profile, left_profile, phase_name in product(
            profiles,
            profiles,
            phase_arrangements
        ):

            row = run_trial(
                configuration,
                competition_weight,
                right_profile,
                left_profile,
                phase_name
            )

            key = (
                configuration,
                competition_weight,
                right_profile,
                left_profile,
                phase_name
            )

            rows.append(row)
            lookup[key] = row

        print(
            f"Inhibition={competition_weight:4.1f} | "
            f"Completed {len(rows)}/{expected_trials}"
        )


#compare with isolated directional responses
for row in rows:

    configuration = row["configuration"]
    weight = row["competition_weight"]

    right_profile = row["right_profile"]
    left_profile = row["left_profile"]
    phase = row["phase"]

    isolated_l = lookup[
        (
            configuration,
            0.0,
            right_profile,
            "clear",
            phase
        )
    ]["turn_l_rate"]

    isolated_r = lookup[
        (
            configuration,
            0.0,
            "clear",
            left_profile,
            phase
        )
    ]["turn_r_rate"]

    independent_direction = direction(
        isolated_l - isolated_r,
        tolerance
    )

    row["isolated_l_rate"] = isolated_l
    row["isolated_r_rate"] = isolated_r

    row["independent_direction"] = (
        independent_direction
    )

    row["independent_correct_direction"] = (
        int(
            row["actual_direction"]
            == independent_direction
        )

        if independent_direction != 0
        else np.nan
    )

    row["independent_wrong_direction"] = (
        int(
            row["actual_direction"]
            == -independent_direction
        )

        if independent_direction != 0
        else np.nan
    )

    reference = lookup[
        (
            configuration,
            0.0,
            right_profile,
            left_profile,
            phase
        )
    ]

    row["steering_change_from_zero"] = (
        row["mean_steering"]
        - reference["mean_steering"]
    )

    row["forward_change_from_zero"] = (
        row["mean_forward"]
        - reference["mean_forward"]
    )

    if independent_direction != 0:

        if independent_direction == 1:

            stronger_reference = isolated_l
            weaker_reference = isolated_r

            stronger_rate = row["turn_l_rate"]
            weaker_rate = row["turn_r_rate"]

        else:

            stronger_reference = isolated_r
            weaker_reference = isolated_l

            stronger_rate = row["turn_r_rate"]
            weaker_rate = row["turn_l_rate"]

        row["stronger_retention_percentage"] = (
            100
            * stronger_rate
            / stronger_reference
        )

        row["weaker_suppression_percentage"] = (
            100
            * (1 - weaker_rate / weaker_reference)

            if weaker_reference > 0
            else np.nan
        )

    else:

        row["stronger_retention_percentage"] = np.nan
        row["weaker_suppression_percentage"] = np.nan


#validate mirror symmetry
mirror_errors = []
unilateral_errors = []
symmetric_errors = []
zero_competition_errors = []

for row in rows:

    configuration = row["configuration"]
    weight = row["competition_weight"]

    right_profile = row["right_profile"]
    left_profile = row["left_profile"]
    phase = row["phase"]

    mirror = lookup[
        (
            configuration,
            weight,
            left_profile,
            right_profile,
            mirror_phases[phase]
        )
    ]

    mirror_errors.append(
        max(
            abs(
                row["mean_steering"]
                + mirror["mean_steering"]
            ),
            abs(
                row["mean_forward"]
                - mirror["mean_forward"]
            ),
            abs(
                row["turn_l_rate"]
                - mirror["turn_r_rate"]
            ),
            abs(
                row["turn_r_rate"]
                - mirror["turn_l_rate"]
            )
        )
    )

    if row["unilateral"]:

        unilateral_errors.append(
            max(
                abs(row["steering_change_from_zero"]),
                abs(row["forward_change_from_zero"])
            )
        )

    if (
        row["equal_inputs"]
        and phase in [
            "synchronous",
            "matched_staggered"
        ]
    ):

        symmetric_errors.append(
            row["mean_absolute_steering"]
        )

    if weight == 0:

        zero_competition_errors.append(
            max(
                abs(
                    row["turn_l_rate"]
                    - row["isolated_l_rate"]
                ),
                abs(
                    row["turn_r_rate"]
                    - row["isolated_r_rate"]
                )
            )
        )


#aggregate phase arrangements
groups = defaultdict(list)

for row in rows:

    key = (
        row["configuration"],
        row["competition_weight"],
        row["right_profile"],
        row["left_profile"]
    )

    groups[key].append(row)

summaries = []

summary_metrics = [
    "turn_l_rate",
    "turn_r_rate",
    "mean_left_velocity",
    "mean_right_velocity",
    "mean_forward",
    "mean_steering",
    "mean_absolute_steering",
    "steering_std",
    "stationary_percentage",
    "slow_forward_percentage",
    "correct_direction",
    "wrong_direction",
    "instantaneous_correct_percentage",
    "instantaneous_wrong_percentage",
    "winner_take_all",
    "correct_wta",
    "independent_correct_direction",
    "independent_wrong_direction",
    "stronger_retention_percentage",
    "weaker_suppression_percentage",
    "steering_latency",
    "practical_recovery_latency",
    "exact_recovery_latency",
    "post_stimulus_steering_area"
]

for key, group in groups.items():

    configuration, weight, right, left = key

    summary = {
        "configuration": configuration,
        "competition_weight": weight,
        "right_profile": right,
        "left_profile": left,
        "trial_count": len(group)
    }

    for metric in summary_metrics:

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

    summary["steering_phase_spread"] = (
        summary["max_mean_steering"]
        - summary["min_mean_steering"]
    )

    summary["forward_phase_spread"] = (
        summary["max_mean_forward"]
        - summary["min_mean_forward"]
    )

    summaries.append(summary)


#aggregate performance
performance_groups = defaultdict(list)

for row in rows:

    performance_groups[
        (
            row["configuration"],
            row["competition_weight"]
        )
    ].append(row)

performance = []

for key, group in performance_groups.items():

    configuration, weight = key

    unilateral = [
        row for row in group
        if row["unilateral"]
        and max(
            row["right_intensity"],
            row["left_intensity"]
        ) > 0.3 + tolerance
    ]

    unilateral_moderate = [
        row for row in group
        if row["unilateral"]
        and (
            row["right_profile"] in [
                "front_moderate",
                "diagonal_moderate",
                "side_moderate"
            ]
            or row["left_profile"] in [
                "front_moderate",
                "diagonal_moderate",
                "side_moderate"
            ]
        )
    ]

    matched = [
        row for row in group
        if row["matched_profile"]
    ]

    bilateral_ordered = [
        row for row in group
        if not row["unilateral"]
        and row["expected_direction"] != 0
    ]

    independent = [
        row for row in group
        if not row["unilateral"]
        and not row["equal_inputs"]
        and row["independent_direction"] != 0
    ]

    equal = [
        row for row in group
        if row["equal_inputs"]
        and row["right_profile"] != "clear"
    ]

    equal_maximum = [
        row for row in group
        if row["right_profile"] == "uniform_maximum"
        and row["left_profile"] == "uniform_maximum"
    ]

    background = [
        row for row in group
        if row["right_profile"] in [
            "clear", "background"
        ]
        and row["left_profile"] in [
            "clear", "background"
        ]
    ]

    selected_summaries = [
        row for row in summaries
        if row["configuration"] == configuration
        and row["competition_weight"] == weight
    ]

    result = {
        "configuration": configuration,
        "competition_weight": weight,
        "trial_count": len(group),

        "unilateral_count": len(unilateral),

        "unilateral_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in unilateral
            ]),

        "unilateral_moderate_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in unilateral_moderate
            ]),

        "unilateral_mean_directed_steering":
            finite_mean([
                row["expected_direction"]
                * row["mean_steering"]
                for row in unilateral
            ]),

        "matched_profile_count": len(matched),

        "matched_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in matched
            ]),

        "matched_wrong_percentage":
            100 * finite_mean([
                row["wrong_direction"]
                for row in matched
            ]),

        "bilateral_ordered_count":
            len(bilateral_ordered),

        "bilateral_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in bilateral_ordered
            ]),

        "bilateral_wrong_percentage":
            100 * finite_mean([
                row["wrong_direction"]
                for row in bilateral_ordered
            ]),

        "bilateral_correct_wta_percentage":
            100 * finite_mean([
                row["correct_wta"]
                for row in bilateral_ordered
            ]),

        "bilateral_mean_directed_steering":
            finite_mean([
                row["expected_direction"]
                * row["mean_steering"]
                for row in bilateral_ordered
            ]),

        "bilateral_instantaneous_correct_percentage":
            finite_mean([
                row["instantaneous_correct_percentage"]
                for row in bilateral_ordered
            ]),

        "bilateral_instantaneous_wrong_percentage":
            finite_mean([
                row["instantaneous_wrong_percentage"]
                for row in bilateral_ordered
            ]),

        "independent_count": len(independent),

        "independent_correct_percentage":
            100 * finite_mean([
                row["independent_correct_direction"]
                for row in independent
            ]),

        "independent_wrong_percentage":
            100 * finite_mean([
                row["independent_wrong_direction"]
                for row in independent
            ]),

        "stronger_retention_percentage":
            finite_mean([
                row["stronger_retention_percentage"]
                for row in independent
            ]),

        "weaker_suppression_percentage":
            finite_mean([
                row["weaker_suppression_percentage"]
                for row in independent
            ]),

        "equal_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in equal
            ]),

        "equal_mean_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in equal
            ]),

        "equal_maximum_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in equal_maximum
            ]),

        "equal_maximum_stationary_percentage":
            finite_mean([
                row["stationary_percentage"]
                for row in equal_maximum
            ]),

        "equal_maximum_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in equal_maximum
            ]),

        "background_mean_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in background
            ]),

        "background_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in background
            ]),

        "background_steering_percentage":
            finite_mean([
                100 - row["neutral_steering_percentage"]
                for row in background
            ]),

        "mean_phase_steering_spread":
            finite_mean([
                row["steering_phase_spread"]
                for row in selected_summaries
            ]),

        "maximum_phase_steering_spread":
            finite_max([
                row["steering_phase_spread"]
                for row in selected_summaries
            ]),

        "mean_steering_latency":
            finite_mean([
                row["steering_latency"]
                for row in unilateral
            ]),

        "maximum_exact_recovery_latency":
            finite_max([
                row["exact_recovery_latency"]
                for row in group
            ]),

        "recovery_failures":
            sum(
                not np.isfinite(
                    row["exact_recovery_latency"]
                )
                for row in group
            )
    }

    performance.append(result)


#save experimental results
trials_path = (
    script_path.parent
    / "bilateral_sensory_competition_trials.csv"
)

summary_path = (
    script_path.parent
    / "bilateral_sensory_competition_summary.csv"
)

performance_path = (
    script_path.parent
    / "bilateral_sensory_competition_performance.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print("Total trials:", len(rows))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))

controls = [
    row for row in rows
    if row["right_profile"] == "clear"
    and row["left_profile"] == "clear"
]

print("Control trials:", len(controls))

print(
    "Maximum control directional firing rate:",
    max(
        max(
            row["turn_l_rate"],
            row["turn_r_rate"]
        )
        for row in controls
    )
)

print(
    "Maximum control steering:",
    max(
        row["mean_absolute_steering"]
        for row in controls
    )
)

print(
    "Maximum control forward error:",
    max(
        abs(
            row["mean_forward"]
            - baseline_velocity
        )
        for row in controls
    )
)

for metric in [
    "maximum_encoding_error",
    "potential_error",
    "decoder_error",
    "baseline_error",
    "final_recovery_error"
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
    sum(
        row["spike_mismatches"]
        for row in rows
    )
)

print(
    "Maximum mirror error:",
    max(mirror_errors)
)

print(
    "Maximum unilateral reference error:",
    max(unilateral_errors)
)

print(
    "Maximum symmetric input steering:",
    max(symmetric_errors)
)

print(
    "Maximum zero competition reference error:",
    max(zero_competition_errors)
)

print(
    "Minimum wheel velocity:",
    min(
        row["minimum_velocity"]
        for row in rows
    )
)

print(
    "Maximum wheel velocity:",
    max(
        row["maximum_velocity"]
        for row in rows
    )
)

print(
    "Total recovery failures:",
    sum(
        row["recovery_failures"]
        for row in performance
    )
)


#report directional performance
print("\n" + "=" * 110)
print("DIRECTIONAL PERFORMANCE")
print("=" * 110)

for row in performance:

    print(
        f"{row['configuration']:16s} | "
        f"G={row['competition_weight']:4.1f} | "
        f"Unilateral={row['unilateral_correct_percentage']:6.2f}% | "
        f"Moderate={row['unilateral_moderate_correct_percentage']:6.2f}% | "
        f"Matched={row['matched_correct_percentage']:6.2f}% | "
        f"Bilateral={row['bilateral_correct_percentage']:6.2f}% | "
        f"Wrong={row['bilateral_wrong_percentage']:6.2f}% | "
        f"Independent={row['independent_correct_percentage']:6.2f}%"
    )


#report competition performance
print("\n" + "=" * 110)
print("NEURAL COMPETITION")
print("=" * 110)

for row in performance:

    print(
        f"{row['configuration']:16s} | "
        f"G={row['competition_weight']:4.1f} | "
        f"WTA={row['bilateral_correct_wta_percentage']:6.2f}% | "
        f"Retention={row['stronger_retention_percentage']:7.2f}% | "
        f"Suppression={row['weaker_suppression_percentage']:7.2f}% | "
        f"Directed steering={row['bilateral_mean_directed_steering']:6.3f}rad/s | "
        f"Instant wrong={row['bilateral_instantaneous_wrong_percentage']:6.2f}%"
    )


#report equal stimulation and background behaviour
print("\n" + "=" * 110)
print("EQUAL INPUTS AND BACKGROUND")
print("=" * 110)

for row in performance:

    print(
        f"{row['configuration']:16s} | "
        f"G={row['competition_weight']:4.1f} | "
        f"Equal forward={row['equal_mean_forward']:6.3f} | "
        f"Max equal forward={row['equal_maximum_mean_forward']:6.3f} | "
        f"Max equal stationary={row['equal_maximum_stationary_percentage']:6.2f}% | "
        f"Equal abs steering={row['equal_mean_absolute_steering']:6.3f} | "
        f"Background steering={row['background_mean_absolute_steering']:6.3f} | "
        f"Background forward={row['background_mean_forward']:6.3f}"
    )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_metric(ax, metric, ylabel):

    for configuration in configurations:

        selected = [
            row for row in performance
            if row["configuration"] == configuration
        ]

        ax.plot(
            [
                row["competition_weight"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=configuration
        )

    ax.set_xlabel("Mutual inhibition magnitude")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


#graph 1 directional correctness
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "unilateral_correct_percentage",
        "Unilateral correctness (%)"
    ),
    (
        axes[0, 1],
        "matched_correct_percentage",
        "Matched-profile correctness (%)"
    ),
    (
        axes[1, 0],
        "bilateral_correct_percentage",
        "Bilateral correctness (%)"
    ),
    (
        axes[1, 1],
        "independent_correct_percentage",
        "Independent-response correctness (%)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "01_directional_correctness.png"
)


#graph 2 incorrect steering
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

plot_metric(
    axes[0],
    "bilateral_wrong_percentage",
    "Wrong mean direction (%)"
)

plot_metric(
    axes[1],
    "bilateral_instantaneous_wrong_percentage",
    "Wrong instantaneous steering (%)"
)

save_figure(
    fig,
    "02_incorrect_steering.png"
)


#graph 3 neural competition
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "bilateral_correct_wta_percentage",
        "Correct WTA (%)"
    ),
    (
        axes[1],
        "stronger_retention_percentage",
        "Stronger response retention (%)"
    ),
    (
        axes[2],
        "weaker_suppression_percentage",
        "Weaker response suppression (%)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "03_neural_competition.png"
)


#graph 4 equal bilateral stimulation
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "equal_mean_forward",
        "Mean forward velocity (rad/s)"
    ),
    (
        axes[0, 1],
        "equal_maximum_mean_forward",
        "Maximum-input forward velocity (rad/s)"
    ),
    (
        axes[1, 0],
        "equal_maximum_stationary_percentage",
        "Maximum-input stationary time (%)"
    ),
    (
        axes[1, 1],
        "equal_mean_absolute_steering",
        "Mean absolute steering (rad/s)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "04_equal_bilateral_stimulation.png"
)


#graph 5 background behaviour
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "background_mean_absolute_steering",
        "Background steering (rad/s)"
    ),
    (
        axes[1],
        "background_mean_forward",
        "Background forward velocity (rad/s)"
    ),
    (
        axes[2],
        "background_steering_percentage",
        "Background steering time (%)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "05_background_behaviour.png"
)


#graph 6 phase sensitivity and recovery
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "mean_phase_steering_spread",
        "Mean phase spread (rad/s)"
    ),
    (
        axes[1],
        "maximum_phase_steering_spread",
        "Maximum phase spread (rad/s)"
    ),
    (
        axes[2],
        "maximum_exact_recovery_latency",
        "Maximum recovery latency (s)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "06_phase_sensitivity_and_recovery.png"
)


#graph 7 representative bilateral heatmaps
profile_names = list(profiles)

summary_lookup = {
    (
        row["configuration"],
        row["competition_weight"],
        row["right_profile"],
        row["left_profile"]
    ): row

    for row in summaries
}

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 14)
)

for ax, weight in zip(
    axes.flat,
    [0.0, 1.0, 2.0, 4.0]
):

    matrix = np.zeros(
        (len(profiles), len(profiles))
    )

    for i, right in enumerate(profile_names):

        for j, left in enumerate(profile_names):

            matrix[i, j] = summary_lookup[
                (
                    "C_equal_2.25",
                    weight,
                    right,
                    left
                )
            ]["mean_mean_steering"]

    image = ax.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-baseline_velocity,
        vmax=baseline_velocity
    )

    ax.set_xticks(range(len(profiles)))
    ax.set_yticks(range(len(profiles)))

    ax.set_xticklabels(
        profile_names,
        rotation=70,
        ha="right",
        fontsize=8
    )

    ax.set_yticklabels(
        profile_names,
        fontsize=8
    )

    ax.set_xlabel("Left sensor profile")
    ax.set_ylabel("Right sensor profile")

    ax.set_title(
        f"Equal 2.25, inhibition={weight}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean steering (rad/s)"
    )

save_figure(
    fig,
    "07_bilateral_steering_heatmaps.png"
)


#graph 8 representative neural and motor traces
trace_conditions = [
    (
        0.0,
        "uniform_maximum",
        "uniform_moderate",
        "synchronous"
    ),
    (
        2.0,
        "uniform_maximum",
        "uniform_moderate",
        "synchronous"
    ),
    (
        2.0,
        "uniform_maximum",
        "uniform_maximum",
        "synchronous"
    ),
    (
        2.0,
        "uniform_maximum",
        "uniform_maximum",
        "staggered_ab"
    )
]

fig, axes = plt.subplots(
    4, 3,
    figsize=(18, 14)
)

for i, condition in enumerate(trace_conditions):

    weight, right, left, phase = condition

    _, trace = run_trial(
        "C_equal_2.25",
        weight,
        right,
        left,
        phase,
        return_trace=True
    )

    start = stimulus_start - 10
    end = stimulus_start + 100

    selected = slice(start, end)

    time = (
        trace["time"][selected]
        - stimulus_start * dt
    )

    turn_l_spikes = (
        trace["spikes"][selected, TURN_L]
    )

    turn_r_spikes = (
        trace["spikes"][selected, TURN_R]
    )

    axes[i, 0].eventplot(
        [
            time[turn_l_spikes == 1],
            time[turn_r_spikes == 1]
        ],
        lineoffsets=[1, 0],
        colors=["tab:blue", "tab:orange"]
    )

    axes[i, 0].set_yticks([0, 1])

    axes[i, 0].set_yticklabels([
        "TURN_R",
        "TURN_L"
    ])

    axes[i, 1].plot(
        time,
        trace["potentials"][selected, TURN_L],
        label="TURN_L"
    )

    axes[i, 1].plot(
        time,
        trace["potentials"][selected, TURN_R],
        label="TURN_R"
    )

    axes[i, 1].axhline(
        threshold,
        color="black",
        linestyle="--"
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][selected, 0],
        label="Left wheel"
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][selected, 1],
        label="Right wheel"
    )

    axes[i, 0].set_title(
        f"G={weight}, {right} / {left}"
    )

    axes[i, 1].set_title(
        f"Membrane potentials, {phase}"
    )

    axes[i, 2].set_title("Wheel velocities")

    axes[i, 1].legend()
    axes[i, 2].legend()

    for ax in axes[i]:

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            alpha=0.5
        )

        ax.set_xlabel("Time from stimulus onset (s)")
        ax.grid(alpha=0.3)

save_figure(
    fig,
    "08_representative_neural_motor_traces.png"
)


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
