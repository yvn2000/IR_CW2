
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
sensory_weights = [2.25, 2.5]

competition_weights = [
    0.0, 0.5, 1.0, 1.5, 2.0
]

normalization_min = 67.19

normalization_maxima = [
    400.0, 600.0, 800.0,
    1000.0, 1500.0
]


#actual measured proximity profiles
measured_profiles = {
    "A_start": [
        67, 113, 229, 98,
        99, 283, 133, 67
    ],

    "B_near_left": [
        67, 66, 143, 99,
        100, 766, 242, 67
    ],

    "C_near_right": [
        67, 191, 477, 98,
        98, 163, 88, 67
    ],

    "D_junction_entrance": [
        67, 67, 237, 67,
        66, 312, 69, 67
    ],

    "E_inside_junction": [
        239, 111, 65, 67,
        66, 67, 113, 240
    ]
}

profiles = {
    "clear": np.full(
        8,
        normalization_min
    )
}

mirror_profiles = {
    "clear": "clear"
}

for name, values in measured_profiles.items():

    profiles[name] = np.asarray(
        values,
        dtype=float
    )

    mirror_name = f"{name}_mirror"

    profiles[mirror_name] = (
        profiles[name][::-1].copy()
    )

    mirror_profiles[name] = mirror_name
    mirror_profiles[mirror_name] = name


#expected avoidance directions
expected_directions = {
    "B_near_left": -1,
    "C_near_right": 1,
    "B_near_left_mirror": 1,
    "C_near_right_mirror": -1
}


#encoder phase arrangements
zero_phase = (0.0, 0.0, 0.0)
phase_a = (0.0, 1/3, 2/3)
phase_b = (2/3, 1/3, 0.0)

phase_arrangements = {
    "synchronous": (
        zero_phase, zero_phase
    ),

    "matched_staggered": (
        phase_a, phase_a
    ),

    "staggered_ab": (
        phase_a, phase_b
    ),

    "staggered_ba": (
        phase_b, phase_a
    ),

    "mixed_za": (
        zero_phase, phase_a
    ),

    "mixed_az": (
        phase_a, zero_phase
    )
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

stimulus_start = baseline_steps

stimulus_end = (
    baseline_steps
    + settling_steps
    + measurement_steps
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


#sensor indices ordered front diagonal side
right_indices = [0, 1, 2]
left_indices = [7, 6, 5]

active_indices = (
    right_indices + left_indices
)


#utility functions
def finite_mean(values):

    """returns the mean of finite values or nan if none exist"""

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    return (
        np.mean(valid)
        if len(valid)
        else np.nan
    )


def finite_max(values):

    """returns the maximum of finite values or nan if none exist"""

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    return (
        np.max(valid)
        if len(valid)
        else np.nan
    )


def direction(value, limit):

    """classifies steering direction using the supplied tolerance"""

    if value > limit:
        return 1

    if value < -limit:
        return -1

    return 0


def first_latency(condition):

    """returns the time of the first true condition or nan if none occurs"""

    indices = np.flatnonzero(condition)

    return (
        (indices[0] + 1) * dt
        if len(indices)
        else np.nan
    )


def sustained_latency(
    condition,
    minimum_steps=10
):

    """measures when a condition becomes continuously true until the end"""

    condition = np.asarray(
        condition,
        dtype=bool
    )

    failures = np.flatnonzero(
        ~condition
    )

    start = (
        failures[-1] + 1
        if len(failures)
        else 0
    )

    if len(condition) - start < minimum_steps:
        return np.nan

    return (start + 1) * dt


def write_csv(path, rows):

    """writes experimental rows to a csv file using the first row as the header"""

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


#normalize raw proximity readings
def normalize_proximity(
    readings,
    normalization_max
):

    """scales raw proximity readings and clips them to the range zero to one"""

    return np.clip(
        (
            readings - normalization_min
        ) / (
            normalization_max
            - normalization_min
        ),
        0.0,
        1.0
    )


#generate sensory spike trains
def generate_sensory_spikes(
    profile_name,
    normalization_max,
    phase_name
):

    """generates deterministic sensory spikes for a profile and encoder phase arrangement"""

    raw = profiles[profile_name]

    normalized = normalize_proximity(
        raw,
        normalization_max
    )

    inputs = normalized[
        active_indices
    ]

    right_phase, left_phase = (
        phase_arrangements[phase_name]
    )

    phases = np.asarray(
        right_phase + left_phase,
        dtype=float
    ).copy()

    increments = (
        inputs * max_frequency * dt
    )

    spikes = np.zeros(
        (total_steps, 6),
        dtype=np.int8
    )

    for t in range(
        stimulus_start,
        stimulus_end
    ):

        phases += increments

        fired = (
            phases >= 1.0 - 1e-12
        )

        spikes[t] = fired

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    return normalized, spikes


#precompute sensory spike trains
sensory_cache = {}

for profile, maximum, phase in product(
    profiles,
    normalization_maxima,
    phase_arrangements
):

    sensory_cache[
        (profile, maximum, phase)
    ] = generate_sensory_spikes(
        profile,
        maximum,
        phase
    )


#create neural connection matrix
def create_weights(competition_weight):

    """constructs the neural weight matrix for the specified competition weight"""

    weights = np.zeros(
        (neuron_count, neuron_count)
    )

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    weights[LF, TURN_L] = -motor_inhibition
    weights[RF, TURN_R] = -motor_inhibition

    weights[TURN_L, TURN_R] = (
        -competition_weight
    )

    weights[TURN_R, TURN_L] = (
        -competition_weight
    )

    return weights


weight_matrices = {
    weight: create_weights(weight)
    for weight in competition_weights
}


#simulate neural and motor responses
def run_trial(
    sensory_weight,
    competition_weight,
    normalization_max,
    profile_name,
    phase_name,
    return_trace=False
):

    """simulates neural and motor responses and returns measurements with optional traces"""

    raw = profiles[profile_name]

    normalized, sensory_spikes = (
        sensory_cache[
            (
                profile_name,
                normalization_max,
                phase_name
            )
        ]
    )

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

    delayed_sensory = np.zeros_like(
        sensory_spikes
    )

    delayed_sensory[1:] = (
        sensory_spikes[:-1]
    )

    external_currents = np.zeros(
        (total_steps, neuron_count)
    )

    external_currents[:, DRIVE] = (
        drive_current
    )

    external_currents[:, TURN_L] = (
        sensory_weight
        * np.sum(
            delayed_sensory[:, :3],
            axis=1
        )
    )

    external_currents[:, TURN_R] = (
        sensory_weight
        * np.sum(
            delayed_sensory[:, 3:],
            axis=1
        )
    )

    for t in range(total_steps):

        currents = (
            external_currents[t]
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

    #calculate neural firing rates
    rates = (
        np.sum(
            spikes[steady],
            axis=0
        ) / measurement_duration
    )

    sensory_rates = (
        np.sum(
            sensory_spikes[steady],
            axis=0
        ) / measurement_duration
    )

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

    mean_forward = np.mean(
        steady_forward
    )

    actual_direction = direction(
        mean_steering,
        steering_tolerance
    )

    expected_direction = (
        expected_directions.get(
            profile_name,
            0
        )
    )

    if expected_direction != 0:

        correct_direction = int(
            actual_direction
            == expected_direction
        )

        wrong_direction = int(
            actual_direction
            == -expected_direction
        )

        directed_steering = (
            expected_direction
            * mean_steering
        )

        instantaneous_correct = (
            100 * np.mean(
                expected_direction
                * steady_steering
                > steering_tolerance
            )
        )

        instantaneous_wrong = (
            100 * np.mean(
                expected_direction
                * steady_steering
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

    else:

        correct_direction = np.nan
        wrong_direction = np.nan
        directed_steering = np.nan
        instantaneous_correct = np.nan
        instantaneous_wrong = np.nan
        steering_latency = np.nan

    #calculate recovery
    recovery_error = np.max(
        np.abs(
            velocities[stimulus_end:]
            - baseline_velocity
        ),
        axis=1
    )

    exact_recovery = sustained_latency(
        recovery_error <= tolerance
    )

    practical_recovery = sustained_latency(
        recovery_error <= steering_tolerance
    )

    #validate membrane potential dynamics
    previous = np.zeros_like(spikes)

    previous[1:] = spikes[:-1]

    reference_currents = (
        external_currents
        + previous @ weights.T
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

    #validate motor decoding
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

    encoding_error = np.max(
        np.abs(
            sensory_rates
            - normalized[active_indices]
            * max_frequency
        )
    )

    #store experimental measurements
    row = {
        "sensory_weight": sensory_weight,
        "competition_weight": competition_weight,
        "normalization_max": normalization_max,
        "profile": profile_name,
        "phase": phase_name,

        "expected_direction":
            expected_direction,

        "actual_direction":
            actual_direction,

        "correct_direction":
            correct_direction,

        "wrong_direction":
            wrong_direction,

        "directed_steering":
            directed_steering,

        "drive_rate": rates[DRIVE],
        "turn_l_rate": rates[TURN_L],
        "turn_r_rate": rates[TURN_R],
        "lf_rate": rates[LF],
        "rf_rate": rates[RF],

        "mean_left_velocity":
            np.mean(velocities[steady, 0]),

        "mean_right_velocity":
            np.mean(velocities[steady, 1]),

        "mean_forward":
            mean_forward,

        "forward_retention_percentage":
            100 * mean_forward
            / baseline_velocity,

        "mean_steering":
            mean_steering,

        "mean_absolute_steering":
            np.mean(
                np.abs(steady_steering)
            ),

        "steering_std":
            np.std(steady_steering),

        "forward_std":
            np.std(steady_forward),

        "instantaneous_correct_percentage":
            instantaneous_correct,

        "instantaneous_wrong_percentage":
            instantaneous_wrong,

        "neutral_steering_percentage":
            100 * np.mean(
                np.abs(steady_steering)
                <= steering_tolerance
            ),

        "stationary_percentage":
            100 * np.mean(
                np.max(
                    np.abs(
                        velocities[steady]
                    ),
                    axis=1
                ) <= tolerance
            ),

        "slow_forward_percentage":
            100 * np.mean(
                steady_forward
                < baseline_velocity * 0.5
            ),

        "steering_latency":
            steering_latency,

        "exact_recovery_latency":
            exact_recovery,

        "practical_recovery_latency":
            practical_recovery,

        "post_stimulus_steering_area":
            np.sum(
                np.abs(
                    steering[stimulus_end:]
                )
            ) * dt,

        "simultaneous_turn_spikes_percentage":
            100 * np.mean(
                (spikes[steady, TURN_L] == 1)
                & (spikes[steady, TURN_R] == 1)
            ),

        "minimum_turn_potential":
            np.min(
                potentials[:, [TURN_L, TURN_R]]
            ),

        "maximum_normalized_input":
            np.max(
                normalized[active_indices]
            ),

        "clipped_sensor_count":
            np.count_nonzero(
                raw[active_indices]
                >= normalization_max
            ),

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "decoder_error":
            decoder_error,

        "encoding_error":
            encoding_error,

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

    for i in range(8):

        row[f"raw_ps{i}"] = raw[i]

        row[f"normalized_ps{i}"] = (
            normalized[i]
        )

    for i, sensor_index in enumerate(
        active_indices
    ):

        row[f"ps{sensor_index}_rate"] = (
            sensory_rates[i]
        )

    if return_trace:

        trace = {
            "time":
                (np.arange(total_steps) + 1)
                * dt,

            "sensory_spikes":
                sensory_spikes,

            "spikes":
                spikes,

            "potentials":
                potentials,

            "velocities":
                velocities,

            "steering":
                steering,

            "forward":
                forward
        }

        return row, trace

    return row


#run all experimental configurations
rows = []
lookup = {}

expected_trials = (
    len(sensory_weights)
    * len(competition_weights)
    * len(normalization_maxima)
    * len(profiles)
    * len(phase_arrangements)
)

print("=" * 110)
print("REALISTIC PROXIMITY PROFILES")
print("=" * 110)

print("Expected trials:", expected_trials)
print("Steps per trial:", total_steps)
print("Measurement duration:", measurement_duration)

for sensory_weight, competition_weight in product(
    sensory_weights,
    competition_weights
):

    for maximum, profile, phase in product(
        normalization_maxima,
        profiles,
        phase_arrangements
    ):

        row = run_trial(
            sensory_weight,
            competition_weight,
            maximum,
            profile,
            phase
        )

        key = (
            sensory_weight,
            competition_weight,
            maximum,
            profile,
            phase
        )

        rows.append(row)
        lookup[key] = row

    print(
        f"Sensory weight={sensory_weight:.2f} | "
        f"Inhibition={competition_weight:.1f} | "
        f"Completed {len(rows)}/{expected_trials}"
    )


#validate mirror symmetry
mirror_errors = []

for row in rows:

    mirror = lookup[
        (
            row["sensory_weight"],
            row["competition_weight"],
            row["normalization_max"],
            mirror_profiles[row["profile"]],
            mirror_phases[row["phase"]]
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


#aggregate phase arrangements
groups = defaultdict(list)

for row in rows:

    key = (
        row["sensory_weight"],
        row["competition_weight"],
        row["normalization_max"],
        row["profile"]
    )

    groups[key].append(row)

summary_metrics = [
    "turn_l_rate",
    "turn_r_rate",
    "mean_left_velocity",
    "mean_right_velocity",
    "mean_forward",
    "forward_retention_percentage",
    "mean_steering",
    "mean_absolute_steering",
    "steering_std",
    "forward_std",
    "correct_direction",
    "wrong_direction",
    "directed_steering",
    "instantaneous_correct_percentage",
    "instantaneous_wrong_percentage",
    "neutral_steering_percentage",
    "stationary_percentage",
    "slow_forward_percentage",
    "steering_latency",
    "exact_recovery_latency",
    "practical_recovery_latency",
    "post_stimulus_steering_area"
]

summaries = []

for key, group in groups.items():

    sensory_weight, competition_weight, maximum, profile = key

    summary = {
        "sensory_weight": sensory_weight,
        "competition_weight": competition_weight,
        "normalization_max": maximum,
        "profile": profile,
        "trial_count": len(group),

        "clipped_sensor_count":
            group[0]["clipped_sensor_count"]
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

    summaries.append(summary)


#aggregate configuration performance
performance_groups = defaultdict(list)

for row in rows:

    key = (
        row["sensory_weight"],
        row["competition_weight"],
        row["normalization_max"]
    )

    performance_groups[key].append(row)

performance = []

for key, group in performance_groups.items():

    sensory_weight, competition_weight, maximum = key

    avoidance = [
        row for row in group
        if row["expected_direction"] != 0
    ]

    start = [
        row for row in group
        if row["profile"].startswith("A_")
    ]

    near_left = [
        row for row in group
        if row["profile"].startswith("B_")
    ]

    near_right = [
        row for row in group
        if row["profile"].startswith("C_")
    ]

    entrance = [
        row for row in group
        if row["profile"].startswith("D_")
    ]

    junction = [
        row for row in group
        if row["profile"].startswith("E_")
    ]

    selected_summaries = [
        row for row in summaries
        if (
            row["sensory_weight"],
            row["competition_weight"],
            row["normalization_max"]
        ) == key
    ]

    result = {
        "sensory_weight": sensory_weight,
        "competition_weight": competition_weight,
        "normalization_max": maximum,

        "trial_count": len(group),

        "avoidance_trial_count":
            len(avoidance),

        "avoidance_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in avoidance
            ]),

        "avoidance_wrong_percentage":
            100 * finite_mean([
                row["wrong_direction"]
                for row in avoidance
            ]),

        "near_left_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in near_left
            ]),

        "near_right_correct_percentage":
            100 * finite_mean([
                row["correct_direction"]
                for row in near_right
            ]),

        "mean_directed_avoidance_steering":
            finite_mean([
                row["directed_steering"]
                for row in avoidance
            ]),

        "minimum_directed_avoidance_steering":
            min(
                row["directed_steering"]
                for row in avoidance
            ),

        "instantaneous_correct_percentage":
            finite_mean([
                row["instantaneous_correct_percentage"]
                for row in avoidance
            ]),

        "instantaneous_wrong_percentage":
            finite_mean([
                row["instantaneous_wrong_percentage"]
                for row in avoidance
            ]),

        "mean_avoidance_latency":
            finite_mean([
                row["steering_latency"]
                for row in avoidance
            ]),

        "avoidance_latency_failures":
            sum(
                not np.isfinite(
                    row["steering_latency"]
                )
                for row in avoidance
            ),

        "start_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in start
            ]),

        "start_mean_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in start
            ]),

        "start_maximum_absolute_mean_steering":
            max(
                abs(row["mean_steering"])
                for row in start
            ),

        "entrance_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in entrance
            ]),

        "entrance_mean_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in entrance
            ]),

        "junction_mean_forward":
            finite_mean([
                row["mean_forward"]
                for row in junction
            ]),

        "junction_mean_absolute_steering":
            finite_mean([
                row["mean_absolute_steering"]
                for row in junction
            ]),

        "junction_stationary_percentage":
            finite_mean([
                row["stationary_percentage"]
                for row in junction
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

        "maximum_clipped_sensor_count":
            max(
                row["clipped_sensor_count"]
                for row in group
            ),

        "maximum_recovery_latency":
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
    / "realistic_proximity_trials.csv"
)

summary_path = (
    script_path.parent
    / "realistic_proximity_summary.csv"
)

performance_path = (
    script_path.parent
    / "realistic_proximity_performance.csv"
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
    if row["profile"] == "clear"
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
    "potential_error",
    "decoder_error",
    "encoding_error",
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


#report normalized sensor readings
print("\n" + "=" * 110)
print("NORMALIZED SENSOR PROFILES")
print("=" * 110)

for maximum in normalization_maxima:

    print(f"\nNormalization maximum: {maximum}")

    for profile in measured_profiles:

        normalized = normalize_proximity(
            profiles[profile],
            maximum
        )

        print(
            f"{profile:22s} | "
            f"Right={np.round(normalized[right_indices], 3)} | "
            f"Left={np.round(normalized[left_indices], 3)}"
        )


#report avoidance performance
print("\n" + "=" * 110)
print("AVOIDANCE PERFORMANCE")
print("=" * 110)

for row in performance:

    print(
        f"W={row['sensory_weight']:.2f} | "
        f"G={row['competition_weight']:.1f} | "
        f"Max={row['normalization_max']:6.0f} | "
        f"Correct={row['avoidance_correct_percentage']:6.2f}% | "
        f"Left wall={row['near_left_correct_percentage']:6.2f}% | "
        f"Right wall={row['near_right_correct_percentage']:6.2f}% | "
        f"Wrong={row['avoidance_wrong_percentage']:6.2f}% | "
        f"Steering={row['mean_directed_avoidance_steering']:6.3f} | "
        f"Latency={row['mean_avoidance_latency']:6.3f}s"
    )


#report corridor and junction behaviour
print("\n" + "=" * 110)
print("CORRIDOR AND JUNCTION BEHAVIOUR")
print("=" * 110)

for row in performance:

    print(
        f"W={row['sensory_weight']:.2f} | "
        f"G={row['competition_weight']:.1f} | "
        f"Max={row['normalization_max']:6.0f} | "
        f"Start forward={row['start_mean_forward']:6.3f} | "
        f"Start steering={row['start_mean_absolute_steering']:6.3f} | "
        f"Entrance forward={row['entrance_mean_forward']:6.3f} | "
        f"Entrance steering={row['entrance_mean_absolute_steering']:6.3f} | "
        f"Junction forward={row['junction_mean_forward']:6.3f} | "
        f"Junction steering={row['junction_mean_absolute_steering']:6.3f}"
    )


#report phase sensitivity and clipping
print("\n" + "=" * 110)
print("ROBUSTNESS AND RECOVERY")
print("=" * 110)

for row in performance:

    print(
        f"W={row['sensory_weight']:.2f} | "
        f"G={row['competition_weight']:.1f} | "
        f"Max={row['normalization_max']:6.0f} | "
        f"Phase spread={row['maximum_phase_steering_spread']:6.3f} | "
        f"Instant wrong={row['instantaneous_wrong_percentage']:6.2f}% | "
        f"Clipped sensors={row['maximum_clipped_sensor_count']} | "
        f"Recovery={row['maximum_recovery_latency']:6.3f}s | "
        f"Failures={row['recovery_failures']}"
    )


#plotting helpers
def save_figure(fig, filename):

    """adjusts the figure layout and saves it to the graph directory"""

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_metric(ax, metric, ylabel):

    """plots a performance metric across normalization maxima and weight combinations"""

    for sensory_weight, competition_weight in product(
        sensory_weights,
        competition_weights
    ):

        selected = [
            row for row in performance
            if (
                row["sensory_weight"]
                == sensory_weight
                and row["competition_weight"]
                == competition_weight
            )
        ]

        selected.sort(
            key=lambda row:
                row["normalization_max"]
        )

        ax.plot(
            [
                row["normalization_max"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=(
                f"W={sensory_weight}, "
                f"G={competition_weight}"
            )
        )

    ax.set_xlabel(
        "Proximity normalization maximum"
    )

    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


#graph 1 normalized proximity readings
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9)
)

for ax, profile in zip(
    axes.flat,
    measured_profiles
):

    x = np.arange(6)

    for maximum in normalization_maxima:

        normalized = normalize_proximity(
            profiles[profile],
            maximum
        )

        ax.plot(
            x,
            normalized[active_indices],
            marker="o",
            label=f"Max={maximum:.0f}"
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "ps0", "ps1", "ps2",
        "ps7", "ps6", "ps5"
    ])

    ax.set_title(profile)
    ax.set_ylabel("Normalized intensity")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

axes.flat[-1].axis("off")

save_figure(
    fig,
    "01_normalized_proximity_profiles.png"
)


#graph 2 avoidance correctness
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "avoidance_correct_percentage",
        "Overall correctness (%)"
    ),
    (
        axes[0, 1],
        "near_left_correct_percentage",
        "Near-left correctness (%)"
    ),
    (
        axes[1, 0],
        "near_right_correct_percentage",
        "Near-right correctness (%)"
    ),
    (
        axes[1, 1],
        "instantaneous_wrong_percentage",
        "Wrong instantaneous steering (%)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "02_avoidance_correctness.png"
)


#graph 3 avoidance strength and latency
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "mean_directed_avoidance_steering",
        "Mean directed steering (rad/s)"
    ),
    (
        axes[1],
        "minimum_directed_avoidance_steering",
        "Worst directed steering (rad/s)"
    ),
    (
        axes[2],
        "mean_avoidance_latency",
        "Mean successful response latency (s)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "03_avoidance_strength_latency.png"
)


#graph 4 start and junction entrance behaviour
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "start_mean_forward",
        "Start forward velocity (rad/s)"
    ),
    (
        axes[0, 1],
        "start_mean_absolute_steering",
        "Start absolute steering (rad/s)"
    ),
    (
        axes[1, 0],
        "entrance_mean_forward",
        "Entrance forward velocity (rad/s)"
    ),
    (
        axes[1, 1],
        "entrance_mean_absolute_steering",
        "Entrance absolute steering (rad/s)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "04_corridor_behaviour.png"
)


#graph 5 junction behaviour
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "junction_mean_forward",
        "Junction forward velocity (rad/s)"
    ),
    (
        axes[1],
        "junction_mean_absolute_steering",
        "Junction absolute steering (rad/s)"
    ),
    (
        axes[2],
        "junction_stationary_percentage",
        "Junction stationary time (%)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "05_junction_behaviour.png"
)


#graph 6 phase sensitivity and recovery
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, metric, label in [
    (
        axes[0],
        "maximum_phase_steering_spread",
        "Maximum phase spread (rad/s)"
    ),
    (
        axes[1],
        "maximum_clipped_sensor_count",
        "Maximum saturated sensor count"
    ),
    (
        axes[2],
        "maximum_recovery_latency",
        "Maximum recovery latency (s)"
    )
]:

    plot_metric(ax, metric, label)

save_figure(
    fig,
    "06_robustness_and_recovery.png"
)


#graph 7 representative neural and motor traces
fig, axes = plt.subplots(
    5, 3,
    figsize=(18, 17)
)

for i, profile in enumerate(
    measured_profiles
):

    _, trace = run_trial(
        sensory_weight=2.25,
        competition_weight=1.0,
        normalization_max=600.0,
        profile_name=profile,
        phase_name="synchronous",
        return_trace=True
    )

    selected = slice(
        stimulus_start - 10,
        stimulus_start + 100
    )

    time = (
        trace["time"][selected]
        - stimulus_start * dt
    )

    #directional spike activity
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

    #membrane potentials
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

    #decoded wheel velocities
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

    axes[i, 0].set_title(profile)
    axes[i, 1].set_title("Membrane potentials")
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

        ax.set_xlabel(
            "Time from stimulus onset (s)"
        )

        ax.grid(alpha=0.3)

fig.suptitle(
    "Representative traces: W=2.25, G=1, maximum=600",
    fontsize=14
)

save_figure(
    fig,
    "07_representative_neural_motor_traces.png"
)


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
