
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
    600.0, 800.0, 1000.0
]

noise_levels = [
    0.0, 5.0, 15.0, 30.0
]

noise_repetitions = 5
random_seed = 42


#measured proximity profiles
profiles = {
    "clear": np.full(
        8,
        normalization_min
    ),

    "A": np.array([
        67, 113, 229, 98,
        99, 283, 133, 67
    ], dtype=float),

    "B": np.array([
        67, 66, 143, 99,
        100, 766, 242, 67
    ], dtype=float),

    "C": np.array([
        67, 191, 477, 98,
        98, 163, 88, 67
    ], dtype=float),

    "D": np.array([
        67, 67, 237, 67,
        66, 312, 69, 67
    ], dtype=float),

    "E": np.array([
        239, 111, 65, 67,
        66, 67, 113, 240
    ], dtype=float)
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


#neuron indices
DRIVE = 0
TURN_L = 1
TURN_R = 2
LF = 3
RF = 4

neuron_count = 5

right_indices = [0, 1, 2]
left_indices = [7, 6, 5]

active_indices = (
    right_indices + left_indices
)


#scenario durations
baseline_steps = 100
ramp_steps = 50
hold_steps = 100
pulse_steps = 5
recovery_steps = 100

total_steps = 450


#utility functions
def finite_mean(values):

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


def first_latency(condition):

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

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def constant_profile(name, steps):

    return np.repeat(
        profiles[name][None, :],
        steps,
        axis=0
    )


def ramp_profile(start, end, steps):

    fractions = np.linspace(
        0.0,
        1.0,
        steps + 1
    )[1:, None]

    return (
        profiles[start]
        + fractions
        * (
            profiles[end]
            - profiles[start]
        )
    )


#create dynamic sensory scenarios
def create_scenario(name):

    baseline = constant_profile(
        "A",
        baseline_steps
    )

    if name == "gradual":

        stimulus = np.concatenate([
            ramp_profile(
                "A", "B", ramp_steps
            ),

            constant_profile(
                "B", hold_steps
            )
        ])

        event_start = baseline_steps
        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = -1
        previous_direction = 0
        final_profile = "A"

    elif name == "sudden":

        stimulus = constant_profile(
            "B",
            hold_steps
        )

        event_start = baseline_steps
        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = -1
        previous_direction = 0
        final_profile = "A"

    elif name == "switch":

        initial = constant_profile(
            "B",
            hold_steps
        )

        baseline = np.concatenate([
            baseline,
            initial
        ])

        stimulus = constant_profile(
            "C",
            hold_steps
        )

        event_start = len(baseline)

        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = 1
        previous_direction = -1
        final_profile = "A"

    elif name == "return":

        initial = constant_profile(
            "B",
            hold_steps
        )

        baseline = np.concatenate([
            baseline,
            initial
        ])

        stimulus = ramp_profile(
            "B",
            "A",
            ramp_steps
        )

        event_start = len(baseline)

        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = 0
        previous_direction = -1
        final_profile = "A"

    elif name == "temporary":

        stimulus = constant_profile(
            "B",
            pulse_steps
        )

        event_start = baseline_steps

        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = -1
        previous_direction = 0
        final_profile = "A"

    elif name == "junction":

        stimulus = np.concatenate([
            ramp_profile(
                "A", "D", ramp_steps
            ),

            constant_profile(
                "D", hold_steps // 2
            ),

            ramp_profile(
                "D", "E", ramp_steps
            ),

            constant_profile(
                "E", hold_steps
            )
        ])

        event_start = baseline_steps

        event_end = (
            event_start + len(stimulus)
        )

        expected_direction = 0
        previous_direction = 0
        final_profile = "E"

    else:

        raise ValueError(
            f"Unknown scenario: {name}"
        )

    remaining_steps = (
        total_steps
        - len(baseline)
        - len(stimulus)
    )

    recovery = constant_profile(
        final_profile,
        remaining_steps
    )

    raw = np.concatenate([
        baseline,
        stimulus,
        recovery
    ])

    return {
        "raw": raw,
        "event_start": event_start,
        "event_end": event_end,
        "expected_direction": expected_direction,
        "previous_direction": previous_direction,
        "final_profile": final_profile
    }


scenario_names = [
    "gradual",
    "sudden",
    "switch",
    "return",
    "temporary",
    "junction"
]

scenarios = {
    name: create_scenario(name)
    for name in scenario_names
}


#shared noise realizations
rng = np.random.default_rng(
    random_seed
)

standard_noise = {
    (scenario, repetition):
        rng.standard_normal(
            (total_steps, 8)
        )

    for scenario in scenario_names
    for repetition in range(
        noise_repetitions
    )
}

noise_conditions = [
    (0.0, 0)
]

for noise in noise_levels[1:]:

    for repetition in range(
        noise_repetitions
    ):

        noise_conditions.append(
            (noise, repetition)
        )


#generate continuous sensory encoding
def encode_sensory(
    raw,
    normalization_max,
    phase_name
):

    normalized = np.clip(
        (
            raw - normalization_min
        ) / (
            normalization_max
            - normalization_min
        ),
        0.0,
        1.0
    )

    inputs = normalized[
        :, active_indices
    ]

    right_phase, left_phase = (
        phase_arrangements[phase_name]
    )

    phases = np.array(
        right_phase + left_phase,
        dtype=float
    )

    initial_phases = phases.copy()

    spikes = np.zeros(
        (len(raw), 6),
        dtype=np.int8
    )

    increments = (
        inputs * max_frequency * dt
    )

    for t in range(len(raw)):

        phases += increments[t]

        fired = (
            phases >= 1.0 - 1e-12
        )

        spikes[t] = fired

        phases[fired] -= 1.0

        phases = np.maximum(
            phases,
            0.0
        )

    #validate cumulative spike encoding
    expected_counts = np.sum(
        increments,
        axis=0
    )

    actual_counts = np.sum(
        spikes,
        axis=0
    )

    count_error = np.max(
        np.abs(
            actual_counts
            - expected_counts
        )
    )

    conservation_error = np.max(
        np.abs(
            initial_phases
            + expected_counts
            - actual_counts
            - phases
        )
    )

    return (
        normalized,
        spikes,
        count_error,
        conservation_error
    )


#create synaptic connection matrix
def create_weights(competition_weight):

    weights = np.zeros(
        (neuron_count, neuron_count)
    )

    weights[LF, DRIVE] = drive_weight
    weights[RF, DRIVE] = drive_weight

    weights[LF, TURN_L] = (
        -motor_inhibition
    )

    weights[RF, TURN_R] = (
        -motor_inhibition
    )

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


#simulate continuous neural activity
def simulate(
    sensory_spikes,
    sensory_weight,
    competition_weight
):

    steps = len(sensory_spikes)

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
        (steps, neuron_count),
        dtype=np.int8
    )

    potentials = np.zeros(
        (steps, neuron_count)
    )

    velocities = np.zeros(
        (steps, 2)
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
        (steps, neuron_count)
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

    for t in range(steps):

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

    #validate membrane dynamics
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

    #validate decoded wheel velocities
    kernel = np.ones(window_steps)

    reference_left = (
        np.convolve(
            spikes[:, LF],
            kernel,
            mode="full"
        )[:steps]
        * max_velocity
        / window_steps
    )

    reference_right = (
        np.convolve(
            spikes[:, RF],
            kernel,
            mode="full"
        )[:steps]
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

    return {
        "spikes": spikes,
        "potentials": potentials,
        "velocities": velocities,

        "steering":
            velocities[:, 1]
            - velocities[:, 0],

        "forward":
            np.mean(
                velocities,
                axis=1
            ),

        "potential_error":
            potential_error,

        "spike_mismatches":
            spike_mismatches,

        "decoder_error":
            decoder_error
    }


#precompute sensory sequences
sensory_cache = {}

for scenario, maximum, mirrored, phase in product(
    scenario_names,
    normalization_maxima,
    [False, True],
    phase_arrangements
):

    for noise, repetition in noise_conditions:

        clean_raw = scenarios[
            scenario
        ]["raw"]

        noisy_raw = (
            clean_raw
            + noise
            * standard_noise[
                (scenario, repetition)
            ]
        )

        noisy_raw = np.maximum(
            noisy_raw,
            0.0
        )

        if mirrored:

            noisy_raw = (
                noisy_raw[:, ::-1].copy()
            )

        normalized, spikes, count_error, conservation_error = (
            encode_sensory(
                noisy_raw,
                maximum,
                phase
            )
        )

        sensory_cache[
            (
                scenario,
                maximum,
                mirrored,
                phase,
                noise,
                repetition
            )
        ] = {
            "raw": noisy_raw,
            "normalized": normalized,
            "spikes": spikes,
            "count_error": count_error,
            "conservation_error": conservation_error
        }


#run one experimental trial
def run_trial(
    sensory_weight,
    competition_weight,
    maximum,
    scenario,
    mirrored,
    phase,
    noise,
    repetition,
    return_trace=False
):

    specification = scenarios[scenario]

    sensory = sensory_cache[
        (
            scenario,
            maximum,
            mirrored,
            phase,
            noise,
            repetition
        )
    ]

    trace = simulate(
        sensory["spikes"],
        sensory_weight,
        competition_weight
    )

    steering = trace["steering"]
    forward = trace["forward"]
    spikes = trace["spikes"]
    velocities = trace["velocities"]

    start = specification["event_start"]
    end = specification["event_end"]

    expected = specification[
        "expected_direction"
    ]

    previous_direction = specification[
        "previous_direction"
    ]

    if mirrored:

        expected *= -1
        previous_direction *= -1

    event_steering = steering[start:end]
    event_forward = forward[start:end]

    #use the settled corridor as the baseline
    baseline_slice = slice(
        baseline_steps - 50,
        baseline_steps
    )

    baseline_steering = np.mean(
        steering[baseline_slice]
    )

    baseline_forward = np.mean(
        forward[baseline_slice]
    )

    #measure the event response
    if expected != 0:

        directed = (
            expected * event_steering
        )

        directed_change = (
            expected
            * (
                event_steering
                - baseline_steering
            )
        )

        first_response = first_latency(
            directed > steering_tolerance
        )

        incremental_response = first_latency(
            directed_change
            > steering_tolerance
        )

        sustained_response = sustained_latency(
            directed > steering_tolerance
        )

        mean_directed = np.mean(directed)

        correct_direction = int(
            mean_directed
            > steering_tolerance
        )

        wrong_direction = int(
            mean_directed
            < -steering_tolerance
        )

        instantaneous_correct = (
            100 * np.mean(
                directed
                > steering_tolerance
            )
        )

        instantaneous_wrong = (
            100 * np.mean(
                directed
                < -steering_tolerance
            )
        )

        correct_area = (
            np.sum(
                np.maximum(
                    directed,
                    0.0
                )
            ) * dt
        )

        wrong_area = (
            np.sum(
                np.maximum(
                    -directed,
                    0.0
                )
            ) * dt
        )

        peak_directed = np.max(
            directed
        )

        #include delayed responses to short stimuli
        extended = (
            expected
            * steering[
                start:min(
                    end + window_steps + 10,
                    total_steps
                )
            ]
        )

        extended_response = first_latency(
            extended > steering_tolerance
        )

    else:

        first_response = np.nan
        incremental_response = np.nan
        sustained_response = np.nan
        mean_directed = np.nan
        correct_direction = np.nan
        wrong_direction = np.nan
        instantaneous_correct = np.nan
        instantaneous_wrong = np.nan
        correct_area = np.nan
        wrong_area = np.nan
        peak_directed = np.nan
        extended_response = np.nan

    #measure the final stable portion of the stimulus
    late_start = max(
        start,
        end - 50
    )

    late_steering = np.mean(
        steering[late_start:end]
    )

    if expected != 0:

        late_correct = int(
            expected * late_steering
            > steering_tolerance
        )

    else:

        late_correct = np.nan

    #measure directional persistence after switching
    if scenario == "switch":

        old_direction_area = (
            np.sum(
                np.maximum(
                    previous_direction
                    * event_steering,
                    0.0
                )
            ) * dt
        )

        old_direction_percentage = (
            100 * np.mean(
                previous_direction
                * event_steering
                > steering_tolerance
            )
        )

        new_neuron = (
            TURN_L
            if expected == 1
            else TURN_R
        )

        new_neuron_latency = first_latency(
            spikes[start:end, new_neuron]
            == 1
        )

    else:

        old_direction_area = np.nan
        old_direction_percentage = np.nan
        new_neuron_latency = np.nan

    #measure return to the corridor response
    recovery_steering = steering[end:]
    recovery_forward = forward[end:]

    recovery_window = min(
        20,
        len(recovery_steering)
    )

    rolling_steering = np.convolve(
        recovery_steering,
        np.ones(recovery_window)
        / recovery_window,
        mode="valid"
    )

    rolling_forward = np.convolve(
        recovery_forward,
        np.ones(recovery_window)
        / recovery_window,
        mode="valid"
    )

    if specification["final_profile"] == "A":

        recovery_condition = (
            (
                np.abs(
                    rolling_steering
                    - baseline_steering
                ) <= steering_tolerance
            )
            & (
                np.abs(
                    rolling_forward
                    - baseline_forward
                ) <= steering_tolerance
            )
        )

        recovery_latency = sustained_latency(
            recovery_condition
        )

        if np.isfinite(recovery_latency):

            recovery_latency += (
                recovery_window - 1
            ) * dt

        residual_steering_area = (
            np.sum(
                np.abs(
                    recovery_steering[
                        :window_steps + 10
                    ]
                    - baseline_steering
                )
            ) * dt
        )

        final_steering_error = abs(
            np.mean(steering[-50:])
            - baseline_steering
        )

        final_forward_error = abs(
            np.mean(forward[-50:])
            - baseline_forward
        )

    else:

        recovery_latency = np.nan
        residual_steering_area = np.nan
        final_steering_error = np.nan
        final_forward_error = np.nan

    #measure response during the gradual approach
    if scenario == "gradual":

        ramp_response = first_latency(
            expected
            * (
                steering[
                    start:start + ramp_steps
                ]
                - baseline_steering
            )
            > steering_tolerance
        )

        ramp_response_fraction = (
            ramp_response
            / (ramp_steps * dt)
        )

    else:

        ramp_response = np.nan
        ramp_response_fraction = np.nan

    #measure the junction response
    if scenario == "junction":

        junction_steering = np.mean(
            np.abs(
                steering[-50:]
            )
        )

        junction_forward = np.mean(
            forward[-50:]
        )

    else:

        junction_steering = np.nan
        junction_forward = np.nan

    #measure temporary stimulus overshoot
    if scenario == "temporary":

        pulse_response_area = (
            np.sum(
                expected
                * (
                    steering[
                        start:end + 20
                    ]
                    - baseline_steering
                )
            ) * dt
        )

        pulse_post_area = (
            np.sum(
                expected
                * (
                    steering[
                        end:end + 20
                    ]
                    - baseline_steering
                )
            ) * dt
        )

    else:

        pulse_response_area = np.nan
        pulse_post_area = np.nan

    row = {
        "sensory_weight": sensory_weight,
        "competition_weight": competition_weight,
        "normalization_max": maximum,
        "scenario": scenario,
        "mirrored": int(mirrored),
        "phase": phase,
        "noise": noise,
        "repetition": repetition,

        "expected_direction": expected,

        "baseline_steering":
            baseline_steering,

        "baseline_absolute_steering":
            np.mean(
                np.abs(
                    steering[baseline_slice]
                )
            ),

        "baseline_forward":
            baseline_forward,

        "event_mean_steering":
            np.mean(event_steering),

        "event_mean_forward":
            np.mean(event_forward),

        "mean_directed_steering":
            mean_directed,

        "peak_directed_steering":
            peak_directed,

        "correct_direction":
            correct_direction,

        "wrong_direction":
            wrong_direction,

        "late_correct_direction":
            late_correct,

        "instantaneous_correct_percentage":
            instantaneous_correct,

        "instantaneous_wrong_percentage":
            instantaneous_wrong,

        "first_response_latency":
            first_response,

        "incremental_response_latency":
            incremental_response,

        "extended_response_latency":
            extended_response,

        "sustained_response_latency":
            sustained_response,

        "correct_steering_area":
            correct_area,

        "wrong_steering_area":
            wrong_area,

        "event_steering_std":
            np.std(event_steering),

        "event_forward_std":
            np.std(event_forward),

        "late_steering":
            late_steering,

        "old_direction_area":
            old_direction_area,

        "old_direction_percentage":
            old_direction_percentage,

        "new_neuron_latency":
            new_neuron_latency,

        "recovery_latency":
            recovery_latency,

        "residual_steering_area":
            residual_steering_area,

        "final_steering_error":
            final_steering_error,

        "final_forward_error":
            final_forward_error,

        "ramp_response_latency":
            ramp_response,

        "ramp_response_fraction":
            ramp_response_fraction,

        "junction_absolute_steering":
            junction_steering,

        "junction_forward":
            junction_forward,

        "pulse_response_area":
            pulse_response_area,

        "pulse_post_area":
            pulse_post_area,

        "turn_l_rate":
            np.mean(
                spikes[start:end, TURN_L]
            ) / dt,

        "turn_r_rate":
            np.mean(
                spikes[start:end, TURN_R]
            ) / dt,

        "lf_rate":
            np.mean(
                spikes[start:end, LF]
            ) / dt,

        "rf_rate":
            np.mean(
                spikes[start:end, RF]
            ) / dt,

        "minimum_velocity":
            np.min(velocities),

        "maximum_velocity":
            np.max(velocities),

        "clipped_input_percentage":
            100 * np.mean(
                sensory["normalized"][
                    :, active_indices
                ] >= 1.0
            ),

        "encoding_count_error":
            sensory["count_error"],

        "encoding_conservation_error":
            sensory["conservation_error"],

        "potential_error":
            trace["potential_error"],

        "spike_mismatches":
            trace["spike_mismatches"],

        "decoder_error":
            trace["decoder_error"]
    }

    if return_trace:

        trace["raw"] = sensory["raw"]

        trace["normalized"] = (
            sensory["normalized"]
        )

        trace["sensory_spikes"] = (
            sensory["spikes"]
        )

        trace["time"] = (
            np.arange(total_steps) + 1
        ) * dt

        trace["event_start"] = start
        trace["event_end"] = end

        return row, trace

    return row


#run all trials
rows = []
lookup = {}

expected_trials = (
    len(sensory_weights)
    * len(competition_weights)
    * len(normalization_maxima)
    * len(scenario_names)
    * 2
    * len(phase_arrangements)
    * len(noise_conditions)
)

print("=" * 110)
print("DYNAMIC PROXIMITY RESPONSES")
print("=" * 110)

print("Expected trials:", expected_trials)
print("Steps per trial:", total_steps)

for sensory_weight, competition_weight in product(
    sensory_weights,
    competition_weights
):

    for maximum, scenario, mirrored, phase in product(
        normalization_maxima,
        scenario_names,
        [False, True],
        phase_arrangements
    ):

        for noise, repetition in noise_conditions:

            row = run_trial(
                sensory_weight,
                competition_weight,
                maximum,
                scenario,
                mirrored,
                phase,
                noise,
                repetition
            )

            key = (
                sensory_weight,
                competition_weight,
                maximum,
                scenario,
                int(mirrored),
                phase,
                noise,
                repetition
            )

            rows.append(row)
            lookup[key] = row

    print(
        f"W={sensory_weight:.2f} | "
        f"G={competition_weight:.1f} | "
        f"Completed {len(rows)}/{expected_trials}"
    )


#validate mirrored responses
mirror_error = 0.0

for row in rows:

    mirror = lookup[
        (
            row["sensory_weight"],
            row["competition_weight"],
            row["normalization_max"],
            row["scenario"],
            1 - row["mirrored"],
            mirror_phases[row["phase"]],
            row["noise"],
            row["repetition"]
        )
    ]

    error = max(
        abs(
            row["event_mean_steering"]
            + mirror["event_mean_steering"]
        ),

        abs(
            row["event_mean_forward"]
            - mirror["event_mean_forward"]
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

    mirror_error = max(
        mirror_error,
        error
    )


#compare noisy trials with clean references
for row in rows:

    reference = lookup[
        (
            row["sensory_weight"],
            row["competition_weight"],
            row["normalization_max"],
            row["scenario"],
            row["mirrored"],
            row["phase"],
            0.0,
            0
        )
    ]

    row["noise_steering_difference"] = abs(
        row["event_mean_steering"]
        - reference["event_mean_steering"]
    )

    row["noise_forward_difference"] = abs(
        row["event_mean_forward"]
        - reference["event_mean_forward"]
    )

    row["noise_baseline_difference"] = abs(
        row["baseline_steering"]
        - reference["baseline_steering"]
    )

    if np.isfinite(
        row["late_correct_direction"]
    ):

        row["noise_induced_failure"] = int(
            reference["late_correct_direction"] == 1
            and row["late_correct_direction"] == 0
        )

    else:

        row["noise_induced_failure"] = np.nan


#aggregate individual scenario results
groups = defaultdict(list)

for row in rows:

    key = (
        row["sensory_weight"],
        row["competition_weight"],
        row["normalization_max"],
        row["scenario"],
        row["noise"]
    )

    groups[key].append(row)

summary_metrics = [
    "baseline_absolute_steering",
    "baseline_forward",
    "event_mean_forward",
    "mean_directed_steering",
    "peak_directed_steering",
    "correct_direction",
    "wrong_direction",
    "late_correct_direction",
    "instantaneous_correct_percentage",
    "instantaneous_wrong_percentage",
    "first_response_latency",
    "incremental_response_latency",
    "extended_response_latency",
    "sustained_response_latency",
    "correct_steering_area",
    "wrong_steering_area",
    "event_steering_std",
    "old_direction_area",
    "old_direction_percentage",
    "new_neuron_latency",
    "recovery_latency",
    "residual_steering_area",
    "final_steering_error",
    "final_forward_error",
    "ramp_response_latency",
    "ramp_response_fraction",
    "junction_absolute_steering",
    "junction_forward",
    "pulse_response_area",
    "pulse_post_area",
    "noise_steering_difference",
    "noise_forward_difference",
    "noise_baseline_difference",
    "noise_induced_failure",
    "clipped_input_percentage"
]

summaries = []

for key, group in groups.items():

    weight, competition, maximum, scenario, noise = key

    summary = {
        "sensory_weight": weight,
        "competition_weight": competition,
        "normalization_max": maximum,
        "scenario": scenario,
        "noise": noise,
        "trial_count": len(group)
    }

    for metric in summary_metrics:

        values = np.array(
            [
                row[metric]
                for row in group
            ],
            dtype=float
        )

        valid = values[
            np.isfinite(values)
        ]

        summary[f"valid_{metric}"] = len(
            valid
        )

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

    summaries.append(summary)


#aggregate overall configuration performance
performance_groups = defaultdict(list)

for row in rows:

    key = (
        row["sensory_weight"],
        row["competition_weight"],
        row["normalization_max"],
        row["noise"]
    )

    performance_groups[key].append(row)

performance = []

for key, group in performance_groups.items():

    weight, competition, maximum, noise = key

    avoidance = [
        row for row in group
        if row["scenario"] in [
            "gradual",
            "sudden",
            "switch"
        ]
    ]

    gradual = [
        row for row in group
        if row["scenario"] == "gradual"
    ]

    sudden = [
        row for row in group
        if row["scenario"] == "sudden"
    ]

    switching = [
        row for row in group
        if row["scenario"] == "switch"
    ]

    temporary = [
        row for row in group
        if row["scenario"] == "temporary"
    ]

    returning = [
        row for row in group
        if row["scenario"] == "return"
    ]

    junction = [
        row for row in group
        if row["scenario"] == "junction"
    ]

    recovery = [
        row for row in group
        if row["scenario"] != "junction"
    ]

    result = {
        "sensory_weight": weight,
        "competition_weight": competition,
        "normalization_max": maximum,
        "noise": noise,
        "trial_count": len(group),

        "avoidance_trial_count":
            len(avoidance),

        "avoidance_correct_percentage":
            100 * finite_mean([
                row["late_correct_direction"]
                for row in avoidance
            ]),

        "avoidance_wrong_percentage":
            100 * finite_mean([
                row["wrong_direction"]
                for row in avoidance
            ]),

        "mean_directed_steering":
            finite_mean([
                row["mean_directed_steering"]
                for row in avoidance
            ]),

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

        "gradual_response_latency":
            finite_mean([
                row["ramp_response_latency"]
                for row in gradual
            ]),

        "gradual_response_percentage":
            100 * np.mean([
                np.isfinite(
                    row["ramp_response_latency"]
                )
                for row in gradual
            ]),

        "sudden_response_latency":
            finite_mean([
                row["first_response_latency"]
                for row in sudden
            ]),

        "sudden_incremental_latency":
            finite_mean([
                row["incremental_response_latency"]
                for row in sudden
            ]),

        "sudden_response_failures":
            sum(
                not np.isfinite(
                    row["first_response_latency"]
                )
                for row in sudden
            ),

        "switch_correct_percentage":
            100 * finite_mean([
                row["late_correct_direction"]
                for row in switching
            ]),

        "switch_first_latency":
            finite_mean([
                row["first_response_latency"]
                for row in switching
            ]),

        "switch_sustained_latency":
            finite_mean([
                row["sustained_response_latency"]
                for row in switching
            ]),

        "switch_sustained_percentage":
            100 * np.mean([
                np.isfinite(
                    row["sustained_response_latency"]
                )
                for row in switching
            ]),

        "switch_old_direction_area":
            finite_mean([
                row["old_direction_area"]
                for row in switching
            ]),

        "pulse_response_percentage":
            100 * np.mean([
                np.isfinite(
                    row["extended_response_latency"]
                )
                for row in temporary
            ]),

        "pulse_response_area":
            finite_mean([
                row["pulse_response_area"]
                for row in temporary
            ]),

        "pulse_post_area":
            finite_mean([
                row["pulse_post_area"]
                for row in temporary
            ]),

        "return_recovery_latency":
            finite_mean([
                row["recovery_latency"]
                for row in returning
            ]),

        "mean_recovery_latency":
            finite_mean([
                row["recovery_latency"]
                for row in recovery
            ]),

        "maximum_recovery_latency":
            finite_max([
                row["recovery_latency"]
                for row in recovery
            ]),

        "recovery_failures":
            sum(
                not np.isfinite(
                    row["recovery_latency"]
                )
                for row in recovery
            ),

        "mean_residual_steering_area":
            finite_mean([
                row["residual_steering_area"]
                for row in recovery
            ]),

        "baseline_absolute_steering":
            finite_mean([
                row["baseline_absolute_steering"]
                for row in group
            ]),

        "baseline_forward":
            finite_mean([
                row["baseline_forward"]
                for row in group
            ]),

        "junction_absolute_steering":
            finite_mean([
                row["junction_absolute_steering"]
                for row in junction
            ]),

        "junction_forward":
            finite_mean([
                row["junction_forward"]
                for row in junction
            ]),

        "noise_steering_difference":
            finite_mean([
                row["noise_steering_difference"]
                for row in group
            ]),

        "noise_baseline_difference":
            finite_mean([
                row["noise_baseline_difference"]
                for row in group
            ]),

        "noise_induced_failure_percentage":
            100 * finite_mean([
                row["noise_induced_failure"]
                for row in avoidance
            ]),

        "clipped_input_percentage":
            finite_mean([
                row["clipped_input_percentage"]
                for row in group
            ])
    }

    performance.append(result)


#save experimental data
trials_path = (
    script_path.parent
    / "dynamic_proximity_trials.csv"
)

summary_path = (
    script_path.parent
    / "dynamic_proximity_summary.csv"
)

performance_path = (
    script_path.parent
    / "dynamic_proximity_performance.csv"
)

write_csv(trials_path, rows)
write_csv(summary_path, summaries)
write_csv(performance_path, performance)


#validation report
print("\n" + "=" * 110)
print("VALIDATION")
print("=" * 110)

print("Total trials:", len(rows))
print("Unique trials:", len(lookup))
print("Summary configurations:", len(summaries))
print("Performance configurations:", len(performance))

print(
    "Clean trials:",
    sum(
        row["noise"] == 0.0
        for row in rows
    )
)

for metric in [
    "potential_error",
    "decoder_error",
    "encoding_count_error",
    "encoding_conservation_error"
]:

    print(
        f"Maximum {metric}:",
        max(
            row[metric]
            for row in rows
        )
    )

print(
    "Total spike mismatches:",
    sum(
        row["spike_mismatches"]
        for row in rows
    )
)

print("Maximum mirror error:", mirror_error)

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
    "Maximum clean reference difference:",
    max(
        row["noise_steering_difference"]
        for row in rows
        if row["noise"] == 0.0
    )
)


#report configuration performance
for noise in noise_levels:

    print("\n" + "=" * 110)
    print(f"PERFORMANCE: NOISE STD={noise}")
    print("=" * 110)

    for row in performance:

        if row["noise"] != noise:
            continue

        print(
            f"W={row['sensory_weight']:.2f} | "
            f"G={row['competition_weight']:.1f} | "
            f"Max={row['normalization_max']:.0f} | "
            f"Correct={row['avoidance_correct_percentage']:.2f}% | "
            f"Steering={row['mean_directed_steering']:.3f} | "
            f"Gradual={row['gradual_response_latency']:.3f}s | "
            f"Sudden={row['sudden_response_latency']:.3f}s | "
            f"Switch={row['switch_first_latency']:.3f}s | "
            f"Switch correct={row['switch_correct_percentage']:.2f}% | "
            f"Noise failures={row['noise_induced_failure_percentage']:.2f}%"
        )


#report corridor and recovery performance
print("\n" + "=" * 110)
print("CORRIDOR STABILITY AND RECOVERY")
print("=" * 110)

for row in performance:

    print(
        f"W={row['sensory_weight']:.2f} | "
        f"G={row['competition_weight']:.1f} | "
        f"Max={row['normalization_max']:.0f} | "
        f"Noise={row['noise']:.0f} | "
        f"Baseline steering={row['baseline_absolute_steering']:.3f} | "
        f"Baseline forward={row['baseline_forward']:.3f} | "
        f"Old direction area={row['switch_old_direction_area']:.3f} | "
        f"Recovery={row['mean_recovery_latency']:.3f}s | "
        f"Recovery failures={row['recovery_failures']} | "
        f"Residual area={row['mean_residual_steering_area']:.3f}"
    )


#plotting helpers
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_metric(
    ax,
    metric,
    ylabel,
    selected_noise
):

    for weight, competition in product(
        sensory_weights,
        competition_weights
    ):

        selected = [
            row for row in performance
            if (
                row["sensory_weight"] == weight
                and row["competition_weight"] == competition
                and row["noise"] == selected_noise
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
            label=f"W={weight}, G={competition}"
        )

    ax.set_xlabel(
        "Normalization maximum"
    )

    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


#graph 1 dynamic input scenarios
fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

time = (
    np.arange(total_steps) + 1
) * dt

for ax, scenario in zip(
    axes.flat,
    scenario_names
):

    specification = scenarios[scenario]

    raw = specification["raw"]

    for index in active_indices:

        ax.plot(
            time,
            raw[:, index],
            label=f"ps{index}"
        )

    ax.axvline(
        specification["event_start"] * dt,
        color="black",
        linestyle="--"
    )

    ax.axvline(
        specification["event_end"] * dt,
        color="black",
        linestyle=":"
    )

    ax.set_title(scenario)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Raw proximity")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

save_figure(
    fig,
    "01_dynamic_sensor_profiles.png"
)


#graph 2 clean response performance
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "avoidance_correct_percentage",
        "Avoidance correctness (%)"
    ),

    (
        axes[0, 1],
        "mean_directed_steering",
        "Directed steering (rad/s)"
    ),

    (
        axes[1, 0],
        "gradual_response_latency",
        "Gradual response latency (s)"
    ),

    (
        axes[1, 1],
        "sudden_response_latency",
        "Sudden response latency (s)"
    )
]:

    plot_metric(
        ax,
        metric,
        label,
        0.0
    )

save_figure(
    fig,
    "02_clean_response_performance.png"
)


#graph 3 switching performance
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "switch_correct_percentage",
        "Switch correctness (%)"
    ),

    (
        axes[0, 1],
        "switch_first_latency",
        "First reversal latency (s)"
    ),

    (
        axes[1, 0],
        "switch_sustained_percentage",
        "Sustained reversal (%)"
    ),

    (
        axes[1, 1],
        "switch_old_direction_area",
        "Old direction area (rad)"
    )
]:

    plot_metric(
        ax,
        metric,
        label,
        0.0
    )

save_figure(
    fig,
    "03_direction_switching.png"
)


#graph 4 corridor and recovery behaviour
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "baseline_absolute_steering",
        "Baseline steering (rad/s)"
    ),

    (
        axes[0, 1],
        "baseline_forward",
        "Baseline forward (rad/s)"
    ),

    (
        axes[1, 0],
        "mean_recovery_latency",
        "Recovery latency (s)"
    ),

    (
        axes[1, 1],
        "mean_residual_steering_area",
        "Residual steering area (rad)"
    )
]:

    plot_metric(
        ax,
        metric,
        label,
        0.0
    )

save_figure(
    fig,
    "04_corridor_and_recovery.png"
)


#graph 5 noise robustness
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "avoidance_correct_percentage",
        "Avoidance correctness (%)"
    ),

    (
        axes[0, 1],
        "noise_steering_difference",
        "Steering change (rad/s)"
    ),

    (
        axes[1, 0],
        "noise_baseline_difference",
        "Baseline steering change (rad/s)"
    ),

    (
        axes[1, 1],
        "noise_induced_failure_percentage",
        "Noise-induced failures (%)"
    )
]:

    for weight, maximum in product(
        sensory_weights,
        normalization_maxima
    ):

        selected = [
            row for row in performance
            if (
                row["sensory_weight"] == weight
                and row["normalization_max"] == maximum
                and row["competition_weight"] == 1.0
            )
        ]

        selected.sort(
            key=lambda row: row["noise"]
        )

        ax.plot(
            [
                row["noise"]
                for row in selected
            ],
            [
                row[metric]
                for row in selected
            ],
            marker="o",
            label=f"W={weight}, Max={maximum}"
        )

    ax.set_xlabel(
        "Raw sensor noise standard deviation"
    )

    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

save_figure(
    fig,
    "05_noise_robustness.png"
)


#graph 6 temporary and junction responses
fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for ax, metric, label in [
    (
        axes[0, 0],
        "pulse_response_percentage",
        "Temporary obstacle response (%)"
    ),

    (
        axes[0, 1],
        "pulse_post_area",
        "Post-pulse steering area (rad)"
    ),

    (
        axes[1, 0],
        "junction_forward",
        "Junction forward velocity (rad/s)"
    ),

    (
        axes[1, 1],
        "junction_absolute_steering",
        "Junction steering (rad/s)"
    )
]:

    plot_metric(
        ax,
        metric,
        label,
        0.0
    )

save_figure(
    fig,
    "06_temporary_and_junction_responses.png"
)


#graph 7 representative neural motor traces
fig, axes = plt.subplots(
    6, 4,
    figsize=(20, 20)
)

for i, scenario in enumerate(
    scenario_names
):

    _, trace = run_trial(
        sensory_weight=2.25,
        competition_weight=1.0,
        maximum=800.0,
        scenario=scenario,
        mirrored=False,
        phase="synchronous",
        noise=0.0,
        repetition=0,
        return_trace=True
    )

    time = (
        trace["time"]
        - trace["event_start"] * dt
    )

    event_duration = (
        trace["event_end"]
        - trace["event_start"]
    ) * dt

    #sensory input
    for index in active_indices:

        axes[i, 0].plot(
            time,
            trace["normalized"][:, index],
            label=f"ps{index}"
        )

    #directional neural activity
    axes[i, 1].eventplot(
        [
            time[
                trace["spikes"][:, TURN_L] == 1
            ],

            time[
                trace["spikes"][:, TURN_R] == 1
            ]
        ],
        lineoffsets=[1, 0],
        colors=["tab:blue", "tab:orange"]
    )

    axes[i, 1].set_yticks([0, 1])

    axes[i, 1].set_yticklabels([
        "TURN_R",
        "TURN_L"
    ])

    #wheel velocities
    axes[i, 2].plot(
        time,
        trace["velocities"][:, 0],
        label="Left"
    )

    axes[i, 2].plot(
        time,
        trace["velocities"][:, 1],
        label="Right"
    )

    #steering difference
    axes[i, 3].plot(
        time,
        trace["steering"],
        label="Steering"
    )

    axes[i, 3].axhline(
        steering_tolerance,
        color="grey",
        linestyle=":"
    )

    axes[i, 3].axhline(
        -steering_tolerance,
        color="grey",
        linestyle=":"
    )

    axes[i, 0].set_title(
        f"{scenario}: sensory input"
    )

    axes[i, 1].set_title(
        "Directional spikes"
    )

    axes[i, 2].set_title(
        "Wheel velocities"
    )

    axes[i, 3].set_title(
        "Steering difference"
    )

    axes[i, 0].legend(fontsize=6)
    axes[i, 2].legend(fontsize=7)

    for ax in axes[i]:

        ax.axvline(
            0,
            color="black",
            linestyle="--"
        )

        ax.axvline(
            event_duration,
            color="black",
            linestyle=":"
        )

        ax.set_xlabel(
            "Time from event onset (s)"
        )

        ax.grid(alpha=0.3)

save_figure(
    fig,
    "07_representative_dynamic_traces.png"
)


#graph 8 clean and noisy trace comparison
fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

for ax, scenario in zip(
    axes.flat,
    scenario_names
):

    for noise in noise_levels:

        _, trace = run_trial(
            sensory_weight=2.25,
            competition_weight=1.0,
            maximum=800.0,
            scenario=scenario,
            mirrored=False,
            phase="synchronous",
            noise=noise,
            repetition=0,
            return_trace=True
        )

        time = (
            trace["time"]
            - trace["event_start"] * dt
        )

        ax.plot(
            time,
            trace["steering"],
            label=f"Noise={noise}"
        )

    ax.set_title(scenario)
    ax.set_xlabel("Time from event onset (s)")
    ax.set_ylabel("Steering (rad/s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

save_figure(
    fig,
    "08_clean_noisy_trace_comparison.png"
)


print("\n" + "=" * 110)
print("OUTPUT FILES")
print("=" * 110)

print(f"Saved: {trials_path}")
print(f"Saved: {summary_path}")
print(f"Saved: {performance_path}")
print(f"Graphs saved to: {graph_dir}")

plt.show()
