
import csv
import sys

from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


#paths
root = Path(__file__).resolve().parent

sys.path.insert(0, str(root.parent))

from LIF_neuron import LIFNeuron
from SlidingWindowDecoder import SlidingWindowDecoder

graph_dir = root / f"GRAPHS_{Path(__file__).stem}"
graph_dir.mkdir(parents=True, exist_ok=True)

project_root = root.parent.parent

recording_dir = (
    project_root
    / "controllers"
    / "junction_approach_diagnostic"
)


#simulation parameters
dt = 0.032

tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

max_frequency = 25.0

proximity_min = 67.19
proximity_max = 800.0

drive_current = 3.25
drive_weight = 2.0

max_velocity = 6.28
baseline_velocity = 3.14

window_steps = 10
reference_frequency = 31.25

velocity_tolerance = 0.314

baseline_steps = 100
recovery_steps = 100

wheel_radius = 0.0205


#neuron indices
DRIVE = 0
DECEL = 1
JUNCTION = 2
LF = 3
RF = 4


#candidate configurations
sensory_weights = [2.25, 2.5, 3.0]

inhibition_weights = [1.0, 1.25, 1.5]

junction_weights = {
    "B2": 2.25,
    "B3": 2.5
}

junction_side_weight = 4.0

configurations = []

for sw, iw, detector in product(
    sensory_weights,
    inhibition_weights,
    junction_weights
):

    configurations.append({
        "name": f"D_{sw}_{iw}_{detector}",
        "sensory_weight": sw,
        "inhibition_weight": iw,
        "detector": detector,
        "junction_weight":
            junction_weights[detector]
    })

for detector in junction_weights:

    configurations.append({
        "name": f"CONTROL_{detector}",
        "sensory_weight": 0.0,
        "inhibition_weight": 0.0,
        "detector": detector,
        "junction_weight":
            junction_weights[detector]
    })


#encoder phases in ps0 ps7 ps2 ps5 order
phase_patterns = [
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.25, 0.5, 0.75),
    (0.75, 0.5, 0.25, 0.0)
]

phase_offsets = [0.0, 0.25, 0.5, 0.75]

phases = [
    tuple((np.array(pattern) + offset) % 1.0)
    for pattern, offset in product(
        phase_patterns,
        phase_offsets
    )
]


#normalization
def normalize(raw):

    return np.clip(
        (np.asarray(raw, dtype=float) - proximity_min)
        / (proximity_max - proximity_min),
        0.0,
        1.0
    )


#csv utilities
def write_csv(filename, rows):

    if not rows:
        return

    with (root / filename).open(
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def finite_stat(values, function):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    return (
        float(function(values))
        if len(values)
        else float("nan")
    )


#synthetic sensory profiles
corridor = normalize([67, 67, 229, 283])

entrance = normalize([67, 67, 237, 312])

junction = normalize([239, 240, 65, 67])

near_front = normalize([530, 530, 67, 67])

asymmetric = normalize([180, 350, 67, 110])

blocked_corridor = normalize([400, 400, 350, 350])

clear = np.zeros(4)


def hold(values, steps):

    return np.repeat(
        np.asarray(values)[None, :],
        steps,
        axis=0
    )


def ramp(start, end, steps):

    return np.linspace(start, end, steps)


def make_scenario(
    name,
    event,
    expected,
    source="synthetic",
    speed=float("nan"),
    recording_id=""
):

    values = np.vstack([
        hold(clear, baseline_steps),
        event,
        hold(clear, recovery_steps)
    ])

    return {
        "name": name,
        "source": source,
        "recording_id": recording_id,
        "speed": speed,
        "expected": expected,
        "values": values,
        "event_start": baseline_steps,
        "event_end": baseline_steps + len(event)
    }


scenarios = []

for name, scale in [
    ("gradual_approach", 1),
    ("fast_approach", 0.5),
    ("slow_approach", 2)
]:

    event = np.vstack([
        hold(corridor, 50),

        ramp(
            corridor,
            entrance,
            int(30 * scale)
        ),

        ramp(
            entrance,
            junction,
            int(30 * scale)
        ),

        ramp(
            junction,
            near_front,
            int(20 * scale)
        )
    ])

    scenarios.append(
        make_scenario(name, event, 1)
    )


scenarios.append(
    make_scenario(
        "asymmetric_approach",
        np.vstack([
            hold(corridor, 50),
            ramp(corridor, asymmetric, 60),
            ramp(asymmetric, near_front, 30)
        ]),
        1
    )
)

scenarios.append(
    make_scenario(
        "temporary_frontal_obstacle",
        np.vstack([
            hold(corridor, 50),
            hold(blocked_corridor, 5),
            hold(corridor, 50)
        ]),
        0
    )
)

scenarios.append(
    make_scenario(
        "blocked_corridor",
        np.vstack([
            hold(corridor, 50),
            ramp(corridor, blocked_corridor, 30),
            hold(blocked_corridor, 50)
        ]),
        0
    )
)

scenarios.append(
    make_scenario(
        "normal_corridor",
        hold(corridor, 150),
        0
    )
)

scenarios.append(
    make_scenario(
        "sudden_frontal_proximity",
        np.vstack([
            hold(corridor, 50),
            hold(near_front, 50)
        ]),
        1
    )
)

scenarios.append(
    make_scenario(
        "zero_input_control",
        hold(clear, 100),
        0
    )
)


#load recorded webots sequences
def find_column(headers, candidates):

    lookup = {
        name.lower().strip(): name
        for name in headers
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[candidate.lower()]

    return None


def load_recordings(path):

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        headers = reader.fieldnames

        trial_column = find_column(
            headers,
            ["trial_id", "trial", "trial_number"]
        )

        stage_column = find_column(
            headers,
            ["stage", "phase"]
        )

        speed_column = find_column(
            headers,
            [
                "target_wheel_velocity",
                "wheel_velocity",
                "target_speed",
                "speed"
            ]
        )

        index_column = find_column(
            headers,
            ["sample_index", "step", "time"]
        )

        sensor_columns = []

        for index in [0, 7, 2, 5]:

            column = find_column(
                headers,
                [
                    f"ps{index}_raw",
                    f"ps{index}",
                    f"proximity_{index}"
                ]
            )

            sensor_columns.append(column)

        if (
            trial_column is None
            or stage_column is None
            or any(
                column is None
                for column in sensor_columns
            )
        ):

            raise ValueError(
                f"Unrecognized recording headers in "
                f"{path.name}: {headers}"
            )

        groups = defaultdict(list)

        for row in reader:

            groups[row[trial_column]].append(row)

    loaded = []

    for trial_id, rows in groups.items():

        if index_column is not None:

            rows.sort(
                key=lambda row: float(
                    row[index_column]
                )
            )

        movement = [
            row for row in rows
            if row[stage_column].strip().lower()
            in ["movement", "moving", "approach"]
        ]

        if not movement:

            raise ValueError(
                f"No movement samples found in "
                f"{path.name}, trial {trial_id}. "
                f"Available stages: "
                f"{sorted(set(row[stage_column] for row in rows))}"
            )

        values = normalize([
            [
                float(row[column])
                for column in sensor_columns
            ]
            for row in rows
        ])

        movement_indices = [
            i for i, row in enumerate(rows)
            if row[stage_column].strip().lower()
            in ["movement", "moving", "approach"]
        ]

        speed = (
            float(movement[0][speed_column])
            if speed_column is not None
            else float("nan")
        )

        recording_id = f"{path.stem}_{trial_id}"

        loaded.append({
            "name": recording_id,
            "source": (
                "pilot"
                if "pilot" in path.stem.lower()
                else "full"
            ),
            "recording_id": recording_id,
            "speed": speed,
            "expected": 1,
            "values": np.vstack([
                hold(clear, baseline_steps),
                values,
                hold(clear, recovery_steps)
            ]),
            "event_start":
                baseline_steps + movement_indices[0],
            "event_end":
                baseline_steps + movement_indices[-1] + 1
        })

    return loaded


recording_files = sorted(
    recording_dir.glob("*samples*.csv")
)

if not recording_files:

    raise FileNotFoundError(
        f"No sample recordings found in {recording_dir}"
    )

for path in recording_files:

    loaded = load_recordings(path)

    scenarios.extend(loaded)

    print(
        f"Loaded {len(loaded)} recordings "
        f"from {path.name}"
    )


#deterministic sensory encoding
def encode(values, phase):

    accumulator = np.asarray(
        phase,
        dtype=float
    ).copy()

    initial = accumulator.copy()

    spikes = np.zeros(
        values.shape,
        dtype=np.int8
    )

    for t, value in enumerate(values):

        accumulator += value * max_frequency * dt

        fired = accumulator >= 1.0 - 1e-12

        spikes[t] = fired

        accumulator[fired] -= 1.0

        accumulator = np.maximum(
            accumulator,
            0.0
        )

    expected_counts = (
        values.sum(axis=0)
        * max_frequency
        * dt
        + initial
        - accumulator
    )

    error = float(
        np.max(
            np.abs(
                spikes.sum(axis=0)
                - expected_counts
            )
        )
    )

    assert error < 1e-8

    return spikes, error


#simulate integrated circuit
def simulate(encoded, config):

    steps = len(encoded)

    neurons = [
        LIFNeuron(
            tau=tau,
            resistance=resistance,
            threshold=threshold,
            reset_potential=reset_potential
        )
        for _ in range(5)
    ]

    decoders = [
        SlidingWindowDecoder(
            window_steps=window_steps,
            dt=dt,
            reference_frequency=reference_frequency,
            max_velocity=max_velocity
        )
        for _ in range(2)
    ]

    spikes = np.zeros(
        (steps, 5),
        dtype=np.int8
    )

    potentials = np.zeros((steps, 5))

    velocities = np.zeros((steps, 2))

    previous = np.zeros(5, dtype=np.int8)

    previous_sensory = np.zeros(
        4,
        dtype=np.int8
    )

    reference_v = np.zeros(5)

    potential_error = 0.0
    decoder_error = 0.0
    spike_mismatches = 0

    for t in range(steps):

        front_count = previous_sensory[:2].sum()
        side_count = previous_sensory[2:].sum()

        motor_current = (
            drive_weight * previous[DRIVE]
            - config["inhibition_weight"]
            * previous[DECEL]
        )

        currents = [
            drive_current,

            config["sensory_weight"]
            * front_count,

            config["junction_weight"]
            * front_count
            - junction_side_weight
            * side_count,

            motor_current,
            motor_current
        ]

        for i, neuron in enumerate(neurons):

            spike, potential = neuron.step(
                float(currents[i]),
                dt
            )

            expected_v = (
                reference_v[i]
                + (dt / tau)
                * (
                    -reference_v[i]
                    + resistance * currents[i]
                )
            )

            expected_spike = int(
                expected_v >= threshold
            )

            potential_error = max(
                potential_error,
                abs(potential - expected_v)
            )

            spike_mismatches += int(
                spike != expected_spike
            )

            reference_v[i] = (
                reset_potential
                if expected_spike
                else expected_v
            )

            spikes[t, i] = spike
            potentials[t, i] = potential

        for j, motor in enumerate([LF, RF]):

            velocity, _, _ = decoders[j].step(
                int(spikes[t, motor])
            )

            velocities[t, j] = velocity

            start = max(
                0,
                t - window_steps + 1
            )

            expected_velocity = (
                spikes[start:t + 1, motor].sum()
                / (
                    window_steps
                    * dt
                    * reference_frequency
                )
                * max_velocity
            )

            decoder_error = max(
                decoder_error,
                abs(velocity - expected_velocity)
            )

        previous = spikes[t].copy()

        previous_sensory = encoded[t].copy()

    assert potential_error < 1e-9
    assert decoder_error < 1e-9
    assert spike_mismatches == 0

    assert np.array_equal(
        spikes[:, LF],
        spikes[:, RF]
    )

    assert velocities.min() >= 0.0

    assert velocities.max() <= max_velocity + 1e-9

    return {
        "spikes": spikes,
        "potentials": potentials,
        "velocities": velocities,
        "potential_error": potential_error,
        "decoder_error": decoder_error,
        "spike_mismatches": spike_mismatches
    }


#first event index
def first_hit(mask, start, end):

    hits = np.flatnonzero(
        mask[start:end]
    )

    return (
        int(start + hits[0])
        if len(hits)
        else -1
    )


def relative_time(index, start):

    return (
        (index - start + 1) * dt
        if index >= 0
        else float("nan")
    )


#evaluate each trial
def evaluate(
    scenario,
    config,
    phase_id,
    result,
    control,
    encoder_error
):

    start = scenario["event_start"]
    end = scenario["event_end"]

    spikes = result["spikes"]

    velocity = result["velocities"].mean(axis=1)

    control_velocity = (
        control["velocities"].mean(axis=1)
    )

    reduction = control_velocity - velocity

    first_decel = first_hit(
        spikes[:, DECEL] > 0,
        0,
        len(spikes)
    )

    first_slow = first_hit(
        reduction >= velocity_tolerance - 1e-9,
        0,
        len(spikes)
    )

    first_junction = first_hit(
        spikes[:, JUNCTION] > 0,
        0,
        len(spikes)
    )

    #check junction independence from deceleration
    assert np.array_equal(
        spikes[:, JUNCTION],
        control["spikes"][:, JUNCTION]
    )

    valid_detection = int(
        start <= first_junction < end
    )

    premature_detection = int(
        0 <= first_junction < start
    )

    late_detection = int(
        first_junction >= end
    )

    missed_detection = int(
        first_junction == -1
    )

    slowed_before_detection = int(
        valid_detection
        and 0 <= first_slow < first_junction
    )

    lead_time = float("nan")
    velocity_at_detection = float("nan")
    reduction_at_detection = float("nan")
    pre_detection_displacement_reduction = float("nan")

    if valid_detection:

        velocity_at_detection = float(
            velocity[first_junction]
        )

        reduction_at_detection = float(
            reduction[first_junction]
        )

        if first_slow >= 0:

            lead_time = (
                first_junction - first_slow
            ) * dt

        pre_detection_displacement_reduction = (
            wheel_radius
            * dt
            * reduction[start:first_junction].sum()
        )

    event_velocity = velocity[start:end]

    maximum_zero_run = 0
    current_zero_run = 0

    for value in event_velocity:

        if value <= 1e-9:

            current_zero_run += 1

            maximum_zero_run = max(
                maximum_zero_run,
                current_zero_run
            )

        else:

            current_zero_run = 0

    #measure recovery from the final input removal
    recovery_start = len(velocity) - recovery_steps

    recovery_latency = float("nan")

    for i in range(
        recovery_start,
        len(velocity) - window_steps + 1
    ):

        if np.all(
            np.abs(
                velocity[i:] - baseline_velocity
            ) <= velocity_tolerance
        ):

            recovery_latency = (
                i - recovery_start + 1
            ) * dt

            break

    return {
        "configuration": config["name"],
        "sensory_weight": config["sensory_weight"],
        "inhibition_weight": config["inhibition_weight"],
        "detector": config["detector"],
        "scenario": scenario["name"],
        "source": scenario["source"],
        "recording_id": scenario["recording_id"],
        "speed": scenario["speed"],
        "expected": scenario["expected"],
        "phase": phase_id,

        "first_decel_time":
            relative_time(first_decel, start),

        "first_slow_time":
            relative_time(first_slow, start),

        "first_junction_time":
            relative_time(first_junction, start),

        "valid_detection": valid_detection,
        "premature_detection": premature_detection,
        "late_detection": late_detection,
        "missed_detection": missed_detection,

        "slowed_before_detection":
            slowed_before_detection,

        "lead_time": lead_time,

        "velocity_at_detection":
            velocity_at_detection,

        "reduction_at_detection":
            reduction_at_detection,

        "mean_event_velocity":
            float(event_velocity.mean()),

        "minimum_event_velocity":
            float(event_velocity.min()),

        "maximum_event_reduction":
            float(reduction[start:end].max()),

        "mean_event_reduction":
            float(reduction[start:end].mean()),

        "zero_velocity_fraction":
            float(np.mean(event_velocity <= 1e-9)),

        "maximum_zero_run_seconds":
            maximum_zero_run * dt,

        "recovery_latency":
            recovery_latency,

        "recovered":
            int(np.isfinite(recovery_latency)),

        "commanded_displacement_reduction":
            float(
                wheel_radius
                * dt
                * reduction[start:end].sum()
            ),

        "pre_detection_displacement_reduction":
            float(pre_detection_displacement_reduction),

        "decel_spikes":
            int(spikes[start:end, DECEL].sum()),

        "junction_spikes":
            int(spikes[start:end, JUNCTION].sum()),

        "encoder_error": encoder_error,

        "potential_error":
            result["potential_error"],

        "decoder_error":
            result["decoder_error"],

        "spike_mismatches":
            result["spike_mismatches"],

        "maximum_wheel_difference":
            float(
                np.abs(
                    result["velocities"][:, 0]
                    - result["velocities"][:, 1]
                ).max()
            )
    }


#run experiments
planned_trials = (
    len(scenarios)
    * len(phases)
    * len(configurations)
)

print("\n" + "=" * 100)
print("DYNAMIC DECELERATION AND JUNCTION DETECTION")
print("=" * 100)

print("Configurations:", len(configurations))
print("Scenarios:", len(scenarios))
print("Phase arrangements:", len(phases))
print("Planned trials:", planned_trials)

trial_rows = []

total_timesteps = 0

for scenario_id, scenario in enumerate(
    scenarios,
    start=1
):

    print(
        f"Scenario {scenario_id}/{len(scenarios)} | "
        f"{scenario['name']}",
        flush=True
    )

    for phase_id, phase in enumerate(phases):

        encoded, encoder_error = encode(
            scenario["values"],
            phase
        )

        controls = {}

        for config in configurations:

            if config["inhibition_weight"] == 0:

                controls[config["detector"]] = simulate(
                    encoded,
                    config
                )

        for config in configurations:

            control = controls[config["detector"]]

            result = (
                control
                if config["inhibition_weight"] == 0
                else simulate(encoded, config)
            )

            trial_rows.append(
                evaluate(
                    scenario,
                    config,
                    phase_id,
                    result,
                    control,
                    encoder_error
                )
            )

            total_timesteps += len(encoded)

assert len(trial_rows) == planned_trials


#control validation
zero_controls = [
    row for row in trial_rows
    if row["scenario"] == "zero_input_control"
]

disabled_controls = [
    row for row in trial_rows
    if row["inhibition_weight"] == 0
]

for row in zero_controls:

    assert row["decel_spikes"] == 0
    assert row["junction_spikes"] == 0

    assert abs(
        row["mean_event_velocity"]
        - baseline_velocity
    ) < 1e-9

for row in disabled_controls:

    assert row["decel_spikes"] == 0

    assert abs(
        row["mean_event_reduction"]
    ) < 1e-9

    assert abs(
        row["commanded_displacement_reduction"]
    ) < 1e-9


#aggregate trial results
def summarize(rows):

    valid = [
        row for row in rows
        if row["valid_detection"]
    ]

    positive = [
        row for row in rows
        if row["expected"] == 1
    ]

    negative = [
        row for row in rows
        if row["expected"] == 0
    ]

    return {
        "trials": len(rows),

        "positive_trials": len(positive),
        "negative_trials": len(negative),

        "valid_detection_pct":
            100 * np.mean([
                row["valid_detection"]
                for row in positive
            ])
            if positive else float("nan"),

        "false_detection_pct":
            100 * np.mean([
                not row["missed_detection"]
                for row in negative
            ])
            if negative else float("nan"),

        "premature_detections":
            sum(
                row["premature_detection"]
                for row in rows
            ),

        "late_detections":
            sum(
                row["late_detection"]
                for row in rows
            ),

        "missed_positive_detections":
            sum(
                row["missed_detection"]
                for row in positive
            ),

        "valid_detections": len(valid),

        "slowed_before_detection_pct":
            100 * np.mean([
                row["slowed_before_detection"]
                for row in valid
            ])
            if valid else float("nan"),

        "lead_at_least_96ms_pct":
            100 * np.mean([
                row["lead_time"] >= 0.096 - 1e-9
                for row in valid
            ])
            if valid else float("nan"),

        "mean_lead_time":
            finite_stat([
                row["lead_time"]
                for row in valid
            ], np.mean),

        "minimum_lead_time":
            finite_stat([
                row["lead_time"]
                for row in valid
            ], np.min),

        "mean_velocity_at_detection":
            finite_stat([
                row["velocity_at_detection"]
                for row in valid
            ], np.mean),

        "maximum_velocity_at_detection":
            finite_stat([
                row["velocity_at_detection"]
                for row in valid
            ], np.max),

        "mean_reduction_at_detection":
            finite_stat([
                row["reduction_at_detection"]
                for row in valid
            ], np.mean),

        "mean_event_velocity":
            float(np.mean([
                row["mean_event_velocity"]
                for row in rows
            ])),

        "minimum_event_velocity":
            min(
                row["minimum_event_velocity"]
                for row in rows
            ),

        "mean_event_reduction":
            float(np.mean([
                row["mean_event_reduction"]
                for row in rows
            ])),

        "maximum_zero_run_seconds":
            max(
                row["maximum_zero_run_seconds"]
                for row in rows
            ),

        "trials_with_zero_velocity":
            sum(
                row["zero_velocity_fraction"] > 0
                for row in rows
            ),

        "recovery_pct":
            100 * np.mean([
                row["recovered"]
                for row in rows
            ]),

        "worst_recovery_latency":
            finite_stat([
                row["recovery_latency"]
                for row in rows
            ], np.max),

        "mean_pre_detection_displacement_reduction":
            finite_stat([
                row["pre_detection_displacement_reduction"]
                for row in valid
            ], np.mean)
    }


scenario_groups = defaultdict(list)

speed_groups = defaultdict(list)

for row in trial_rows:

    scenario_groups[
        (
            row["configuration"],
            row["source"],
            row["scenario"]
        )
    ].append(row)

    if (
        row["source"] != "synthetic"
        and np.isfinite(row["speed"])
    ):

        speed_groups[
            (
                row["configuration"],
                row["source"],
                row["speed"]
            )
        ].append(row)


summary_rows = []

for key, rows in scenario_groups.items():

    summary_rows.append({
        "configuration": key[0],
        "source": key[1],
        "scenario": key[2],
        **summarize(rows)
    })


speed_rows = []

for key, rows in speed_groups.items():

    speed_rows.append({
        "configuration": key[0],
        "source": key[1],
        "speed": key[2],
        **summarize(rows)
    })


#performance at baseline movement speed
performance_rows = []

for config in configurations:

    name = config["name"]

    baseline = [
        row for row in trial_rows
        if row["configuration"] == name
        and row["source"] == "full"
        and np.isclose(row["speed"], baseline_velocity)
    ]

    if not baseline:

        raise ValueError(
            "No full recordings at baseline speed found"
        )

    corridor_rows = [
        row for row in trial_rows
        if row["configuration"] == name
        and row["scenario"] == "normal_corridor"
    ]

    synthetic_negative = [
        row for row in trial_rows
        if row["configuration"] == name
        and row["source"] == "synthetic"
        and row["expected"] == 0
    ]

    all_rows = [
        row for row in trial_rows
        if row["configuration"] == name
    ]

    metrics = summarize(baseline)

    performance_rows.append({
        "configuration": name,

        "sensory_weight":
            config["sensory_weight"],

        "inhibition_weight":
            config["inhibition_weight"],

        "detector": config["detector"],

        **metrics,

        "corridor_maximum_mean_reduction":
            max(
                row["mean_event_reduction"]
                for row in corridor_rows
            ),

        "synthetic_false_detection_pct":
            100 * np.mean([
                not row["missed_detection"]
                for row in synthetic_negative
            ]),

        "all_trials_with_zero_velocity":
            sum(
                row["zero_velocity_fraction"] > 0
                for row in all_rows
            ),

        "all_recovery_pct":
            100 * np.mean([
                row["recovered"]
                for row in all_rows
            ])
    })


performance_rows.sort(
    key=lambda row: (
        -row["valid_detection_pct"],
        row["synthetic_false_detection_pct"],
        row["all_trials_with_zero_velocity"],
        -row["slowed_before_detection_pct"],
        -row["lead_at_least_96ms_pct"],
        row["corridor_maximum_mean_reduction"],
        row["mean_velocity_at_detection"]
    )
)


#save results
write_csv(
    "dynamic_deceleration_trials.csv",
    trial_rows
)

write_csv(
    "dynamic_deceleration_summary.csv",
    summary_rows
)

write_csv(
    "dynamic_deceleration_speed_summary.csv",
    speed_rows
)

write_csv(
    "dynamic_deceleration_performance.csv",
    performance_rows
)


#print numerical validation
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

print("Completed trials:", len(trial_rows))
print("Simulation timesteps:", total_timesteps)
print("Summary rows:", len(summary_rows))
print("Speed summary rows:", len(speed_rows))
print("Performance rows:", len(performance_rows))

print("Zero input controls:", len(zero_controls))
print("Disabled deceleration controls:", len(disabled_controls))

for key in [
    "encoder_error",
    "potential_error",
    "decoder_error",
    "maximum_wheel_difference"
]:

    print(
        f"Maximum {key}:",
        max(row[key] for row in trial_rows)
    )

print(
    "Spike mismatches:",
    sum(
        row["spike_mismatches"]
        for row in trial_rows
    )
)

print(
    "Recovery failures:",
    sum(
        not row["recovered"]
        for row in trial_rows
    )
)

print("Junction independence checks passed")
print("All numerical validation checks passed")


#print performance
print("\n" + "=" * 100)
print("BASELINE SPEED PERFORMANCE")
print("=" * 100)

for row in performance_rows:

    print(
        f"\n{row['configuration']} | "
        f"Trials={row['trials']}"
    )

    print(
        f"Valid detection="
        f"{row['valid_detection_pct']:.2f}% | "
        f"False detection="
        f"{row['synthetic_false_detection_pct']:.2f}%"
    )

    print(
        f"Slowed before detection="
        f"{row['slowed_before_detection_pct']:.2f}% | "
        f"Lead >=96ms="
        f"{row['lead_at_least_96ms_pct']:.2f}%"
    )

    print(
        f"Mean lead="
        f"{row['mean_lead_time'] * 1000:.2f}ms | "
        f"Minimum lead="
        f"{row['minimum_lead_time'] * 1000:.2f}ms"
    )

    print(
        f"Velocity at detection="
        f"{row['mean_velocity_at_detection']:.3f}rad/s | "
        f"Mean reduction="
        f"{row['mean_reduction_at_detection']:.3f}rad/s"
    )

    print(
        f"Commanded displacement reduction="
        f"{row['mean_pre_detection_displacement_reduction'] * 1000:.3f}mm"
    )

    print(
        f"Corridor reduction="
        f"{row['corridor_maximum_mean_reduction']:.3f}rad/s | "
        f"Zero velocity trials="
        f"{row['all_trials_with_zero_velocity']} | "
        f"Recovery="
        f"{row['all_recovery_pct']:.2f}%"
    )


#graph utilities
def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )


active_performance = [
    row for row in performance_rows
    if row["inhibition_weight"] > 0
]

representatives = active_performance[:6]

names = [
    row["configuration"]
    for row in active_performance
]


#graph 1 early deceleration
fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    names,
    [
        row["slowed_before_detection_pct"]
        for row in active_performance
    ]
)

ax.set_xlim(0, 105)
ax.set_xlabel("Valid detections preceded by slowing (%)")
ax.set_title("Deceleration before junction detection")
ax.invert_yaxis()

save_figure(
    fig,
    "01_early_deceleration.png"
)


#graph 2 deceleration lead time
fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    names,
    [
        row["mean_lead_time"] * 1000
        for row in active_performance
    ]
)

ax.axvline(0, linestyle="--")
ax.axvline(96, linestyle=":")

ax.set_xlabel("Mean deceleration lead time (ms)")
ax.set_title("Timing relative to junction detection")
ax.invert_yaxis()

save_figure(
    fig,
    "02_deceleration_lead_time.png"
)


#graph 3 velocity at junction detection
fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    names,
    [
        row["mean_velocity_at_detection"]
        for row in active_performance
    ]
)

ax.axvline(
    baseline_velocity,
    linestyle="--",
    label="Normal locomotion"
)

ax.set_xlabel("Mean wheel velocity (rad/s)")
ax.set_title("Velocity at junction detection")
ax.legend()
ax.invert_yaxis()

save_figure(
    fig,
    "03_velocity_at_detection.png"
)


#graph 4 speed dependent response
fig, ax = plt.subplots(figsize=(11, 6))

for representative in representatives:

    rows = sorted(
        [
            row for row in speed_rows
            if row["configuration"]
            == representative["configuration"]
            and row["source"] == "full"
        ],
        key=lambda row: row["speed"]
    )

    ax.plot(
        [row["speed"] for row in rows],
        [
            row["slowed_before_detection_pct"]
            for row in rows
        ],
        marker="o",
        label=representative["configuration"]
    )

ax.set_xlabel("Recorded approach speed (rad/s)")
ax.set_ylabel("Early deceleration (%)")
ax.set_title("Effect of recorded approach speed")
ax.grid(alpha=0.3)
ax.legend()

save_figure(
    fig,
    "04_speed_dependent_response.png"
)


#graph 5 synthetic scenario comparison
synthetic_names = [
    scenario["name"]
    for scenario in scenarios
    if scenario["source"] == "synthetic"
]

summary_lookup = {
    (
        row["configuration"],
        row["source"],
        row["scenario"]
    ): row
    for row in summary_rows
}

matrix = np.array([
    [
        summary_lookup[
            (
                row["configuration"],
                "synthetic",
                scenario
            )
        ]["mean_event_reduction"]
        for scenario in synthetic_names
    ]
    for row in representatives
])

fig, ax = plt.subplots(figsize=(13, 6))

image = ax.imshow(
    matrix,
    aspect="auto"
)

ax.set_xticks(range(len(synthetic_names)))

ax.set_xticklabels(
    synthetic_names,
    rotation=45,
    ha="right"
)

ax.set_yticks(range(len(representatives)))

ax.set_yticklabels([
    row["configuration"]
    for row in representatives
])

fig.colorbar(
    image,
    ax=ax,
    label="Mean velocity reduction (rad/s)"
)

ax.set_title("Deceleration across synthetic scenarios")

save_figure(
    fig,
    "05_synthetic_scenario_comparison.png"
)


#graph 6 representative traces
primary = representatives[0]

primary_config = next(
    config for config in configurations
    if config["name"] == primary["configuration"]
)

control_config = next(
    config for config in configurations
    if config["name"]
    == f"CONTROL_{primary_config['detector']}"
)

recorded_example = next(
    scenario for scenario in scenarios
    if scenario["source"] == "full"
    and np.isclose(
        scenario["speed"],
        baseline_velocity
    )
)

trace_scenarios = [
    scenarios[0],
    recorded_example
]

for trace_id, scenario in enumerate(
    trace_scenarios,
    start=1
):

    encoded, _ = encode(
        scenario["values"],
        phases[0]
    )

    result = simulate(
        encoded,
        primary_config
    )

    control = simulate(
        encoded,
        control_config
    )

    times = (
        np.arange(len(encoded))
        - scenario["event_start"]
        + 1
    ) * dt

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 11),
        sharex=True
    )

    for i, name in enumerate(
        ["PS0", "PS7", "PS2", "PS5"]
    ):

        axes[0].plot(
            times,
            scenario["values"][:, i],
            label=name
        )

    axes[0].set_ylabel("Normalized input")
    axes[0].legend(ncol=4)

    for i, name in enumerate(
        ["DRIVE", "DECEL", "JUNCTION", "LF", "RF"]
    ):

        hits = np.flatnonzero(
            result["spikes"][:, i]
        )

        axes[1].scatter(
            times[hits],
            np.full(len(hits), i),
            marker="|",
            s=15
        )

    axes[1].set_yticks(range(5))

    axes[1].set_yticklabels([
        "DRIVE",
        "DECEL",
        "JUNCTION",
        "LF",
        "RF"
    ])

    axes[1].set_ylabel("Spikes")

    axes[2].plot(
        times,
        result["potentials"][:, DECEL],
        label="DECEL"
    )

    axes[2].plot(
        times,
        result["potentials"][:, JUNCTION],
        label="JUNCTION"
    )

    axes[2].axhline(
        threshold,
        linestyle=":"
    )

    axes[2].set_ylabel("Membrane potential")
    axes[2].legend()

    axes[3].plot(
        times,
        result["velocities"][:, 0],
        label="With deceleration"
    )

    axes[3].plot(
        times,
        control["velocities"][:, 0],
        linestyle="--",
        label="Without deceleration"
    )

    axes[3].set_ylabel("Wheel velocity (rad/s)")
    axes[3].set_xlabel("Time relative to movement start (s)")
    axes[3].legend()

    first_junction = first_hit(
        result["spikes"][:, JUNCTION] > 0,
        0,
        len(encoded)
    )

    for ax in axes:

        if first_junction >= 0:

            ax.axvline(
                times[first_junction],
                linestyle=":"
            )

        ax.axvspan(
            times[scenario["event_start"]],
            times[scenario["event_end"] - 1],
            alpha=0.08
        )

        ax.grid(alpha=0.2)

    fig.suptitle(
        f"{scenario['name']} | "
        f"{primary_config['name']}"
    )

    save_figure(
        fig,
        f"06_trace_{trace_id}.png"
    )


print("\nCSV files saved to:", root)
print("Graphs saved to:", graph_dir)

plt.show()
