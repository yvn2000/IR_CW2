
import csv
import math
from pathlib import Path
from itertools import product

import numpy as np
from controller import Supervisor


#paths
script_path = Path(__file__).resolve()
output_dir = script_path.parent

robot = Supervisor()

timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0


#devices
ground_sensors = [
    robot.getDevice(f"gs{i}")
    for i in range(3)
]

proximity_sensors = [
    robot.getDevice(f"ps{i}")
    for i in range(8)
]

for sensor in ground_sensors + proximity_sensors:

    sensor.enable(timestep)

left_motor = robot.getDevice(
    "left wheel motor"
)

right_motor = robot.getDevice(
    "right wheel motor"
)

motors = [
    left_motor,
    right_motor
]

for motor in motors:

    motor.setPosition(float("inf"))
    motor.setVelocity(0.0)


#supervisor nodes
robot_node = robot.getSelf()
marker_node = robot.getFromDef("Mark")

if marker_node is None:

    raise RuntimeError(
        "Marker DEF Mark not found"
    )

translation_field = robot_node.getField(
    "translation"
)

rotation_field = robot_node.getField(
    "rotation"
)

marker_translation_field = marker_node.getField(
    "translation"
)


#experimental parameters
start_translation = [
    0.007, 0.0, 0.35
]

start_rotation = [
    -0.5, 0.5, 0.5, 2.09
]

visible_marker = [
    0.01, -0.0249, 0.193
]

hidden_marker = [
    0.01, -0.1, 0.193
]

wheel_velocities = [
    1.256,
    2.512,
    3.14,
    4.396,
    6.28
]

lateral_offsets = [
    -0.010,
    -0.005,
    0.0,
    0.005,
    0.010
]

orientation_offsets = [
    -1.5,
    0.0,
    1.5
]

marker_conditions = [
    False,
    True
]

repetitions = 3

wheel_radius = 0.0205

settling_steps = 32
baseline_steps = 32
recovery_steps = 32

target_z = 0.10

maximum_lateral_displacement = 0.025

white_reference = 846.0
black_reference = 300.0


#simulation stepping
def step():

    if robot.step(timestep) == -1:

        raise SystemExit


def set_velocity(velocity):

    for motor in motors:

        motor.setVelocity(velocity)


#convert axis angle to rotation matrix
def axis_angle_to_matrix(rotation):

    axis = np.asarray(
        rotation[:3],
        dtype=float
    )

    axis /= np.linalg.norm(axis)

    angle = rotation[3]

    x, y, z = axis

    c = math.cos(angle)
    s = math.sin(angle)
    k = 1 - c

    return np.array([
        [
            c + x*x*k,
            x*y*k - z*s,
            x*z*k + y*s
        ],
        [
            y*x*k + z*s,
            c + y*y*k,
            y*z*k - x*s
        ],
        [
            z*x*k - y*s,
            z*y*k + x*s,
            c + z*z*k
        ]
    ])


#convert rotation matrix to axis angle
def matrix_to_axis_angle(matrix):

    cosine = np.clip(
        (np.trace(matrix) - 1) / 2,
        -1.0,
        1.0
    )

    angle = math.acos(cosine)

    if abs(angle) < 1e-9:

        return [0.0, 1.0, 0.0, 0.0]

    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1]
    ])

    axis /= np.linalg.norm(axis)

    return [
        float(axis[0]),
        float(axis[1]),
        float(axis[2]),
        angle
    ]


#rotate around the world vertical axis
def get_trial_rotation(offset_degrees):

    angle = math.radians(
        offset_degrees
    )

    yaw_matrix = np.array([
        [
            math.cos(angle),
            0.0,
            math.sin(angle)
        ],
        [
            0.0,
            1.0,
            0.0
        ],
        [
            -math.sin(angle),
            0.0,
            math.cos(angle)
        ]
    ])

    base_matrix = axis_angle_to_matrix(
        start_rotation
    )

    trial_matrix = (
        yaw_matrix @ base_matrix
    )

    return matrix_to_axis_angle(
        trial_matrix
    )


#normalize ground readings
def normalize_ground(raw_values):

    return np.clip(
        (
            white_reference
            - np.asarray(raw_values)
        )
        / (
            white_reference
            - black_reference
        ),
        0.0,
        1.0
    )


#reset experimental conditions
def reset_trial(
    lateral_offset,
    orientation_offset,
    marker_present
):

    set_velocity(0.0)

    marker_translation_field.setSFVec3f(
        visible_marker
        if marker_present
        else hidden_marker
    )

    position = start_translation.copy()

    position[0] += lateral_offset

    translation_field.setSFVec3f(
        position
    )

    rotation_field.setSFRotation(
        get_trial_rotation(
            orientation_offset
        )
    )

    marker_node.resetPhysics()
    robot_node.resetPhysics()

    for _ in range(settling_steps):

        step()


#record one simulation sample
def record_sample(
    trial_id,
    sample_index,
    stage,
    velocity,
    lateral_offset,
    orientation_offset,
    marker_present,
    repetition
):

    position = robot_node.getPosition()

    orientation = (
        robot_node.getOrientation()
    )

    physical_velocity = (
        robot_node.getVelocity()
    )

    ground_raw = [
        sensor.getValue()
        for sensor in ground_sensors
    ]

    ground_normalized = normalize_ground(
        ground_raw
    )

    proximity_raw = [
        sensor.getValue()
        for sensor in proximity_sensors
    ]

    row = {
        "trial_id": trial_id,
        "sample_index": sample_index,
        "time": sample_index * dt,
        "stage": stage,

        "marker_present": int(
            marker_present
        ),

        "repetition": repetition,

        "target_wheel_velocity":
            velocity,

        "lateral_offset":
            lateral_offset,

        "orientation_offset":
            orientation_offset,

        "robot_x": position[0],
        "robot_y": position[1],
        "robot_z": position[2],

        "linear_velocity_x":
            physical_velocity[0],

        "linear_velocity_y":
            physical_velocity[1],

        "linear_velocity_z":
            physical_velocity[2],

        "angular_velocity_x":
            physical_velocity[3],

        "angular_velocity_y":
            physical_velocity[4],

        "angular_velocity_z":
            physical_velocity[5],

        "left_command":
            left_motor.getVelocity(),

        "right_command":
            right_motor.getVelocity(),

        "ground_mean_raw":
            np.mean(ground_raw),

        "ground_mean_normalized":
            np.mean(ground_normalized)
    }

    for i in range(3):

        row[f"gs{i}_raw"] = (
            ground_raw[i]
        )

        row[f"gs{i}_normalized"] = (
            ground_normalized[i]
        )

    for i in range(8):

        row[f"ps{i}_raw"] = (
            proximity_raw[i]
        )

    for i in range(9):

        row[f"orientation_{i}"] = (
            orientation[i]
        )

    return row


#generate trial configurations
approaches = []

for offset in lateral_offsets:

    approaches.append(
        (offset, 0.0)
    )

for angle in orientation_offsets:

    if angle != 0:

        approaches.append(
            (0.0, angle)
        )

trial_configurations = list(
    product(
        wheel_velocities,
        approaches,
        marker_conditions,
        range(repetitions)
    )
)


#run one trial
def run_trial(
    trial_id,
    velocity,
    approach,
    marker_present,
    repetition
):

    lateral_offset, orientation_offset = (
        approach
    )

    reset_trial(
        lateral_offset,
        orientation_offset,
        marker_present
    )

    rows = []

    sample_index = 0

    def capture(stage):

        nonlocal sample_index

        rows.append(
            record_sample(
                trial_id,
                sample_index,
                stage,
                velocity,
                lateral_offset,
                orientation_offset,
                marker_present,
                repetition
            )
        )

        sample_index += 1

    #stationary baseline
    for _ in range(baseline_steps):

        step()
        capture("baseline")

    initial_position = (
        robot_node.getPosition()
    )

    initial_z = initial_position[2]

    expected_speed = (
        wheel_radius * velocity
    )

    expected_duration = (
        abs(initial_z - target_z)
        / expected_speed
    )

    maximum_movement_steps = math.ceil(
        (
            2 * expected_duration
            + 2.0
        ) / dt
    )

    set_velocity(velocity)

    status = "timeout"

    #physical marker crossing
    for movement_step in range(
        maximum_movement_steps
    ):

        step()
        capture("movement")

        position = robot_node.getPosition()

        if position[2] <= target_z:

            status = "completed"
            break

        if (
            abs(
                position[0]
                - start_translation[0]
            )
            > maximum_lateral_displacement
        ):

            status = "lateral_limit"
            break

        if (
            movement_step >= 31
            and position[2] > initial_z + 0.01
        ):

            status = "wrong_direction"
            break

        if movement_step >= 63:

            previous_z = rows[-33][
                "robot_z"
            ]

            progress = (
                previous_z
                - position[2]
            )

            if progress < 0.002:

                status = "insufficient_progress"
                break

    set_velocity(0.0)

    #stationary recovery
    for _ in range(recovery_steps):

        step()
        capture("recovery")

    movement_rows = [
        row for row in rows
        if row["stage"] == "movement"
    ]

    movement_ground = np.array([
        [
            row[f"gs{i}_normalized"]
            for i in range(3)
        ]
        for row in movement_rows
    ])

    #diagnostic coverage measurements
    any_black = np.any(
        movement_ground >= 0.5,
        axis=1
    )

    two_black = (
        np.sum(
            movement_ground >= 0.5,
            axis=1
        ) >= 2
    )

    all_black = np.all(
        movement_ground >= 0.5,
        axis=1
    )

    mean_ground = np.mean(
        movement_ground,
        axis=1
    )

    baseline_rows = [
        row for row in rows
        if row["stage"] == "baseline"
    ]

    summary = {
        "trial_id": trial_id,
        "status": status,

        "marker_present":
            int(marker_present),

        "repetition": repetition,

        "wheel_velocity": velocity,

        "lateral_offset":
            lateral_offset,

        "orientation_offset":
            orientation_offset,

        "total_samples":
            len(rows),

        "movement_samples":
            len(movement_rows),

        "movement_duration":
            len(movement_rows) * dt,

        "initial_x":
            initial_position[0],

        "initial_z":
            initial_position[2],

        "final_x":
            movement_rows[-1]["robot_x"],

        "final_z":
            movement_rows[-1]["robot_z"],

        "maximum_lateral_displacement":
            max(
                abs(
                    row["robot_x"]
                    - start_translation[0]
                )
                for row in movement_rows
            ),

        "any_black_duration":
            np.sum(any_black) * dt,

        "two_black_duration":
            np.sum(two_black) * dt,

        "all_black_duration":
            np.sum(all_black) * dt,

        "peak_mean_ground":
            np.max(mean_ground),

        "mean_baseline_ground":
            np.mean([
                row["ground_mean_normalized"]
                for row in baseline_rows
            ]),

        "maximum_baseline_ground":
            max(
                row["ground_mean_normalized"]
                for row in baseline_rows
            ),

        "minimum_ground_raw":
            min(
                row[f"gs{i}_raw"]
                for row in rows
                for i in range(3)
            ),

        "maximum_ground_raw":
            max(
                row[f"gs{i}_raw"]
                for row in rows
                for i in range(3)
            ),

        "maximum_proximity_raw":
            max(
                row[f"ps{i}_raw"]
                for row in movement_rows
                for i in range(8)
            )
    }

    for i in range(3):

        summary[
            f"gs{i}_black_duration"
        ] = (
            np.sum(
                movement_ground[:, i] >= 0.5
            ) * dt
        )

        summary[
            f"gs{i}_baseline_mean_raw"
        ] = np.mean([
            row[f"gs{i}_raw"]
            for row in baseline_rows
        ])

        summary[
            f"gs{i}_baseline_std_raw"
        ] = np.std([
            row[f"gs{i}_raw"]
            for row in baseline_rows
        ])

    return rows, summary


#pilot mode
pilot_mode = False

if pilot_mode:

    trial_configurations = [
        (3.14, (0.0, 0.0), False, 0),
        (3.14, (0.0, 0.0), True, 0),
        (3.14, (-0.010, 0.0), True, 0),
        (3.14, (0.010, 0.0), True, 0),
        (3.14, (0.0, -1.5), True, 0),
        (3.14, (0.0, 1.5), True, 0),
        (6.28, (0.0, 0.0), True, 0),
        (1.256, (0.0, 0.0), True, 0)
    ]


#execute and save trials
prefix = (
    "marker_crossing_pilot"
    if pilot_mode
    else "marker_crossing"
)

samples_path = (
    output_dir
    / f"{prefix}_samples.csv"
)

summary_path = (
    output_dir
    / f"{prefix}_summary.csv"
)

summaries = []

print("=" * 100)
print("REALISTIC MARKER CROSSING")
print("=" * 100)

print("Timestep:", timestep)
print("Pilot mode:", pilot_mode)
print("Planned trials:", len(trial_configurations))

with open(
    samples_path, "w", newline=""
) as sample_file, open(
    summary_path, "w", newline=""
) as summary_file:

    sample_writer = None
    summary_writer = None

    for trial_id, configuration in enumerate(
        trial_configurations,
        start=1
    ):

        velocity, approach, marker_present, repetition = (
            configuration
        )

        rows, summary = run_trial(
            trial_id,
            velocity,
            approach,
            marker_present,
            repetition
        )

        if sample_writer is None:

            sample_writer = csv.DictWriter(
                sample_file,
                fieldnames=list(rows[0].keys())
            )

            sample_writer.writeheader()

        if summary_writer is None:

            summary_writer = csv.DictWriter(
                summary_file,
                fieldnames=list(summary.keys())
            )

            summary_writer.writeheader()

        sample_writer.writerows(rows)
        summary_writer.writerow(summary)

        sample_file.flush()
        summary_file.flush()

        summaries.append(summary)

        print(
            f"Trial {trial_id:03d}/"
            f"{len(trial_configurations):03d} | "
            f"Marker={int(marker_present)} | "
            f"Velocity={velocity:.3f} | "
            f"Offset={approach[0]*1000:+.0f}mm | "
            f"Angle={approach[1]:+.1f}deg | "
            f"Status={summary['status']} | "
            f"Any={summary['any_black_duration']:.3f}s | "
            f"Two={summary['two_black_duration']:.3f}s | "
            f"All={summary['all_black_duration']:.3f}s | "
            f"Peak={summary['peak_mean_ground']:.3f} | "
            f"FinalZ={summary['final_z']:.4f}"
        )


#final validation report
print("\n" + "=" * 100)
print("VALIDATION")
print("=" * 100)

completed = [
    row for row in summaries
    if row["status"] == "completed"
]

failed = [
    row for row in summaries
    if row["status"] != "completed"
]

present = [
    row for row in completed
    if row["marker_present"] == 1
]

absent = [
    row for row in completed
    if row["marker_present"] == 0
]

print("Total trials:", len(summaries))
print("Completed trials:", len(completed))
print("Incomplete trials:", len(failed))

print(
    "Completed marker-present trials:",
    len(present)
)

print(
    "Completed marker-absent trials:",
    len(absent)
)

print(
    "Total recorded samples:",
    sum(
        row["total_samples"]
        for row in summaries
    )
)

if present:

    print(
        "Minimum any-black duration:",
        min(
            row["any_black_duration"]
            for row in present
        )
    )

    print(
        "Minimum two-black duration:",
        min(
            row["two_black_duration"]
            for row in present
        )
    )

    print(
        "Minimum all-black duration:",
        min(
            row["all_black_duration"]
            for row in present
        )
    )

if absent:

    print(
        "Maximum absent-marker peak:",
        max(
            row["peak_mean_ground"]
            for row in absent
        )
    )

    print(
        "Absent-marker black coverage duration:",
        sum(
            row["any_black_duration"]
            for row in absent
        )
    )

print(
    "Minimum raw ground reading:",
    min(
        row["minimum_ground_raw"]
        for row in summaries
    )
)

print(
    "Maximum raw ground reading:",
    max(
        row["maximum_ground_raw"]
        for row in summaries
    )
)

print(
    "Maximum proximity reading:",
    max(
        row["maximum_proximity_raw"]
        for row in summaries
    )
)

print("Samples saved:", samples_path)
print("Summary saved:", summary_path)


#restore original experimental pose
reset_trial(
    0.0,
    0.0,
    False
)

set_velocity(0.0)

print("Experiment finished")

robot.simulationSetMode(
    Supervisor.SIMULATION_MODE_PAUSE
)
