
import csv
import math
from pathlib import Path

import numpy as np

from controller import Supervisor


#experiment mode
pilot_mode = False


#output paths
output_dir = Path(__file__).resolve().parent

prefix = (
    "junction_approach_pilot"
    if pilot_mode
    else "junction_approach"
)


#initialize webots
robot = Supervisor()

timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

robot_node = robot.getSelf()

translation_field = robot_node.getField(
    "translation"
)

rotation_field = robot_node.getField(
    "rotation"
)


#initialize motors
left_motor = robot.getDevice(
    "left wheel motor"
)

right_motor = robot.getDevice(
    "right wheel motor"
)

for motor in [left_motor, right_motor]:

    motor.setPosition(float("inf"))
    motor.setVelocity(0.0)


#initialize proximity sensors
proximity_sensors = [
    robot.getDevice(f"ps{i}")
    for i in range(8)
]

for sensor in proximity_sensors:

    sensor.enable(timestep)


#fixed geometry
initial_x = 0.007
initial_y = 0.0
initial_z = 0.350

initial_rotation = [
    -0.5, 0.5, 0.5, 2.09
]

left_wall_x = -0.045
right_wall_x = 0.062

left_wall_end_z = -0.077
right_wall_end_z = -0.069

front_wall_z = -0.212401

robot_radius = 0.037

front_safety_margin = 0.008
side_safety_margin = 0.002

target_z = (
    front_wall_z
    + robot_radius
    + front_safety_margin
)

maximum_trial_seconds = 60.0

settling_steps = 32
baseline_steps = 32
recovery_steps = 32


#proximity normalization
proximity_min = 67.19
proximity_max = 800.0


#construct trial configurations
if pilot_mode:

    configurations = [
        (3.140, 0.000, 0.0, 0),
        (1.256, 0.000, 0.0, 0),
        (6.280, 0.000, 0.0, 0),
        (3.140, -0.010, 0.0, 0),
        (3.140, 0.010, 0.0, 0),
        (3.140, 0.000, -1.5, 0),
        (3.140, 0.000, 1.5, 0)
    ]

else:

    configurations = []

    for speed in [
        1.256, 2.512, 3.140,
        4.396, 6.280
    ]:

        for repetition in range(3):

            for offset in [
                -0.010, -0.005, 0.0,
                0.005, 0.010
            ]:

                configurations.append(
                    (
                        speed,
                        offset,
                        0.0,
                        repetition
                    )
                )

            for angle in [-1.5, 1.5]:

                configurations.append(
                    (
                        speed,
                        0.0,
                        angle,
                        repetition
                    )
                )


#convert axis angle to quaternion
def axis_angle_to_quaternion(rotation):

    axis = np.asarray(
        rotation[:3],
        dtype=float
    )

    axis /= np.linalg.norm(axis)

    half_angle = rotation[3] / 2.0

    return np.concatenate([
        [math.cos(half_angle)],
        axis * math.sin(half_angle)
    ])


#quaternion multiplication
def multiply_quaternions(a, b):

    aw, ax, ay, az = a
    bw, bx, by, bz = b

    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    ])


#convert quaternion to axis angle
def quaternion_to_axis_angle(q):

    q = q / np.linalg.norm(q)

    angle = 2.0 * math.acos(
        np.clip(q[0], -1.0, 1.0)
    )

    scale = math.sqrt(
        max(0.0, 1.0 - q[0]**2)
    )

    if scale < 1e-12:

        return [0.0, 1.0, 0.0, 0.0]

    return [
        float(q[1] / scale),
        float(q[2] / scale),
        float(q[3] / scale),
        float(angle)
    ]


#apply orientation offset around world y axis
def get_rotation(offset_degrees):

    offset = math.radians(
        offset_degrees
    )

    base = axis_angle_to_quaternion(
        initial_rotation
    )

    yaw = axis_angle_to_quaternion(
        [0.0, 1.0, 0.0, offset]
    )

    return quaternion_to_axis_angle(
        multiply_quaternions(yaw, base)
    )


#set equal wheel commands
def set_velocity(velocity):

    left_motor.setVelocity(velocity)
    right_motor.setVelocity(velocity)


#advance simulation
def step():

    if robot.step(timestep) == -1:

        raise SystemExit(
            "Webots simulation terminated"
        )


#estimate geometric clearances
def get_clearances(position):

    x, y, z = position

    front = (
        z - front_wall_z - robot_radius
    )

    left = (
        x - left_wall_x - robot_radius
    )

    right = (
        right_wall_x - x - robot_radius
    )

    left_relevant = (
        z + robot_radius
        >= left_wall_end_z
    )

    right_relevant = (
        z + robot_radius
        >= right_wall_end_z
    )

    fully_inside_junction = (
        not left_relevant
        and not right_relevant
    )

    return (
        front,
        left,
        right,
        left_relevant,
        right_relevant,
        fully_inside_junction
    )


#normalize proximity reading
def normalize(value):

    return float(
        np.clip(
            (value - proximity_min)
            / (proximity_max - proximity_min),
            0.0,
            1.0
        )
    )


#reset robot pose between diagnostic trials
def reset_robot(offset, angle):

    set_velocity(0.0)

    translation_field.setSFVec3f([
        initial_x + offset,
        initial_y,
        initial_z
    ])

    rotation_field.setSFRotation(
        get_rotation(angle)
    )

    robot_node.resetPhysics()

    for _ in range(settling_steps):

        step()


#record one simulation sample
def record_sample(
    trial_id,
    index,
    stage,
    speed,
    offset,
    angle,
    repetition,
    command
):

    position = robot_node.getPosition()

    velocity = robot_node.getVelocity()

    orientation = (
        robot_node.getOrientation()
    )

    raw = [
        sensor.getValue()
        for sensor in proximity_sensors
    ]

    normalized = [
        normalize(value)
        for value in raw
    ]

    (
        front_clearance,
        left_clearance,
        right_clearance,
        left_relevant,
        right_relevant,
        fully_inside
    ) = get_clearances(position)

    row = {
        "trial_id": trial_id,
        "sample_index": index,
        "time": index * dt,
        "stage": stage,

        "repetition": repetition,
        "target_wheel_velocity": speed,
        "lateral_offset": offset,
        "orientation_offset": angle,

        "robot_x": position[0],
        "robot_y": position[1],
        "robot_z": position[2],

        "linear_velocity_x": velocity[0],
        "linear_velocity_y": velocity[1],
        "linear_velocity_z": velocity[2],

        "angular_velocity_x": velocity[3],
        "angular_velocity_y": velocity[4],
        "angular_velocity_z": velocity[5],

        "left_command": command,
        "right_command": command,

        "front_mean_raw":
            (raw[0] + raw[7]) / 2.0,

        "side_mean_raw":
            (raw[2] + raw[5]) / 2.0,

        "front_clearance":
            front_clearance,

        "left_clearance":
            left_clearance,

        "right_clearance":
            right_clearance,

        "left_wall_relevant":
            int(left_relevant),

        "right_wall_relevant":
            int(right_relevant),

        "fully_inside_junction":
            int(fully_inside)
    }

    for i in range(8):

        row[f"ps{i}_raw"] = raw[i]

        row[f"ps{i}_normalized"] = (
            normalized[i]
        )

    for i in range(9):

        row[f"orientation_{i}"] = (
            orientation[i]
        )

    return row


#determine whether diagnostic motion should stop
def get_stop_reason(row):

    if row["robot_z"] <= target_z:

        return "target_reached"

    if (
        row["left_wall_relevant"]
        and row["left_clearance"]
        <= side_safety_margin
    ):

        return "left_safety_stop"

    if (
        row["right_wall_relevant"]
        and row["right_clearance"]
        <= side_safety_margin
    ):

        return "right_safety_stop"

    if abs(row["robot_y"]) > 0.025:

        return "vertical_safety_stop"

    return None


#csv writing utility
def write_csv(filename, rows):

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


#run diagnostic trials
all_samples = []
summaries = []

print("=" * 100)
print("JUNCTION APPROACH DIAGNOSTIC")
print("=" * 100)

print("Pilot mode:", pilot_mode)
print("Timestep:", timestep)
print("Target z:", target_z)
print("Planned trials:", len(configurations))

assert timestep == 32

for trial_id, configuration in enumerate(
    configurations,
    start=1
):

    speed, offset, angle, repetition = (
        configuration
    )

    print(
        f"\nTrial {trial_id}/"
        f"{len(configurations)} | "
        f"speed={speed:.3f} | "
        f"offset={offset:.3f} | "
        f"angle={angle:.1f}",
        flush=True
    )

    reset_robot(offset, angle)

    samples = []
    index = 0

    #record stationary baseline
    for _ in range(baseline_steps):

        step()

        samples.append(
            record_sample(
                trial_id,
                index,
                "baseline",
                speed,
                offset,
                angle,
                repetition,
                0.0
            )
        )

        index += 1

    #move towards the junction
    stop_reason = get_stop_reason(
        samples[-1]
    )

    if stop_reason is not None:

        stop_reason = (
            "initial_" + stop_reason
        )

    movement_steps = 0

    if stop_reason is None:

        set_velocity(speed)

        maximum_steps = int(
            maximum_trial_seconds / dt
        )

        for _ in range(maximum_steps):

            step()

            row = record_sample(
                trial_id,
                index,
                "movement",
                speed,
                offset,
                angle,
                repetition,
                speed
            )

            samples.append(row)

            index += 1
            movement_steps += 1

            stop_reason = get_stop_reason(
                row
            )

            if stop_reason is not None:

                break

    if stop_reason is None:

        stop_reason = "timeout"

    #stop and record residual motion
    set_velocity(0.0)

    stop_sample = samples[-1]

    for _ in range(recovery_steps):

        step()

        samples.append(
            record_sample(
                trial_id,
                index,
                "recovery",
                speed,
                offset,
                angle,
                repetition,
                0.0
            )
        )

        index += 1

    #summarize geometric and sensory results
    movement = [
        row for row in samples
        if row["stage"] == "movement"
    ]

    junction_samples = [
        row for row in movement
        if row["fully_inside_junction"]
    ]

    first_inside = (
        junction_samples[0]
        if junction_samples
        else None
    )

    relevant_side_clearances = []

    for row in samples:

        if row["left_wall_relevant"]:

            relevant_side_clearances.append(
                row["left_clearance"]
            )

        if row["right_wall_relevant"]:

            relevant_side_clearances.append(
                row["right_clearance"]
            )

    summary = {
        "trial_id": trial_id,
        "repetition": repetition,

        "target_wheel_velocity": speed,
        "lateral_offset": offset,
        "orientation_offset": angle,

        "stop_reason": stop_reason,

        "sample_count": len(samples),

        "movement_steps": movement_steps,

        "movement_seconds":
            movement_steps * dt,

        "initial_x":
            samples[0]["robot_x"],

        "initial_z":
            samples[0]["robot_z"],

        "stop_x":
            stop_sample["robot_x"],

        "stop_z":
            stop_sample["robot_z"],

        "final_x":
            samples[-1]["robot_x"],

        "final_z":
            samples[-1]["robot_z"],

        "maximum_lateral_deviation":
            max(
                abs(
                    row["robot_x"] - initial_x
                )
                for row in samples
            ),

        "minimum_front_clearance":
            min(
                row["front_clearance"]
                for row in samples
            ),

        "minimum_relevant_side_clearance":
            min(relevant_side_clearances)
            if relevant_side_clearances
            else float("nan"),

        "stop_front_clearance":
            stop_sample["front_clearance"],

        "residual_forward_displacement":
            stop_sample["robot_z"]
            - min(
                row["robot_z"]
                for row in samples
                if row["stage"] == "recovery"
            ),

        "first_fully_inside_time":
            first_inside["time"]
            if first_inside
            else float("nan"),

        "first_fully_inside_z":
            first_inside["robot_z"]
            if first_inside
            else float("nan"),

        "fully_inside_movement_seconds":
            len(junction_samples) * dt,

        "maximum_front_mean_raw":
            max(
                row["front_mean_raw"]
                for row in samples
            ),

        "minimum_side_mean_raw":
            min(
                row["side_mean_raw"]
                for row in samples
            ),

        "maximum_vertical_displacement":
            max(
                abs(row["robot_y"])
                for row in samples
            )
    }

    summaries.append(summary)
    all_samples.extend(samples)

    print("  Stop reason:", stop_reason)

    print(
        "  Movement time:",
        f"{summary['movement_seconds']:.3f}s"
    )

    print(
        "  Stop position:",
        f"{summary['stop_z']:.6f}m"
    )

    print(
        "  Minimum front clearance:",
        f"{summary['minimum_front_clearance']:.6f}m"
    )

    print(
        "  Minimum side clearance:",
        f"{summary['minimum_relevant_side_clearance']:.6f}m"
    )

    print(
        "  Time fully inside junction:",
        f"{summary['fully_inside_movement_seconds']:.3f}s"
    )

    print(
        "  Maximum frontal reading:",
        f"{summary['maximum_front_mean_raw']:.3f}"
    )

    #save after each trial
    write_csv(
        f"{prefix}_samples.csv",
        all_samples
    )

    write_csv(
        f"{prefix}_summary.csv",
        summaries
    )

    #abort if estimated footprint overlaps a wall
    if (
        summary["minimum_front_clearance"] < 0
        or summary[
            "minimum_relevant_side_clearance"
        ] < 0
    ):

        print(
            "WARNING: estimated wall overlap"
        )

        print(
            "Stopping experiment for inspection"
        )

        break


#final validation
set_velocity(0.0)

print("\n" + "=" * 100)
print("DIAGNOSTIC SUMMARY")
print("=" * 100)

print(
    "Completed trials:",
    len(summaries)
)

print(
    "Recorded samples:",
    len(all_samples)
)

print(
    "Target reached:",
    sum(
        row["stop_reason"] == "target_reached"
        for row in summaries
    )
)

print(
    "Other stops:",
    sum(
        row["stop_reason"] != "target_reached"
        for row in summaries
    )
)

print(
    "Minimum front clearance:",
    min(
        row["minimum_front_clearance"]
        for row in summaries
    )
)

print(
    "Maximum residual forward displacement:",
    max(
        row["residual_forward_displacement"]
        for row in summaries
    )
)

assert len(all_samples) == sum(
    row["sample_count"]
    for row in summaries
)

assert all(
    0.0 <= row[f"ps{i}_normalized"] <= 1.0
    for row in all_samples
    for i in range(8)
)

assert all(
    abs(row["left_command"]) <= 6.28
    and abs(row["right_command"]) <= 6.28
    for row in all_samples
)

print("Numerical validation passed")

print(
    "All planned trials completed:",
    len(summaries) == len(configurations)
)

print("CSV files saved to:", output_dir)

robot.simulationSetMode(
    Supervisor.SIMULATION_MODE_PAUSE
)
