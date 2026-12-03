
import csv
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

from controller import Supervisor


#experiment mode
pilot_mode = False


#output paths
output_dir = Path(__file__).resolve().parent

prefix = (
    "junction_deceleration_pilot"
    if pilot_mode
    else "junction_deceleration"
)


sys.path.insert(0, str(output_dir.parent.parent / "neurobotics"))
from LIF_neuron import LIFNeuron
from SlidingWindowDecoder import SlidingWindowDecoder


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
conditions = [("CONTROL_B2", 0.0, 0.0, 2.25),
              ("DECEL_B2", 3.0, 1.25, 2.25),
              ("CONTROL_B3", 0.0, 0.0, 2.5),
              ("DECEL_B3", 3.0, 1.25, 2.5)]
poses = [(0.0, 0.0)] if pilot_mode else [
    (x, 0.0) for x in [-0.010, -0.005, 0.0, 0.005, 0.010]
] + [(0.0, -1.5), (0.0, 1.5)]
phases = [(0., 0., 0., 0.), (0., .5, 0., .5),
          (0., .25, .5, .75), (.75, .5, .25, 0.)]
configurations = list(product(poses, range(1 if pilot_mode else 3),
                              range(1 if pilot_mode else 4), conditions))


#neural controller receives only normalized sensory readings
class ApproachSNN:
    def __init__(self, condition, phase):
        self.name, self.sw, self.iw, self.jw = condition
        self.acc = np.array(phase, dtype=float)
        self.previous_sensory = np.zeros(4, dtype=int)
        self.previous = np.zeros(5, dtype=int)
        self.neurons = [LIFNeuron(tau=0.1, resistance=1.0,
                                  threshold=1.0, reset_potential=0.0)
                        for _ in range(5)]
        self.decoders = [SlidingWindowDecoder(window_steps=10, dt=dt,
                         reference_frequency=31.25, max_velocity=6.28)
                         for _ in range(2)]

    def update(self, values):
        self.acc += np.asarray(values) * 25.0 * dt
        encoded = (self.acc >= 1.0 - 1e-12).astype(int)
        self.acc = np.maximum(self.acc - encoded, 0.0)
        front = self.previous_sensory[:2].sum()
        side = self.previous_sensory[2:].sum()
        motor = 2.0 * self.previous[0] - self.iw * self.previous[1]
        currents = [3.25, self.sw * front, self.jw * front - 4.0 * side,
                    motor, motor]
        results = [n.step(float(c), dt) for n, c in zip(self.neurons, currents)]
        spikes = np.array([r[0] for r in results], dtype=int)
        potentials = [float(r[1]) for r in results]
        commands = [float(d.step(int(v))[0]) for d, v in zip(self.decoders, spikes[3:])]
        assert all(0 <= v <= 6.28 + 1e-9 for v in commands)
        assert abs(commands[0] - commands[1]) < 1e-9
        self.previous = spikes.copy()
        self.previous_sensory = encoded.copy()
        trace = {}
        for name, spike, potential, current in zip(
                ["drive", "decel", "junction", "lf", "rf"], spikes, potentials, currents):
            trace[name + "_spike"] = int(spike)
            trace[name + "_potential"] = potential
            trace[name + "_current"] = float(current)
        for i, value in zip([0, 7, 2, 5], encoded):
            trace[f"ps{i}_spike"] = int(value)
        return commands, trace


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
            fieldnames=list(dict.fromkeys(key for row in rows for key in row))
        )

        writer.writeheader()
        writer.writerows(rows)


#run diagnostic trials
all_samples = []
summaries = []

print("=" * 100)
print("JUNCTION DECELERATION DIAGNOSTIC")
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

    (offset, angle), repetition, phase_id, condition = configuration
    speed = 3.14
    network = ApproachSNN(condition, phases[phase_id])
    print(f"\nTrial {trial_id}/{len(configurations)} | {condition[0]} | "
          f"offset={offset:.3f} | angle={angle:.1f} | phase={phase_id} | rep={repetition}", flush=True)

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

        maximum_steps = int(maximum_trial_seconds / dt)
        for _ in range(maximum_steps):
            #sample current state before applying the next command
            row = record_sample(trial_id, index, "movement", speed,
                                offset, angle, repetition, 0.0)
            stop_reason = get_stop_reason(row)
            if stop_reason is not None:
                row["stage"] = "boundary"
                samples.append(row)
                index += 1
                break
            values = [row[f"ps{i}_normalized"] for i in [0, 7, 2, 5]]
            commands, trace = network.update(values)
            row.update(trace)
            row["left_command"], row["right_command"] = commands
            samples.append(row)
            left_motor.setVelocity(commands[0])
            right_motor.setVelocity(commands[1])
            step()
            index += 1
            movement_steps += 1
        if stop_reason is None:
            row = record_sample(trial_id, index, "boundary", speed,
                                offset, angle, repetition, 0.0)
            samples.append(row)
            index += 1
            stop_reason = get_stop_reason(row)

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

    #attach condition metadata and mark inactive neural samples
    neural_keys = [f"{name}_{field}" for name in ["drive", "decel", "junction", "lf", "rf"]
                   for field in ["spike", "potential", "current"]]
    neural_keys += [f"ps{i}_spike" for i in [0, 7, 2, 5]]
    for row in samples:
        row.update(condition=condition[0], phase_id=phase_id,
                   decel_weight=condition[1], inhibition_weight=condition[2],
                   junction_weight=condition[3])
        for key in neural_keys:
            row.setdefault(key, float("nan"))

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
            max(0.0, stop_sample["robot_z"]
            - min(
                row["robot_z"]
                for row in samples
                if row["stage"] == "recovery"
            )),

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

    #measure first neural events and clearance at detection
    first_detection = next((r for r in movement if r["junction_spike"] == 1), None)
    first_decel = next((r for r in movement if r["decel_spike"] == 1), None)
    #exclude initial decoder ramp from slowing measurement
    first_slow = next((r for r in movement[10:] if r["left_command"] <= 3.14 - 0.314 + 1e-9), None)
    nan = float("nan")
    def event_time(row):
        return (row["sample_index"] - baseline_steps) * dt if row else nan
    summary.update(
        condition=condition[0], phase_id=phase_id,
        detected=int(first_detection is not None),
        detection_time=event_time(first_detection),
        detection_z=first_detection["robot_z"] if first_detection else nan,
        detection_front_clearance=first_detection["front_clearance"] if first_detection else nan,
        detection_fully_inside=first_detection["fully_inside_junction"] if first_detection else nan,
        detection_wheel_command=first_detection["left_command"] if first_detection else nan,
        detection_forward_speed=-first_detection["linear_velocity_z"] if first_detection else nan,
        detection_to_stop_seconds=(stop_sample["sample_index"] - first_detection["sample_index"]) * dt if first_detection else nan,
        detection_to_stop_distance=first_detection["robot_z"] - stop_sample["robot_z"] if first_detection else nan,
        first_decel_time=event_time(first_decel), first_slow_time=event_time(first_slow),
        deceleration_lead_seconds=event_time(first_detection)-event_time(first_slow),
        minimum_command_after_startup=min((r["left_command"] for r in movement[10:]), default=nan),
        mean_movement_command=float(np.mean([r["left_command"] for r in movement])) if movement else nan,
        junction_spikes=sum(r["junction_spike"] for r in movement),
        decel_spikes=sum(r["decel_spike"] for r in movement))
    print(f"  Detected: {summary['detected']} | Fully inside: {summary['detection_fully_inside']}")
    print(f"  Detection clearance: {summary['detection_front_clearance']*1000:.3f}mm")
    print(f"  Detection command: {summary['detection_wheel_command']:.3f}rad/s")
    print(f"  Detection to stop: {summary['detection_to_stop_seconds']:.3f}s")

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

print("\nCONDITION SUMMARY")
for condition in conditions:
    rows = [r for r in summaries if r["condition"] == condition[0]]
    if not rows:
        continue
    print(condition[0], "trials:", len(rows), "detections:", sum(r["detected"] for r in rows))
    for key in ["movement_seconds", "detection_front_clearance", "detection_wheel_command",
                "detection_to_stop_seconds", "detection_fully_inside"]:
        values = [r[key] for r in rows if np.isfinite(r[key])]
        print(f"  {key}: {np.mean(values):.6f}" if values else f"  {key}: unavailable")

robot.simulationSetMode(
    Supervisor.SIMULATION_MODE_PAUSE
)
