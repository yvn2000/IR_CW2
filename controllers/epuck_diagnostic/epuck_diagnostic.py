
from controller import Robot, Supervisor
import math
import time


#create robot instance
#robot = Robot()

#create supervisor instance
robot = Supervisor()

#get simulation timestep
timestep = int(robot.getBasicTimeStep())


#experiment configuration / starting point location and rotation for epuch and black marker
#robot_translation = [0.007, 0, 0.35]       #expA - regular start
#robot_translation = [-0.003, 0, 0.35]       #expB - closer to left wall
#robot_translation = [0.017, 0, 0.35]      #expC - closer to right wall
#robot_translation = [0.007, 0, -0.07]        #expD - before T junction
#robot_translation = [0.007, 0, -0.16]       #expE - closer to top wall

'''
Experiments Results
Sensor	A: Start	B: Left	    C: Right	D: Entrance	    E: Junction
ps0	    67	        67	        67	        67	            239
ps1	    113	        66	        191	        67	            111
ps2	    229	        143	        477	        237	            65
ps3	    98	        99	        98	        67	            67
ps4	    99	        100	        98	        66	            66
ps5	    283	        766	        163	        312	            67
ps6	    133	        242	        88	        69	            113
ps7	    67	        67	        67	        67	            240
'''

'''
Movement Experiment Results
Property	M1 - Forward	M2 - Backward
Left motor	2 rad/s	-2 rad/s
Right motor	2 rad/s	-2 rad/s
Linear velocity (robot-relative)	+0.04 m/s	-0.04 m/s
Z displacement	-7.923 cm	+7.952 cm
Lateral displacement magnitude	0.59 mm	0.84 mm
Successfully stopped	Yes	Yes
'''


marker_visible = False
marker_rotation = [0, 0, 1, 0]

if marker_visible:
    marker_translation = [0.01, -0.0249, 0.193]
else:
    marker_translation = [0.01, -0.1, 0.193]


#experiment m6 - curved right movement
robot_translation = [0.007, 0, 0.25]
robot_rotation = [-0.5, 0.5, 0.5, 2.09]


#timing experiment configuration
test_left_velocity = 0.0
test_right_velocity = 0.0

test_duration = 0.5
settling_duration = 1.0


#get robot and marker nodes
robot_node = robot.getSelf()
marker_node = robot.getFromDef("Mark")

#set marker pose
marker_node.getField("translation").setSFVec3f(marker_translation)
marker_node.getField("rotation").setSFRotation(marker_rotation)
marker_node.resetPhysics()

#set robot pose
robot_node.getField("translation").setSFVec3f(robot_translation)
robot_node.getField("rotation").setSFRotation(robot_rotation)
robot_node.resetPhysics()


#proximity sensor normalisation parameters
proximity_min = 67.19
proximity_max = 1000.0


#normalise proximity sensor reading
def normalise_proximity(value):
    normalised = (value - proximity_min) / (proximity_max - proximity_min)

    return max(0.0, min(1.0, normalised))


'''
#inspect proximity sensor properties
print("=" * 60)
print("Proximity sensor properties")
for i in range(8):
    sensor = robot.getDevice(f"ps{i}")
    print(f"ps{i}:")
    print(f"  Minimum value: {sensor.getMinValue()}")
    print(f"  Maximum value: {sensor.getMaxValue()}")
    print(f"  Aperture: {sensor.getAperture()}")
    print(f"  Lookup table: {sensor.getLookupTable()}")
print("=" * 60)
'''


#initialise ground sensors
ground_sensors = []

for i in range(3):
    sensor = robot.getDevice(f"gs{i}")
    sensor.enable(timestep)

    ground_sensors.append(sensor)


#initialise proximity sensors
proximity_sensors = []

for i in range(8):
    sensor = robot.getDevice(f"ps{i}")
    sensor.enable(timestep)

    proximity_sensors.append(sensor)


#initialise wheel motors
left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")


'''
#inspect motor properties
print("=" * 60)
print("Motor properties")
for motor in [left_motor, right_motor]:
    print(f"Motor: {motor.getName()}")
    print(f"  Maximum velocity: {motor.getMaxVelocity()}")
    print(f"  Acceleration: {motor.getAcceleration()}")
    print(f"  Maximum torque: {motor.getMaxTorque()}")
    print(f"  Minimum position: {motor.getMinPosition()}")
    print(f"  Maximum position: {motor.getMaxPosition()}")
print("=" * 60)
'''


#set motors to velocity control mode
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

#keep robot stationary
#angular velocity in radians per second (rad/s)
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)


#initialise step counter
step_count = 0


#print experiment configuration
print("Experiment configuration:")
print(f"Robot translation: {robot_translation}")
print(f"Robot rotation: {robot_rotation}")
print(f"Marker visible: {marker_visible}")
print(f"Marker translation: {marker_translation}")
print("=" * 60)


#initialise simulation and real world timers
start_simulation_time = robot.getTime()
start_real_time = time.perf_counter()

#configure timing experiment
timing_test_duration = 10.0
timing_test_complete = False


#main simulation loop
while robot.step(timestep) != -1:

    #calculate elapsed simulation time
    elapsed_simulation_time = robot.getTime() - start_simulation_time

    #calculate elapsed real world time
    elapsed_real_time = time.perf_counter() - start_real_time

    #check whether the timing experiment is complete
    if elapsed_simulation_time >= timing_test_duration and not timing_test_complete:

        #calculate simulation speed multiplier
        speed_multiplier = elapsed_simulation_time / elapsed_real_time

        #print timing experiment results
        print("=" * 60)
        print("Timing experiment results")
        print(f"Simulation time: {elapsed_simulation_time:.3f} s")
        print(f"Real world time: {elapsed_real_time:.3f} s")
        print(f"Simulation speed: {speed_multiplier:.3f}x")
        print(f"Simulation steps: {step_count + 1}")
        print("=" * 60)

        #mark timing experiment as complete
        timing_test_complete = True

    #get current simulation time
    current_time = robot.getTime()

    #control motors based on simulation time
    if current_time < settling_duration:
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)

    elif current_time < settling_duration + test_duration:
        left_motor.setVelocity(test_left_velocity)
        right_motor.setVelocity(test_right_velocity)

    else:
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)

    #read ground sensor values
    gs_values = []

    for sensor in ground_sensors:
        gs_values.append(sensor.getValue())

    #read proximity sensor values
    ps_values = []

    for sensor in proximity_sensors:
        ps_values.append(sensor.getValue())

    #normalise all proximity readings
    normalised_ps_values = []

    for value in ps_values:
        normalised_ps_values.append(normalise_proximity(value))

    #calculate average ground sensor reading
    gs_average = sum(gs_values) / len(gs_values)

    #normalise and invert ground sensor reading
    marker_input = (846.0 - gs_average) / (846.0 - 300.0)

    #clip normalised input between zero and one
    marker_input = max(0.0, min(1.0, marker_input))

    #print readings every 16 timesteps
    #if step_count % 16 == 0:
    #print readings every 4 timesteps
    #if step_count % 4 == 0:
    #print readings every 32 timesteps
    if step_count % 32 == 0:
        print(f"Time: {robot.getTime():.3f} s")

        #retrieve current robot position
        current_position = robot_node.getPosition()

        print(
            f"Robot position: "
            f"x={current_position[0]:.5f} | "
            f"y={current_position[1]:.5f} | "
            f"z={current_position[2]:.5f}"
        )

        #print commanded wheel velocities
        print(
            f"Left velocity: {left_motor.getVelocity():.2f} | "
            f"Right velocity: {right_motor.getVelocity():.2f}"
        )

        print(
            f"Ground average: {gs_average:.2f} | "
            f"Marker input: {marker_input:.4f}"
        )

        #format the raw proximity readings into a single output line
        formatted_ps_values = []

        for i, value in enumerate(ps_values):
            formatted_ps_values.append(f"ps{i}: {value:.2f}")

        print(" | ".join(formatted_ps_values))

        #print normalised proximity readings
        print("Normalised proximity:")

        formatted_normalised_ps_values = []

        for i, value in enumerate(normalised_ps_values):
            formatted_normalised_ps_values.append(f"ps{i}: {value:.4f}")

        print(" | ".join(formatted_normalised_ps_values))

        #get robot orientation matrix
        orientation = robot_node.getOrientation()

        #calculate robot forward direction
        forward_x = orientation[0]
        forward_z = orientation[6]

        #calculate heading angle in degrees
        heading = math.degrees(math.atan2(forward_x, -forward_z))

        #print robot heading
        print(f"Robot heading: {heading:.2f} degrees")

        print("-" * 60)

    step_count += 1
