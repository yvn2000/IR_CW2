from pathlib import Path
import sys
import csv
from datetime import datetime
from uuid import uuid4
from math import isfinite
from controller import Robot

#locate the shared neural implementation relative to this controller
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root / 'neurobotics'))
from NeuroboticsSNN import NeuroboticsSNN


#normal robot controller, with no supervisor access
#the perception-action loop reads sensors, updates the snn and applies wheel commands
def main():
    robot = Robot()
    #webots reports milliseconds but the neural equations use seconds
    timestep = int(robot.getBasicTimeStep())
    snn = NeuroboticsSNN()
    #reject a mismatched timestep rather than silently changing neural dynamics
    if abs(timestep / 1000 - snn.dt) > 1e-9:
        raise ValueError('world timestep must match the snn timestep of 32 ms')

    #initialize motors in velocity control mode
    left_motor = robot.getDevice('left wheel motor')
    right_motor = robot.getDevice('right wheel motor')
    for motor in (left_motor, right_motor):
        #infinite target position enables velocity control rather than position control
        motor.setPosition(float('inf'))
        motor.setVelocity(0.0)
        if motor.getMaxVelocity() < 6.28 - 1e-9:
            raise ValueError('motor velocity limit is below the configured decoder limit')

    #enable all sensory devices at the neural update interval
    proximity_sensors = [robot.getDevice(f'ps{i}') for i in range(8)]
    ground_sensors = [robot.getDevice(f'gs{i}') for i in range(3)]
    for sensor in proximity_sensors + ground_sensors:
        sensor.enable(timestep)

    print(f'NR initialized: {len(snn.names)} neurons, timestep {timestep} ms', flush=True)
    #create a unique log for each controller launch
    log_dir = Path(__file__).resolve().parent / 'LOGS_NR'
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"nr_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.csv"
    #define the same diagnostic field order for the csv header and each data row
    #raw sensors, normalized inputs, spikes, potentials, currents and motor activity
    groups = [('normalized', snn.sensory_names),
              ('sensory_spikes', snn.sensory_names),
              ('spikes', snn.names), ('potentials', snn.names),
              ('currents', snn.names)]
    #rates are in hz, activations are dimensionless and wheel commands are in rad/s
    motor_fields = ('lf_rate', 'lr_rate', 'rf_rate', 'rr_rate',
                    'lf_activation', 'lr_activation', 'rf_activation', 'rr_activation',
                    'left_activation', 'right_activation')
    header = ['sample_index', 'simulation_time_s']
    header += [f'ps{i}_raw' for i in range(8)] + [f'gs{i}_raw' for i in range(3)]
    for key, names in groups:
        header.extend(f'{key}_{name}' for name in names)
    header.extend(f'motor_{name}' for name in motor_fields)
    header.extend(['left_command', 'right_command'])
    sample_index = 0
    try:
        with log_path.open('x', newline='', encoding='utf-8') as log:
            writer = csv.writer(log)
            writer.writerow(header)
            log.flush()
            print(f'NR log: {log_path}', flush=True)
            #each successful simulation step provides the next sensor observation
            #wheel commands affect the environment and therefore subsequent sensor readings
            while robot.step(timestep) != -1:
                #read the environment and advance the neural network once
                proximity_raw = [sensor.getValue() for sensor in proximity_sensors]
                ground_raw = [sensor.getValue() for sensor in ground_sensors]
                left, right, diagnostics = snn.step(proximity_raw, ground_raw)

                #validate the decoder output without changing its behavioural decisions
                if not all(isfinite(v) and abs(v) <= 6.28 + 1e-9 for v in (left, right)):
                    raise ValueError('invalid neural motor command')
                left_motor.setVelocity(left)
                right_motor.setVelocity(right)
                #record the sensor inputs and neural outputs from this update together
                row = [sample_index, robot.getTime(), *proximity_raw, *ground_raw]
                for key, names in groups:
                    row.extend(diagnostics[key][name] for name in names)
                row.extend(diagnostics['motor'][name] for name in motor_fields)
                writer.writerow(row + [left, right])
                
                #flush each sample so an interrupted run retains its recorded data
                log.flush()
                sample_index += 1

    #stop both wheels when the controller exits its main loop
    finally:
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)


if __name__ == '__main__':
    main()
