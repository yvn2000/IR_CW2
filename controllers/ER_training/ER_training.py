from controller import Robot
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'ERbotics'))
from TrainingProtocol import encode, drain, tick
from MLP import MLP
from DeepMLP import DeepMLP
from RNN import RNN
from CTRNN import CTRNN
from SensorNormalizer import SensorNormalizer


class Controller:
    #keep trial state local to the execution loop
    def run_robot(self):
        robot = Robot()
        DT = .032
        time_step = 32
        if time_step % robot.getBasicTimeStep():
            raise RuntimeError('incompatible basic timestep')
        receiver, emitter = robot.getDevice('receiver'), robot.getDevice('emitter')
        receiver.enable(time_step)
        motors = [robot.getDevice(n+' wheel motor') for n in ('left','right')]
        proximity_sensors = [robot.getDevice('ps'+str(i)) for i in range(8)]
        ground_sensors = [robot.getDevice('gs'+str(i)) for i in range(3)]
        for sensor in proximity_sensors+ground_sensors: sensor.enable(time_step)
        for motor in motors: motor.setPosition(float('inf'))
        def drive(values):
            for motor,value in zip(motors,values): motor.setVelocity(float(value))
        drive([0,0])
        trial = -1
        network = None
        bbr = None
        mask_ground = False
        cue_profile = None
        cue_start = 0
        active = False
        previous = None
        seq = 0
        while robot.step(time_step) != -1:
            try:
                for p in drain(receiver):
                    kind = p['kind']
                    if kind == 'prepare' and p['trial'] > trial:
                        active = False; previous = None; drive([0,0])
                        trial = p['trial']
                        mask_ground = p.get('mask_ground', False)
                        cue_profile = p.get('cue_profile')
                        cue_start = p.get('cue_start', 0)
                        bbr = None
                        if p['architecture']=='BBR_DIAGNOSTIC':
                            sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'BBRbotics'))
                            from BBRController import BBRController
                            bbr=BBRController(); network=MLP()
                        else:
                            network = {'MLP':MLP,'DeepMLP':DeepMLP,'RNN':RNN,'CTRNN':CTRNN}[p['architecture']](**p['network'])
                        if bbr is None: network.set_genome(p['genome'])
                        normalizer = SensorNormalizer(**p['normalizer'])
                        emitter.send(encode('ready',trial,genome_size=0 if bbr is not None else network.genome_size))
                    elif p['trial'] == trial and kind == 'start' and not active and network is not None:
                        network.reset()
                        if bbr is not None: bbr.reset()
                        seq = 0; previous = None; active = True
                    elif p['trial'] == trial and kind == 'stop':
                        active = False; previous = None; drive([0,0]); emitter.send(encode('stopped',trial))
                if active:
                    now = tick(robot,DT)
                    if previous is not None:
                        emitter.send(encode('sample',trial,seq=seq,tick=now,**previous)); seq += 1
                    else:
                        emitter.send(encode('started',trial,tick=now,hidden=network.hidden.tolist(), state=network.state.tolist() if network.continuous else None))
                    proximity_values = [s.getValue() for s in proximity_sensors]; ground_values = [s.getValue() for s in ground_sensors]
                    #seq identifies the current motor command starting at zero
                    effective_ground = [normalizer.white]*3 if mask_ground else ground_values
                    if cue_profile is not None:
                        #replay the measured cue against a constant white baseline
                        k = seq-cue_start
                        effective_ground = cue_profile[k] if 0 <= k < len(cue_profile) else [normalizer.white]*3
                    wheels = np.asarray(bbr.step(proximity_values,ground_values)[:2]) if bbr is not None else np.clip(network.step(normalizer.normalize(proximity_values,effective_ground)),-1,1)*6.28
                    if not np.isfinite(wheels).all(): raise ValueError('nonfinite motor output')
                    drive(wheels)
                    previous = dict(ps=proximity_values,gs=ground_values,wheels=wheels.tolist(),hidden=network.hidden.tolist(),state=network.state.tolist() if network.continuous else None)
            except Exception as exc:
                active = False; previous = None; drive([0,0]); emitter.send(encode('error',trial,message=str(exc)))


if __name__ == "__main__":
    Controller().run_robot()
