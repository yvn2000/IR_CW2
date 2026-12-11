from controller import Robot
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'ERbotics'))
from MLP import MLP
from SensorNormalizer import SensorNormalizer

class Controller:
    def __init__(self):
        #load the frozen validation selected genome without running evolution
        self.config=json.loads(Path(__file__).with_name('genome.json').read_text())
        self.network=MLP(**self.config['network'])
        self.network.set_genome(self.config['genome'])
        self.normalizer=SensorNormalizer(**self.config['normalizer'])
        self.robot=Robot()
        self.time_step=32
        if self.time_step % self.robot.getBasicTimeStep(): raise RuntimeError('incompatible basic timestep')
        self.proximity_sensors=[self.robot.getDevice('ps'+str(i)) for i in range(8)]
        self.ground_sensors=[self.robot.getDevice('gs'+str(i)) for i in range(3)]
        self.motors=[self.robot.getDevice(n+' wheel motor') for n in ('left','right')]
        for sensor in self.proximity_sensors+self.ground_sensors: sensor.enable(self.time_step)
        for motor in self.motors:
            motor.setPosition(float('inf'))
            motor.setVelocity(0.)

    def sense_compute_and_actuate(self):
        #convert raw sensor readings into bounded neural inputs
        inputs=self.normalizer.normalize([s.getValue() for s in self.proximity_sensors],[s.getValue() for s in self.ground_sensors])
        #map signed neural outputs to the permitted wheel speed range
        wheels=np.clip(self.network.propagate_forward(inputs),-1,1)*6.28
        if not np.isfinite(wheels).all():
            for motor in self.motors: motor.setVelocity(0.)
            raise ValueError('nonfinite motor output')
        for motor,value in zip(self.motors,wheels): motor.setVelocity(float(value))

    def run_robot(self):
        #allow the robot physics and sensors to settle before navigation
        for _ in range(32):
            if self.robot.step(self.time_step)==-1: sys.exit(0)
        self.network.reset()
        while self.robot.step(self.time_step)!=-1:
            self.sense_compute_and_actuate()

if __name__ == "__main__":
    Controller().run_robot()
