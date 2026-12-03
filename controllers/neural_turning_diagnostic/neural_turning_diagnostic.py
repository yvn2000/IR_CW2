import csv
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
from controller import Supervisor

#pilot mode uses six trials
pilot_mode = False
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent.parent / 'neurobotics'))
from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000
assert timestep == 32
node = robot.getSelf()
translation = node.getField('translation')
rotation = node.getField('rotation')
left = robot.getDevice('left wheel motor')
right = robot.getDevice('right wheel motor')
for motor in (left, right):
    motor.setPosition(float('inf'))
    motor.setVelocity(0)
ps = [robot.getDevice(f'ps{i}') for i in range(8)]
for sensor in ps:
    sensor.enable(timestep)

D, L, R, LF, LR, RF, RR, TL, TR, XL, XR = range(11)
names = ['DRIVE', 'TURN_L', 'TURN_R', 'LF', 'LR', 'RF', 'RR', 'TIMER_L', 'TIMER_R', 'RESET_L', 'RESET_R']

class TurnSNN:
    def __init__(self):
        self.w = np.zeros((11, 11))
        self.w[L,L] = self.w[R,R] = 3.25
        self.w[L,R] = self.w[R,L] = -2
        self.w[LF,D] = self.w[RF,D] = 2
        self.w[LF,L] = self.w[RF,R] = -1.25
        self.w[LR,L] = self.w[RR,R] = 2.5
        self.w[TL,L] = self.w[TR,R] = 1.1099178968450036
        self.w[XL,TL] = self.w[XR,TR] = 3.25
        self.w[L,XL] = self.w[R,XR] = -.5
        self.neurons = [LIFNeuron(tau=.3 if i in (TL,TR) else .1, resistance=1., threshold=1., reset_potential=0.) for i in range(len(names))]
        self.decoder = BidirectionalMotorDecoder(window_steps=10, dt=dt, reference_frequency=31.25, max_velocity=6.28)
        self.prev = np.zeros(11)

    def update(self, select_left=0, select_right=0):
        #inputs are diagnostic spikes delivered to the synapses on this update
        current = self.w @ self.prev
        current[D] += 3.25
        current[L] += 3.25 * select_left
        current[R] += 3.25 * select_right
        results = [n.step(float(c), dt) for n,c in zip(self.neurons,current)]
        spikes = np.array([s for s,v in results], dtype=int)
        potentials = [float(v) for s,v in results]
        self.prev = spikes.copy()
        vl,vr,_ = self.decoder.step(*map(int,spikes[[LF,LR,RF,RR]]))
        return float(vl),float(vr),spikes,potentials


def command(vl,vr):
    left.setVelocity(float(vl))
    right.setVelocity(float(vr))


def step():
    if robot.step(timestep) == -1:
        raise SystemExit


def clearance(x,z):
    #approximate circular footprint clearance from the supplied maze walls
    distances = [z + .212401, x + .417842, .422158 - x]
    for xmin,xmax,zmin,zmax in [(-.095,-.045,-.077,.423),(.062,.112,-.069,.431)]:
        distances.append(math.hypot(max(xmin-x,0,x-xmax),max(zmin-z,0,z-zmax)))
    return min(distances) - .037


def save(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    prefix = 'neural_turning_pilot' if pilot_mode else 'neural_turning'
    poses = list(product([0.] if pilot_mode else [-.005,0.,.005],[-.120,-.140,-.160]))
    configs = list(product([90],['left','right'],poses,range(1 if pilot_mode else 2)))
    print(f"Total planned trials: {len(configs)}", flush=True)
    samples,summary = [],[]
    for trial,(target,direction,(offset,z0),rep) in enumerate(configs):
        command(0,0)
        translation.setSFVec3f([.007+offset,0.,z0])
        rotation.setSFRotation([-.5,.5,.5,2.09])
        node.resetPhysics()
        for _ in range(32): step()
        base = np.asarray(node.getOrientation()).reshape(3,3)
        #choose the local axis closest to the initial forward direction
        axis = int(np.argmax(abs(base[2,:])))
        sign_axis = -1 if base[2,axis]>0 else 1
        def heading():
            mat = np.asarray(node.getOrientation()).reshape(3,3)
            v = sign_axis*mat[:,axis]
            return math.atan2(-v[0],-v[2])
        previous_heading = heading()
        yaw = 0.
        direction_sign = 1 if direction=='left' else -1
        snn = TurnSNN()
        reset_index = None
        reset_angle = float('nan')
        status = 'timeout'
        minimum_clearance = float('inf')
        trial_rows = []
        for k in range(32+160+32):
            h = heading()
            yaw += math.atan2(math.sin(h-previous_heading),math.cos(h-previous_heading))
            previous_heading = h
            angle = direction_sign*math.degrees(yaw)
            x,y,z = node.getPosition()
            velocity = node.getVelocity()
            c = clearance(x,z)
            minimum_clearance = min(minimum_clearance,c)
            select = int(k==32)
            #record reset arrival from the previous neural spike, not orientation
            reset = int(snn.prev[XL if direction=='left' else XR])
            if reset and reset_index is None:
                reset_index = k
                reset_angle = angle
            vl,vr,spikes,potentials = snn.update(select if direction=='left' else 0,select if direction=='right' else 0)
            #warm up the neural circuit with stationary physical motors
            stage = 'baseline' if k<32 else 'rotation' if reset_index is None else 'recovery' if k-reset_index<10 else 'stationary'
            if stage in ('baseline','stationary'):
                vl=vr=0.
            if c<.001 or abs(y)>.025:
                status='safety_stop'
                vl=vr=0.
            if reset_index is None and k>=192:
                status='timeout'
                vl=vr=0.
            row = dict(trial_id=trial,sample_index=k,time=k*dt,stage=stage,direction=direction,target_reset_angle=target,lateral_offset=offset,start_z=z0,repetition=rep,robot_x=x,robot_y=y,robot_z=z,heading_change_deg=math.degrees(yaw),directed_angle_deg=angle,angular_velocity_y=velocity[4],clearance_m=c,left_command=vl,right_command=vr,select_spike=select,reset_spike=reset)
            for i,sensor in enumerate(ps):
                raw=float(sensor.getValue())
                row[f'ps{i}_raw']=raw
                row[f'ps{i}_normalized']=float(np.clip((raw-67.19)/(800-67.19),0,1))
            for i,name in enumerate(names):
                row[f'{name}_spike']=int(spikes[i])
                row[f'{name}_potential']=potentials[i]
            trial_rows.append(row)
            command(vl,vr)
            if status=='safety_stop' or (reset_index is None and k>=192): break
            if reset_index is not None and k-reset_index>=30:
                status='completed' if not any(r['TURN_L_spike'] or r['TURN_R_spike'] for r in trial_rows if r['sample_index']>=reset_index) and sum(r['RESET_L_spike']+r['RESET_R_spike'] for r in trial_rows)==1 else 'reset_failed'
                break
            step()
        command(0,0)
        samples.extend(trial_rows)
        final=trial_rows[-1]['directed_angle_deg']
        result=dict(trial_id=trial,direction=direction,target_reset_angle=target,lateral_offset=offset,start_z=z0,repetition=rep,status=status,reset_angle_deg=reset_angle,final_angle_deg=final,residual_angle_deg=final-reset_angle,alignment_error_deg=final-90,minimum_clearance_mm=1000*minimum_clearance,samples=len(trial_rows),reset_delay_ms=(reset_index-32)*dt*1000 if reset_index is not None else float('nan'),timer_spikes=sum(r['TIMER_L_spike']+r['TIMER_R_spike'] for r in trial_rows),reset_neuron_spikes=sum(r['RESET_L_spike']+r['RESET_R_spike'] for r in trial_rows),within_5=int(abs(final-90)<=5),within_10=int(abs(final-90)<=10))
        summary.append(result)
        print(result,flush=True)
        save(root/f'{prefix}_samples.csv',samples)
        save(root/f'{prefix}_summary.csv',summary)
    print(f'Completed {sum(r["status"]=="completed" for r in summary)}/{len(configs)} trials; samples: {len(samples)}',flush=True)
    command(0,0)
    #keep motors stopped until the simulation is reset
    while robot.step(timestep)!=-1:
        pass

if __name__=='__main__':
    main()
