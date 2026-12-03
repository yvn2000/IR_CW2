from controller import Supervisor
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import csv
import json
import math
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'neurobotics'))
from NeuroboticsSNN import NeuroboticsSNN
from LIF_neuron import LIFNeuron

DT = .032
MEMORY = ('M1', 'M2', 'M3')
REPETITIONS = 1


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def update(snn, p, g):
    #the same neural update is used for recording and replay
    left, right, diagnostics = snn.step(p, g)
    if not all(math.isfinite(v) and abs(v) <= 6.28 + 1e-9 for v in (left, right)):
        raise RuntimeError('invalid motor command')
    row = dict(left_command=left, right_command=right)
    for group, values in diagnostics.items():
        row.update({f'{group}_{name}': v for name, v in values.items()})
    return row


def decision(rows):
    for r in rows:
        l, rr = r['spikes_SELECT_L'], r['spikes_SELECT_R']
        if l or rr:
            return 'both' if l and rr else 'left' if l else 'right'
    return 'none'


def compare(original, replay):
    #compare every neural and motor output at the corresponding sample
    if len(original) != len(replay):
        raise RuntimeError('replay length mismatch')
    result = {}
    for prefix in ('normalized_', 'sensory_spikes_', 'spikes_', 'potentials_', 'currents_', 'motor_'):
        keys = [k for k in original[0] if k.startswith(prefix)]
        errors = [abs(float(a[k])-float(b[k])) for a,b in zip(original,replay) for k in keys]
        result[prefix+'max_error'] = max(errors)
        result[prefix+'mismatches'] = sum(e > 1e-10 for e in errors)
    for k in ('left_command','right_command'):
        errors = [abs(float(a[k])-float(b[k])) for a,b in zip(original,replay)]
        result[k+'_max_error'] = max(errors)
        result[k+'_rmse'] = math.sqrt(sum(e*e for e in errors)/len(errors))
    return result


def main():
    robot = Supervisor()
    dt = int(robot.getBasicTimeStep())
    if dt != 32:
        raise RuntimeError('expected 32 ms timestep')
    node, marker = robot.getFromDef('Controller'), robot.getFromDef('Mark')
    if node is None or marker is None:
        raise RuntimeError('missing robot or marker def')
    motors = [robot.getDevice(n) for n in ('left wheel motor','right wheel motor')]
    for m in motors:
        m.setPosition(float('inf'))
        m.setVelocity(0.)
        if m.getMaxVelocity() < 6.28 - 1e-9:
            raise RuntimeError('motor limit too low')
    ps = [robot.getDevice(f'ps{i}') for i in range(8)]
    gs = [robot.getDevice(f'gs{i}') for i in range(3)]
    for s in ps+gs:
        s.enable(dt)
    def stop():
        for m in motors:
            m.setVelocity(0.)
    def advance():
        if robot.step(dt) == -1:
            raise SystemExit
    def reset_world(present):
        stop()
        marker.getField('translation').setSFVec3f([.01,-.0249 if present else -.1,.193])
        node.getField('translation').setSFVec3f([.007,0.,.35])
        node.getField('rotation').setSFRotation([-.5,.5,.5,2.09])
        node.resetPhysics()
        for _ in range(32):
            advance()
    folder = root/'neurobotics'/'TASK_3D'/'RESULTS'/f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    folder.mkdir(parents=True)
    (folder/'configuration.json').write_text(json.dumps(dict(dt=DT,repetitions=REPETITIONS,thresholds=[1.,1.2],start_translation=[.007,0,.35],start_rotation=[-.5,.5,.5,2.09],settle_steps=32,max_steps=937,replay_motor_command=0),indent=2))
    print('Task 3.D logs:', folder, flush=True)
    summaries = []
    try:
        for present in (0,1):
            for rep in range(REPETITIONS):
                tag = f'maze_{"B" if present else "A"}_rep_{rep+1}'
                reset_world(present)
                snn = NeuroboticsSNN()
                rows = []
                outcome = 'timeout'
                for k in range(937):
                    advance()
                    p = [s.getValue() for s in ps]
                    g = [s.getValue() for s in gs]
                    x,y,z = node.getPosition()
                    row = dict(step=k,time=(k+1)*DT,x=x,y=y,z=z)
                    row.update({f'ps{i}_raw':v for i,v in enumerate(p)})
                    row.update({f'gs{i}_raw':v for i,v in enumerate(g)})
                    row.update(update(snn,p,g))
                    rows.append(row)
                    #position is only used to terminate the diagnostic recording
                    if abs(x)>=.36 and -.212401<z<-.107401:
                        outcome = 'correct_branch' if (x>0)==bool(present) else 'wrong_branch'
                        break
                    motors[0].setVelocity(row['left_command'])
                    motors[1].setVelocity(row['right_command'])
                stop()
                path = folder/f'{tag}_closed_loop.csv'
                write_csv(path,rows)
                print(tag, 'recording:', outcome, len(rows), 'samples', decision(rows), flush=True)
                #read the saved raw sensor sequence rather than live sensor values
                with path.open(newline='',encoding='utf-8') as f:
                    recorded = list(csv.DictReader(f))
                if outcome != 'correct_branch':
                    print('recording unsuccessful; inspect before replay',flush=True)
                    continue
                for threshold in (1.,1.2):
                    reset_world(present)
                    snn = NeuroboticsSNN()
                    if threshold != 1.:
                        for name in MEMORY:
                            snn.neurons[snn.index[name]] = LIFNeuron(tau=.1,resistance=1.,threshold=threshold,reset_potential=0.)
                    snn.reset()
                    replay = []
                    for k,r in enumerate(recorded):
                        #motors remain at zero and no live sensor readings enter the snn
                        advance()
                        p = [float(r[f'ps{i}_raw']) for i in range(8)]
                        g = [float(r[f'gs{i}_raw']) for i in range(3)]
                        row = dict(step=k,time=(k+1)*DT,recorded_x=float(r['x']),recorded_y=float(r['y']),recorded_z=float(r['z']),applied_left=0.,applied_right=0.)
                        row.update({f'ps{i}_raw':v for i,v in enumerate(p)})
                        row.update({f'gs{i}_raw':v for i,v in enumerate(g)})
                        row.update(update(snn,p,g))
                        replay.append(row)
                    mode = 'exact' if threshold == 1. else 'altered'
                    write_csv(folder/f'{tag}_{mode}_replay.csv',replay)
                    result = dict(maze=tag,mode=mode,threshold=threshold,samples=len(replay),recording_outcome=outcome,original_selection=decision(rows),replay_selection=decision(replay))
                    for name in ('MARKER',*MEMORY,'JUNCTION','SELECT_L','SELECT_R','TURN_L','TURN_R'):
                        result['original_'+name]=sum(r['spikes_'+name] for r in rows)
                        result['replay_'+name]=sum(r['spikes_'+name] for r in replay)
                    result.update(compare(rows,replay))
                    summaries.append(result)
                    write_csv(folder/'replay_summary.csv',summaries)
                    print(result,flush=True)
        print('Completed replay comparisons:',len(summaries),flush=True)
    finally:
        stop()
    while robot.step(dt)!=-1:
        pass


if __name__ == '__main__':
    main()
