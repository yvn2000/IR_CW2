from controller import Supervisor
from pathlib import Path
import csv
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'BBRbotics'))
from BBRController import BBRController

START = [0.007, 0, 0.35]
ROTATION = [-0.5773502691896258, 0.5773502691896258, 0.5773502691896258, 2.09]
MARKER = {'A': [0.01, -0.1, 0.193], 'B': [0.01, -0.0249, 0.193]}
def rotated_pose(degrees):
    #compose a world y-axis rotation with the original robot orientation
    axis = [-.5,.5,.5]
    norm = math.sqrt(sum(v*v for v in axis))
    q = [math.cos(2.09/2)] + [v/norm*math.sin(2.09/2) for v in axis]
    a = math.radians(degrees)/2
    c, t = math.cos(a), math.sin(a)
    w,x,y,z = q
    w,x,y,z = c*w-t*y,c*x+t*z,c*y+t*w,c*z-t*x
    n = math.sqrt(x*x+y*y+z*z)
    return [x/n,y/n,z/n,2*math.atan2(n,w)]

WALLS = {
    'front': (-.452842,.447158,-.272401,-.212401),
    'left_end': (-.447842,-.417842,-.452401,.447599),
    'right_end': (.422158,.452158,-.452401,.447599),
    'back': (-.452842,.447158,.422599,.452599),
    'stem_left': (-.095,-.045,-.077,.423),
    'stem_right': (.062,.112,-.069,.431),
    'branch_left': (-.444,-.044,-.107401,-.057401),
    'branch_right': (.061,.461,-.107401,-.057401),
    'outer_front': (-.452842,.447158,-.447401,-.417401),
}

def clearance(x,z):
    distances = {n: math.hypot(max(a-x,0,x-b),max(c-z,0,z-d))-.037
                 for n,(a,b,c,d) in WALLS.items()}
    n = min(distances,key=distances.get)
    return n, distances[n]

#identify the supplied walls by unique solid names rather than repeated def names
WALL_NAMES = dict(zip(WALLS, ['red box(8)', 'red box(2)', 'red box(3)', 'red box(1)', 'red box(5)', 'red box(4)', 'red box(6)', 'red box(7)', 'red box']))

def find_walls(robot):
    children = robot.getRoot().getField('children')
    found = {}
    for i in range(children.getCount()):
        child = children.getMFNode(i)
        field = child.getField('name')
        if field is not None:
            name = field.getSFString()
            for label, expected in WALL_NAMES.items():
                if name == expected:
                    found[label] = child
    if set(found) != set(WALL_NAMES):
        raise RuntimeError(f'missing walls: {set(WALL_NAMES)-set(found)}')
    return found


TESTS = [('D6','A','stationary',5,0), ('D7','A','forward',25,0),
         ('D8','A','forward',5,20), ('D9','A','bbr',60,0),
         ('D10','B','bbr',60,0), ('D11','A','bbr',60,0)]

def branch(x,z):
    if -.212401 <= z <= -.107401:
        if x <= -.12:
            return 'left'
        if x >= .12:
            return 'right'
    return ''


def goal(x,z):
    b = branch(x,z)
    return b if abs(x) >= .36 else ''



def compare_contacts(node, walls):
    start = time.perf_counter_ns()
    raw = [[*map(float,p.point),int(p.node_id)] for p in node.getContactPoints(True)]
    shared_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    hits = sum(y > .003 and any(a-.003 <= x <= b+.003 and c-.003 <= z <= d+.003
               for a,b,c,d in WALLS.values()) for x,y,z,_ in raw)
    a_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    matches = []
    wall_raw = {}
    for label,wall in walls.items():
        pts = [list(map(float,p.point)) for p in wall.getContactPoints(False)]
        if pts:
            wall_raw[label] = pts
        if any(math.dist(p[:3],q) <= 1e-6 for p in raw for q in pts):
            matches.append(label)
    b_ns = time.perf_counter_ns()-start
    return raw,hits,matches,wall_raw,shared_ns,a_ns,b_ns

def main():
    robot = Supervisor()
    dt = int(robot.getBasicTimeStep())
    if dt != 32:
        raise RuntimeError(f'expected 32 ms, received {dt}')
    step_s = dt / 1000
    node = robot.getSelf()
    marker = robot.getFromDef('Mark')
    if marker is None or node.getField('translation') is None:
        raise RuntimeError('run on the supervisor-enabled e-puck with DEF Mark present')
    walls = find_walls(robot)
    trans, rot = node.getField('translation'), node.getField('rotation')
    mark = marker.getField('translation')
    motors = [robot.getDevice(f'{s} wheel motor') for s in ('left','right')]
    ps = [robot.getDevice(f'ps{i}') for i in range(8)]
    gs = [robot.getDevice(f'gs{i}') for i in range(3)]
    for m in motors:
        m.setPosition(float('inf'))
        m.setVelocity(0.)
    for s in ps+gs:
        s.enable(dt)
    out = Path(__file__).resolve().parent / ('RESULTS_' + time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    print('original pose:', trans.getSFVec3f(), rot.getSFRotation(), flush=True)
    print('results:', out, flush=True)
    summaries = []
    mode = 'fast'
    robot.simulationSetMode(robot.SIMULATION_MODE_FAST)
    for test,maze,behavior,limit,heading in TESTS:
        robot.simulationSetMode(robot.SIMULATION_MODE_FAST)
        for m in motors:
            m.setVelocity(0.)
        mark.setSFVec3f(MARKER[maze])
        trans.setSFVec3f(START)
        rot.setSFRotation(rotated_pose(heading) if heading else ROTATION)
        node.resetPhysics()
        bbr = BBRController(ground_threshold=.5)
        for _ in range(32):
            if robot.step(dt) == -1:
                return
        previous = node.getPosition()
        path = angle = duration = longest = streak = 0.
        events = max_points = 0
        touching = False
        first = ''
        wrong = False
        target = 'right' if test == 'D11' or maze == 'B' else 'left'
        counts = [0,0,0,0]
        shared_total = a_total = b_total = 0
        b_events = b_steps = b_streak = b_longest = 0
        b_touching = False
        all_walls = set()
        min_clearance = float('inf')
        wrong_entries = wrong_steps = 0
        was_wrong = False
        reason = 'timeout'
        min_ground = float('inf')
        start_wall = time.perf_counter()
        fields = ['step','time','x','y','z','yaw_delta','path','left','right','branch','goal','wall_points','raw_contacts','ground_mean','matched_walls','wall_raw','shared_ns','a_ns','b_ns','clearance_m','nearest_wall'] + [f'ps{i}' for i in range(8)] + [f'gs{i}' for i in range(3)]
        with (out / f'{test}_{mode}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for k in range(1,math.ceil(limit/step_s)+1):
                p,g = [s.getValue() for s in ps],[s.getValue() for s in gs]
                if behavior == 'bbr':
                    left,right,_ = bbr.step(p,g)
                else:
                    left,right = {'stationary':(0.,0.),'forward':(3.14,3.14),'spin':(-3.14,3.14)}[behavior]
                for m,v in zip(motors,(left,right)):
                    m.setVelocity(v)
                if robot.step(dt) == -1:
                    return
                if robot.simulationGetMode() != robot.SIMULATION_MODE_FAST:
                    raise RuntimeError('simulation mode changed during trial')
                x,y,z = node.getPosition()
                path += math.hypot(x-previous[0],z-previous[2])
                previous = (x,y,z)
                yaw_delta = node.getVelocity()[4]*step_s
                angle += abs(yaw_delta)
                raw,hits,matches,wall_raw,shared_ns,a_ns,b_ns = compare_contacts(node,walls)
                counts[2*int(bool(hits))+int(bool(matches))] += 1
                shared_total += shared_ns
                a_total += a_ns
                b_total += b_ns
                b_events += int(bool(matches) and not b_touching)
                b_touching = bool(matches)
                b_steps += int(b_touching)
                b_streak = b_streak+1 if b_touching else 0
                b_longest = max(b_longest,b_streak)
                all_walls.update(matches)
                nearest,clear = clearance(x,z)
                min_clearance = min(min_clearance,clear)
                max_points = max(max_points,hits)
                if hits:
                    events += int(not touching)
                    duration += step_s
                    streak += step_s
                    longest = max(longest,streak)
                else:
                    streak = 0.
                touching = bool(hits)
                b,h = branch(x,z),goal(x,z)
                if b and not first:
                    first = b
                is_wrong = bool(b and b != target)
                wrong |= is_wrong
                wrong_entries += int(is_wrong and not was_wrong)
                wrong_steps += int(is_wrong)
                was_wrong = is_wrong
                p,g = [s.getValue() for s in ps],[s.getValue() for s in gs]
                ground = sum(g)/3
                min_ground = min(min_ground,ground)
                writer.writerow(dict(step=k,time=k*step_s,x=x,y=y,z=z,yaw_delta=yaw_delta,path=path,left=left,right=right,branch=b,goal=h,wall_points=hits,raw_contacts=json.dumps(raw),ground_mean=ground,matched_walls=';'.join(matches),wall_raw=json.dumps(wall_raw),shared_ns=shared_ns,a_ns=a_ns,b_ns=b_ns,clearance_m=clear,nearest_wall=nearest,**{f'ps{i}':v for i,v in enumerate(p)},**{f'gs{i}':v for i,v in enumerate(g)}))
                if h:
                    reason = 'success' if h == target else 'wrong_goal'
                    break
        elapsed = time.perf_counter()-start_wall
        for m in motors:
            m.setVelocity(0.)
        summary = dict(expected_branch=target,heading_offset_deg=heading,actual_mode=robot.simulationGetMode(),both_clear=counts[0],b_only=counts[1],a_only=counts[2],both_contact=counts[3],agreement_fraction=(counts[0]+counts[3])/k,shared_mean_us=shared_total/k/1000,a_mean_us=a_total/k/1000,b_mean_us=b_total/k/1000,b_events=b_events,b_contact_seconds=b_steps*step_s,b_longest_contact=b_longest*step_s,contacted_walls=';'.join(sorted(all_walls)),min_clearance_m=min_clearance,wrong_branch_entries=wrong_entries,wrong_branch_seconds=wrong_steps*step_s,test=test,mode=mode,maze=maze,behavior=behavior,reason=reason,first_branch=first,wrong_turn=wrong,sim_seconds=k*step_s,real_seconds=elapsed,speed_factor=k*step_s/max(elapsed,1e-9),path_m=path,rotation_rad=angle,contact_events=events,contact_seconds=duration,longest_contact=longest,max_wall_points=max_points,min_ground_mean=min_ground,final_x=x,final_y=y,final_z=z)
        summaries.append(summary)
        with (out/'summary.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(summary))
            writer.writeheader()
            writer.writerows(summaries)
        print(json.dumps(summary),flush=True)
    print('diagnostics complete:',out,flush=True)
    robot.simulationSetMode(robot.SIMULATION_MODE_PAUSE)


if __name__ == '__main__':
    main()
