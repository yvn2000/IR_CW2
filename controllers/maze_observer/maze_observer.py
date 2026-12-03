from controller import Supervisor
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import csv
import math

#wall rectangles from the supplied world, excluding the marker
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
RADIUS = .037


def clearance(x,z):
    distances = {}
    for name,(xmin,xmax,zmin,zmax) in WALLS.items():
        distances[name] = math.hypot(max(xmin-x,0,x-xmax),max(zmin-z,0,z-zmax))-RADIUS
    nearest = min(distances,key=distances.get)
    return nearest,distances[nearest]


def main():
    observer = Supervisor()
    timestep = int(observer.getBasicTimeStep())
    node = observer.getFromDef('Controller')
    if node is None:
        raise RuntimeError('cannot locate DEF Controller')
    folder = Path(__file__).resolve().parent / 'LOGS_PHYSICAL'
    folder.mkdir(exist_ok=True)
    path = folder / f'physical_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.csv'
    fields = ['sample_index','simulation_time_s','robot_x','robot_y','robot_z','heading_deg','heading_change_deg','vx','vy','vz','angular_velocity_y','path_length_m','nearest_wall','clearance_m','near_wall_proxy','contact_point_count']
    #infer the forward local axis from the known initial direction toward negative z
    matrix = node.getOrientation()
    axis = max(range(3),key=lambda i: abs(matrix[6+i]))
    sign = -1 if matrix[6+axis]>0 else 1
    def heading():
        m = node.getOrientation()
        return math.atan2(-sign*m[axis],-sign*m[6+axis])
    previous_heading = heading()
    previous_position = node.getPosition()
    yaw = length = 0.0
    k = 0
    print(f'Physical observer initialized: {timestep} ms',flush=True)
    print(f'Physical log: {path}',flush=True)
    with path.open('x',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        f.flush()
        while observer.step(timestep) != -1:
            x,y,z = node.getPosition()
            h = heading()
            yaw += math.atan2(math.sin(h-previous_heading),math.cos(h-previous_heading))
            length += math.hypot(x-previous_position[0],z-previous_position[2])
            previous_position = (x,y,z)
            previous_heading = h
            v = node.getVelocity()
            wall,c = clearance(x,z)
            #contact points include floor and marker contacts, not just walls
            try:
                contacts = len(node.getContactPoints(True))
            except (AttributeError,TypeError):
                contacts = -1
            writer.writerow([k,observer.getTime(),x,y,z,math.degrees(h),math.degrees(yaw),v[0],v[1],v[2],v[4],length,wall,c,int(c<=.001),contacts])
            f.flush()
            k += 1


if __name__ == '__main__':
    main()
