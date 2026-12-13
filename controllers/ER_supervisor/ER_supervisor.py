
from controller import Supervisor
from pathlib import Path
import sys
import json
import csv
import time
import os
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ERbotics'))

from TrainingProtocol import encode, drain, tick, validate_sample
from MazeGeometry import MazeGeometry, WALL_NAMES
from TrialEvaluator import TrialEvaluator
from FitnessFunction import FitnessFunction
from MLP import MLP
from DeepMLP import DeepMLP
from RNN import RNN
from CTRNN import CTRNN
from ExperimentRunner import run_experiment, atomic_json
from ValidateGenome import run_validation
from RobustnessEvaluation import run_robustness, rotated_pose


class SupervisorGA:
    """manages evolutionary experiments and evaluates robot navigation"""

    #keep trial state local to the execution loop
    def run_optimization(self):
        """initializes the simulation and executes the configured experiment"""

        robot = Supervisor()

        time_step = 32
        DT = .032

        if time_step % robot.getBasicTimeStep():
            raise RuntimeError('incompatible basic timestep')

        #initialize communication with the robot controller
        receiver = robot.getDevice('receiver')
        emitter = robot.getDevice('emitter')

        receiver.enable(time_step)

        robot_node = robot.getFromDef('Controller')
        marker = robot.getFromDef('Mark')

        if robot_node is None or marker is None:
            raise RuntimeError('missing robot or marker def')

        trans_field = robot_node.getField('translation')
        rot_field = robot_node.getField('rotation')

        START = [.007, 0, .35]

        ROT = [
            -.5773502691896258,
            .5773502691896258,
            .5773502691896258,
            2.09
        ]

        geometry = MazeGeometry()
        fitness = FitnessFunction()

        #use the configured output directory or create a timestamped directory
        output = Path(
            os.environ.get(
                'ER_RUN_DIR',
                str(
                    Path(__file__).resolve().parent
                    / time.strftime('RESULTS_%Y%m%d_%H%M%S')
                )
            )
        )

        output.mkdir(parents=True, exist_ok=True)

        poses = {}
        contact_stats = None
        walls = {}

        def find_walls():
            """locates the wall nodes used for diagnostic contact comparisons"""

            children = robot.getRoot().getField('children')

            for i in range(children.getCount()):
                child = children.getMFNode(i)
                field = child.getField('name')

                if field is not None:
                    for label, name in WALL_NAMES.items():
                        if field.getSFString() == name:
                            walls[label] = child

            if set(walls) != set(WALL_NAMES):
                raise RuntimeError('missing diagnostic walls')

        def compare(raw, x, z):
            """compares the accuracy and computational cost of three contact detectors"""

            #method a uses geometric classification of robot contact points
            t = time.perf_counter_ns()
            a = geometry.geometric_contact(raw)
            ta = time.perf_counter_ns() - t

            def points(n):
                return [
                    list(q.point)
                    for q in walls[n].getContactPoints(False)
                ]

            #method b compares contact coordinates against all walls
            t = time.perf_counter_ns()
            b = geometry.matched_walls(raw, points)
            tb = time.perf_counter_ns() - t

            #method c restricts physical contact comparisons to nearby walls
            t = time.perf_counter_ns()
            names = geometry.candidates(x, z, .01)
            c = geometry.matched_walls(raw, points, names)
            tc = time.perf_counter_ns() - t

            return a, dict(
                a_ns=ta,
                b_ns=tb,
                c_ns=tc,
                candidates=len(names),
                a_b_disagree=int(a != bool(b)),
                b_c_disagree=int(set(b) != set(c)),
                reference_contact=int(bool(b))
            )

        def step():
            """advances the simulation and records the state associated with each tick"""

            if robot.step(time_step) == -1:
                raise RuntimeError('simulation ended')

            now = tick(robot, DT)

            x, y, z = robot_node.getPosition()

            raw = [
                list(p.point)
                for p in robot_node.getContactPoints(True)
            ]

            #only perform the more expensive comparison during diagnostic trials
            if contact_stats is not None:
                contact, comparison = compare(raw, x, z)
            else:
                contact, comparison = (
                    geometry.geometric_contact(raw),
                    None
                )

            #associate the physical robot state with its telemetry tick
            poses[now] = (
                x,
                z,
                contact,
                robot_node.getVelocity()[4] * DT,
                comparison
            )

            #discard old poses to prevent the state history growing indefinitely
            for old in list(poses):
                if old < now - 16:
                    del poses[old]

            return list(drain(receiver))

        def wait(kind, trial):
            """waits for a specific response from the robot controller"""

            for _ in range(100):
                for p in step():
                    if p['trial'] == trial:

                        if p['kind'] == 'error':
                            raise RuntimeError(p['message'])

                        if p['kind'] == kind:
                            return p

            raise TimeoutError(f'trial {trial}: no {kind}')

        def send(kind, trial, **fields):
            """encodes and transmits a message to the robot controller"""

            emitter.send(encode(kind, trial, **fields))

        def evaluate(
            trial,
            maze,
            architecture,
            genome,
            limit,
            network_config=None,
            normalizer_config=None,
            detail=True,
            record_key=None,
            x_offset=0.,
            heading_offset=0.,
            mask_ground=False,
            cue_profile=None,
            cue_start=0
        ):
            """evaluates one controller in a maze and returns its performance and fitness"""

            #prepare a fresh controller with the requested genome and sensory configuration
            send(
                'prepare',
                trial,
                architecture=architecture,
                network=network_config or {},
                normalizer=normalizer_config or {},
                genome=genome.tolist(),
                mask_ground=mask_ground,
                cue_profile=cue_profile,
                cue_start=cue_start
            )

            ready = wait('ready', trial)

            if ready['genome_size'] != len(genome):
                raise RuntimeError('genome size mismatch')

            #configure marker visibility according to the selected maze
            marker.getField('translation').setSFVec3f([
                .01,
                -.1 if maze == 'A' else -.0249,
                .193
            ])

            #restore the robot pose while applying any requested perturbations
            trans_field.setSFVec3f([
                START[0] + x_offset,
                START[1],
                START[2]
            ])

            rot_field.setSFRotation(
                rotated_pose(ROT, heading_offset)
            )

            robot_node.resetPhysics()

            #allow the robot and sensors to settle before starting the trial
            for _ in range(32):
                step()

            x, _, z = robot_node.getPosition()

            initial = [x, z]

            evaluator = TrialEvaluator(
                'left' if maze == 'A' else 'right',
                limit=limit,
                start=(x, z)
            )

            send('start', trial)
            started = wait('started', trial)

            #construct a reference network to validate the initial neural state
            reference = {
                'MLP': MLP,
                'DeepMLP': DeepMLP,
                'RNN': RNN,
                'CTRNN': CTRNN
            }[
                'MLP' if architecture == 'BBR_DIAGNOSTIC' else architecture
            ](**(network_config or {}))

            if architecture != 'BBR_DIAGNOSTIC':
                reference.set_genome(genome)

            reference.reset()

            #verify that neural state does not carry over from a previous trial
            if not np.allclose(
                started['hidden'],
                reference.hidden,
                rtol=0,
                atol=1e-12
            ):
                raise RuntimeError('unexpected initial hidden state')

            if reference.continuous and not np.allclose(
                started['state'],
                reference.state,
                rtol=0,
                atol=1e-12
            ):
                raise RuntimeError('unexpected initial dynamical state')

            seq = 0
            idle = 0
            rows = []

            wall_start = time.perf_counter()

            while not evaluator.reason:
                packets = step()
                idle += 1

                for p in packets:

                    #ignore messages belonging to other trials
                    if p['trial'] != trial:
                        continue

                    if p['kind'] == 'error':
                        raise RuntimeError(p['message'])

                    if p['kind'] != 'sample':
                        continue

                    validate_sample(p, seq)

                    #ensure each telemetry sample matches the corresponding physical state
                    if (
                        p['tick'] != started['tick'] + seq + 1
                        or p['tick'] not in poses
                    ):
                        raise RuntimeError('telemetry timing mismatch')

                    x, z, contact, yaw, comparison = poses[p['tick']]

                    if comparison is not None:
                        for k, v in comparison.items():
                            contact_stats[k] = contact_stats.get(k, 0) + v

                    #validate the dimensions and numerical values of neural telemetry
                    if (
                        np.asarray(p['hidden']).shape != reference.hidden.shape
                        or not np.isfinite(p['hidden']).all()
                    ):
                        raise ValueError('invalid hidden telemetry')

                    if reference.continuous and (
                        np.asarray(p['state']).shape != reference.state.shape
                        or not np.isfinite(p['state']).all()
                    ):
                        raise ValueError('invalid state telemetry')

                    #update the trial measurements using synchronized robot data
                    evaluator.update(
                        x,
                        z,
                        contact,
                        *p['wheels'],
                        p['ps'],
                        yaw
                    )

                    #retain detailed telemetry only when requested
                    if detail:
                        rows.append(dict(
                            hidden=json.dumps(p['hidden']),
                            state=json.dumps(p['state']),
                            seq=seq,
                            tick=p['tick'],
                            x=x,
                            z=z,
                            contact=int(contact),
                            left=p['wheels'][0],
                            right=p['wheels'][1],
                            **{
                                f'ps{i}': v
                                for i, v in enumerate(p['ps'])
                            },
                            **{
                                f'gs{i}': v
                                for i, v in enumerate(p['gs'])
                            }
                        ))

                    seq += 1
                    idle = 0

                    if evaluator.reason:
                        break

                #terminate if the robot stops providing telemetry
                if idle > 100:
                    raise TimeoutError('telemetry timeout')

            #stop the robot before calculating the final trial results
            send('stop', trial)
            wait('stopped', trial)

            metrics = evaluator.metrics()
            score = fitness.score(metrics)

            if rows:
                trace = output / 'traces'
                trace.mkdir(exist_ok=True)

                path = trace / f'{record_key or trial}.csv'

                #write to a temporary file before replacing the final trace
                with path.with_suffix('.tmp').open(
                    'w',
                    newline=''
                ) as f:

                    w = csv.DictWriter(
                        f,
                        fieldnames=list(rows[0])
                    )

                    w.writeheader()
                    w.writerows(rows)

                os.replace(path.with_suffix('.tmp'), path)

            result = dict(
                trial=trial,
                maze=maze,
                architecture=architecture,
                start=initial,
                samples=seq,
                real_seconds=time.perf_counter() - wall_start,
                **metrics,
                **score
            )

            print(json.dumps(result), flush=True)

            return result

        try:
            #load the requested experiment configuration or the default pilot
            config_path = Path(
                os.environ.get(
                    'ER_CONFIG',
                    str(
                        Path(__file__).resolve().parents[2]
                        / 'ERbotics/configurations/pilot.json'
                    )
                )
            )

            config = json.loads(config_path.read_text())

            fitness = FitnessFunction(**config.get('fitness', {}))

            robot.simulationSetMode(
                Supervisor.SIMULATION_MODE_FAST
            )

            if config.get('mode') == 'diagnostic':
                find_walls()

                atomic_json(output / 'config.json', config)

                results = []

                models = {
                    'MLP': MLP,
                    'DeepMLP': DeepMLP,
                    'RNN': RNN,
                    'CTRNN': CTRNN
                }

                #compare contact detection across neural architectures and bbr
                for arch in (*models, 'BBR_DIAGNOSTIC'):

                    if arch in models:
                        genome = np.random.default_rng(42).uniform(
                            -.3,
                            .3,
                            models[arch]().genome_size
                        )
                    else:
                        genome = np.array([])

                    for maze in ('A', 'B'):
                        contact_stats = {}

                        key = f'{arch}_{maze}'

                        r = evaluate(
                            len(results) + 1,
                            maze,
                            arch,
                            genome,
                            60 if arch == 'BBR_DIAGNOSTIC' else 8,
                            record_key=key
                        )

                        r['contact_comparison'] = contact_stats
                        contact_stats = None

                        results.append(r)

                        atomic_json(output / (key + '.json'), r)

                atomic_json(
                    output / 'diagnostics.json',
                    results
                )

                atomic_json(
                    output / 'completed.json',
                    dict(trials=len(results))
                )

                print(
                    json.dumps(results, indent=2),
                    flush=True
                )

            elif config.get("mode") == "robustness":
                run_robustness(config, output, evaluate)

            elif config.get("mode") == "validation":
                run_validation(config, output, evaluate)

            else:
                run_experiment(config, output, evaluate)

            print('experiment completed:', output, flush=True)

            #managed experiments exit automatically so the launcher can continue
            if os.environ.get('ER_MANAGED') == '1':
                robot.simulationQuit(0)
            else:
                robot.simulationSetMode(
                    Supervisor.SIMULATION_MODE_PAUSE
                )

        except Exception as exc:
            print('experiment failed:', repr(exc), flush=True)

            #return a failure exit code so the launcher can detect failed experiments
            if os.environ.get('ER_MANAGED') == '1':
                robot.simulationQuit(1)
            else:
                robot.simulationSetMode(
                    Supervisor.SIMULATION_MODE_PAUSE
                )

            raise


if __name__ == "__main__":
    SupervisorGA().run_optimization()
