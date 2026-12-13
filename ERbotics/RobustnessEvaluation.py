
import csv
import math
import time
import itertools
import numpy as np
from pathlib import Path

from ExperimentRunner import atomic_json, read


def rotated_pose(rotation, degrees):
    """applies a heading offset to the original robot orientation"""

    #compose a world vertical rotation with the original robot orientation
    if degrees == 0:
        return list(rotation)

    #normalize the original rotation axis
    axis = np.asarray(rotation[:3], dtype=float)
    axis /= np.linalg.norm(axis)

    #convert the original axis-angle rotation into quaternion components
    w = math.cos(rotation[3] / 2)
    v = axis * math.sin(rotation[3] / 2)

    #construct a quaternion representing the requested vertical rotation
    a = math.radians(degrees) / 2

    u = np.array([0., math.sin(a), 0.])
    c = math.cos(a)

    #combine both rotations through quaternion multiplication
    q = c * w - np.dot(u, v)
    xyz = c * v + w * u + np.cross(u, v)

    norm = np.linalg.norm(xyz)

    #convert the combined quaternion back into axis-angle representation
    return [
        *(xyz / norm).tolist(),
        2 * math.atan2(norm, q)
    ]


def write_csv(path, rows):
    """writes a collection of result dictionaries to a csv file"""

    with path.open('w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(name, rows):
    """calculates navigation and collision statistics for a candidate genome"""

    #count collision free success over all trials including failures
    def rate(rs, clean=False):
        """calculates the proportion of successful or collision-free successful trials"""

        return sum(
            bool(r['S'])
            and (not clean or r['contact_seconds'] == 0)
            for r in rs
        ) / len(rs)

    #separate trial results according to the maze configuration
    a = [
        r for r in rows
        if r['maze'] == 'A'
    ]

    b = [
        r for r in rows
        if r['maze'] == 'B'
    ]

    #only successful trials contribute to the mean successful completion time
    times = [
        r['elapsed']
        for r in rows
        if r['S']
    ]

    return dict(
        candidate=name,
        trials=len(rows),

        success_a=rate(a),
        success_b=rate(b),
        success=rate(rows),

        clean_a=rate(a, True),
        clean_b=rate(b, True),
        collision_free_success=rate(rows, True),

        wrong_turn_rate=float(np.mean([
            r['wrong_turn'] for r in rows
        ])),

        timeout_rate=float(np.mean([
            r['reason'] == 'timeout' for r in rows
        ])),

        mean_contact=float(np.mean([
            r['contact_seconds'] for r in rows
        ])),

        contact_events=sum(
            r['contact_events'] for r in rows
        ),

        mean_success_time=float(np.mean(times)) if times else None,

        mean_path=float(np.mean([
            r['path'] for r in rows
        ])),

        min_clearance=min(
            r['min_clearance'] for r in rows
        )
    )


def run_robustness(config, directory, evaluate):
    """evaluates candidate genomes under varied conditions and ranks their robustness"""

    root = Path(directory)

    root.mkdir(parents=True, exist_ok=True)

    manifest = root / 'config.json'

    #prevent an existing evaluation from being resumed with different settings
    if manifest.exists() and read(manifest) != config:
        raise ValueError('configuration mismatch')

    atomic_json(manifest, config)

    all_rows = []
    ranking = []

    trial = 0

    #evaluate each candidate independently using the same configured test conditions
    for i, c in enumerate(config['candidates']):
        rows = []

        #generate every combination of maze, lateral offset, heading offset and repetition
        for j, (maze, x, h, rep) in enumerate(
            itertools.product(
                ('A', 'B'),
                config['x_offsets'],
                config['heading_offsets'],
                range(config['repetitions'])
            )
        ):
            trial += 1

            #construct a unique checkpoint identifier for the candidate and condition
            key = f'robust_{i:02d}_{j:03d}'

            path = root / (key + '.json')

            if path.exists():
                #reuse previously completed trials when resuming an evaluation
                r = read(path)

            else:
                #record the current trial for external progress monitoring
                atomic_json(
                    root / 'heartbeat.json',
                    dict(
                        key=key,
                        time=time.time()
                    )
                )

                #evaluate the candidate under the requested physical and sensory conditions
                r = evaluate(
                    trial,
                    maze,
                    c['architecture'],
                    np.asarray(c['genome']),
                    config['limit'],
                    c['network'],
                    c['normalizer'],
                    True,
                    key,
                    x_offset=x,
                    heading_offset=h,
                    mask_ground=c.get("mask_ground", False),
                    cue_profile=c.get("cue_profile"),
                    cue_start=c.get("cue_start", 0)
                )

                #associate the trial measurements with the candidate and test condition
                r.update(
                    candidate=c['name'],
                    x_offset=x,
                    heading_offset=h,
                    repetition=rep
                )

                atomic_json(path, r)

            rows.append(r)
            all_rows.append(r)

        #calculate the combined performance of the current candidate
        ranking.append(
            summarize(c['name'], rows)
        )

    #prioritize success in the weaker maze before considering overall performance
    #use collision-free success, wrong turns, contact duration and completion time as further criteria
    ranking.sort(
        key=lambda r: (
            -min(r['success_a'], r['success_b']),
            -r['success'],
            -min(r['clean_a'], r['clean_b']),
            -r['collision_free_success'],
            r['wrong_turn_rate'],
            r['mean_contact'],
            r['mean_success_time']
            if r['mean_success_time'] is not None
            else math.inf
        )
    )

    #save the candidate rankings and individual trial measurements
    atomic_json(
        root / 'ranking.json',
        ranking
    )

    write_csv(
        root / 'ranking.csv',
        ranking
    )

    write_csv(
        root / 'trials.csv',
        all_rows
    )

    #retrieve the original configuration of the highest-ranked candidate
    winner = next(
        c for c in config['candidates']
        if c['name'] == ranking[0]['candidate']
    )

    atomic_json(
        root / 'selected_genome.json',
        dict(
            **winner,
            robustness=ranking[0]
        )
    )

    #mark the evaluation as complete after all results have been saved
    atomic_json(
        root / 'completed.json',
        dict(trials=len(all_rows))
    )

    print(ranking, flush=True)
