
import argparse
import csv
import json
import sys
import zipfile
import io
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from MazeGeometry import MazeGeometry
from TrialEvaluator import TrialEvaluator
from FitnessFunction import FitnessFunction


def read(z, name):
    """reads a csv file directly from a zip archive"""

    return list(
        csv.DictReader(
            io.StringIO(z.read(name).decode('utf-8-sig'))
        )
    )


def main():
    """replays diagnostic recordings to validate fitness and contact detection"""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'archives',
        nargs='+',
        type=Path
    )

    args = parser.parse_args()

    out = (
        Path(__file__).resolve().parent
        / ('GRAPHS_' + Path(__file__).stem)
    )

    out.mkdir(exist_ok=True)

    results = []

    #initialize counters for each candidate wall search margin
    hybrid = {
        m: [0, 0, 0, 0]
        for m in (0, .005, .01, .02)
    }

    for archive in args.archives:
        with zipfile.ZipFile(archive) as z:

            #locate the diagnostic summary within the archive
            summaries = read(
                z,
                next(
                    n for n in z.namelist()
                    if n.endswith('/summary.csv')
                )
            )

            for s in summaries:

                #locate the recorded samples corresponding to the current trial
                name = next(
                    n for n in z.namelist()
                    if n.endswith(
                        '/' + s['test'] + '_' + s['mode'] + '.csv'
                    )
                )

                rows = read(z, name)

                #account for the different goal boundaries used by the diagnostic versions
                g = MazeGeometry(
                    .36 if 'expected_branch' in s else .33
                )

                target = s.get('expected_branch') or (
                    'left' if s['maze'] == 'A' else 'right'
                )

                #replay the original diagnostic horizon, not an invented 60-second continuation
                t = TrialEvaluator(
                    target,
                    limit=float(s['sim_seconds']),
                    geometry=g
                )

                for r in rows:
                    x = float(r['x'])
                    zz = float(r['z'])

                    raw = json.loads(r['raw_contacts'])

                    #verify that geometric contact detection reproduces the recorded result
                    a = g.geometric_contact(raw)

                    assert a == bool(int(r['wall_points'])), (
                        name,
                        r['step'],
                        'geometric mismatch'
                    )

                    #compare physical wall contacts when reference data is available
                    if 'wall_raw' in r:
                        wall = json.loads(r['wall_raw'])

                        ref = set(
                            g.matched_walls(
                                raw,
                                lambda n: wall.get(n, [])
                            )
                        )

                        assert ref == set(
                            filter(None, r['matched_walls'].split(';'))
                        ), (
                            name,
                            r['step'],
                            'reference mismatch'
                        )

                        #evaluate whether restricting the search to nearby walls loses contacts
                        for margin, c in hybrid.items():
                            candidates = g.candidates(x, zz, margin)

                            found = set(
                                g.matched_walls(
                                    raw,
                                    lambda n: wall.get(n, []),
                                    candidates
                                )
                            )

                            #accumulate sample counts, mismatches, queries and contact samples
                            c[0] += 1
                            c[1] += int(found != ref)
                            c[2] += len(candidates)
                            c[3] += int(bool(ref))

                    #reconstruct the trial using the recorded physical and sensory measurements
                    t.update(
                        x,
                        zz,
                        a,
                        float(r['left']),
                        float(r['right']),
                        [float(r[f'ps{i}']) for i in range(8)],
                        float(r['yaw_delta'])
                    )

                m = t.metrics()

                #verify that the replay reproduces the original trial outcome
                assert m['reason'] == s['reason'], (
                    name,
                    m['reason'],
                    s['reason']
                )

                assert m['contact_events'] == int(s['contact_events'])

                assert abs(
                    m['contact_seconds'] - float(s['contact_seconds'])
                ) < 1e-8

                #use common 60-second normalization for observed-prefix scores only
                m['limit'] = 60.

                result = dict(
                    archive=archive.name,
                    test=s['test'],
                    mode=s['mode'],
                    **m
                )

                #evaluate the same recorded behaviour using each fitness function
                for v in ('F1', 'F2', 'F3', 'F4'):
                    result[v] = FitnessFunction(v).score(m)['fitness']

                results.append(result)

                print(
                    s['test'],
                    s['mode'],
                    m['reason'],
                    f"Pmax={m['max_progress']:.4f} Pfinal={m['final_progress']:.4f}",
                    ' '.join(
                        f'{v}={result[v]:.3f}'
                        for v in ('F1', 'F2', 'F3', 'F4')
                    )
                )

    #save the reconstructed trial measurements and fitness comparisons
    with (out / 'replay.csv').open('w', newline='') as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(results[0])
        )

        w.writeheader()
        w.writerows(results)

    #save the accuracy and candidate wall query statistics for each margin
    with (out / 'hybrid.csv').open('w', newline='') as f:
        w = csv.writer(f)

        w.writerow([
            'margin_m',
            'steps',
            'wall_set_mismatches',
            'mean_candidate_walls',
            'contact_steps'
        ])

        for margin, (n, errors, queries, contacts) in hybrid.items():
            if n:
                w.writerow([
                    margin,
                    n,
                    errors,
                    queries / n,
                    contacts
                ])

                print(
                    'hybrid',
                    margin,
                    n,
                    errors,
                    queries / n,
                    contacts
                )

    print(
        'replay assertions passed:',
        len(results),
        'trials; output:',
        out
    )


if __name__ == '__main__':
    main()
