
import argparse
import json
import hashlib
import csv
from pathlib import Path
import numpy as np

from ExperimentRunner import atomic_json, read
from FitnessFunction import FitnessFunction


def select(source, count=3):
    """selects the highest-fitness unique genomes from a completed training experiment"""

    source = Path(source)

    #only select candidates from successfully completed training experiments
    if not (source / 'completed.json').exists():
        raise ValueError('training not complete')

    config = read(source / 'config.json')

    entries = []

    #collect evaluated genomes from every saved generation
    for folder in sorted(source.glob('generation_*')):
        pop = read(folder / 'population.json')['population']

        for row in read(folder / 'individuals.json'):
            i = row['individual']
            genome = pop[i]

            entries.append(dict(
                generation=int(folder.name.split('_')[-1]),
                individual=i,
                fitness=row['fitness'],
                genome=genome
            ))

    seen = set()
    candidates = []

    #consider genomes in descending order of training fitness
    for row in sorted(entries, key=lambda r: -r['fitness']):

        #convert the genome into a hashable tuple to detect duplicate candidates
        key = tuple(row['genome'])

        if key in seen:
            continue

        seen.add(key)
        candidates.append(row)

        #stop once the requested number of unique candidates has been selected
        if len(candidates) == count:
            break

    #retain the original training configuration for consistent validation
    return dict(
        mode='validation',
        architecture=config.get('architecture', 'MLP'),
        network=config.get('network', {}),
        normalizer=config.get('normalizer', {}),
        fitness=config.get('fitness', {}),
        limit=config.get('limit', 60),
        repetitions=3,
        candidates=candidates,
        source=str(source.resolve())
    )


def run_validation(config, directory, evaluate):
    """reevaluates selected genomes and ranks them using independent validation trials"""

    root = Path(directory)

    root.mkdir(parents=True, exist_ok=True)

    manifest = root / 'config.json'

    #prevent an existing validation experiment from being resumed with different settings
    if manifest.exists() and read(manifest) != config:
        raise ValueError('configuration mismatch')

    atomic_json(manifest, config)

    results = []

    trial = 0

    #use the same fitness configuration that was used during training
    fitness = FitnessFunction(**config['fitness'])

    for i, c in enumerate(config['candidates']):
        rows = []

        #evaluate each candidate repeatedly in both maze configurations
        for rep in range(config['repetitions']):
            for maze in ('A', 'B'):
                key = f'candidate_{i:03d}_{maze}_r{rep:03d}'

                path = root / (key + '.json')

                if path.exists():
                    #reuse completed validation trials when resuming
                    r = read(path)

                else:
                    trial += 1

                    import time

                    #record the current trial for external progress monitoring
                    atomic_json(
                        root / 'heartbeat.json',
                        dict(
                            key=key,
                            time=time.time()
                        )
                    )

                    #reevaluate the candidate with detailed telemetry enabled
                    r = evaluate(
                        trial,
                        maze,
                        config['architecture'],
                        np.asarray(c['genome']),
                        config['limit'],
                        config['network'],
                        config['normalizer'],
                        True,
                        key
                    )

                    atomic_json(path, r)

                rows.append(r)

        #separate validation results according to the maze configuration
        a = [
            r for r in rows
            if r['maze'] == 'A'
        ]

        b = [
            r for r in rows
            if r['maze'] == 'B'
        ]

        #calculate the proportion of successful trials in each maze
        sa = float(np.mean([
            r['S'] for r in a
        ]))

        sb = float(np.mean([
            r['S'] for r in b
        ]))

        #record training fitness alongside independently measured validation performance
        results.append(dict(
            candidate=i,
            generation=c['generation'],
            individual=c['individual'],
            training_fitness=c['fitness'],

            success_a=sa,
            success_b=sb,

            validation_fitness=fitness.aggregate(
                [r['fitness'] for r in a],
                [r['fitness'] for r in b]
            ),

            mean_progress=float(np.mean([
                r['P'] for r in rows
            ])),

            #measure progress in the weaker maze to identify uneven performance
            min_maze_progress=min(
                float(np.mean([
                    r['P'] for r in a
                ])),
                float(np.mean([
                    r['P'] for r in b
                ]))
            ),

            #count successful trials without wall contact across both mazes
            collision_free_success=float(np.mean([
                r['S'] and r['contact_seconds'] == 0
                for r in rows
            ])),

            min_collision_free_success=min(
                float(np.mean([
                    r['S'] and r['contact_seconds'] == 0
                    for r in a
                ])),
                float(np.mean([
                    r['S'] and r['contact_seconds'] == 0
                    for r in b
                ]))
            ),

            timeout_rate=float(np.mean([
                r['reason'] == 'timeout'
                for r in rows
            ])),

            mean_contact=float(np.mean([
                r['contact_seconds']
                for r in rows
            ])),

            wrong_turn_rate=float(np.mean([
                r['wrong_turn']
                for r in rows
            ])),

            #only successful trials contribute to the mean completion time
            mean_success_time=(
                float(np.mean([
                    r['elapsed']
                    for r in rows
                    if r['S']
                ]))
                if any(r['S'] for r in rows)
                else None
            )
        ))

    #use navigation success as the primary selection criterion when success is observed
    if any(
        r['success_a'] + r['success_b'] > 0
        for r in results
    ):
        #prioritize reliable performance in both mazes before considering fitness
        results.sort(
            key=lambda r: (
                -min(r['success_a'], r['success_b']),
                -(r['success_a'] + r['success_b']),
                -r['min_collision_free_success'],
                -r['collision_free_success'],
                r['wrong_turn_rate'],
                r['mean_contact'],
                -r['validation_fitness']
            )
        )

    else:
        #fall back to validation fitness when no candidate reaches a correct goal
        results.sort(
            key=lambda r: (
                -r['validation_fitness'],
                r['mean_contact']
            )
        )

    #distinguish candidates with observed success in both mazes from fallback selections
    atomic_json(
        root / 'selection_status.json',
        dict(
            status=(
                'observed_success_both_mazes'
                if min(
                    results[0]['success_a'],
                    results[0]['success_b']
                ) > 0
                else 'best_available_candidate'
            )
        )
    )

    atomic_json(
        root / 'ranking.json',
        results
    )

    #save the highest-ranked genome with its network configuration and validation metrics
    winner = results[0]

    atomic_json(
        root / 'selected_genome.json',
        dict(
            **config['candidates'][winner['candidate']],
            architecture=config['architecture'],
            network=config['network'],
            normalizer=config['normalizer'],
            validation=winner
        )
    )

    #export the candidate rankings in csv format for further analysis
    with (root / 'ranking.csv').open('w', newline='') as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(winner)
        )

        w.writeheader()
        w.writerows(results)

    #record completion only after all validation results have been saved
    atomic_json(
        root / 'completed.json',
        dict(
            trials=len(config['candidates']) * 2 * config['repetitions']
        )
    )

    print(json.dumps(results, indent=2), flush=True)

    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()

    #allow candidate selection to be performed independently from the campaign launcher
    p.add_argument('source')
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--output', required=True)

    a = p.parse_args()

    if a.count < 1:
        p.error('count must be positive')

    atomic_json(
        a.output,
        select(a.source, a.count)
    )
