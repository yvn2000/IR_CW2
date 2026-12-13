
import json
import os
import time
import hashlib
import csv
from pathlib import Path
import numpy as np

from GeneticAlgorithm import GeneticAlgorithm, GAConfig
from FitnessFunction import FitnessFunction
from MLP import MLP
from DeepMLP import DeepMLP
from RNN import RNN
from CTRNN import CTRNN


def atomic_json(path, data):
    """writes a json file atomically to protect saved results from interruptions"""

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    #write to a temporary file before replacing the destination
    tmp = path.with_suffix(path.suffix + '.tmp')

    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, allow_nan=False)

        #flush buffered data and synchronize it with the storage device
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def read(path):
    """loads the contents of a saved json file"""

    return json.loads(
        path.read_text(encoding='utf-8')
    )


def run_experiment(config, directory, evaluate):
    """runs or resumes an evolutionary experiment using saved generation and trial records"""

    root = Path(directory)

    root.mkdir(parents=True, exist_ok=True)

    #retrieve the requested neural network architecture and configuration
    arch = config.get('architecture', 'MLP')
    net = config.get('network', {})

    model = {
        'MLP': MLP,
        'DeepMLP': DeepMLP,
        'RNN': RNN,
        'CTRNN': CTRNN
    }[arch](**net)

    #verify compatibility with the robot sensors and wheel motors
    if model.n_inputs != 11 or model.n_outputs != 2:
        raise ValueError('expected 11 inputs and 2 outputs')

    #continuous neural dynamics must use the same timestep as the simulation
    if model.continuous and model.dt != .032:
        raise ValueError('ctrnn timestep mismatch')

    ga = GeneticAlgorithm(
        model.genome_size,
        GAConfig(**config.get('ga', {}))
    )

    fitness = FitnessFunction(
        **config.get('fitness', {})
    )

    reps = config.get('repetitions', 1)
    limit = config.get('limit', 60)

    if (
        not isinstance(reps, int)
        or reps < 1
        or not 0 < limit <= 60
    ):
        raise ValueError('invalid trial configuration')

    manifest = root / 'config.json'

    #prevent an existing experiment from being resumed with different parameters
    if manifest.exists() and read(manifest) != config:
        raise ValueError('configuration mismatch')

    atomic_json(manifest, config)

    #immutable generation snapshots and trial records are the recovery source
    trial_id = 0
    best = None
    history = []

    #evaluate generation zero and every subsequent generation through the fixed stopping budget
    for g in range(ga.config.final_generation + 1):
        folder = root / f'generation_{g:04d}'

        folder.mkdir(exist_ok=True)

        snapshot = folder / 'population.json'

        if snapshot.exists():
            #restore the population and genetic algorithm state from the checkpoint
            saved = read(snapshot)

            population = np.asarray(saved['population'])

            ga.restore(saved['ga'])

            records = saved['reproduction']

        else:
            if g == 0:
                #initialize the first population without reproduction records
                population = ga.initialize()
                records = [None] * len(population)

            else:
                #generate the next population using the previous generation's fitness values
                population, records = ga.reproduce(
                    population,
                    scores
                )

            #save the population before evaluating any of its individuals
            atomic_json(
                snapshot,
                dict(
                    population=population.tolist(),
                    ga=ga.state(),
                    reproduction=records
                )
            )

        #verify that the restored or newly generated population is valid
        if (
            ga.generation != g
            or population.shape != (
                ga.config.population_size,
                model.genome_size
            )
            or not np.isfinite(population).all()
            or np.any(abs(population) > 1)
        ):
            raise ValueError('invalid population checkpoint')

        scores = []
        individuals = []

        for i, genome in enumerate(population):
            results = []

            #evaluate every genome in both mazes including copied elites
            for maze in ('A', 'B'):
                for rep in range(reps):

                    #construct a unique identifier for the current trial
                    key = f'g{g:04d}_i{i:04d}_{maze}_r{rep:03d}'

                    path = folder / f'{key}.json'

                    if path.exists():
                        #reuse completed trial results instead of evaluating them again
                        result = read(path)

                    else:
                        trial_id += 1

                        #record the current trial so the managed launcher can monitor progress
                        atomic_json(
                            root / 'heartbeat.json',
                            dict(
                                key=key,
                                time=time.time()
                            )
                        )

                        #evaluate the genome and record detailed telemetry when requested
                        result = evaluate(
                            trial_id,
                            maze,
                            arch,
                            genome,
                            limit,
                            net,
                            config.get('normalizer', {}),
                            (
                                config.get('detail', 'none') == 'all'
                                or (
                                    config.get('detail') == 'sample'
                                    and i == 0
                                    and rep == 0
                                    and g in (0, ga.config.final_generation)
                                )
                            ),
                            key
                        )

                        #associate the evaluation results with their evolutionary identifiers
                        result.update(
                            generation=g,
                            individual=i,
                            repetition=rep,
                            key=key
                        )

                        atomic_json(path, result)

                        #inject a single managed-process failure after a durable trial commit
                        fault = os.environ.get('ER_TEST_INTERRUPT_AFTER')

                        marker = root / 'injected_failure.json'

                        if (
                            os.environ.get('ER_MANAGED') == '1'
                            and fault
                            and trial_id == int(fault)
                            and not marker.exists()
                        ):
                            atomic_json(
                                marker,
                                dict(
                                    key=key,
                                    committed=trial_id
                                )
                            )

                            raise RuntimeError(
                                'intentional recovery test after committed trial'
                            )

                    #ensure the checkpoint belongs to the requested trial and maze
                    if (
                        result['key'] != key
                        or result['maze'] != maze
                    ):
                        raise ValueError('trial checkpoint mismatch')

                    results.append(result)

            #separate fitness values according to the maze configuration
            a = [
                r['fitness']
                for r in results
                if r['maze'] == 'A'
            ]

            b = [
                r['fitness']
                for r in results
                if r['maze'] == 'B'
            ]

            #calculate the combined fitness used for evolutionary selection
            score = fitness.aggregate(a, b)

            scores.append(score)

            #record individual fitness, maze performance and reproduction information
            entry = dict(
                individual=i,
                fitness=score,
                maze_a=float(np.mean(a)),
                maze_b=float(np.mean(b)),

                success_a=float(np.mean([
                    r['S']
                    for r in results
                    if r['maze'] == 'A'
                ])),

                success_b=float(np.mean([
                    r['S']
                    for r in results
                    if r['maze'] == 'B'
                ])),

                dual_success=all(
                    r['S'] for r in results
                ),

                reproduction=records[i]
            )

            individuals.append(entry)

            #retain the highest-fitness genome encountered throughout evolution
            if best is None or score > best['fitness']:
                best = dict(
                    generation=g,
                    individual=i,
                    fitness=score,
                    genome=genome.tolist(),
                    architecture=arch,
                    network=net,
                    normalizer=config.get('normalizer', {}),
                    metrics=entry
                )

        #calculate population-level fitness and diversity statistics
        stats = ga.statistics(population, scores)

        #include navigation success rates and the cumulative evaluation count
        stats.update(
            generation=g,
            historical_best=best['fitness'],

            success_a=float(np.mean([
                r['success_a'] for r in individuals
            ])),

            success_b=float(np.mean([
                r['success_b'] for r in individuals
            ])),

            dual_success=float(np.mean([
                r['dual_success'] for r in individuals
            ])),

            evaluations=(g + 1) * len(population) * 2 * reps
        )

        history.append(stats)

        #save the completed generation and updated evolutionary history
        atomic_json(
            folder / 'individuals.json',
            individuals
        )

        atomic_json(
            root / 'history.json',
            history
        )

        atomic_json(
            root / 'best_genome.json',
            best
        )

        print(json.dumps(stats), flush=True)

    #mark the experiment as complete only after all generations have been evaluated
    atomic_json(
        root / 'completed.json',
        dict(
            generations=len(history),
            trials=history[-1]['evaluations']
        )
    )

    return history
