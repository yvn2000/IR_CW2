
import argparse
import csv
import json
import re
import zipfile
import sys
from pathlib import Path
import numpy as np
import matplotlib

#use a non-interactive backend to generate graphs without opening windows
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from MazeGeometry import WALLS


def main():
    """generates graphs and summary statistics from completed evolutionary experiments"""

    parser = argparse.ArgumentParser()

    parser.add_argument('results', type=Path)

    args = parser.parse_args()

    source = args.results

    out = (
        Path(__file__).resolve().parent
        / ('GRAPHS_' + Path(__file__).stem)
        / source.stem
    )

    out.mkdir(parents=True, exist_ok=True)

    #support both compressed archives and ordinary results directories
    archive = zipfile.ZipFile(source) if source.is_file() else None

    try:
        if archive:
            names = archive.namelist()
        else:
            names = [
                p.relative_to(source).as_posix()
                for p in source.rglob('*')
                if p.is_file()
            ]

        #locate the experiment directory using its history file
        roots = [
            n[:-len('history.json')]
            for n in names
            if n.endswith('history.json')
        ]

        if len(roots) != 1:
            raise ValueError('expected exactly one experiment history')

        prefix = roots[0]

        names = {
            n[len(prefix):]
            for n in names
            if n.startswith(prefix)
        }

        def read(n):
            """reads a text file from the experiment directory or archive"""

            if archive:
                return archive.read(prefix + n).decode('utf-8-sig')

            return (source / (prefix + n)).read_text(
                encoding='utf-8-sig'
            )

        def load(n):
            """loads the contents of an experiment json file"""

            return json.loads(read(n))

        history = load('history.json')

        gs = np.array([
            h['generation'] for h in history
        ])

        config = load('config.json')

        populations = []
        scores = []
        individuals = []
        trials = []

        #collect the genomes, fitness values and trial records from every generation
        for g in gs:
            folder = f'generation_{g:04d}/'

            pop = np.asarray(
                load(folder + 'population.json')['population'],
                float
            )

            entries = sorted(
                load(folder + 'individuals.json'),
                key=lambda r: r['individual']
            )

            #verify that each fitness record corresponds to the correct genome
            if [r['individual'] for r in entries] != list(range(len(pop))):
                raise ValueError('population alignment error')

            populations.append(pop)

            scores.append(np.array([
                r['fitness'] for r in entries
            ]))

            for r in entries:
                individuals.append(dict(
                    generation=int(g),
                    **r
                ))

            #only load completed individual trial records
            for n in sorted(names):
                if (
                    n.startswith(folder)
                    and re.search(r'/g\d+_i\d+_[AB]_r\d+\.json$', n)
                ):
                    trials.append(load(n))

        if not trials:
            raise ValueError('no completed trial records')

        #ensure the recorded number of evaluations matches the experiment history
        if len(trials) != history[-1]['evaluations']:
            raise ValueError('trial count mismatch')

        def save(fig, name):
            """saves and closes a completed figure"""

            fig.tight_layout()

            fig.savefig(
                out / (name + '.png'),
                dpi=160,
                bbox_inches='tight'
            )

            plt.close(fig)

        def lines(name, keys, ylabel):
            """plots selected generation-level statistics as line graphs"""

            fig, ax = plt.subplots(figsize=(8, 4.5))

            for k in keys:
                ax.plot(
                    gs,
                    [h[k] for h in history],
                    marker='o',
                    label=k.replace('_', ' ')
                )

            ax.set(
                xlabel='generation',
                ylabel=ylabel
            )

            ax.legend()
            ax.grid(alpha=.2)

            save(fig, name)

        #plot the progression of fitness throughout evolution
        lines(
            '01_fitness',
            ['best', 'historical_best', 'mean', 'median', 'worst'],
            'fitness'
        )

        #visualize fitness variation using individual scores and standard deviation
        fig, ax = plt.subplots(figsize=(8, 4.5))

        mean = np.array([
            h['mean'] for h in history
        ])

        std = np.array([
            h['std'] for h in history
        ])

        ax.plot(
            gs,
            mean,
            label='mean'
        )

        ax.fill_between(
            gs,
            mean - std,
            mean + std,
            alpha=.2,
            label='mean ± SD'
        )

        for g, s in zip(gs, scores):
            ax.scatter(
                np.full(len(s), g),
                s,
                s=13,
                alpha=.6
            )

        ax.set(
            xlabel='generation',
            ylabel='fitness'
        )

        ax.legend()

        save(fig, '02_fitness_variation')

        #compare the fitness distributions of individual generations
        fig, ax = plt.subplots(figsize=(8, 4.5))

        ax.boxplot(
            scores,
            positions=gs
        )

        ax.set(
            xlabel='generation',
            ylabel='fitness'
        )

        save(fig, '03_fitness_distribution')

        #combine all genomes so every generation shares the same pca projection
        allpop = np.concatenate(populations)

        pca = PCA(n_components=2)

        xy = pca.fit_transform(allpop)

        allscores = np.concatenate(scores)

        if not np.isfinite(xy).all():
            raise ValueError('invalid PCA coordinates')

        #select up to six evenly spaced generations for convergence visualization
        indices = np.unique(
            np.linspace(
                0,
                len(gs) - 1,
                min(6, len(gs))
            ).round().astype(int)
        )

        #identify where each generation begins within the combined population
        offsets = np.r_[
            0,
            np.cumsum([len(p) for p in populations])
        ]

        #use a common fitness colour scale across every generation
        norm = Normalize(
            float(allscores.min()),
            float(allscores.max())
            if allscores.max() > allscores.min()
            else float(allscores.min() + 1)
        )

        fig, axes = plt.subplots(
            2 if len(indices) > 3 else 1,
            min(3, len(indices)),
            figsize=(11, 7 if len(indices) > 3 else 4),
            squeeze=False,
            layout='constrained'
        )

        #use shared coordinate boundaries to make population convergence comparable
        pad = np.maximum(
            np.ptp(xy, axis=0) * .08,
            .05
        )

        for ax, i in zip(axes.flat, indices):

            #retrieve the projected genomes belonging to the selected generation
            sl = slice(offsets[i], offsets[i + 1])

            sc = ax.scatter(
                *xy[sl].T,
                c=scores[i],
                norm=norm,
                cmap='viridis',
                s=35,
                edgecolors='black',
                linewidths=.3
            )

            ax.set(
                xlim=(
                    xy[:, 0].min() - pad[0],
                    xy[:, 0].max() + pad[0]
                ),
                ylim=(
                    xy[:, 1].min() - pad[1],
                    xy[:, 1].max() + pad[1]
                ),
                title=f'generation {gs[i]}',
                xlabel='PC1',
                ylabel='PC2'
            )

            ax.set_aspect(
                'equal',
                adjustable='box'
            )

        #hide unused subplot positions
        for ax in list(axes.flat)[len(indices):]:
            ax.set_visible(False)

        fig.colorbar(
            sc,
            ax=list(axes.flat)[:len(indices)],
            label='fitness',
            shrink=.8
        )

        #report how much genome variation is represented by the two components
        variance = float(
            pca.explained_variance_ratio_.sum()
        )

        fig.suptitle(
            f'common PCA projection — {variance:.1%} variance explained'
        )

        fig.savefig(
            out / '04_population_pca.png',
            dpi=160
        )

        plt.close(fig)

        #plot population diversity and other indicators of evolutionary convergence
        lines(
            '05_diversity',
            ['diversity'],
            'normalized pairwise distance'
        )

        lines(
            '06_boundary_fraction',
            ['boundary_fraction'],
            'fraction of genes'
        )

        lines(
            '07_unique',
            ['unique'],
            'unique genomes'
        )

        lines(
            '08_success',
            ['success_a', 'success_b', 'dual_success'],
            'success fraction'
        )

        #compare individual fitness across the two maze configurations
        fig, ax = plt.subplots(figsize=(8, 4.5))

        ax.scatter(
            [r['maze_a'] for r in individuals],
            [r['maze_b'] for r in individuals],
            c=[r['generation'] for r in individuals]
        )

        ax.set(
            xlabel='Maze A fitness',
            ylabel='Maze B fitness'
        )

        save(fig, '09_maze_balance')

        def grouped(name, keys, ylabel, transform=lambda r, k: r[k]):
            """plots mean trial-level measurements for each generation"""

            fig, ax = plt.subplots(figsize=(8, 4.5))

            for k in keys:
                values = []

                #calculate the mean transformed measurement for each generation
                for g in gs:
                    generation_values = [
                        transform(r, k)
                        for r in trials
                        if r['generation'] == g
                    ]

                    values.append(
                        np.mean(generation_values)
                    )

                ax.plot(
                    gs,
                    values,
                    marker='o',
                    label=str(k)
                )

            ax.set(
                xlabel='generation',
                ylabel=ylabel
            )

            ax.legend()

            save(fig, name)

        #identify the fitness components recorded by the configured fitness function
        grouped(
            '10_fitness_components',
            (
                [
                    'success',
                    'shaping',
                    'efficiency',
                    'contact',
                    'wrong',
                    'failure'
                ]
                + (
                    ['rotation']
                    if config.get('fitness', {}).get('variant') == 'F5'
                    else []
                )
            ),
            'mean weighted contribution',
            lambda r, k: r['terms'][
                (
                    [
                        'success',
                        'shaping',
                        'efficiency',
                        'contact',
                        'wrong',
                        'failure'
                    ]
                    + (
                        ['rotation']
                        if config.get('fitness', {}).get('variant') == 'F5'
                        else []
                    )
                ).index(k)
            ]
        )

        #plot movement, contact, duration and simulation throughput measurements
        for n, k, u in [
            ('11_path', 'path', 'm'),
            ('12_rotation', 'rotation', 'rad'),
            ('13_contact', 'contact_seconds', 's'),
            ('14_duration', 'elapsed', 's'),
            ('15_throughput', 'real_seconds', 'simulated s / wall s')
        ]:
            grouped(
                n,
                [k],
                u,
                (
                    lambda r, k: r['elapsed'] / r[k]
                )
                if k == 'real_seconds'
                else (
                    lambda r, k: r[k]
                )
            )

        #calculate cumulative wall-clock evaluation time across generations
        fig, ax = plt.subplots(figsize=(8, 4.5))

        ax.plot(
            gs,
            np.cumsum([
                sum(
                    r['real_seconds']
                    for r in trials
                    if r['generation'] == g
                )
                for g in gs
            ]),
            marker='o'
        )

        ax.set(
            xlabel='generation',
            ylabel='cumulative evaluation wall seconds'
        )

        save(fig, '16_runtime')

        #calculate the proportion of trials ending in each possible outcome
        grouped(
            '17_outcomes',
            ['success', 'wrong_goal', 'timeout'],
            'fraction of trials',
            lambda r, k: float(r['reason'] == k)
        )

        #select best paired genome and one wrong-goal example when available
        best = load('best_genome.json')

        selected = [
            r for r in trials
            if r['generation'] == best['generation']
            and r['individual'] == best['individual']
            and r['repetition'] == 0
        ]

        selected += [
            r for r in trials
            if r['reason'] == 'wrong_goal'
        ][:1]

        #remove duplicate trial selections using their unique keys
        selected = {
            r['key']: r for r in selected
        }

        trace_count = 0

        for key, r in selected.items():
            name = 'traces/' + key + '.csv'

            #skip trials whose detailed telemetry was not recorded
            if name not in names:
                continue

            rows = list(
                csv.DictReader(
                    read(name).splitlines()
                )
            )

            #convert recorded sample indices into simulated time
            t = (
                np.array([
                    int(v['seq']) for v in rows
                ]) + 1
            ) * .032

            def col(k):
                """extracts a numerical telemetry column as a numpy array"""

                return np.array([
                    float(v[k]) for v in rows
                ])

            #draw the maze walls and recorded robot trajectory
            fig, ax = plt.subplots(figsize=(6, 6))

            for a, b, c, d in WALLS.values():
                ax.add_patch(
                    Rectangle(
                        (a, c),
                        b - a,
                        d - c,
                        color='gray',
                        alpha=.5
                    )
                )

            ax.plot(
                col('x'),
                col('z'),
                lw=1
            )

            ax.scatter(
                col('x')[-1],
                col('z')[-1],
                marker='x',
                label='end'
            )

            ax.scatter(
                *r['start'],
                marker='o',
                label='start'
            )

            ax.set(
                xlim=(-.46, .47),
                ylim=(.46, -.46),
                aspect='equal',
                xlabel='x (m)',
                ylabel='z (m)',
                title=f"{key}: {r['reason']}"
            )

            ax.legend()

            save(fig, 'trajectory_' + key)

            #plot the commanded wheel velocities throughout the trial
            fig, ax = plt.subplots(figsize=(9, 4))

            ax.plot(
                t,
                col('left'),
                label='left'
            )

            ax.plot(
                t,
                col('right'),
                label='right'
            )

            ax.set(
                xlabel='time (s)',
                ylabel='wheel command (rad/s)'
            )

            ax.legend()

            save(fig, 'motors_' + key)

            #plot the three raw ground sensor readings
            fig, ax = plt.subplots(figsize=(9, 4))

            for k in ['gs0', 'gs1', 'gs2']:
                ax.plot(
                    t,
                    col(k),
                    label=k
                )

            ax.set(
                xlabel='time (s)',
                ylabel='raw ground sensor'
            )

            ax.legend()

            save(fig, 'ground_' + key)

            #plot internal neural activity when the corresponding telemetry is available
            for field in ['hidden', 'state']:
                if (
                    field not in rows[0]
                    or json.loads(rows[0][field]) is None
                ):
                    continue

                values = np.asarray([
                    json.loads(v[field])
                    for v in rows
                ])

                fig, ax = plt.subplots(figsize=(9, 4))

                ax.plot(t, values)

                ax.set(
                    xlabel='time (s)',
                    ylabel=field
                )

                save(fig, field + '_' + key)

            trace_count += 1

        def write_csv(name, records):
            """writes records using the combined set of available column names"""

            #preserve the first occurrence ordering of the csv columns
            keys = list(dict.fromkeys(
                k
                for r in records
                for k in r
            ))

            with (out / name).open(
                'w',
                newline='',
                encoding='utf-8'
            ) as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=keys
                )

                w.writeheader()
                w.writerows(records)

        #calculate collision-free success rates separately for each maze
        fig, ax = plt.subplots(figsize=(8, 4.5))

        for maze in ('A', 'B'):
            values = []

            for g in gs:
                generation_values = [
                    r['S'] and r['contact_seconds'] == 0
                    for r in trials
                    if r['generation'] == g
                    and r['maze'] == maze
                ]

                values.append(
                    np.mean(generation_values)
                )

            ax.plot(
                gs,
                values,
                label=maze
            )

        ax.set(
            xlabel='generation',
            ylabel='collision-free success rate',
            ylim=(0, 1)
        )

        ax.legend()

        save(fig, '30_collision_free_success')

        #export the underlying experimental data for further analysis
        write_csv('generations.csv', history)
        write_csv('trials.csv', trials)
        write_csv('individuals.csv', individuals)

        #associate each projected genome with its generation, individual and fitness
        pca_records = []

        for j, g in enumerate(gs):
            for i in range(len(scores[j])):
                pca_records.append(dict(
                    generation=int(g),
                    individual=i,
                    pc1=float(xy[offsets[j] + i, 0]),
                    pc2=float(xy[offsets[j] + i, 1]),
                    fitness=float(scores[j][i])
                ))

        write_csv('pca.csv', pca_records)

        #summarize the complete experiment and its evolutionary outcomes
        summary = dict(
            generations=len(gs),
            individuals=len(individuals),
            trials=len(trials),
            genome_size=allpop.shape[1],

            pca_variance=variance,

            pca_variance_components=(
                pca.explained_variance_ratio_.tolist()
            ),

            initial_diversity=history[0]['diversity'],
            final_diversity=history[-1]['diversity'],

            outcomes={
                k: sum(r['reason'] == k for r in trials)
                for k in ['success', 'wrong_goal', 'timeout']
            },

            sim_seconds=sum(
                r['elapsed'] for r in trials
            ),

            evaluation_wall_seconds=sum(
                r['real_seconds'] for r in trials
            ),

            selected_traces=trace_count,
            architecture=config.get('architecture'),
            best_fitness=best['fitness']
        )

        (out / 'summary.json').write_text(
            json.dumps(summary, indent=2)
        )

        print(json.dumps(summary, indent=2))
        print('graphs saved to', out)

    finally:
        #close the archive even if processing fails
        if archive:
            archive.close()


if __name__ == '__main__':
    main()
