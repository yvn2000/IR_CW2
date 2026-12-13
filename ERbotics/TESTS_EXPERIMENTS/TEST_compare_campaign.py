
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib

#use a non-interactive backend to generate graphs without opening windows
matplotlib.use('Agg')

import matplotlib.pyplot as plt


root = Path(sys.argv[1])

out = (
    Path(__file__).resolve().parent
    / ('GRAPHS_' + Path(__file__).stem)
    / root.name
)

out.mkdir(parents=True, exist_ok=True)


def read(p):
    """loads and returns the contents of a json file"""

    return json.loads(p.read_text())


rows = []

#collect the highest-ranked candidate from each completed validation run
for run in sorted(root.iterdir()):

    if not (run / 'ranking.json').exists():
        continue

    cfg = read(run / 'config.json')

    #locate the corresponding training run
    source = Path(cfg['source'])
    training = root / source.name

    if not (training / 'config.json').exists():
        continue

    tc = read(training / 'config.json')

    best = read(run / 'ranking.json')[0]

    #combine training configuration details with validation results
    rows.append(dict(
        run=training.name,
        group=training.name.rsplit('_seed', 1)[0],
        seed=tc['ga']['seed'],
        architecture=tc.get('architecture', 'MLP'),
        fitness=tc['fitness']['variant'],
        **best
    ))

if not rows:
    raise ValueError('no completed validation runs')


#collect all unique csv column names while preserving their first occurrence
with (out / 'validation_comparison.csv').open('w', newline='') as f:
    fieldnames = []

    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)

    w = csv.DictWriter(f, fieldnames=fieldnames)

    w.writeheader()
    w.writerows(rows)


#generate a separate comparison graph for each validation metric
for metric in (
    'success_a',
    'success_b',
    'min_maze_progress',
    'mean_contact',
    'wrong_turn_rate',
    'mean_success_time',
    'collision_free_success',
    'min_collision_free_success',
    'timeout_rate'
):
    #group runs belonging to the same configuration across different seeds
    groups = set()

    for r in rows:
        groups.add(r['group'])

    groups = sorted(groups)

    #increase the figure width according to the number of experiment groups
    fig, ax = plt.subplots(
        figsize=(max(8, len(groups) * .55), 5)
    )

    for i, g in enumerate(groups):
        values = []

        for r in rows:
            if r['group'] == g and r.get(metric) is not None:
                values.append(r[metric])

        if values:
            #display individual validation results as scatter points
            ax.scatter(
                [i] * len(values),
                values
            )

            #display the group mean as a horizontal black line
            ax.plot(
                [i - .2, i + .2],
                [np.mean(values)] * 2,
                color='black'
            )

    ax.set_xticks(
        range(len(groups)),
        groups,
        rotation=70,
        ha='right'
    )

    ax.set_ylabel(metric)

    fig.tight_layout()

    fig.savefig(
        out / (metric + '.png'),
        dpi=150
    )

    #release the figure before generating the next graph
    plt.close(fig)


print('validated runs', len(rows), 'output', out)
