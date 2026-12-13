
from pathlib import Path
import argparse
import json
import zipfile
import tempfile

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


APPROACHES = ['BBR', 'ER', 'NR']

COLORS = ['#438765', '#5475c4', '#d78048']

CONDITIONS = [
    'nominal',
    'left',
    'right',
    'heading_negative',
    'heading_positive',
    'random_heading'
]

LABELS = [
    'Nominal',
    '−10 mm',
    '+10 mm',
    '−5°',
    '+5°',
    'Random ±5°'
]


def plot(run, out):
    """generates comparative performance graphs and trajectory visualizations from a completed task 4 campaign"""

    #read the completed campaign rather than mixing pilot and final trials
    df = pd.read_csv(run / 'trials.csv')

    config = json.loads(
        (run / 'config.json').read_text()
    )

    #verify that the recorded trials match the planned and completed trial counts
    assert len(df) == len(config['plan']) == json.loads(
        (run / 'completed.json').read_text()
    )['trials']

    assert df.trial.is_unique

    #combine individual controlled perturbations into one comparison group
    df['group'] = df.condition.where(
        df.condition.isin(['nominal', 'random_heading']),
        'controlled'
    )

    out.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        out / 'trial_metrics.csv',
        index=False
    )

    def save(fig, name):
        """saves a graph using consistent output settings and closes the figure"""

        fig.savefig(
            out / (name + '.png'),
            dpi=240,
            bbox_inches='tight',
            facecolor='white'
        )

        plt.close(fig)

    #compare navigation success, collision-free success and wrong-turn rates
    for metric, name, title in [
        ('success', 'success', 'Navigation success'),
        ('clean_success', 'clean_success', 'Collision-free success'),
        ('wrong_turn', 'wrong_turn', 'Wrong-turn rate')
    ]:

        fig, ax = plt.subplots(
            figsize=(9, 4.5)
        )

        for j, (a, c) in enumerate(zip(APPROACHES, COLORS)):

            groups = []

            #separate trials by approach and perturbation group
            for g in [
                'nominal',
                'controlled',
                'random_heading'
            ]:

                groups.append(
                    df[
                        (df.approach == a)
                        & (df.group == g)
                    ]
                )

            vals = [
                100 * s[metric].mean()
                for s in groups
            ]

            bars = ax.bar(
                np.arange(3) + (j - 1) * .25,
                vals,
                .24,
                color=c,
                label=a
            )

            #display both the percentage and underlying trial count
            ax.bar_label(
                bars,
                labels=[
                    f'{v:.1f}%\n({int(s[metric].sum())}/{len(s)})'
                    for v, s in zip(vals, groups)
                ],
                fontsize=8,
                padding=3
            )

        ax.set(
            xticks=range(3),
            xticklabels=[
                'Nominal',
                'Controlled perturbations',
                'Random heading'
            ],
            ylabel='Trials (%)',
            ylim=(0, 120),
            title=title
        )

        ax.legend(
            ncol=3,
            loc='upper center'
        )

        ax.grid(
            axis='y',
            alpha=.2
        )

        save(fig, name)

    #compare success rates for individual starting conditions and maze configurations
    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    groups = []

    for a in APPROACHES:

        for m in ['A', 'B']:

            groups.append(
                df[
                    (df.approach == a)
                    & (df.maze == m)
                ]
            )

    vals = np.array([
        [
            100 * g[g.condition == c].success.mean()
            for c in CONDITIONS
        ]
        for g in groups
    ])

    im = ax.imshow(
        vals,
        vmin=0,
        vmax=100,
        cmap='RdYlGn',
        aspect='auto'
    )

    #annotate each heatmap cell with its success percentage and trial count
    for i, g in enumerate(groups):

        for j, c in enumerate(CONDITIONS):

            s = g[g.condition == c]

            ax.text(
                j,
                i,
                f'{vals[i, j]:g}%\n{int(s.success.sum())}/{len(s)}',
                ha='center',
                va='center',
                fontsize=9
            )

    ax.set(
        xticks=range(6),
        xticklabels=LABELS,
        yticks=range(6),
        yticklabels=[
            f'{a} – {m}'
            for a in APPROACHES
            for m in ['A', 'B']
        ],
        title='Success by starting condition and maze'
    )

    fig.colorbar(
        im,
        ax=ax,
        label='Success (%)'
    )

    save(fig, 'condition_heatmap')

    #compare navigation efficiency, clearance, computational cost and contact duration
    for metric, label, successful, scale in [
        ('elapsed', 'Completion time (s)', True, 1),
        ('path', 'Path length (m)', True, 1),
        ('wheel_effort', 'Commanded wheel-motion effort (rad)', True, 1),
        ('min_clearance', 'Minimum estimated clearance (mm)', False, 1000),
        ('mean_update_us', 'Mean controller update (µs)', False, 1),
        ('contact_seconds', 'Wall contact duration (s)', False, 1)
    ]:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        data = []

        #evaluate completion efficiency using successful trials and other metrics using all trials
        for a in APPROACHES:

            data.append(
                df[
                    (df.approach == a)
                    & ((df.success == 1) if successful else True)
                ][metric] * scale
            )

        bp = ax.boxplot(
            data,
            patch_artist=True,
            showmeans=True
        )

        for patch, c in zip(bp['boxes'], COLORS):

            patch.set_facecolor(c)
            patch.set_alpha(.65)

        ax.set(
            xticks=[1, 2, 3],
            xticklabels=[
                f'{a}\n(n={len(d)})'
                for a, d in zip(APPROACHES, data)
            ],
            ylabel=label,
            title='Successful trials only' if successful else 'All trials'
        )

        ax.grid(
            axis='y',
            alpha=.2
        )

        #zero clearance separates positive clearance from estimated overlap
        if metric == 'min_clearance':

            ax.axhline(
                0,
                color='black',
                ls='--',
                lw=.8
            )

        save(fig, metric)

    #use the exact maze rectangles from the evaluated geometry
    walls = [
        (-.452842, .447158, -.272401, -.212401),
        (-.447842, -.417842, -.452401, .447599),
        (.422158, .452158, -.452401, .447599),
        (-.452842, .447158, .422599, .452599),
        (-.095, -.045, -.077, .423),
        (.062, .112, -.069, .431),
        (-.444, -.044, -.107401, -.057401),
        (.061, .461, -.107401, -.057401),
        (-.452842, .447158, -.447401, -.417401)
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11, 8),
        sharex=True,
        sharey=True
    )

    selected = []

    #create a trajectory comparison for each approach and maze combination
    for i, m in enumerate(['A', 'B']):

        for j, (a, c) in enumerate(zip(APPROACHES, COLORS)):

            ax = axes[i, j]

            g = df[
                (df.approach == a)
                & (df.maze == m)
            ]

            ok = g[g.success == 1]

            #select the successful trial whose path length is closest to the median
            if len(ok):

                representative = (
                    ok.path - ok.path.median()
                ).abs().idxmin()

            else:

                representative = None

            #draw the maze walls using their recorded geometric boundaries
            for x0, x1, z0, z1 in walls:

                ax.add_patch(
                    Rectangle(
                        (x0, z0),
                        x1 - x0,
                        z1 - z0,
                        color='#b7b7b7',
                        zorder=0
                    )
                )

            #overlay every recorded trajectory and emphasize the representative successful trial
            for idx, r in g.iterrows():

                t = pd.read_csv(
                    run / 'traces' / f'trial_{int(r.trial):03d}.csv'
                )

                #include the initial robot position before the first recorded movement sample
                x = np.r_[r.start_x, t.x]
                z = np.r_[r.start_z, t.z]

                ax.plot(
                    x,
                    z,
                    color=c if r.success else '#c62e35',
                    alpha=.95 if idx == representative else .15,
                    lw=2 if idx == representative else .7,
                    zorder=3 if idx == representative else 1
                )

                if idx == representative:

                    selected.append(
                        dict(
                            approach=a,
                            maze=m,
                            trial=int(r.trial),
                            path=r.path,
                            condition=r.condition
                        )
                    )

            #mark the correct and incorrect goal boundaries
            for sign in [-1, 1]:

                ax.plot(
                    [sign * .36] * 2,
                    [-.212401, -.107401],
                    ls='--',
                    color='green' if (sign == -1) == (m == 'A') else 'red',
                    lw=1.2
                )

            #display the black marker only for maze b
            if m == 'B':

                ax.add_patch(
                    Rectangle(
                        (-.045, .153),
                        .11,
                        .08,
                        color='black',
                        alpha=.45,
                        zorder=.5
                    )
                )

            ax.set(
                title=f'{a} – Maze {m} ({int(g.success.sum())}/{len(g)})',
                xlim=(-.47, .47),
                ylim=(.46, -.29),
                aspect='equal'
            )

            ax.set_xlabel('x (m)')
            ax.set_ylabel('z (m)')

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color='#555',
                lw=2,
                label='Median-path successful trial'
            ),

            Line2D(
                [0],
                [0],
                color='#555',
                alpha=.25,
                label='Other successful trials'
            ),

            Line2D(
                [0],
                [0],
                color='#c62e35',
                label='Unsuccessful trials'
            )
        ],
        loc='lower center',
        ncol=3
    )

    fig.tight_layout(
        rect=(0, .05, 1, 1)
    )

    save(fig, 'trajectories')

    #record the selected representative trials for reproducibility
    pd.DataFrame(selected).to_csv(
        out / 'representative_trials.csv',
        index=False
    )

    print(f'{len(df)} trials; figures saved to {out}')


if __name__ == '__main__':

    p = argparse.ArgumentParser()

    p.add_argument(
        'results',
        type=Path
    )

    args = p.parse_args()

    out = Path(__file__).resolve().parent / (
        'GRAPHS_' + Path(__file__).stem
    )

    #support both archived campaign results and extracted result directories
    if args.results.is_file():

        with tempfile.TemporaryDirectory() as tmp:

            with zipfile.ZipFile(args.results) as z:
                z.extractall(tmp)

            #require exactly one completed campaign within the archive
            runs = list(
                Path(tmp).rglob('completed.json')
            )

            assert len(runs) == 1

            plot(
                runs[0].parent,
                out
            )

    else:

        plot(
            args.results,
            out
        )
