
from pathlib import Path
import sys
import csv

import numpy as np


root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))

from NeuroboticsSNN import NeuroboticsSNN


#synthetic inputs for component checks only
clear = np.full(8, 67.19)

right = clear.copy()
right[1:3] = 800

left = clear.copy()
left[5:7] = 800

junction = clear.copy()
junction[[0, 7]] = 800

white = [846] * 3
black = [300] * 3

rows = []
summary = []


def run(snn, name, stages, expected=None):
    """evaluates the complete snn using synthetic sensor sequences and component-level validation checks"""

    records = []

    #simulate each stage using its corresponding sensor readings
    for stage, length, ps, gs in stages:

        for _ in range(length):

            l, r, d = snn.step(ps, gs)

            row = dict(
                trial=name,
                stage=stage,
                step=len(records),
                left=l,
                right=r
            )

            #record internal neural activity alongside the wheel commands
            for key in (
                'spikes',
                'potentials',
                'currents',
                'sensory_spikes',
                'normalized'
            ):

                row.update({
                    f'{key}_{k}': v
                    for k, v in d[key].items()
                })

            records.append(row)

    rows.extend(records)

    def spikes(n, subset=records):
        """counts the recorded spikes produced by a specified neuron"""

        return sum(
            r['spikes_' + n]
            for r in subset
        )

    def tail(stage):
        """retrieves the final forty samples of a specified simulation stage"""

        return [
            r for r in records
            if r['stage'] == stage
        ][-40:]

    def wheels(stage):
        """calculates the mean wheel velocities over the final samples of a stage"""

        a = tail(stage)

        return (
            np.mean([r['left'] for r in a]),
            np.mean([r['right'] for r in a])
        )

    checks = {}

    #verify baseline forward movement
    l, r = wheels('baseline')

    checks['baseline'] = bool(
        np.allclose([l, r], 3.14, atol=.01)
    )

    #verify that all wheel commands remain within the motor limits
    checks['bounded'] = all(
        abs(q[k]) <= 6.28 + 1e-9
        for q in records
        for k in ('left', 'right')
    )

    #verify that all recorded numerical values are finite
    checks['finite'] = all(
        np.isfinite(v)
        for q in records
        for k, v in q.items()
        if k not in ('trial', 'stage')
    )

    if expected is None:

        #validate obstacle avoidance independently of junction turning
        for stage, sign in [
            ('right_obstacle', 1),
            ('left_obstacle', -1)
        ]:

            l, r = wheels(stage)

            checks[stage] = bool(
                sign * (r - l) > .314
            )

        #obstacle avoidance should not activate the junction turning circuit
        checks['no_turn'] = (
            spikes('TURN_L') + spikes('TURN_R') == 0
        )

        #memory and turn completion neurons should remain inactive
        checks['no_memory'] = all(
            spikes(n) == 0
            for n in ('M1', 'M2', 'M3', 'TURN_DONE')
        )

    else:

        other = 'R' if expected == 'L' else 'L'

        #identify every timestep during which the expected turning neuron fires
        active = [
            i for i, q in enumerate(records)
            if q['spikes_TURN_' + expected]
        ]

        #verify that only the expected turning direction is activated
        checks['correct_turn'] = (
            bool(active)
            and spikes('TURN_' + other) == 0
        )

        #verify that turning occurs as one uninterrupted sequence of spikes
        checks['single_turn'] = (
            bool(active)
            and all(
                b - a == 1
                for a, b in zip(active, active[1:])
            )
        )

        #verify the expected turn duration and reset spike timing
        checks['turn_timing'] = (
            len(active) == 23
            and records[active[-1]]['spikes_RESET_' + expected] == 1
        )

        #verify that only the expected timer neuron fires once
        checks['single_timer'] = (
            spikes('TIMER_' + expected) == 1
            and spikes('TIMER_' + other) == 0
        )

        #verify that only the expected reset neuron fires once
        checks['single_reset'] = (
            spikes('RESET_' + expected) == 1
            and spikes('RESET_' + other) == 0
        )

        #prevent turning before the junction stimulus is introduced
        checks['no_premature_turn'] = not any(
            q['spikes_TURN_L'] or q['spikes_TURN_R']
            for q in records
            if q['stage'] in ('baseline', 'cue', 'gap')
        )

        #verify that the marker memory is retained after the cue disappears
        checks['memory'] = all(
            q['spikes_' + n] == int(expected == 'R')
            for q in tail('gap')
            for n in ('M1', 'M2', 'M3')
        )

        #verify that the turn completion state remains active
        checks['done_retained'] = all(
            q['spikes_TURN_DONE'] == 1
            for q in tail('post_obstacle')
        )

        #verify that obstacle avoidance is suppressed during the active turn
        checks['avoidance_suppressed'] = (
            bool(active)
            and all(
                not records[i]['spikes_AVOID_L']
                and not records[i]['spikes_AVOID_R']
                for i in active[1:]
            )
        )

        #verify that direction selection is suppressed after turning begins
        checks['selection_suppressed'] = (
            bool(active)
            and all(
                not records[i]['spikes_SELECT_L']
                and not records[i]['spikes_SELECT_R']
                for i in active[1:]
            )
        )

        #verify that forward movement resumes after turning
        l, r = wheels('recovery')

        checks['forward_recovery'] = bool(
            np.allclose([l, r], 3.14, atol=.01)
        )

        #verify that obstacle avoidance becomes available again after turning
        l, r = wheels('post_obstacle')

        checks['post_avoidance'] = bool(
            r - l > .314
        )

    #summarize neural activity and validation outcomes for the current trial
    result = dict(
        trial=name,
        expected=expected or 'none',

        turn_l=spikes('TURN_L'),
        turn_r=spikes('TURN_R'),

        timer_l=spikes('TIMER_L'),
        timer_r=spikes('TIMER_R'),

        reset_l=spikes('RESET_L'),
        reset_r=spikes('RESET_R'),

        done=spikes('TURN_DONE'),

        passed=sum(checks.values()),
        total=len(checks),

        failed=';'.join(
            k for k, v in checks.items()
            if not v
        )
    )

    summary.append(result)
    print(result)


s = NeuroboticsSNN()

#validate obstacle avoidance without a marker or junction stimulus
run(
    s,
    'avoidance',
    [
        ('baseline', 100, clear, white),
        ('right_obstacle', 100, right, white),
        ('gap', 100, clear, white),
        ('left_obstacle', 100, left, white)
    ],
    None
)

#evaluate both marker conditions across different stimulus onset phases
for marker in (False, True):

    for offset in range(4):

        #ensure that each trial begins without retained neural activity
        s.reset()

        run(
            s,
            f'marker_{int(marker)}_offset_{offset}',
            [
                ('baseline', 100 + offset, clear, white),
                ('cue', 40, clear, black if marker else white),
                ('gap', 100, clear, white),
                ('junction', 100, junction, white),
                ('recovery', 150, clear, white),
                ('post_obstacle', 100, right, white)
            ],
            'R' if marker else 'L'
        )


#verify that resetting clears retained memory and turning activity
s.reset()

l, r, d = s.step(clear, white)

reset_ok = (
    not any(
        d['spikes'][n]
        for n in (
            'M1',
            'M2',
            'M3',
            'TURN_DONE',
            'TURN_L',
            'TURN_R'
        )
    )
    and l == r == 0
)

print('Reset check:', reset_ok)


#export individual simulation samples and trial validation summaries
for filename, data in [
    ('complete_SNN_samples.csv', rows),
    ('complete_SNN_summary.csv', summary)
]:

    with (root / filename).open('w', newline='') as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(data[0])
        )

        w.writeheader()
        w.writerows(data)


print(
    'Trials:',
    len(summary),
    'Samples:',
    len(rows),
    'Checks:',
    sum(q['passed'] for q in summary),
    '/',
    sum(q['total'] for q in summary)
)
