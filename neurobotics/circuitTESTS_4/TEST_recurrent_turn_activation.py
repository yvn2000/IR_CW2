
from pathlib import Path
import sys
import csv
from itertools import product

import numpy as np
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))

from LIF_neuron import LIFNeuron
from BidirectionalMotorDecoder import BidirectionalMotorDecoder


dt = .032

#neuron indices
D, L, R, LF, LR, RF, RR = range(7)

graph_dir = root / f'GRAPHS_{Path(__file__).stem}'
graph_dir.mkdir(exist_ok=True)


def save(name, rows):
    """exports experimental measurements to a csv file"""

    with (root / name).open('w', newline='') as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)


def run(a, recurrence, inhibition, direction, offset, reset_steps, scenario):
    """evaluates recurrent turning, reset inhibition and reactivation for an individual configuration"""

    W = np.zeros((7, 7))

    #allow each turning neuron to sustain its own activity
    W[L, L] = W[R, R] = recurrence

    #prevent simultaneous activation of opposing turning neurons
    W[L, R] = W[R, L] = -2

    #provide tonic forward movement
    W[LF, D] = W[RF, D] = 2

    #suppress forward activity and activate reverse activity on the selected side
    W[LF, L] = W[RF, R] = -1.25
    W[LR, L] = W[RR, R] = 2.5

    neurons = [
        LIFNeuron(
            tau=.1,
            resistance=1.,
            threshold=1.,
            reset_potential=0.
        )
        for _ in range(7)
    ]

    decoder = BidirectionalMotorDecoder(
        window_steps=10,
        dt=dt,
        reference_frequency=31.25,
        max_velocity=6.28
    )

    #define the activation, reset, recovery and reactivation intervals
    start = 100 + offset
    stop = start + 100
    end = stop + reset_steps
    restart = end + 100
    n = restart + 100

    selected = L if direction == 'left' else R
    other = R if selected == L else L
    sign = 1 if selected == L else -1

    S = np.zeros((n, 7), dtype=int)
    V = np.zeros((n, 7))

    wheels = np.zeros((n, 2))

    prev = np.zeros(7)

    #initialize independent reference model states
    ref_v = np.zeros(7)
    ref_s = np.zeros(7)

    error = 0.
    mismatch = 0

    #external selection and reset spikes arrive through one timestep delay
    for t in range(n):

        ext = np.zeros(7)
        ext[D] = 3.25

        #activate the selected turning neuron at the beginning of each turning interval
        if scenario != 'silent' and t in (start + 1, restart + 1):
            ext[selected] += a

        #test whether an opposing selection signal can disrupt an active turn
        if scenario == 'opposite' and t == start + 51:
            ext[other] += a

        #apply reset inhibition to both turning neurons
        if stop + 1 <= t < end + 1:
            ext[[L, R]] -= inhibition

        current = W @ prev + ext

        #independently calculate the expected membrane potentials and spikes
        ref = ref_v + .32 * (-ref_v + W @ ref_s + ext)
        ref_s = (ref >= 1).astype(int)

        for i, neuron in enumerate(neurons):

            S[t, i], V[t, i] = neuron.step(
                float(current[i]),
                dt
            )

        #compare the simulated neural activity against the reference calculations
        error = max(
            error,
            float(np.max(np.abs(V[t] - ref)))
        )

        mismatch += int(
            np.count_nonzero(S[t] != ref_s)
        )

        ref_v = np.where(ref_s, 0, ref)
        prev = S[t].copy()

        #decode opposing motor neuron activity into signed wheel velocities
        vl, vr, _ = decoder.step(
            *map(int, S[t, [LF, LR, RF, RR]])
        )

        wheels[t] = vl, vr

    #extract neural and motor activity during turning and recovery
    active = S[start + 1:stop + 1, selected]

    steady = wheels[stop - 40:stop]
    recovered = wheels[restart - 40:restart]

    #use the same steering sign convention for both turning directions
    steering = sign * (
        steady[:, 1] - steady[:, 0]
    )

    target = np.array([-3.14, 3.14]) * sign

    #use mean wheel commands over complete decoder windows
    motor_ok = bool(
        np.allclose(
            steady.mean(axis=0),
            target,
            atol=.01
        )
    )

    recovery_ok = bool(
        np.allclose(
            recovered.mean(axis=0),
            [3.14, 3.14],
            atol=.01
        )
    )

    #verify that neither turning neuron remains active after reset
    reset_ok = bool(
        not S[end + 1:restart + 1, L:R + 1].any()
    )

    #verify that the selected neuron can sustain another turn after recovery
    reactivated = bool(
        S[restart + 1:, selected].all()
    )

    wrong = int(
        S[:, other].sum()
    )

    premature = int(
        S[:start + 1, L:R + 1].sum()
    )

    persistent = bool(active.all())

    #silent trials must maintain forward movement without activating either turn neuron
    if scenario == 'silent':

        success = (
            not S[:, L:R + 1].any()
            and recovery_ok
        )

    else:

        #successful turning requires sustained activity, correct motor output and reliable reset
        success = (
            persistent
            and motor_ok
            and reset_ok
            and recovery_ok
            and reactivated
            and wrong == 0
            and premature == 0
        )

    row = dict(
        activation_weight=a,
        recurrent_weight=recurrence,
        reset_magnitude=inhibition,
        direction=direction,
        offset=offset,
        reset_steps=reset_steps,
        scenario=scenario,

        persistent=int(persistent),
        motor_ok=int(motor_ok),
        reset_ok=int(reset_ok),
        recovery_ok=int(recovery_ok),
        reactivated=int(reactivated),

        wrong_spikes=wrong,
        premature_spikes=premature,

        mean_turn_left=float(
            steady[:, 0].mean()
        ),

        mean_turn_right=float(
            steady[:, 1].mean()
        ),

        mean_steering=float(
            steering.mean()
        ),

        success=int(success),
        potential_error=error,
        spike_mismatches=mismatch
    )

    return row, (
        S,
        wheels,
        start,
        stop,
        end,
        restart
    )


def main():
    """evaluates all recurrent turning configurations and generates performance summaries and graphs"""

    #generate combinations of activation, recurrence and reset inhibition weights
    configs = list(
        product(
            [3.25, 3.5],
            [3.25, 3.5, 4.],
            [.5, 1., 2.]
        )
    )

    rows = []
    perf = []

    example = None

    for a, r, i in configs:

        group = []

        #evaluate both turning directions under different activation phases and reset durations
        for direction, offset, reset_steps, scenario in product(
            ['left', 'right'],
            range(4),
            [1, 2, 4],
            ['normal', 'opposite', 'silent']
        ):

            row, trace = run(
                a,
                r,
                i,
                direction,
                offset,
                reset_steps,
                scenario
            )

            group.append(row)

            #retain a representative configuration for visualizing neural and motor responses
            if (
                a,
                r,
                i,
                direction,
                offset,
                reset_steps,
                scenario
            ) == (
                3.25,
                3.25,
                .5,
                'left',
                0,
                1,
                'normal'
            ):

                example = trace

        rows.extend(group)

        p = dict(
            activation_weight=a,
            recurrent_weight=r,
            reset_magnitude=i
        )

        #calculate success percentages independently for each stimulus scenario
        for scenario in ['normal', 'opposite', 'silent']:

            g = [
                x for x in group
                if x['scenario'] == scenario
            ]

            p[scenario + '_success_pct'] = (
                100 * np.mean([
                    x['success']
                    for x in g
                ])
            )

        #compare reset reliability across different inhibition durations
        for steps in [1, 2, 4]:

            g = [
                x for x in group
                if x['scenario'] == 'normal'
                and x['reset_steps'] == steps
            ]

            p[f'reset_{steps}_step_success_pct'] = (
                100 * np.mean([
                    x['reset_ok']
                    for x in g
                ])
            )

        perf.append(p)

    save(
        'recurrent_turn_activation_trials.csv',
        rows
    )

    save(
        'recurrent_turn_activation_performance.csv',
        perf
    )

    print(
        'Configurations:',
        len(configs),
        'Completed trials:',
        len(rows)
    )

    print(
        'Maximum potential error:',
        max(x['potential_error'] for x in rows),
        'Spike mismatches:',
        sum(x['spike_mismatches'] for x in rows)
    )

    for p in perf:
        print(p)

    #extract the representative simulation trace
    S, w, start, stop, end, restart = example

    t = np.arange(len(S)) * dt

    #graph 1 wheel commands during activation, reset and reactivation
    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.plot(
        t,
        w[:, 0],
        label='left wheel'
    )

    ax.plot(
        t,
        w[:, 1],
        label='right wheel'
    )

    for k in [start, stop, restart]:

        ax.axvline(
            k * dt,
            ls='--',
            color='gray'
        )

    ax.set(
        xlabel='Time (s)',
        ylabel='Wheel command (rad/s)'
    )

    ax.legend()

    fig.savefig(
        graph_dir / '01_turn_response.png',
        dpi=300,
        bbox_inches='tight'
    )

    #graph 2 neural spike activity throughout the representative trial
    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    for k, name in enumerate([
        'DRIVE',
        'TURN_L',
        'TURN_R',
        'LF',
        'LR',
        'RF',
        'RR'
    ]):

        times = t[S[:, k] > 0]

        ax.scatter(
            times,
            np.full(len(times), k),
            s=3
        )

    ax.set(
        xlabel='Time (s)',
        yticks=range(7),
        yticklabels=[
            'DRIVE',
            'TURN_L',
            'TURN_R',
            'LF',
            'LR',
            'RF',
            'RR'
        ]
    )

    fig.savefig(
        graph_dir / '02_spikes.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()


if __name__ == '__main__':
    main()
