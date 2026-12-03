import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt
import csv

from itertools import product
from pathlib import Path

from LIF_neuron import LIFNeuron
from TEST_deterministic_encoding import DeterministicRateEncoder


#define simulation parameters
dt = 0.032
steps = 320
duration = steps * dt
repetitions = 30

#define lif parameters
tau = 0.1
resistance = 1.0
threshold = 1.0
reset_potential = 0.0

#define experimental parameters
sensor_values = [0.0, 0.25, 0.5, 0.75, 1.0]

max_frequencies = [5, 10, 15, 20, 25, 31.25]

synaptic_weights = [
    1.0, 1.5, 2.0, 2.25, 2.5,
    2.75, 3.0, 3.1, 3.125, 3.5, 4.0
]

noise_levels = [
    0.0, 0.01, 0.025, 0.05, 0.1, 0.2
]

#define reproducible random noise
rng = np.random.default_rng(42)

base_noise = rng.standard_normal(
    (repetitions, steps)
)

#define output directory
output_dir = Path(__file__).resolve().parent

def run_trial(
    sensor_value,
    max_frequency,
    weight,
    noise_std,
    noise_sequence,
    record=False
):

    #create sensory encoder
    encoder = DeterministicRateEncoder(
        max_frequency=max_frequency,
        dt=dt
    )

    #create receiving lif neuron
    neuron = LIFNeuron(
        tau=tau,
        resistance=resistance,
        threshold=threshold,
        reset_potential=reset_potential
    )

    #generate noisy sensory readings
    noisy_sensor = np.clip(
        sensor_value + noise_std * noise_sequence,
        0.0,
        1.0
    )

    #initialise recording arrays
    sensory_spikes = np.zeros(steps, dtype=int)
    downstream_spikes = np.zeros(steps, dtype=int)
    potentials = np.zeros(steps)

    #initialise previous sensory spike
    previous_spike = 0

    #simulate neural dynamics
    for t in range(steps):

        sensory_spike, _ = encoder.step(
            noisy_sensor[t]
        )

        #calculate delayed synaptic current
        current = weight * previous_spike

        #update receiving neuron
        downstream_spike, potential = neuron.step(
            current,
            dt
        )

        #record neural activity
        sensory_spikes[t] = sensory_spike
        downstream_spikes[t] = downstream_spike
        potentials[t] = potential

        #store sensory spike for next timestep
        previous_spike = sensory_spike

    #calculate spike counts
    sensory_count = np.sum(sensory_spikes)
    downstream_count = np.sum(downstream_spikes)

    #calculate firing rates
    sensory_rate = sensory_count / duration
    downstream_rate = downstream_count / duration

    #calculate spike transmission ratio
    if sensory_count > 0:
        transmission_ratio = (
            downstream_count / sensory_count
        ) * 100
    else:
        transmission_ratio = np.nan

    #calculate first downstream spike latency
    spike_indices = np.flatnonzero(
        downstream_spikes
    )

    if len(spike_indices) > 0:
        latency = (spike_indices[0] + 1) * dt
    else:
        latency = np.nan

    #store trial measurements
    result = {
        "sensory_rate": sensory_rate,
        "downstream_rate": downstream_rate,
        "transmission_ratio": transmission_ratio,
        "activated": int(downstream_count > 0),
        "latency": latency,
        "max_potential": np.max(potentials)
    }

    #optionally store complete time series
    if record:
        result["sensor"] = noisy_sensor
        result["sensory_spikes"] = sensory_spikes
        result["downstream_spikes"] = downstream_spikes
        result["potentials"] = potentials

    return result

def plot_representative_trials():

    time = np.arange(1, steps + 1) * dt

    for sensor_value in [0.0, 0.5, 1.0]:

        fig, axes = plt.subplots(
            4, 1,
            figsize=(14, 9),
            sharex=True
        )

        fig.suptitle(
            f"Downstream response: sensor = {sensor_value}\n"
            "Maximum frequency = 31.25 Hz, noise std = 0.1"
        )

        for weight in [2.0, 3.0, 4.0]:

            result = run_trial(
                sensor_value,
                31.25,
                weight,
                0.1,
                base_noise[0],
                record=True
            )

            if weight == 2.0:

                #plot noisy sensory readings
                axes[0].plot(
                    time,
                    result["sensor"],
                    label="Noisy sensor"
                )

                axes[0].axhline(
                    sensor_value,
                    color="black",
                    linestyle="--",
                    label="True sensor"
                )

                #plot sensory spike train
                sensory_times = time[
                    result["sensory_spikes"] == 1
                ]

                axes[1].eventplot(
                    sensory_times
                )

            #plot membrane potential
            axes[2].plot(
                time,
                result["potentials"],
                label=f"Weight {weight}",
                alpha=0.8
            )

            #plot downstream spike train
            downstream_times = time[
                result["downstream_spikes"] == 1
            ]

            axes[3].eventplot(
                downstream_times,
                lineoffsets=weight,
                linelengths=0.6,
                label=f"Weight {weight}"
            )

        axes[0].set_title("Sensory input")
        axes[0].set_ylabel("Sensor")
        axes[0].legend()

        axes[1].set_title("Encoded sensory spikes")
        axes[1].set_yticks([])

        axes[2].set_title("Receiving lif membrane potential")

        axes[2].axhline(
            threshold,
            color="black",
            linestyle="--",
            label="Threshold"
        )

        axes[2].set_ylabel("Potential")
        axes[2].legend()

        axes[3].set_title("Downstream spike trains")
        axes[3].set_yticks([2, 3, 4])
        axes[3].set_ylabel("Weight")
        axes[3].set_xlabel("Time (s)")

        for ax in axes:
            ax.grid(alpha=0.3)

        fig.tight_layout()

def safe_nanmean(values):

    values = np.asarray(values, dtype=float)

    valid = values[~np.isnan(values)]

    if len(valid) == 0:
        return np.nan

    return np.mean(valid)


def run_parameter_sweep():

    results = []

    configurations = list(product(
        sensor_values,
        max_frequencies,
        synaptic_weights,
        noise_levels
    ))

    total = len(configurations)

    for index, configuration in enumerate(
        configurations,
        start=1
    ):

        sensor, frequency, weight, noise = configuration

        #run repeated trials
        trials = [
            run_trial(
                sensor,
                frequency,
                weight,
                noise,
                base_noise[rep]
            )
            for rep in range(repetitions)
        ]

        #aggregate experimental measurements
        result = {
            "sensor": sensor,
            "frequency": frequency,
            "weight": weight,
            "noise": noise,

            "sensory_rate": np.mean([
                t["sensory_rate"] for t in trials
            ]),

            "downstream_rate": np.mean([
                t["downstream_rate"] for t in trials
            ]),

            "downstream_rate_std": np.std([
                t["downstream_rate"] for t in trials
            ]),

            "transmission_ratio": safe_nanmean([
                t["transmission_ratio"] for t in trials
            ]),

            "activation_probability": 100 * np.mean([
                t["activated"] for t in trials
            ]),

            "latency": safe_nanmean([
                t["latency"] for t in trials
            ]),

            "max_potential": np.mean([
                t["max_potential"] for t in trials
            ])
        }

        results.append(result)

        if index % 100 == 0 or index == total:

            print(
                f"Completed {index}/{total} "
                f"configurations"
            )

    return results

def save_results(results):

    path = output_dir / "downstream_response_results.csv"

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {path}")

def plot_sensory_response(results):

    for noise in [0.0, 0.1, 0.2]:

        fig, axes = plt.subplots(
            2, 3,
            figsize=(16, 9),
            sharex=True,
            sharey=True
        )

        fig.suptitle(
            f"Downstream sensory response: noise std = {noise}"
        )

        for ax, frequency in zip(
            axes.flat,
            max_frequencies
        ):

            for weight in synaptic_weights:

                subset = [
                    r for r in results
                    if r["frequency"] == frequency
                    and r["weight"] == weight
                    and r["noise"] == noise
                ]

                subset.sort(
                    key=lambda r: r["sensor"]
                )

                ax.plot(
                    [r["sensor"] for r in subset],
                    [r["downstream_rate"] for r in subset],
                    marker="o",
                    label=f"w = {weight}"
                )

            ax.set_title(
                f"Maximum frequency = {frequency} Hz"
            )

            ax.set_xlabel("Sensory intensity")
            ax.set_ylabel("Downstream firing rate (Hz)")
            ax.grid(alpha=0.3)

        handles, labels = axes.flat[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=6
        )

        fig.tight_layout(
            rect=[0, 0.08, 1, 0.94]
        )

def plot_false_positive_response(results):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9),
        sharex=True,
        sharey=True
    )

    fig.suptitle(
        "False-positive downstream activation"
    )

    for ax, frequency in zip(
        axes.flat,
        max_frequencies
    ):

        for weight in synaptic_weights:

            subset = [
                r for r in results
                if r["sensor"] == 0.0
                and r["frequency"] == frequency
                and r["weight"] == weight
            ]

            subset.sort(
                key=lambda r: r["noise"]
            )

            ax.plot(
                [r["noise"] for r in subset],
                [r["activation_probability"] for r in subset],
                marker="o",
                label=f"w = {weight}"
            )

        ax.set_title(
            f"Maximum frequency = {frequency} Hz"
        )

        ax.set_xlabel("Noise standard deviation")
        ax.set_ylabel("Trials with downstream spikes (%)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6
    )

    fig.tight_layout(
        rect=[0, 0.08, 1, 0.94]
    )

def plot_response_heatmaps(results):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 9)
    )

    fig.suptitle(
        "Downstream neural response at noise std = 0.1"
    )

    scenarios = [
        (0.0, "No obstacle"),
        (0.5, "Moderate obstacle"),
        (1.0, "Maximum obstacle")
    ]

    metrics = [
        ("downstream_rate", "Firing rate (Hz)"),
        ("activation_probability", "Activation (%)")
    ]

    for row, (metric, label) in enumerate(metrics):

        for col, (sensor, scenario) in enumerate(
            scenarios
        ):

            matrix = np.zeros((
                len(synaptic_weights),
                len(max_frequencies)
            ))

            for i, weight in enumerate(
                synaptic_weights
            ):

                for j, frequency in enumerate(
                    max_frequencies
                ):

                    result = next(
                        r for r in results
                        if r["sensor"] == sensor
                        and r["weight"] == weight
                        and r["frequency"] == frequency
                        and r["noise"] == 0.1
                    )

                    matrix[i, j] = result[metric]

            ax = axes[row, col]

            im = ax.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                cmap="viridis",
                vmin=0,
                vmax=31.25 if row == 0 else 100
            )

            ax.set_title(
                f"{scenario}\n{label}"
            )

            ax.set_xticks(
                np.arange(len(max_frequencies))
            )

            ax.set_xticklabels(
                max_frequencies
            )

            ax.set_yticks(
                np.arange(len(synaptic_weights))
            )

            ax.set_yticklabels(
                synaptic_weights
            )

            ax.set_xlabel("Maximum frequency (Hz)")
            ax.set_ylabel("Synaptic weight")

            fig.colorbar(im, ax=ax)

    fig.tight_layout()

def plot_response_latency(results):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9),
        sharex=True,
        sharey=True
    )

    fig.suptitle(
        "Downstream first spike latency\n"
        "Moderate obstacle, noise std = 0.1"
    )

    for ax, frequency in zip(
        axes.flat,
        max_frequencies
    ):

        subset = [
            r for r in results
            if r["sensor"] == 0.5
            and r["frequency"] == frequency
            and r["noise"] == 0.1
        ]

        subset.sort(
            key=lambda r: r["weight"]
        )

        ax.plot(
            [r["weight"] for r in subset],
            [r["latency"] for r in subset],
            marker="o"
        )

        ax.axvline(
            3.125,
            color="black",
            linestyle="--",
            label="Isolated spike threshold"
        )

        ax.set_title(
            f"Maximum frequency = {frequency} Hz"
        )

        ax.set_xlabel("Synaptic weight")
        ax.set_ylabel("Mean first spike latency (s)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()

if __name__ == "__main__":

    print("=" * 80)
    print("Downstream neural response experiment")
    print("=" * 80)

    print(f"Timestep: {dt:.3f} s")
    print(f"Trial duration: {duration:.3f} s")
    print(f"Repetitions: {repetitions}")

    #generate representative time series
    plot_representative_trials()

    #run complete experiment
    results = run_parameter_sweep()

    #save experimental measurements
    save_results(results)

    #generate statistical plots
    plot_sensory_response(results)
    plot_false_positive_response(results)
    plot_response_heatmaps(results)
    plot_response_latency(results)

    print("=" * 80)
    print("Experiment completed")
    print("=" * 80)

    plt.show()