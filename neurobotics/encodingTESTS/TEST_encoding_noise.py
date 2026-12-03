import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

from LIF_neuron import LIFNeuron


#define simulation parameters
dt = 0.032
num_steps = 128
num_trials = 100

#define encoding parameters
gain = 4.0

bias_values = [
    -0.5,
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25
]

noise_levels = [
    0.0,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2
]

#define stimulus timing
stimulus_start = 32
sustained_end = 96
brief_end = 34

#create reproducible random number generator
rng = np.random.default_rng(42)

#create ideal sensory inputs
noise_only = np.zeros(num_steps)

sustained_stimulus = np.zeros(num_steps)
sustained_stimulus[
    stimulus_start:sustained_end
] = 0.5

brief_stimulus = np.zeros(num_steps)
brief_stimulus[
    stimulus_start:brief_end
] = 0.5

#define experimental scenarios
scenarios = {
    "Noise only": noise_only,
    "Sustained stimulus": sustained_stimulus,
    "Brief stimulus": brief_stimulus
}

#define stimulus end for each scenario
stimulus_ends = {
    "Noise only": None,
    "Sustained stimulus": sustained_end,
    "Brief stimulus": brief_end
}

#generate standard gaussian noise for all repetitions
standard_noise = rng.normal(
    loc=0.0,
    scale=1.0,
    size=(num_trials, num_steps)
)


def run_trial(sensor_values, bias, noise):

    #create neuron with clean initial state
    neuron = LIFNeuron(
        tau=0.1,
        resistance=1.0,
        threshold=1.0,
        reset_potential=0.0
    )

    neuron.reset()

    #introduce noise and constrain sensor readings
    noisy_values = np.clip(
        sensor_values + noise,
        0.0,
        1.0
    )

    #allocate arrays for recorded activity
    currents = np.zeros(num_steps)
    potentials = np.zeros(num_steps)
    spikes = np.zeros(num_steps, dtype=int)

    #simulate continuous neural activity
    for step in range(num_steps):

        current = gain * noisy_values[step] + bias

        spike, potential = neuron.step(
            current,
            dt
        )

        currents[step] = current
        potentials[step] = potential
        spikes[step] = spike

    return noisy_values, currents, potentials, spikes


#store aggregated experimental results
results = {}

for scenario_name, sensor_values in scenarios.items():

    results[scenario_name] = {}

    print("=" * 100)
    print(f"Scenario: {scenario_name}")
    print("=" * 100)

    for bias in bias_values:

        results[scenario_name][bias] = {}

        for noise_std in noise_levels:

            false_positive_counts = []
            stimulus_counts = []
            detection_latencies = []

            detected_trials = 0
            false_positive_trials = 0

            for trial in range(num_trials):

                #use identical noise across configurations
                noise = standard_noise[trial] * noise_std

                noisy_values, currents, potentials, spikes = run_trial(
                    sensor_values,
                    bias,
                    noise
                )

                if scenario_name == "Noise only":

                    #all spikes occur without a true stimulus
                    false_positive_count = np.sum(spikes)

                    false_positive_counts.append(
                        false_positive_count
                    )

                    if false_positive_count > 0:
                        false_positive_trials += 1

                else:

                    #measure activity before stimulus onset
                    baseline_spikes = spikes[:stimulus_start]

                    false_positive_count = np.sum(
                        baseline_spikes
                    )

                    false_positive_counts.append(
                        false_positive_count
                    )

                    if false_positive_count > 0:
                        false_positive_trials += 1

                    #extract activity during the stimulus
                    stimulus_end = stimulus_ends[
                        scenario_name
                    ]

                    stimulus_spikes = spikes[
                        stimulus_start:stimulus_end
                    ]

                    stimulus_count = np.sum(
                        stimulus_spikes
                    )

                    stimulus_counts.append(
                        stimulus_count
                    )

                    #measure whether stimulus was detected
                    spike_indices = np.flatnonzero(
                        stimulus_spikes
                    )

                    if len(spike_indices) > 0:

                        detected_trials += 1

                        latency = (
                            spike_indices[0] + 1
                        ) * dt

                        detection_latencies.append(
                            latency
                        )

            #calculate false positive observation duration
            if scenario_name == "Noise only":
                baseline_duration = num_steps * dt
            else:
                baseline_duration = stimulus_start * dt

            #calculate aggregated metrics
            false_positive_rate = (
                np.mean(false_positive_counts)
                / baseline_duration
            )

            false_positive_probability = (
                false_positive_trials / num_trials
            ) * 100

            if scenario_name == "Noise only":

                detection_probability = np.nan
                mean_latency = np.nan
                stimulus_rate = np.nan

            else:

                detection_probability = (
                    detected_trials / num_trials
                ) * 100

                stimulus_duration = (
                    stimulus_end - stimulus_start
                ) * dt

                stimulus_rate = (
                    np.mean(stimulus_counts)
                    / stimulus_duration
                )

                if detection_latencies:
                    mean_latency = np.mean(
                        detection_latencies
                    )
                else:
                    mean_latency = np.nan

            #store results
            results[scenario_name][bias][noise_std] = {
                "false_positive_rate": false_positive_rate,
                "false_positive_probability": false_positive_probability,
                "detection_probability": detection_probability,
                "mean_latency": mean_latency,
                "stimulus_rate": stimulus_rate
            }

            #print experimental summary
            print(
                f"Bias: {bias:5.2f} | "
                f"Noise: {noise_std:5.3f} | "
                f"False rate: {false_positive_rate:7.4f} Hz | "
                f"False trials: {false_positive_probability:6.2f}% | "
                f"Detection: {detection_probability:6.2f}% | "
                f"Latency: {mean_latency:7.4f} s | "
                f"Stimulus rate: {stimulus_rate:7.4f} Hz"
            )

        print("-" * 100)


plt.figure(figsize=(10, 6))

for bias in bias_values:

    rates = [
        results["Noise only"][bias][noise_std][
            "false_positive_rate"
        ]
        for noise_std in noise_levels
    ]

    plt.plot(
        noise_levels,
        rates,
        marker="o",
        label=f"Bias: {bias}"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("False-positive firing rate (Hz)")
plt.title("Effect of sensory noise on unwanted neural activity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.figure(figsize=(10, 6))

for bias in bias_values:

    probabilities = [
        results["Noise only"][bias][noise_std][
            "false_positive_probability"
        ]
        for noise_std in noise_levels
    ]

    plt.plot(
        noise_levels,
        probabilities,
        marker="o",
        label=f"Bias: {bias}"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Trials containing false-positive spikes (%)")
plt.title("Probability of false sensory detection")
plt.ylim(-5, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.figure(figsize=(10, 6))

for bias in bias_values:

    probabilities = [
        results["Sustained stimulus"][bias][noise_std][
            "detection_probability"
        ]
        for noise_std in noise_levels
    ]

    plt.plot(
        noise_levels,
        probabilities,
        marker="o",
        label=f"Bias: {bias}"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Detection probability (%)")
plt.title("Robustness of sustained stimulus detection")
plt.ylim(-5, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


plt.figure(figsize=(10, 6))

for bias in bias_values:

    probabilities = [
        results["Brief stimulus"][bias][noise_std][
            "detection_probability"
        ]
        for noise_std in noise_levels
    ]

    plt.plot(
        noise_levels,
        probabilities,
        marker="o",
        label=f"Bias: {bias}"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Detection probability (%)")
plt.title("Robustness of brief stimulus detection")
plt.ylim(-5, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6)
)

for ax, scenario_name in zip(
    axes,
    ["Sustained stimulus", "Brief stimulus"]
):

    for bias in bias_values:

        latencies = [
            results[scenario_name][bias][noise_std][
                "mean_latency"
            ]
            for noise_std in noise_levels
        ]

        ax.plot(
            noise_levels,
            latencies,
            marker="o",
            label=f"Bias: {bias}"
        )

    ax.set_xlabel("Noise standard deviation")
    ax.set_ylabel("Mean first spike latency (s)")
    ax.set_title(scenario_name)
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("Effect of sensory noise on response latency")
plt.tight_layout()

plt.show()