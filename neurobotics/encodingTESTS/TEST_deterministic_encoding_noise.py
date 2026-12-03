import numpy as np
import matplotlib.pyplot as plt
from math import erf

#define experimental parameters
dt = 0.032
steps = 320
duration = steps * dt
repetitions = 30

max_frequencies = [5, 10, 15, 20, 25, 31.25]
noise_levels = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2]

scenarios = {
    "No obstacle": 0.0,
    "Moderate obstacle": 0.5,
    "Maximum obstacle": 1.0
}

times = np.arange(1, steps + 1) * dt

#generate reproducible standard gaussian noise
rng = np.random.default_rng(42)

standard_noise = rng.normal(
    loc=0.0,
    scale=1.0,
    size=(repetitions, steps)
)


#define deterministic rate encoding
def encode(sensor_values, max_frequency):

    phase = 0.0

    spikes = np.zeros(len(sensor_values), dtype=int)
    peak_phases = np.zeros(len(sensor_values))
    remaining_phases = np.zeros(len(sensor_values))

    for i, sensor in enumerate(sensor_values):

        #convert sensory intensity into target frequency
        target_frequency = sensor * max_frequency

        #accumulate phase
        phase += target_frequency * dt

        #record phase before spike subtraction
        peak_phases[i] = phase

        #generate spike when threshold is reached
        if phase >= 1.0 - 1e-10:

            spikes[i] = 1
            phase = max(0.0, phase - 1.0)

        #record remaining phase
        remaining_phases[i] = phase

    return spikes, peak_phases, remaining_phases


#calculate theoretical mean of clipped gaussian input
def theoretical_sensor_mean(sensor, sigma):

    if sigma == 0.0:
        return sensor

    #define standard normal probability density
    def pdf(x):
        return np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)

    #define standard normal cumulative probability
    def cdf(x):
        return 0.5 * (1.0 + erf(x / np.sqrt(2)))

    #calculate standardised clipping boundaries
    a = -sensor / sigma
    b = (1.0 - sensor) / sigma

    #calculate expected clipped sensory value
    return (
        sensor * (cdf(b) - cdf(a))
        + sigma * (pdf(a) - pdf(b))
        + 1.0 - cdf(b)
    )


#store experimental results
results = {}

print("=" * 100)
print("Deterministic rate encoding noise robustness")
print("=" * 100)

print(f"Timestep: {dt:.3f} s")
print(f"Trial duration: {duration:.3f} s")
print(f"Repetitions: {repetitions}")

for scenario_name, true_sensor in scenarios.items():

    results[scenario_name] = {}

    print("=" * 100)
    print(f"Scenario: {scenario_name}")
    print(f"True sensor value: {true_sensor:.2f}")
    print("=" * 100)

    for max_frequency in max_frequencies:

        results[scenario_name][max_frequency] = {}

        for sigma in noise_levels:

            firing_rates = []
            spike_counts = []
            sensor_means = []
            first_spike_latencies = []
            isi_values = []
            trial_isi_stds = []
            phase_errors = []

            #repeat each experimental configuration
            for repetition in range(repetitions):

                #scale the shared noise sequence
                noise = standard_noise[repetition] * sigma

                #add noise and clip sensory values
                noisy_sensor = np.clip(
                    true_sensor + noise,
                    0.0,
                    1.0
                )

                #encode the noisy sensory signal
                spikes, peak_phases, remaining_phases = encode(
                    noisy_sensor,
                    max_frequency
                )

                #calculate spike count and firing rate
                spike_count = int(np.sum(spikes))
                firing_rate = spike_count / duration

                spike_counts.append(spike_count)
                firing_rates.append(firing_rate)
                sensor_means.append(np.mean(noisy_sensor))

                #identify spike times
                spike_times = times[spikes == 1]

                #record first spike latency
                if len(spike_times) > 0:
                    first_spike_latencies.append(spike_times[0])

                #calculate inter-spike intervals
                if len(spike_times) > 1:

                    intervals = np.diff(spike_times)
                    isi_values.extend(intervals)

                    #measure timing variability within each trial
                    if len(intervals) > 1:
                        trial_isi_stds.append(np.std(intervals))

                #verify conservation of accumulated phase
                total_phase_input = (
                    np.sum(noisy_sensor)
                    * max_frequency
                    * dt
                )

                reconstructed_phase = (
                    spike_count + remaining_phases[-1]
                )

                phase_error = abs(
                    total_phase_input - reconstructed_phase
                )

                phase_errors.append(phase_error)

            #calculate summary statistics
            mean_rate = np.mean(firing_rates)
            std_rate = np.std(firing_rates)

            mean_sensor = np.mean(sensor_means)
            sensor_bias = mean_sensor - true_sensor

            ideal_rate = true_sensor * max_frequency

            theoretical_mean = theoretical_sensor_mean(
                true_sensor,
                sigma
            )

            theoretical_rate = (
                theoretical_mean * max_frequency
            )

            #calculate probability of generating at least one spike
            spike_probability = np.mean(
                np.array(spike_counts) > 0
            )

            #calculate latency for trials containing spikes
            mean_latency = (
                np.mean(first_spike_latencies)
                if first_spike_latencies
                else np.nan
            )

            #calculate inter-spike interval statistics
            mean_isi = (
                np.mean(isi_values)
                if isi_values
                else np.nan
            )

            mean_isi_std = (
                np.mean(trial_isi_stds)
                if trial_isi_stds
                else np.nan
            )

            #calculate error relative to the clean target frequency
            rate_error = mean_rate - ideal_rate

            #store summary statistics
            results[scenario_name][max_frequency][sigma] = {
                "mean_rate": mean_rate,
                "std_rate": std_rate,
                "mean_sensor": mean_sensor,
                "sensor_bias": sensor_bias,
                "ideal_rate": ideal_rate,
                "theoretical_rate": theoretical_rate,
                "spike_probability": spike_probability,
                "mean_latency": mean_latency,
                "mean_isi": mean_isi,
                "mean_isi_std": mean_isi_std,
                "rate_error": rate_error,
                "max_phase_error": max(phase_errors)
            }

            #print experimental results
            print(
                f"Frequency: {max_frequency:5.2f} Hz | "
                f"Noise: {sigma:.3f}"
            )

            print(
                f"Mean sensor: {mean_sensor:.6f} | "
                f"Sensor bias: {sensor_bias:+.6f}"
            )

            print(
                f"Mean firing rate: {mean_rate:.4f} Hz | "
                f"Rate std: {std_rate:.4f} Hz"
            )

            print(
                f"Ideal rate: {ideal_rate:.4f} Hz | "
                f"Theoretical noisy rate: "
                f"{theoretical_rate:.4f} Hz"
            )

            print(
                f"Rate error: {rate_error:+.4f} Hz | "
                f"Spike probability: "
                f"{spike_probability * 100:.2f}%"
            )

            print(
                f"Mean first spike latency: "
                f"{mean_latency:.4f} s"
            )

            print(
                f"Mean isi: {mean_isi:.4f} s | "
                f"Mean within-trial isi std: "
                f"{mean_isi_std:.4f} s"
            )

            print(
                f"Maximum phase error: "
                f"{max(phase_errors):.3e}"
            )

            print("-" * 100)


#figure 1 to 3 show representative noisy sensory signals
representative_frequency = 31.25
representative_sigma = 0.1

for scenario_name, true_sensor in scenarios.items():

    #select the first noise sequence
    noise = standard_noise[0] * representative_sigma

    #calculate unclipped and clipped readings
    unclipped_sensor = true_sensor + noise
    noisy_sensor = np.clip(unclipped_sensor, 0.0, 1.0)

    #encode clean and noisy sensory signals
    clean_sensor = np.full(steps, true_sensor)

    clean_spikes, _, _ = encode(
        clean_sensor,
        representative_frequency
    )

    noisy_spikes, peak_phases, remaining_phases = encode(
        noisy_sensor,
        representative_frequency
    )

    fig, axes = plt.subplots(
        4, 1,
        figsize=(14, 9),
        sharex=True
    )

    fig.suptitle(
        f"Noise robustness: {scenario_name}\n"
        f"Maximum frequency = "
        f"{representative_frequency} Hz, "
        f"Noise std = {representative_sigma}"
    )

    #plot sensory input before and after clipping
    axes[0].plot(
        times,
        unclipped_sensor,
        color="gray",
        alpha=0.5,
        label="Before clipping"
    )

    axes[0].plot(
        times,
        noisy_sensor,
        label="After clipping"
    )

    axes[0].axhline(
        true_sensor,
        color="black",
        linestyle="--",
        label="True sensory reading"
    )

    axes[0].set_ylabel("Sensor")
    axes[0].set_title("Sensory input")
    axes[0].legend()

    #plot target sensory firing frequency
    axes[1].plot(
        times,
        noisy_sensor * representative_frequency,
        label="Noisy target frequency"
    )

    axes[1].axhline(
        true_sensor * representative_frequency,
        color="black",
        linestyle="--",
        label="Clean target frequency"
    )

    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_title("Target sensory firing frequency")
    axes[1].legend()

    #plot accumulated phase
    axes[2].plot(
        times,
        peak_phases,
        label="Before spike subtraction"
    )

    axes[2].plot(
        times,
        remaining_phases,
        alpha=0.7,
        label="Remaining phase"
    )

    axes[2].axhline(
        1.0,
        color="black",
        linestyle="--",
        label="Threshold"
    )

    axes[2].set_ylabel("Phase")
    axes[2].set_title("Phase accumulation")
    axes[2].legend()

    #plot clean and noisy spike trains
    axes[3].eventplot(
        [
            times[clean_spikes == 1],
            times[noisy_spikes == 1]
        ],
        lineoffsets=[1, 2],
        linelengths=0.6,
        colors=["tab:blue", "tab:orange"]
    )

    axes[3].set_yticks([1, 2])
    axes[3].set_yticklabels(["Clean", "Noisy"])
    axes[3].set_title("Generated sensory spikes")
    axes[3].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()


#figure 4 compares sensory clipping bias
plt.figure(figsize=(10, 6))

for scenario_name, true_sensor in scenarios.items():

    biases = [
        results[scenario_name][31.25][sigma]["sensor_bias"]
        for sigma in noise_levels
    ]

    theoretical_biases = [
        theoretical_sensor_mean(true_sensor, sigma)
        - true_sensor
        for sigma in noise_levels
    ]

    line, = plt.plot(
        noise_levels,
        biases,
        marker="o",
        label=f"{scenario_name}: measured"
    )

    plt.plot(
        noise_levels,
        theoretical_biases,
        linestyle="--",
        color=line.get_color(),
        label=f"{scenario_name}: theoretical"
    )

plt.axhline(0.0, color="black", linestyle=":")
plt.xlabel("Noise standard deviation")
plt.ylabel("Mean sensory bias")
plt.title("Effect of clipping on sensory noise")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 5 to 7 compare measured and theoretical firing rates
for scenario_name in scenarios:

    plt.figure(figsize=(11, 6))

    for max_frequency in max_frequencies:

        means = [
            results[scenario_name][max_frequency][sigma]
            ["mean_rate"]
            for sigma in noise_levels
        ]

        stds = [
            results[scenario_name][max_frequency][sigma]
            ["std_rate"]
            for sigma in noise_levels
        ]

        theoretical_rates = [
            results[scenario_name][max_frequency][sigma]
            ["theoretical_rate"]
            for sigma in noise_levels
        ]

        line = plt.errorbar(
            noise_levels,
            means,
            yerr=stds,
            marker="o",
            capsize=3,
            label=f"{max_frequency} Hz"
        )

        plt.plot(
            noise_levels,
            theoretical_rates,
            linestyle="--",
            color=line[0].get_color(),
            alpha=0.6
        )

    plt.xlabel("Noise standard deviation")
    plt.ylabel("Mean firing rate (Hz)")
    plt.title(
        f"Firing rate under sensory noise: {scenario_name}\n"
        "Solid = measured, dashed = theoretical"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()


#figure 8 shows probability of unwanted spikes
plt.figure(figsize=(10, 6))

for max_frequency in max_frequencies:

    probabilities = [
        results["No obstacle"][max_frequency][sigma]
        ["spike_probability"] * 100
        for sigma in noise_levels
    ]

    plt.plot(
        noise_levels,
        probabilities,
        marker="o",
        label=f"{max_frequency} Hz"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Trials with unwanted spikes (%)")
plt.title("False-positive sensory spike probability")
plt.ylim(-5, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 9 shows timing variability
plt.figure(figsize=(10, 6))

for max_frequency in max_frequencies:

    timing_variability = [
        results["Moderate obstacle"][max_frequency][sigma]
        ["mean_isi_std"] * 1000
        for sigma in noise_levels
    ]

    plt.plot(
        noise_levels,
        timing_variability,
        marker="o",
        label=f"{max_frequency} Hz"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Mean within-trial isi std (ms)")
plt.title("Effect of sensory noise on spike timing")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#figure 10 shows latency of unwanted spikes
plt.figure(figsize=(10, 6))

for max_frequency in max_frequencies:

    latencies = [
        results["No obstacle"][max_frequency][sigma]
        ["mean_latency"]
        for sigma in noise_levels
    ]

    plt.plot(
        noise_levels,
        latencies,
        marker="o",
        label=f"{max_frequency} Hz"
    )

plt.xlabel("Noise standard deviation")
plt.ylabel("Mean first spike latency (s)")
plt.title("Latency of noise-induced sensory spikes")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#print overall mathematical validation
all_phase_errors = [
    results[scenario][frequency][sigma]["max_phase_error"]
    for scenario in scenarios
    for frequency in max_frequencies
    for sigma in noise_levels
]

total_trials = (
    len(scenarios)
    * len(max_frequencies)
    * len(noise_levels)
    * repetitions
)

print("=" * 100)
print("Overall experimental validation")
print("=" * 100)

print(f"Total trials: {total_trials}")
print(f"Maximum phase error: {max(all_phase_errors):.3e}")

print(
    "Phase conservation:",
    "PASSED" if max(all_phase_errors) < 1e-8 else "FAILED"
)

print("=" * 100)

plt.show()