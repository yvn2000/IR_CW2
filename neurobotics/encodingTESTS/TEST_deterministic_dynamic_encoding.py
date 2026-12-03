import sys
sys.path.insert(0, "../")

import numpy as np
import matplotlib.pyplot as plt

#define experimental parameters
dt = 0.032
steps = 128

max_frequencies = [5, 10, 15, 20, 25, 31.25]

time = (np.arange(steps) + 1) * dt

stimulus_start = 32
stimulus_end = 96

#define sudden obstacle
sudden = np.zeros(steps)
sudden[stimulus_start:stimulus_end] = 0.5

#define gradual obstacle
gradual = np.zeros(steps)

gradual[32:64] = np.linspace(0, 1, 32)
gradual[64:96] = np.linspace(1, 0, 32)

#define brief stimulus
brief = np.zeros(steps)
brief[32:34] = 0.5

#define intermittent stimulus
intermittent = np.zeros(steps)

pulse_steps = [32, 40, 48, 56, 64]
intermittent[pulse_steps] = 1.0

#define residual phase retention stimulus
residual = np.zeros(steps)

residual[32] = 1.0
residual[96] = 1.0

#define experimental scenarios
scenarios = {
    "Sudden obstacle": sudden,
    "Gradual obstacle": gradual,
    "Brief stimulus": brief,
    "Intermittent stimulus": intermittent,
    "Residual phase retention": residual
}

#store experimental results
results = {}

#iterate through each scenario
for scenario_name, sensor_values in scenarios.items():

    print("=" * 100)
    print(f"Scenario: {scenario_name}")
    print("=" * 100)

    results[scenario_name] = {}

    #identify stimulus boundaries
    active_steps = np.flatnonzero(sensor_values > 0)

    first_active = active_steps[0]
    last_active = active_steps[-1]

    active_mask = sensor_values > 0

    #test each maximum frequency
    for max_frequency in max_frequencies:

        #reset encoder before each independent trial
        phase = 0.0

        phase_before_reset = np.zeros(steps)
        phase_after_reset = np.zeros(steps)
        spikes = np.zeros(steps, dtype=int)

        target_frequencies = sensor_values * max_frequency

        #simulate continuous sensory encoding
        for i in range(steps):

            #accumulate phase from current sensory input
            phase += target_frequencies[i] * dt

            #record phase before spike generation
            phase_before_reset[i] = phase

            #generate spike when phase reaches threshold
            if phase >= 1.0 - 1e-10:

                spikes[i] = 1
                phase -= 1.0

                #prevent tiny negative floating point errors
                phase = max(0.0, phase)

            #record remaining phase
            phase_after_reset[i] = phase

        #calculate spike counts
        total_spikes = np.sum(spikes)

        active_spikes = np.sum(spikes[active_mask])

        inactive_spikes = np.sum(spikes[~active_mask])

        spikes_before = np.sum(spikes[:first_active])

        spikes_after = np.sum(spikes[last_active + 1:])

        #calculate expected total spike count
        total_phase_input = np.sum(target_frequencies * dt)

        expected_spikes = int(
            np.floor(total_phase_input + 1e-10)
        )

        #calculate first spike latency
        spike_indices = np.flatnonzero(spikes)

        if len(spike_indices) > 0:

            first_spike = spike_indices[0]

            latency = (
                first_spike - first_active + 1
            ) * dt

            sensor_at_first_spike = sensor_values[first_spike]

        else:

            latency = np.nan
            sensor_at_first_spike = np.nan

        #calculate firing rate during positive sensory input
        active_duration = np.sum(active_mask) * dt

        active_rate = active_spikes / active_duration

        #store trial results
        results[scenario_name][max_frequency] = {
            "target_frequencies": target_frequencies,
            "phase_before_reset": phase_before_reset,
            "phase_after_reset": phase_after_reset,
            "spikes": spikes,
            "total_spikes": total_spikes,
            "expected_spikes": expected_spikes,
            "active_spikes": active_spikes,
            "inactive_spikes": inactive_spikes,
            "latency": latency,
            "active_rate": active_rate,
            "final_phase": phase
        }

        #print trial results
        print(f"Maximum frequency: {max_frequency:.2f} Hz")
        print(f"Total phase input: {total_phase_input:.6f}")
        print(f"Expected spikes: {expected_spikes}")
        print(f"Actual spikes: {total_spikes}")
        print(f"Spikes before stimulus: {spikes_before}")
        print(f"Spikes during active input: {active_spikes}")
        print(f"Spikes during zero input: {inactive_spikes}")
        print(f"Spikes after stimulus: {spikes_after}")
        print(f"Active input firing rate: {active_rate:.4f} Hz")
        print(f"First spike latency: {latency:.4f} s")
        print(f"Sensor at first spike: {sensor_at_first_spike:.4f}")
        print(f"Final remaining phase: {phase:.6f}")

        #print individual pulse responses
        if scenario_name in [
            "Intermittent stimulus",
            "Residual phase retention"
        ]:

            print("Individual pulse responses:")

            for i in active_steps:

                previous_phase = (
                    phase_after_reset[i - 1]
                    if i > 0 else 0.0
                )

                print(
                    f"  Time: {time[i]:.3f} s | "
                    f"Previous phase: {previous_phase:.4f} | "
                    f"Peak phase: {phase_before_reset[i]:.4f} | "
                    f"Spike: {spikes[i]} | "
                    f"Remaining phase: {phase_after_reset[i]:.4f}"
                )

        print("-" * 100)


#define consistent colours
colours = plt.cm.tab10(
    np.arange(len(max_frequencies))
)

#plot individual scenarios
for scenario_name, sensor_values in scenarios.items():

    fig, axes = plt.subplots(
        4, 1,
        figsize=(15, 10),
        sharex=True
    )

    fig.suptitle(
        f"Dynamic deterministic encoding: {scenario_name}"
    )

    #plot normalised sensory input
    axes[0].step(
        time,
        sensor_values,
        where="pre",
        color="black"
    )

    axes[0].set_title("Normalised sensory input")
    axes[0].set_ylabel("Sensor")

    #plot each maximum frequency
    for index, max_frequency in enumerate(max_frequencies):

        data = results[scenario_name][max_frequency]

        label = f"Max frequency: {max_frequency} Hz"
        colour = colours[index]

        #plot target frequency
        axes[1].step(
            time,
            data["target_frequencies"],
            where="pre",
            label=label,
            color=colour
        )

        #plot phase before spike subtraction
        axes[2].plot(
            time,
            data["phase_before_reset"],
            label=label,
            color=colour
        )

        #plot spike activity
        spike_times = time[data["spikes"] == 1]

        axes[3].eventplot(
            spike_times,
            lineoffsets=index,
            linelengths=0.7,
            colors=[colour]
        )

    #configure target frequency plot
    axes[1].set_title("Target sensory firing frequency")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].legend(loc="upper right")

    #configure phase plot
    axes[2].axhline(
        1.0,
        color="black",
        linestyle="--",
        label="Threshold"
    )

    axes[2].set_title("Phase before spike subtraction")
    axes[2].set_ylabel("Phase")
    axes[2].legend(loc="upper right")

    #configure spike activity plot
    axes[3].set_title("Generated sensory spike activity")

    axes[3].set_yticks(
        np.arange(len(max_frequencies))
    )

    axes[3].set_yticklabels([
        f"{frequency} Hz"
        for frequency in max_frequencies
    ])

    axes[3].set_xlabel("Time (s)")

    #highlight periods of positive sensory input
    for ax in axes:

        for i in np.flatnonzero(sensor_values > 0):

            ax.axvspan(
                i * dt,
                (i + 1) * dt,
                color="grey",
                alpha=0.1,
                linewidth=0
            )

        ax.grid(alpha=0.3)

    plt.tight_layout()


#plot first spike latency comparison
plt.figure(figsize=(12, 6))

for scenario_name in scenarios:

    latencies = [
        results[scenario_name][frequency]["latency"]
        for frequency in max_frequencies
    ]

    plt.plot(
        max_frequencies,
        latencies,
        marker="o",
        label=scenario_name
    )

plt.title("Dynamic deterministic encoding response latency")
plt.xlabel("Maximum encoding frequency (Hz)")
plt.ylabel("First spike latency (s)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot total spike count comparison
plt.figure(figsize=(12, 6))

for scenario_name in scenarios:

    spike_counts = [
        results[scenario_name][frequency]["total_spikes"]
        for frequency in max_frequencies
    ]

    plt.plot(
        max_frequencies,
        spike_counts,
        marker="o",
        label=scenario_name
    )

plt.title("Total spikes generated by dynamic stimuli")
plt.xlabel("Maximum encoding frequency (Hz)")
plt.ylabel("Total spike count")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


#plot residual phase between stimuli
plt.figure(figsize=(12, 6))

for index, max_frequency in enumerate(max_frequencies):

    data = results["Residual phase retention"][max_frequency]

    plt.step(
        time,
        data["phase_after_reset"],
        where="post",
        label=f"{max_frequency} Hz",
        color=colours[index]
    )

plt.title("Retention of phase between separated stimuli")
plt.xlabel("Time (s)")
plt.ylabel("Remaining phase")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()