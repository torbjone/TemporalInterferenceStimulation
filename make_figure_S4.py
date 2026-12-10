"""Script for making Figure S4
(Results/pop_size_duration_scan_ou_5.0_0.03_2000_20_dt0.025.pdf)

How the detectability of the TI beat in the population firing rate depends on
the number of neurons recorded from and on the recording duration. One
simulation of 10,000 unconnected neurons with 5 mV OU noise and a weak TI
stimulation (0.03 mV per carrier, 2000/2020 Hz, 20 Hz beat) is run for
1000 s; smaller populations and shorter durations are then analysed as
subsets of it:

    A: PSD of the population firing rate for the full population and duration
    B: SNR at the beat frequency versus population size and duration
    C: SNR versus population size, for three durations
    D: SNR versus duration, for three population sizes

The SNR is the peak-bin power over the local median noise floor
(calculate_non_welch_snr_and_zscore), as in all other figures. Note that the
peak-bin PSD of a coherent line grows with the duration, so part of the SNR
increase along the duration axis is the narrowing frequency bin.

The scan matrices in `results/pop_scan/` are reused, so nothing is rerun (set
rerun_analysis=True below to redo the analysis, and force_rerun=True to redo
the 1000 s simulation of the 10,000-neuron population).
"""

import os
from os.path import join

import numpy as np

from unconnected_pop_TI import (
    analyze_pop_size_duration,
    plot_pop_size_duration_scan,
    run_network_simulation,
)

dt = 0.025
carrier_f = 2000
beat_f = 20
noise_type = "ou"
noise_level_Vm = 5.
target_stim_dVm = 0.03

rerun_analysis = False
force_rerun = False

sim_params = dict(
    pop_size=10000,
    sim_time=1000e3,
    f_values=[carrier_f, carrier_f + beat_f],
    target_stim_dVm=target_stim_dVm,
    noise_level_Vm=noise_level_Vm,
    C=100,
    V_th=-50.,
    E_m=-60.,
    tau_m=10,
    n_record=5,
    pop_rate_bin_size=dt,
    seed=2,
    resolution=dt,
    n_threads=4,
    sim_name=f"pop_size_duration_scan_{noise_type}_{noise_level_Vm}_"
             f"{target_stim_dVm}_{carrier_f}_{beat_f}_dt{dt}",
    force_rerun=force_rerun,
    noise_type=noise_type,
    save_Vm=True,
    save_all_spikes=True,
)

# Scanned axes: the analysed subsets of the one simulation.
pop_sizes = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
durations = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])  # s


if __name__ == "__main__":
    matrix_path = join("results", "pop_scan",
                       f"{sim_params['sim_name']}_matrices.npz")
    if rerun_analysis or not os.path.isfile(matrix_path):
        results = run_network_simulation(**sim_params)
        snr, z_score, mean_rate = analyze_pop_size_duration(
            results, pop_sizes, durations, analysis_freq=beat_f, bin_size=dt)
        os.makedirs(os.path.dirname(matrix_path), exist_ok=True)
        np.savez(matrix_path, pop_sizes=pop_sizes, durations=durations,
                 snr=snr, z_score=z_score, mean_rate=mean_rate,
                 analysis_freq=beat_f)
    else:
        with np.load(matrix_path) as data:
            pop_sizes = data["pop_sizes"]
            durations = data["durations"]
            snr = data["snr"]
            z_score = data["z_score"]
        print(f"Loaded scan matrices from '{matrix_path}'")

    plot_pop_size_duration_scan(snr, z_score, pop_sizes, durations,
                                analysis_freq=beat_f,
                                scan_params=sim_params,
                                save_name=f"{sim_params['sim_name']}.pdf")
