"""Script for making Figure 2 (Results/param_scan_dt0.025_welch_4.pdf, panels
A-C, and Results/param_scan_freq_dt:0.025_welch_4.pdf, panels D-F)

Figure 2 consists of two parameter scans of the single-cell TI simulation,
stacked in the manuscript:

    A-C: firing rate, firing-rate power and firing-rate SNR at the 20 Hz beat
         frequency, as a function of the membrane-potential noise level
         (3-15 mV) and the TI stimulation amplitude (0-1 mV)
         [single_cell_param_scan.py]
    D-F: the same three quantities for a fixed noise level (5 mV) and
         stimulation amplitude (0.3 mV), as a function of the carrier
         frequency (500-3000 Hz) and the beat frequency (10-100 Hz)
         [single_cell_param_scan_freq.py]

The SNR is the peak-bin power over the local median noise floor
(calculate_non_welch_snr_and_zscore), the same measure as in all other
figures.

Both scans are read from the saved matrices in `results/param_scan*/`, so
nothing is rerun. Set rerun_scan=True below to redo the scans, which means
5000 s of simulated time per grid point (275 and 110 points respectively).
"""

import os
from os.path import join

import numpy as np

import single_cell_param_scan as scan
import single_cell_param_scan_freq as scan_freq

dt = 0.025
noise_type = "ou"
use_welch = True
welch_segments = 4
welch_addon = f"_welch_{welch_segments}" if use_welch else ""

rerun_scan = False

# Scanned axes of the noise/amplitude scan (A-C) and its constant parameters.
analysis_freq = 20.0
carrier_freq = 2000.0
target_stim_dVms = np.linspace(0, 1, 11)    # mV
noise_level_Vms = np.linspace(3, 15, 25)    # mV
const_params = dict(
    sim_time=5000e3,
    f_values=[carrier_freq, carrier_freq + analysis_freq],
    seed=2,
    V_th=-50.,
    E_m=-60.,
    C=100,
    tau_m=10,
    resolution=dt,
    force_rerun=False,
    noise_type=noise_type,
    description="param scan OU noise",
)

# Scanned axes of the frequency scan (D-F) and its constant parameters.
carrier_freqs = np.linspace(500, 3000, 11)   # Hz
beat_freqs = np.linspace(10, 100, 10)        # Hz
const_params_freq = dict(
    sim_time=5000e3,
    target_stim_dVm=0.3,
    noise_level_Vm=5.0,
    seed=2,
    V_th=-50.,
    E_m=-60.,
    C=100,
    tau_m=10,
    resolution=dt,
    force_rerun=False,
    noise_type=noise_type,
    description="param scan OU noise",
)


def make_panels_ABC():
    """Run (or load) the noise-level/stimulation-amplitude scan and plot
    panels A-C."""
    matrix_path = join("results", "param_scan",
                       f"param_scan_matrices_dt{dt}{welch_addon}.npz")
    if rerun_scan:
        firing_rate, fr_power, fr_SNR, fr_z_score = scan.run_param_scan(
            target_stim_dVms, noise_level_Vms, const_params,
            analysis_freq=analysis_freq, use_welch=use_welch,
            welch_segments=welch_segments)
        os.makedirs(os.path.dirname(matrix_path), exist_ok=True)
        np.savez(matrix_path,
                 target_stim_dVms=target_stim_dVms,
                 noise_level_Vms=noise_level_Vms,
                 firing_rate=firing_rate, fr_power=fr_power, fr_SNR=fr_SNR,
                 fr_z_score=fr_z_score, analysis_freq=analysis_freq)
        x_axis, y_axis, freq = target_stim_dVms, noise_level_Vms, analysis_freq
    else:
        with np.load(matrix_path) as data:
            x_axis = data["target_stim_dVms"]
            y_axis = data["noise_level_Vms"]
            firing_rate = data["firing_rate"]
            fr_power = data["fr_power"]
            fr_SNR = data["fr_SNR"]
            fr_z_score = data["fr_z_score"]
            freq = float(data["analysis_freq"])
        print(f"Loaded scan matrices from '{matrix_path}'")

    return scan.plot_param_scan(
        firing_rate, fr_power, fr_SNR, fr_z_score, x_axis, y_axis,
        analysis_freq=freq,
        save_name=f"param_scan_dt{dt}{welch_addon}.pdf")


def make_panels_DEF():
    """Run (or load) the carrier/beat-frequency scan and plot panels D-F."""
    matrix_path = join("results", "param_scan_freq",
                       f"param_scan_freq_matrices_dt:{dt}{welch_addon}.npz")
    if rerun_scan:
        firing_rate, fr_power, fr_SNR, fr_z_score = scan_freq.run_param_scan(
            carrier_freqs, beat_freqs, const_params_freq, use_welch=use_welch,
            welch_segments=welch_segments)
        os.makedirs(os.path.dirname(matrix_path), exist_ok=True)
        np.savez(matrix_path,
                 carrier_freqs=carrier_freqs, beat_freqs=beat_freqs,
                 firing_rate=firing_rate, fr_power=fr_power, fr_SNR=fr_SNR,
                 fr_z_score=fr_z_score)
        x_axis, y_axis = carrier_freqs, beat_freqs
    else:
        with np.load(matrix_path) as data:
            x_axis = data["carrier_freqs"]
            y_axis = data["beat_freqs"]
            firing_rate = data["firing_rate"]
            fr_power = data["fr_power"]
            fr_SNR = data["fr_SNR"]
            fr_z_score = data["fr_z_score"]
        print(f"Loaded scan matrices from '{matrix_path}'")

    return scan_freq.plot_param_scan(
        firing_rate, fr_power, fr_SNR, fr_z_score, x_axis, y_axis,
        n_levels=6,
        save_name=f"param_scan_freq_dt:{dt}{welch_addon}.pdf")


if __name__ == "__main__":
    make_panels_ABC()
    make_panels_DEF()
