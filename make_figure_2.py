"""Script for making Figure 2 (panels A-F).

Figure 2 can be produced as two separate PDFs (panels A-C:
param_scan_dt{dt}{welch_addon}.pdf, and panels D-F:
param_scan_freq_dt:{dt}{welch_addon}.pdf), stacked in the manuscript, or as
one combined 2x3 figure via make_combined_figure()
(param_scan_combined_dt{dt}{welch_addon}.pdf).

Figure 2 consists of two parameter scans of the single-cell TI simulation,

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
import matplotlib.pyplot as plt

import single_cell_param_scan as scan
import single_cell_param_scan_freq as scan_freq
from single_cell_simulations import mark_subplots

dt = 0.025
noise_type = "ou"
use_welch = False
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


def _get_ABC_data():
    """Run (if rerun_scan) or load the noise-level/stimulation-amplitude scan
    matrices for panels A-C. Returns a dict with the matrices, the plot axes
    and the analysis frequency."""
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
        print(f"Saved scan matrices to '{matrix_path}'")
    else:
        with np.load(matrix_path) as data:
            firing_rate = data["firing_rate"]
            fr_power = data["fr_power"]
            fr_SNR = data["fr_SNR"]
            fr_z_score = data["fr_z_score"]
            target_stim_dVms = data["target_stim_dVms"]
            noise_level_Vms = data["noise_level_Vms"]
            analysis_freq = float(data["analysis_freq"])
        print(f"Loaded scan matrices from '{matrix_path}'")

    return dict(firing_rate=firing_rate, fr_power=fr_power, fr_SNR=fr_SNR,
                fr_z_score=fr_z_score, x_axis=target_stim_dVms,
                y_axis=noise_level_Vms, freq=analysis_freq)


def _get_DEF_data():
    """Run (if rerun_scan) or load the carrier/beat-frequency scan matrices for
    panels D-F. Returns a dict with the matrices and the plot axes."""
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
        print(f"Saved scan matrices to '{matrix_path}'")
    else:
        with np.load(matrix_path) as data:
            firing_rate = data["firing_rate"]
            fr_power = data["fr_power"]
            fr_SNR = data["fr_SNR"]
            fr_z_score = data["fr_z_score"]
            carrier_freqs = data["carrier_freqs"]
            beat_freqs = data["beat_freqs"]
        print(f"Loaded scan matrices from '{matrix_path}'")

    return dict(firing_rate=firing_rate, fr_power=fr_power, fr_SNR=fr_SNR,
                fr_z_score=fr_z_score, x_axis=carrier_freqs, y_axis=beat_freqs)


def make_panels_ABC():
    """Run (or load) the noise-level/stimulation-amplitude scan and plot
    panels A-C."""
    d = _get_ABC_data()
    return scan.plot_param_scan(
        d["firing_rate"], d["fr_power"], d["fr_SNR"], d["fr_z_score"],
        d["x_axis"], d["y_axis"], analysis_freq=d["freq"],
        save_name=f"param_scan_dt{dt}{welch_addon}.pdf")


def make_panels_DEF():
    """Run (or load) the carrier/beat-frequency scan and plot panels D-F."""
    d = _get_DEF_data()
    return scan_freq.plot_param_scan(
        d["firing_rate"], d["fr_power"], d["fr_SNR"], d["fr_z_score"],
        d["x_axis"], d["y_axis"], n_levels=15,
        save_name=f"param_scan_freq_dt:{dt}{welch_addon}.pdf")


def make_combined_figure(save_name=None):
    """Combine panels A-C (noise/amplitude scan, top row) and D-F (carrier/
    beat-frequency scan, bottom row) into a single 2x3 figure, saved to
    `figures/`/`save_name` (default: param_scan_combined_dt{dt}{welch_addon}.pdf).

    Both scans are read from (or, if rerun_scan, written to) the saved
    matrices in `results/param_scan*/`, exactly as in make_panels_ABC and
    make_panels_DEF; the two plot_param_scan functions draw their row into
    the provided axes."""
    abc = _get_ABC_data()
    df = _get_DEF_data()

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.))
    fig.subplots_adjust(wspace=0.27, hspace=0.27, left=0.05, right=0.97,
                        bottom=0.07, top=0.95)

    scan.plot_param_scan(
        abc["firing_rate"], abc["fr_power"], abc["fr_SNR"], abc["fr_z_score"],
        abc["x_axis"], abc["y_axis"], analysis_freq=abc["freq"], axes=axes[0])
    scan_freq.plot_param_scan(
        df["firing_rate"], df["fr_power"], df["fr_SNR"], df["fr_z_score"],
        df["x_axis"], df["y_axis"], n_levels=15, axes=axes[1])

    mark_subplots(list(axes.flat), ypos=1.04)

    if save_name is None:
        save_name = f"param_scan_combined_dt{dt}{welch_addon}.pdf"
    fig.savefig(join("figures", save_name), dpi=150)
    print(f"\nSaved figure to '{save_name}'")
    return fig


if __name__ == "__main__":
    # make_panels_ABC()
    # make_panels_DEF()
    make_combined_figure()
