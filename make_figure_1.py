"""Script for making Figure 1 (Results/Fig1_combined_alt_3.pdf)

Combines the four single-cell simulations of fig1_sim_params (noise only,
noise + 20 Hz beat stimulation, noise + 2000 Hz carrier stimulation, and
noise + TI stimulation at 2000/2020 Hz) into the membrane-potential and
spectrum panels of Figure 1, using plot_combined_single_cell_examples in
single_cell_simulations.py.

The simulations are obtained through run_single_cell_simulation, so the
cached results in `results/` are reused and nothing is rerun (set
force_rerun=True below to rerun them; each run is 5000 s of simulated time).
"""

from single_cell_simulations import (
    fig1_sim_params,
    plot_combined_single_cell_examples,
)

dt = 0.025
force_rerun = False

# Welch segments used for the spectra. Note that the SNRs and z-scores
# printed by plot_combined_single_cell_examples assume an unaveraged
# periodogram; set psd_segments=None for calibrated z-scores.
psd_segments = 4

if __name__ == "__main__":
    plot_combined_single_cell_examples(
        fig1_sim_params(dt=dt, force_rerun=force_rerun),
        firing_rate_bin_size=dt,
        tlim=[3.850, 4.150],
        psd_segments=psd_segments,
        save_name="Fig1_combined_alt_3.pdf",
    )
