"""Script for making Figure S1 (supplementary/single_cell_inputs.pdf)

Combines the membrane-potential traces of the five single-cell simulations
of figS1_sim_params, which were previously plotted separately by
plot_single_cell_results in single_cell_simulations.py and combined by hand:

    A: OU noise only, high spike threshold (no spikes)
    B: OU noise only, normal spike threshold (-50 mV, spiking)
    C: 20 Hz (beat-frequency) stimulation, no noise
    D: 2000 Hz (carrier-frequency) stimulation, no noise
    E: TI stimulation (2000/2020 Hz), no noise

The simulations are obtained through run_single_cell_simulation, so the
cached results in `results/` are reused and nothing is rerun (set
force_rerun=True below to rerun them).
"""

import os
from os.path import join

import numpy as np
import matplotlib.pyplot as plt

from single_cell_simulations import (
    figS1_sim_params,
    run_single_cell_simulation,
    simplify_axes,
    mark_subplots,
)

dt = 0.025
force_rerun = False

# Per-panel time window (s) and membrane-potential limits (mV), reproducing
# those of plot_single_cell_results: a wide y-window for the noisy runs and a
# narrow one for the subthreshold, noise-free runs, and a short time window
# for the runs that have to resolve the 2000 Hz carrier.
YLIM_NOISY = [-75, -44]
YLIM_CLEAN = [-61, -59]

panel_windows = [
    ([3.8, 4.2], YLIM_NOISY),
    ([3.8, 4.2], YLIM_NOISY),
    ([3.8, 4.2], YLIM_CLEAN),
    ([5.0, 5.01], YLIM_CLEAN),
    ([5.0, 5.05], YLIM_CLEAN),
]


def plot_figure_S1(sim_params_list, panel_windows, fig_folder="figures",
                   save_name="single_cell_inputs.pdf"):
    """Make the combined Figure S1: one membrane-potential panel per entry of
    `sim_params_list`, stacked vertically and labelled A, B, C, ...

    `sim_params_list` holds valid keyword-argument sets for
    run_single_cell_simulation (so cached results are reused) and
    `panel_windows` a (tlim, ylim) pair per entry, with `tlim` the plotted
    time window in seconds and `ylim` the membrane-potential limits in mV.
    Spikes are marked by short red vertical lines at the spike threshold, as
    in plot_single_cell_results.

    Returns the figure, which is also saved to `fig_folder`/`save_name`."""
    n = len(sim_params_list)
    fig = plt.figure(figsize=(7, 1.9 * n))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.07,
                        hspace=0.9)

    for idx, (sim_params, (tlim, ylim)) in enumerate(zip(sim_params_list,
                                                         panel_windows)):
        results = run_single_cell_simulation(**sim_params)
        if "Vm" not in results:
            raise ValueError(f"{sim_params['sim_name']} has no saved Vm; "
                             "rerun it with save_Vm='full'.")

        t = np.asarray(results["times"]) / 1000.   # ms -> s
        in_window = (t >= tlim[0]) & (t <= tlim[1])

        ax = fig.add_subplot(n, 1, idx + 1, xlim=tlim, ylim=ylim,
                             xlabel="time (s)", ylabel=r"$V_{\rm m}$ (mV)")
        ax.plot(t[in_window], np.asarray(results["Vm"])[in_window], 'k', lw=1.)

        V_th = sim_params["V_th"]
        for t_spike in np.asarray(results["spike_times"]) / 1000.:
            if tlim[0] <= t_spike <= tlim[1]:
                ax.vlines(x=t_spike, ymin=V_th, ymax=V_th + 5, color="r")

        print(f"{sim_params['sim_name']}: firing rate "
              f"{results['firing_rate']:.2f} Hz, "
              f"STD(Vm) {np.std(results['Vm']):.2f} mV "
              f"({sim_params['description']})")
        del results

    simplify_axes(fig.axes)
    mark_subplots(fig.axes, xpos=-0.1, ypos=1.15)

    os.makedirs(fig_folder, exist_ok=True)
    save_path = join(fig_folder, save_name)
    fig.savefig(save_path)
    print(f"Saved figure to '{save_path}'")
    return fig


if __name__ == "__main__":
    plot_figure_S1(figS1_sim_params(dt=dt, force_rerun=force_rerun),
                   panel_windows)
