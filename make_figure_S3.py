"""Script for making Figure S3 (supplementary/vm_compare.pdf)

Compares the membrane potentials of the four Figure 1 simulations
(fig1_sim_params: noise only, noise + 20 Hz beat, noise + 2000 Hz carrier and
noise + TI at 2000/2020 Hz) on three time scales, using plot_compare_Vms in
single_cell_simulations.py:

    A: the four membrane potentials overlaid (300 ms)
    B: their difference from the 'only noise' run (50 ms)
    C: the same difference on a 1.5 ms window, resolving the carriers

The simulations are the same as for Figure 1 and are obtained through
run_single_cell_simulation, so the cached results in `results/` are reused
and nothing is rerun (set force_rerun=True below to rerun them).
"""

from single_cell_simulations import fig1_sim_params, plot_compare_Vms

dt = 0.025
force_rerun = False

if __name__ == "__main__":
    plot_compare_Vms(fig1_sim_params(dt=dt, force_rerun=force_rerun))
