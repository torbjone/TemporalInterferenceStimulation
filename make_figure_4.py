"""Script for making Figure 4
(Results/snr_vs_target_stim_dVm_both_E_I_ou_5.0_2000_20_dt0.025w4.5_g4.0_v3.pdf)

A postsynaptic neuron receives input from a population of 10,000 unconnected
presynaptic neurons (8000 excitatory, 2000 inhibitory with 4x stronger
weights), of which either both, only the excitatory or only the inhibitory
subpopulation is TI-stimulated. For each requested TI amplitude
(target_stim_dVm = 0, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25 and 0.3 mV) the figure
shows, in one row per condition:

    A/E/I : presynaptic E and I firing rates
    B/F/J : postsynaptic firing rate
    C/G/K : postsynaptic firing-rate SNR at the 20 Hz beat (black) and at the
            2000 Hz carrier (grey)
    D/H/L : the corresponding z-scores, with the significance threshold at 3

The SNR is the peak-bin power over the local median noise floor of an
unaveraged periodogram (use_welch=False), as in all other figures.

By default only the plotting step is run, from the simulations cached in
`results/` (set run_simulations=True below to (re)run them; that is 24 runs
of a 10,000-neuron population for 1000 s each, so it takes a long time).
"""

from single_neuron_loaded_inputs import (
    build_pop_sim_params,
    plot_results,
    plot_snr_vs_target_stim_dVm,
    run_single_neuron_selective_stim,
)

dt = 0.025
carrier_f = 2000
beat_f = 20
noise_type = "ou"
noise_level_Vm = 5.0
w = 4.5
g = 4.0

run_simulations = False
force_rerun = False

target_stim_dVms = [0.0, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
stim_targets = ["E", "I", "both"]

# Parameters of the presynaptic population and of the postsynaptic neuron.
sim_params = dict(
    noise_type=noise_type,
    noise_level_Vm=noise_level_Vm,
    carrier_f=carrier_f,
    beat_f=beat_f,
    dt=dt,
    w=w,
    g=g,
    exc_fraction=0.8,
    syn_delay=1.5,
    syn_delay_std=0.5,
    tau_syn=2.0,
    noise_level_Vm_B=0.0,
    C=100,
    V_th=-50.0,
    E_m=-60.0,
    tau_m=10,
    seed=3,
    pop_size=10000,
    sim_time=1000e3,
    save_Vm=True,
    save_dir="results",
)


def run_all_simulations():
    """Run (or load) the population and postsynaptic simulations behind all
    three rows of Figure 4, and make the per-run diagnostic plots."""
    for stim_target in stim_targets:
        for target_stim_dVm in target_stim_dVms:
            results = run_single_neuron_selective_stim(
                target_stim_dVm=target_stim_dVm, stim_target=stim_target,
                force_rerun=force_rerun, **sim_params)
            pop_sim_params = build_pop_sim_params(
                target_stim_dVm=target_stim_dVm, noise_type=noise_type,
                noise_level_Vm=noise_level_Vm, carrier_f=carrier_f,
                beat_f=beat_f, dt=dt)
            plot_results(results, pop_sim_params, tlim=(3.8, 4.2),
                         use_welch=False, welch_segments=4)


if __name__ == "__main__":
    if run_simulations:
        run_all_simulations()

    plot_snr_vs_target_stim_dVm(
        noise_type=noise_type,
        noise_level_Vm=noise_level_Vm,
        carrier_f=carrier_f,
        beat_f=beat_f,
        dt=dt,
        w=w,
        g=g,
        stim_target="compare",
        save_dir="results",
        # Unaveraged periodogram, peak-bin SNR over the local median noise
        # floor (as in all other figures).
        use_welch=False,
        welch_segments=4,
        freq_window=5,
        force_recompute=False,
        save_name=f"snr_vs_target_stim_dVm_both_E_I_{noise_type}_"
                  f"{noise_level_Vm}_{carrier_f}_{beat_f}_dt{dt}w{w}_"
                  f"g{g}_v3.pdf",
    )
