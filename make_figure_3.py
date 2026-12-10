"""Script for making Figure 3 (Results/synaptic_demo_cases_20s_mod.pdf)

Shows how the 2000 Hz carrier is attenuated in a postsynaptic neuron, while
the 20 Hz beat is preserved. The same presynaptic spike trains (50 inputs,
each a Poisson train with a 10 spikes/s background rate modulated by
5 spikes/s at 20 Hz and at 2000 Hz) are replayed into four versions of the
same postsynaptic neuron:

    reference : one shared synaptic delay, no membrane noise, no spiking
    delay     : synaptic delays drawn with a 0.25 ms standard deviation
    noise     : 0.05 mV membrane-potential noise
    spikes    : spike threshold lowered to -50 mV, so the neuron fires

Panel A shows the membrane potentials of all four, and the rows below show
the PSD of the net synaptic input current (left) and of the membrane
potential (right) for each case, annotated with the SNR at 20 and 2000 Hz.

The simulations are obtained through run_synaptic_input_simulation, so the
cached results in `results/` are reused when the parameters match (set
force_rerun=True below to rerun them; each run is 20 s of simulated time).

The "_mod" in the file name is historical: the figure in the manuscript was
originally hand-edited, and is now produced directly by this script.
"""

from synaptic_input_demo import (
    generate_input_spike_trains,
    run_synaptic_input_simulation,
    plot_synaptic_input_results,
)

dt = 0.025
sim_time = 20e3
force_rerun = False

input_params = dict(
    sim_time=sim_time,
    input_freqs=(20.0, 2000.0),
    input_rate=(10.0, 10.0),
    input_ampl=(5.0, 5.0),
    n_inputs=50,
    seed=2,
    resolution=dt,
)

# Reference: one shared delay, no noise, no spikes.
reference = dict(
    sim_time=sim_time,
    syn_weight=10.0,
    syn_delay=2.0,
    syn_delay_std=0.0,
    tau_syn=2,
    tau_syn_ref=2,
    noise_level_Vm=0.0,
    C=100,
    V_th=0.,
    E_m=-60.,
    tau_m=10,
    seed=2,
    resolution=dt,
    force_rerun=force_rerun,
)

# Each case is the reference with one individual modification.
cases = [
    ("clean reference", {}),
    ("synaptic delay std = 0.25 ms", {"syn_delay_std": 0.25}),
    (r"$V_{\rm m}$ noise = 0.05 mV", {"noise_level_Vm": 0.05}),
    (r"with spikes", {"V_th": -50.}),
]


if __name__ == "__main__":
    inputs = generate_input_spike_trains(**input_params)

    case_results = []
    for i, (label, mod) in enumerate(cases):
        sim_params = {**reference, **mod, "sim_name": f"synaptic_demo_case{i}"}
        case_results.append((label, run_synaptic_input_simulation(
            inputs, input_params, **sim_params)))
        print(f"{label}: firing rate "
              f"{case_results[-1][1]['firing_rate']:.2f} Hz")

    plot_synaptic_input_results(
        case_results, input_params["input_freqs"], dt,
        fig_name=f"synaptic_demo_cases_{int(sim_time / 1000)}s_mod",
        tlim=(9.5, 10))
