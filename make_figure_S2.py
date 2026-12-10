"""Script for making Figure S2
(supplementary/control_RT_sim_allen_626170736.pdf)

Reciprocity-based estimate of the membrane-potential response of a detailed
human pyramidal cell (Allen model 626170736, passive, axon removed) to
transcranial stimulation, as a function of frequency. A flat-spectrum,
random-phase current (1 nA per frequency component) is injected into the
soma, and the resulting current-dipole moment is converted to an EEG signal
through the New York head model; by reciprocity, that EEG per unit injected
current equals the membrane response per unit scalp current. The panels are:

    A: cell morphology
    B: the cell location (black dot) in the New York head model, seen from
       the left, with the EEG electrodes as discs and the electrode closest
       to the cell in orange
    C: cross-section of the cortical surface through the cell location, with
       the morphology to scale and the closest electrode in orange
    D, E: injected somatic current, time course and amplitude spectrum
    F, G: current-dipole moment (Px, Py, Pz), time course and spectrum
    H, I: EEG signal at the closest electrode, time course and spectrum
    J: the resulting membrane-potential response versus frequency (black),
       with the subthreshold RC response of the point neuron used elsewhere
       in the paper (red, normalised to the maximum of the black curve)

All parameters (cell model, time step, duration, stimulation current and the
New York head lead field) are defined at the top of reciprocity_calc.py; this
script only runs the simulation and makes the figure. The run needs LFPy and
NEURON, downloads the Allen cell model on first use, and takes a while; it is
not cached, so running this script always redoes the simulation.

Panels B and C require the New York head model file `sa_nyhead.mat`; if it is
not found in any of the locations listed in reciprocity_calc.py, they are
skipped and the stored lead field is used instead.
"""

import reciprocity_calc as rc

if __name__ == "__main__":
    rc.run_RT_based_simulation(rc.cell_name, rc.dt, rc.tstop, rc.cutoff,
                               rc.input_idx, rc.stim_current, rc.tES_field)
