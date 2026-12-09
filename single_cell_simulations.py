"""
Single cell simulations for making Figure 1, Figure S1 and Figure S3

Figure 1:  plot_combined_single_cell_examples (Fig1_combined_alt_3.pdf)
Figure S1: the per-simulation panels made by plot_single_cell_results for
           sim_params_S1, sim_params_S2 and sim_params_S3, combined by hand
           into supplementary/single_cell_inputs.pdf
Figure S3: plot_compare_Vms (vm_compare.pdf)
"""

import os
import sys
import pickle
import math
from os.path import join
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import welch
import warnings

def find_I(target_dVm, f, tau_m=10., C_m=100.):
    """Current amplitude (pA) for a sinusoidal input at frequency `f` (Hz) that
    produces a subthreshold membrane-potential deviation of amplitude
    `target_dVm` (mV) in an iaf_psc_alpha neuron, in the absence of noise.

    The neuron's subthreshold RC response gives
        |dVm| = I_amp * R / sqrt(1 + (2*pi*f*tau_m)^2),
    with membrane resistance R = tau_m / C_m (matching NEST's tau_m = R*C_m).
    Rearranged for I_amp and returned in pA, the unit NEST's ac_generator
    expects. `tau_m` is in ms and `C_m` in pF to match the simulation
    parameters."""
    tau_si = tau_m * 1e-3            # ms -> s
    C_si = C_m * 1e-12              # pF -> F
    R_si = tau_si / C_si            # Ohm; R = tau_m / C_m
    dV_si = target_dVm * 1e-3       # mV -> V
    I_si = dV_si * math.sqrt(1 + (2*math.pi*f*tau_si)**2) / R_si
    return I_si / 1e-12            # A -> pA


def find_noise_std(noise_level_Vm, tau_m=10., C_m=100., resolution=0.1):
    """Noise_generator current std (pA) that produces a membrane-potential
    standard deviation of `noise_level_Vm` mV in the subthreshold
    iaf_psc_alpha neuron, in the absence of any other input.

    The noise_generator injects a piecewise-constant Gaussian current, redrawn
    every `resolution` ms. Exact integration of the RC membrane over one step
    gives the AR(1) recursion x_{k+1} = a*x_k + R*(1-a)*I_k, with
    a = exp(-dt/tau_m) and R = tau_m/C_m, whose stationary std is
        sigma_V = R * sigma_I * sqrt((1 - a) / (1 + a)).
    Inverting for sigma_I and returning pA (NEST's unit). `tau_m`, `resolution`
    in ms and `C_m` in pF, to match the simulation parameters."""
    tau_si = tau_m * 1e-3           # ms -> s
    C_si = C_m * 1e-12             # pF -> F
    R_si = tau_si / C_si           # Ohm; R = tau_m / C_m
    dt_si = resolution * 1e-3      # ms -> s
    a = math.exp(-dt_si / tau_si)
    sigma_V = noise_level_Vm * 1e-3  # mV -> V
    sigma_I = sigma_V / (R_si * math.sqrt((1 - a) / (1 + a)))
    return sigma_I / 1e-12         # A -> pA


def find_syn_noise_weight(noise_level_Vm, n_ex, rate, ei_ratio=4, g=4.,
                          tau_syn=2., tau_m=10., C_m=100., resolution=0.1):
    """Excitatory synaptic weight (pA, alpha-PSC peak) that makes balanced
    Poisson synaptic input drive a membrane-potential standard deviation of
    `noise_level_Vm` mV in the subthreshold iaf_psc_alpha neuron.

    The neuron receives `n_ex` excitatory inputs of weight w and
    n_in = n_ex / `ei_ratio` inhibitory inputs of weight -g*w, each an
    independent Poisson train of `rate` (spikes/s). With ei_ratio == g the mean
    input current cancels. By Campbell's theorem the Vm variance of this shot
    noise is
        sigma_V^2 = rate * (n_ex + n_in * g^2) * w^2 * int k(t)^2 dt,
    where k(t) is the PSP (mV) evoked by a unit-peak (1 pA) alpha current:
        k(t) = e/(tau_syn*C_m) * exp(-t/tau_m) * (1 - exp(-b*t)*(1 + b*t)) / b^2,
    with b = 1/tau_syn - 1/tau_m. Spikes are delivered on the simulation grid
    with Poisson counts per step, so the integral is evaluated as the sum over
    grid points times `resolution`. For a sinusoidally modulated rate the
    same holds on average, with `rate` the mean rate. `tau_syn`, `tau_m`,
    `resolution` in ms and `C_m` in pF, to match the simulation parameters."""
    if noise_level_Vm == 0.0:
        return 0.0
    n_in = n_ex / ei_ratio
    t = np.arange(0, 20 * max(tau_m, tau_syn), resolution)  # ms
    b = 1. / tau_syn - 1. / tau_m
    if abs(b) < 1e-9:
        k = np.e / (tau_syn * C_m) * t**2 / 2 * np.exp(-t / tau_m)
    else:
        k = (np.e / (tau_syn * C_m) * np.exp(-t / tau_m)
             * (1 - np.exp(-b * t) * (1 + b * t)) / b**2)
    int_k2 = np.sum(k**2) * resolution * 1e-3  # mV^2 s per pA^2
    return noise_level_Vm / np.sqrt(rate * (n_ex + n_in * g**2) * int_k2)


def find_multisine_noise_amp(noise_level_Vm, freqs, tau_m=10., C_m=100.):
    """Per-frequency sinusoidal current amplitude (pA) for multisine noise
    distributed across `freqs` (Hz) that produces a membrane-potential
    standard deviation of `noise_level_Vm` mV in an iaf_psc_alpha neuron.

    Each sinusoidal component I_k * sin(2*pi*f_k*t + phi_k) produces a steady-state
    subthreshold membrane potential fluctuation with variance
        Var(dVm_k) = 0.5 * (I_0 * R)^2 / (1 + (2*pi*f_k*tau_m)^2)
    Summing over all orthogonal frequencies and inverting for I_0 yields
        I_0 = sigma_V / (R * sqrt(0.5 * sum_k 1 / (1 + (2*pi*f_k*tau_m)^2)))
    `tau_m` is in ms and `C_m` in pF. Returns amplitude in pA."""
    if noise_level_Vm == 0.0 or len(freqs) == 0:
        return 0.0
    tau_si = tau_m * 1e-3            # ms -> s
    C_si = C_m * 1e-12              # pF -> F
    R_si = tau_si / C_si            # Ohm; R = tau_m / C_m
    freqs_arr = np.asarray(freqs, dtype=float)
    sum_denom = np.sum(1.0 / (1.0 + (2 * np.pi * freqs_arr * tau_si)**2))
    sigma_V = noise_level_Vm * 1e-3  # mV -> V
    I_si = sigma_V / (R_si * np.sqrt(0.5 * sum_denom))
    return I_si / 1e-12             # A -> pA


def generate_multisine_current(sim_time, cutoff, resolution, noise_level_Vm,
                               noise_freqs=None, tau_m=10., C_m=100.,
                               seed=2, max_f=3200.0):
    """Generates discrete time vector and multisine current array (pA) calibrated
    to induce a membrane-potential standard deviation of `noise_level_Vm` mV.

    The frequency grid is constructed for the analysis period `sim_time` (the signal
    duration after removing the initial `cutoff` period). The multisine signal is
    generated across the full duration `sim_time + cutoff` so that the stimulation
    is active for the entire simulation, but retains exact harmonic frequency
    orthogonality when the initial `cutoff` is removed.

    Returns (tvec, I_t, noise_freqs, I_0_pA).
    """
    total_time = sim_time + cutoff  # ms
    dt = resolution                # ms
    n_points_total = int(round(total_time / dt)) + 1
    tvec = np.arange(n_points_total) * dt

    if noise_level_Vm == 0.0:
        freqs = np.array([]) if noise_freqs is None else np.asarray(noise_freqs, dtype=float)
        return tvec, np.zeros(len(tvec)), freqs, 0.0

    np_rng = np.random.RandomState(seed)

    if noise_freqs is None:
        n_points_stim = int(round(sim_time / dt))
        fft_freqs = np.fft.rfftfreq(n_points_stim, d=dt * 1e-3)
        mask = (fft_freqs >= 1) & (fft_freqs <= max_f)
        freqs = fft_freqs[mask]

        if len(freqs) == 0:
            return tvec, np.zeros(len(tvec)), freqs, 0.0

        I_0_pA = find_multisine_noise_amp(noise_level_Vm, freqs, tau_m=tau_m, C_m=C_m)
        phases = np_rng.uniform(0, 2 * np.pi, size=len(freqs))

        # Real sinusoidal signal over one sim_time period:
        # sum_k I_0 * sin(2*pi*f_k*t + phi_k) = sum_k I_0 * cos(2*pi*f_k*t + phi_k - pi/2)
        X = np.zeros(len(fft_freqs), dtype=complex)
        X[mask] = (n_points_stim / 2.0) * I_0_pA * np.exp(1j * (phases - np.pi / 2.0))
        I_stim = np.fft.irfft(X, n=n_points_stim)

        # Extend periodically across the full simulation time (cutoff + sim_time)
        num_repeats = int(np.ceil(n_points_total / n_points_stim)) + 1
        I_t = np.tile(I_stim, num_repeats)[:n_points_total]
    else:
        freqs = np.asarray(noise_freqs, dtype=float)
        if len(freqs) == 0:
            return tvec, np.zeros(len(tvec)), freqs, 0.0

        I_0_pA = find_multisine_noise_amp(noise_level_Vm, freqs, tau_m=tau_m, C_m=C_m)
        phases = np_rng.uniform(0, 2 * np.pi, size=len(freqs))

        I_t = np.zeros(len(tvec))
        # Vectorized chunked summation for memory efficiency and speed
        chunk_size = 100
        for i in range(0, len(freqs), chunk_size):
            f_chunk = freqs[i:i + chunk_size]
            p_chunk = phases[i:i + chunk_size]
            angles = 2 * np.pi * (tvec[:, None] * 1e-3) * f_chunk[None, :] + p_chunk[None, :]
            I_t += I_0_pA * np.sum(np.sin(angles), axis=1)

    return tvec, I_t, freqs, I_0_pA


def find_ou_noise_std(noise_level_Vm, tau_ou, tau_m=10., C_m=100., resolution=0.1):
    """Noise_generator current std (pA), and the resulting stationary std (pA)
    of the Ornstein-Uhlenbeck current, that produce a membrane-potential
    standard deviation of `noise_level_Vm` mV in the subthreshold iaf_psc_exp
    neuron, when the noise_generator is connected to its filtered current
    port (receptor_type=1) and tau_syn_ex = `tau_ou`.

    NEST passes current on receptor 1 through the exponential excitatory
    synaptic filter, so the piecewise-constant Gaussian noise u_k (std
    sigma_u, redrawn every `resolution` ms) becomes the exact discrete OU
    process
        I_{k+1} = c*I_k + (1-c)*u_k,     c = exp(-dt/tau_ou),
    with stationary std sigma_I = sigma_u * sqrt((1 - c) / (1 + c)). The
    membrane is updated as x_{k+1} = a*x_k + P21*I_k, with a = exp(-dt/tau_m)
    and NEST's exact propagator
        P21 = tau_ou*tau_m / (C_m*(tau_m - tau_ou)) * (a - c).
    An AR(1) filter driven by AR(1) input has the stationary variance
        sigma_V^2 = (P21*sigma_I)^2 * (1 + a*c) / ((1 - a^2) * (1 - a*c)),
    which for dt -> 0 approaches the continuous result
    sigma_V^2 = (R*sigma_I)^2 * tau_ou / (tau_ou + tau_m), R = tau_m/C_m.
    Inverting gives sigma_I and sigma_u. Returns (sigma_u, sigma_I) in pA.
    `tau_ou`, `tau_m`, `resolution` in ms and `C_m` in pF, to match the
    simulation parameters."""
    h = resolution
    a = math.exp(-h / tau_m)
    c = math.exp(-h / tau_ou)
    if abs(tau_m - tau_ou) < 1e-10 * tau_m:
        P21 = h / C_m * a                        # limit tau_ou -> tau_m
    else:
        P21 = tau_ou * tau_m / (C_m * (tau_m - tau_ou)) * (a - c)  # mV/pA
    sigma_I = noise_level_Vm / (P21 * math.sqrt((1 + a * c) / ((1 - a**2) * (1 - a * c))))
    sigma_u = sigma_I * math.sqrt((1 + c) / (1 - c))
    return sigma_u, sigma_I


def return_freq_and_psd(tvec, sig):
    """Returns the frequencies (Hz, >= 1 Hz) and the one-sided power spectral
    density (periodogram) of `sig`, in units of sig^2/Hz.

    `tvec` is either the time vector (ms) of `sig` or its time step (ms). The
    PSD is normalised as PSD(f_k) = 2 * dt * |FFT_k|^2 / N, the same
    convention as scipy.signal.welch (density scaling), so it is independent
    of the time step and of the signal duration T for broadband signals:
    e.g. a Poisson spike train of rate r gives a noise floor of 2*r, and
    sum(PSD) * df (df = 1/T) is the signal variance. A sinusoidal component
    of amplitude A falls in a single bin with PSD = A^2/2 * T, i.e. its power
    is PSD * df = A^2/2."""
    import scipy.fftpack as ff
    sig = np.array(sig)
    if len(sig.shape) == 1:
        sig = np.array([sig])
    elif len(sig.shape) == 2:
        pass
    else:
        raise RuntimeError("Not compatible with given array shape!")
    dt_ms = (tvec[1] - tvec[0]) if type(tvec) in [list, np.ndarray] else tvec
    timestep = dt_ms / 1000.   # ms -> s
    N = sig.shape[1]

    sample_freq = ff.fftfreq(N, d=timestep)
    pidxs = np.where(sample_freq >= 1)
    freqs = sample_freq[pidxs]

    Y = ff.fft(sig, axis=1)[:, pidxs[0]]

    psd = 2 * timestep * np.abs(Y)**2 / N
    return freqs, psd


def simplify_axes(axes):

    if not type(axes) is list:
        axes = [axes]

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.get_xaxis().tick_bottom()
        ax.get_yaxis().tick_left()


def mark_subplots(axes, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ', xpos=-0.12, ypos=1.15):

    if not type(axes) is list:
        axes = [axes]

    for idx, ax in enumerate(axes):
        ax.text(xpos, ypos, letters[idx].capitalize(),
                horizontalalignment='center',
                verticalalignment='center',
                fontweight='bold',
                fontsize=10,
                transform=ax.transAxes)


def find_spike_rate(spike_times, bin_size, sim_time):
    # creating bins with width = bin_size (ms)
    t_bins = np.arange(0, sim_time + bin_size, bin_size)

    # putting spike train into the bins
    spike_counts, _ = np.histogram(spike_times, bins=t_bins)

    # plt.plot(t_bins[1:], spike_counts)
    # for t in results["spike_times"]:
    #     plt.vlines(x=t, ymin=-1, ymax=0, color="black")
    #
    # plt.show()
    #

    # Spike rate
    spike_rate = spike_counts / (bin_size / 1000.0)

    return spike_rate, t_bins


def psd_welch(spike_times, sim_time, bin_size=0.1, segments=8,):
    """Computes the PSD of spiketrain given:
    spike_times : spike train,
    sim_time : duration of simulation
    bin_size : frequency resolution
    segments : number of segments the signal is to be divided into
    It returns PSD-values of the spike train, and corresponding frequencies"""
    spike_rate, spike_counts = find_spike_rate(spike_times, bin_size, sim_time)
    # Sampling rate (measurements per sec)
    fs = 1000 / bin_size

    # using scipys Welch function to find frequencies and psd values. overlap fraction is 0.5
    # This function splits the signal into overlapping segments, computes PSD for each segment and averages
    freqs, psd_values = welch(spike_rate, fs=fs, nperseg=len(spike_counts) // segments,
                              noverlap=(len(spike_counts) // segments) // 2)

    # if normalize:
    #     psd_values = psd_values / np.max(psd_values)

    # Cut off high-frequency tail to avoid artifacts near Nyquist
    # mask = freqs < f + 800
    # freqs = freqs[mask]
    # psd = psd_values[mask]

    return freqs, psd_values

def welch_psd_fixed_resolution(sig, fs, freq_resolution=0.05,
                               detrend="constant"):
    """Welch PSD of `sig` with a *fixed* frequency resolution.

    `nperseg` is set from the requested `freq_resolution` (Hz) instead of from
    a requested number of segments, so the bin width df is the same for every
    simulation, independent of the recording length. Longer recordings then
    simply give more averaged segments (lower variance) rather than a finer df.
    This keeps all spectral measures directly comparable across runs.

    Returns (freqs, psd), with psd in units of sig^2/Hz (density scaling)."""
    nperseg = int(round(fs / freq_resolution))
    nperseg = int(min(nperseg, len(sig)))
    freqs, psd = welch(sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                       detrend=detrend)
    return freqs, psd


def calculate_band_snr_and_zscore(
    freqs: np.ndarray,
    psd_signal: np.ndarray,
    analysis_freq: float,
    band_halfwidth: float = 0.2,
    freq_window: float = 5.0,
    ref_bandwidth: float = 0.01
) -> dict:
    """Band-integrated SNR and z-score for a narrow spectral line at
    `analysis_freq`.

    Unlike the peak-bin measure (calculate_spectral_snr_and_zscore), this
    estimator is (to first order) *invariant* with respect to the frequency
    resolution df: a stationary sinusoidal line has a PSD peak that scales as
    1/df, but its integrated power, sum(psd[band]) * df, is independent of df
    as long as the band covers the line. One can therefore average many Welch
    segments (small variance in the noise estimate) without losing the signal.

    The signal band spans [f0 - band_halfwidth, f0 + band_halfwidth]. The null
    distribution is built from *equally wide* control bands tiling the local
    window [f0 - freq_window, f0 + freq_window], excluding the signal band and
    its immediate neighbour blocks. Both the noise level and its scatter are
    thus measured on exactly the same statistic as the signal, which makes the
    z-score meaningful even though single PSD bins are chi2 distributed.

    Parameters
    ----------
    freqs, psd_signal : np.ndarray
        Frequencies (Hz) and one-sided PSD (density scaling, sig^2/Hz).
    analysis_freq : float
        Target frequency f_0 (e.g. the beat frequency).
    band_halfwidth : float
        Half-width (Hz) of the integration band around f_0. Should cover the
        line (i.e. be at least ~2 frequency bins wide), but no wider than
        needed, since the noise contribution grows with the band width.
    freq_window : float
        Half-width (Hz) of the local window used for the control bands.
    ref_bandwidth : float
        Reference noise bandwidth B_ref (Hz) used for 'snr_ref'. The line power
        is compared with the noise power contained in B_ref rather than with
        the noise in the (arbitrary) integration band, which keeps the measure
        independent of both df and `band_halfwidth`. B_ref must be stated
        wherever 'snr_ref' is reported.

    Returns
    -------
    dict
        - 'snr_band_ratio'  : P_band / P_noise (1.0 means "pure noise")
        - 'snr_band_excess' : (P_band - P_noise) / P_noise
        - 'snr_band_db'     : 10*log10(snr_band_ratio)
        - 'z_score'         : (P_band - P_noise) / sigma_noise, with the median
                              and the MAD-based sigma taken over the control
                              bands
        - 'p_value'         : empirical one-sided p-value, the fraction of
                              control bands with at least as much power
        - 'band_power'      : integrated power in the signal band
        - 'noise_power'     : median integrated power of the control bands
        - 'excess_power'    : band_power - noise_power (the line power)
        - 'noise_psd_level' : noise PSD level N0 = noise_power / (n_band * df)
        - 'snr_ref'         : excess_power / (N0 * ref_bandwidth), i.e. the line
                              power relative to the noise power in a *fixed*
                              reference bandwidth B_ref
        - 'amplitude'       : amplitude of the equivalent sinusoid,
                              sqrt(2 * excess_power) (nan if excess <= 0)
        - 'band_freqs'      : (f_lo, f_hi) of the integration band
        - 'n_band_bins', 'n_control_bands', 'df'
    """
    freqs = np.asarray(freqs)
    psd_signal = np.asarray(psd_signal)

    df = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 1.0

    peak_idx = int(np.argmin(np.abs(freqs - analysis_freq)))
    f0 = float(freqs[peak_idx])

    # Small relative tolerance so that a bin sitting exactly at the band edge
    # is not dropped by floating-point round-off in the frequency grid.
    band_tol = band_halfwidth * (1 + 1e-9)
    band_idx = np.where(np.abs(freqs - f0) <= band_tol)[0]
    if len(band_idx) == 0:
        band_idx = np.array([peak_idx])
    n_band = len(band_idx)

    band_power = float(np.sum(psd_signal[band_idx]) * df)

    # Control bands: blocks of n_band contiguous bins tiling the local window,
    # leaving one block of guard distance on each side of the signal band.
    i_lo = int(np.searchsorted(freqs, f0 - freq_window))
    i_hi = int(np.searchsorted(freqs, f0 + freq_window, side="right"))

    control_power = []
    start = band_idx[0] - 2 * n_band
    while start >= i_lo:
        control_power.append(np.sum(psd_signal[start:start + n_band]) * df)
        start -= n_band
    start = band_idx[-1] + 1 + n_band
    while start + n_band <= i_hi:
        control_power.append(np.sum(psd_signal[start:start + n_band]) * df)
        start += n_band

    control_power = np.asarray(control_power, dtype=float)
    if len(control_power) < 3:
        raise ValueError(
            f"Insufficient control bands ({len(control_power)} found). "
            "Increase `freq_window` or decrease `band_halfwidth`.")

    noise_power = float(np.median(control_power))
    mad = float(np.median(np.abs(control_power - noise_power)))
    sigma_noise = max(1.4826 * mad, 1e-12)
    noise_power_safe = max(noise_power, 1e-12)

    excess_power = band_power - noise_power
    snr_band_ratio = band_power / noise_power_safe
    z_score = excess_power / sigma_noise
    p_value = float((1 + np.sum(control_power >= band_power))
                    / (1 + len(control_power)))
    amplitude = float(np.sqrt(2 * excess_power)) if excess_power > 0 else np.nan

    # Noise PSD level (sig^2/Hz) behind the control bands, and the line power
    # expressed relative to the noise power in a fixed reference bandwidth.
    noise_psd_level = noise_power_safe / (n_band * df)
    snr_ref = excess_power / (noise_psd_level * ref_bandwidth)

    return {
        'snr_band_ratio': float(snr_band_ratio),
        'snr_band_excess': float(excess_power / noise_power_safe),
        'snr_band_db': float(10.0 * np.log10(max(snr_band_ratio, 1e-12))),
        'z_score': float(z_score),
        'p_value': p_value,
        'band_power': band_power,
        'noise_power': noise_power,
        'excess_power': float(excess_power),
        'amplitude': amplitude,
        'noise_psd_level': float(noise_psd_level),
        'snr_ref': float(snr_ref),
        'ref_bandwidth': float(ref_bandwidth),
        'band_freqs': (f0 - band_halfwidth, f0 + band_halfwidth),
        'n_band_bins': int(n_band),
        'n_control_bands': int(len(control_power)),
        'df': df,
    }


def calculate_non_welch_snr_and_zscore(
    freqs: np.ndarray,
    psd_signal: np.ndarray,
    analysis_freq: float,
    freq_window: float,
    exclude_window: float = None,
) -> dict:
    """Exact chi-squared tail test of a prespecified peak in a raw
    (non-Welch) periodogram.

    Parameters
    ----------
    freqs : np.ndarray
        1D array of frequency values (Hz).
    psd_signal : np.ndarray
        1D array of periodogram power values corresponding to `freqs`.
        Must be a single unaveraged periodogram: under the null its
        ordinates are Exp(mu) = chi2(2)/2 * mu/2 distributed.
    analysis_freq : float
        Target frequency of interest f_0 (e.g., beat frequency).
    freq_window : float
        Half-width of the local noise analysis window around analysis_freq.
        Local window spans [analysis_freq - freq_window, analysis_freq + freq_window].
    exclude_window : float, optional
        Half-width of the exclusion zone masking the signal peak.
        Defaults to 2 * df.


    Returns
    -------
    dict
        - 'z_score': tail-equivalent Gaussian sigma: the z whose one-sided
          Gaussian tail equals the exact chi2(2)/2 tail. Calibrated meaning.
        - 'p_value': exact one-sided p = exp(-I0) (underflows to 0.0 if
          I0 > ~745; see 'log_p_value').
        - 'log_p_value': ln(p) = -I0, exact and free of underflow.
        - 'I0': Poisson-normalized ordinate peak_power / mu_local.
        - 'snr_peak_ratio': S_peak / median_noise (scale-free, unchanged).
        - 'snr_excess_ratio': (S_peak - median_noise) / median_noise.
        - 'snr_db': 10*log10(snr_peak_ratio).
        - 'peak_freq', 'peak_power': bin used for the peak.
        - 'mu_noise': local exponential floor scale (median / ln 2).
        - 'median_noise', 'mad_std_noise': local median and MAD-sd
          (diagnostics only; NOT used for significance).
        - 'n_noise_bins': number of bins in the local noise window.
    """

    print("Using non-Welch method for SNR calculation.")
    freqs = np.asarray(freqs)
    psd_signal = np.asarray(psd_signal)

    # 1. Locate the frequency bin closest to the prespecified target
    peak_idx = int(np.argmin(np.abs(freqs - analysis_freq)))
    actual_freq = freqs[peak_idx]
    peak_power = float(psd_signal[peak_idx])

    # Frequency bin resolution
    df = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 1.0

    if exclude_window is None:
        exclude_window = 2.0 * df

    # 2. Local window and exclusion masks
    in_local = (freqs >= actual_freq - freq_window) & (freqs <= actual_freq + freq_window)
    in_exclude = (freqs >= actual_freq - exclude_window) & (freqs <= actual_freq + exclude_window)

    noise_mask = in_local & (~in_exclude)

    noise_psd = psd_signal[noise_mask]

    print("noise  var: ", np.var(noise_psd))
    if len(noise_psd) < 3:
        raise ValueError(
            f"Insufficient background noise bins ({len(noise_psd)} found). "
            "Increase `freq_window` or decrease `exclude_window`."
        )

    # 3. Guard against averaged input: an averaged PSD has Gamma(K, 1/K)
    #    ordinates (variance 1/K), the exponential test on it would be
    #    severely conservative. Method-of-moments K_hat = mean^2 / var.
    k_hat = float(np.mean(noise_psd) ** 2 / np.var(noise_psd))
    if k_hat > 2.0:
        warnings.warn(
            f"Local ordinates look averaged (K_hat = {k_hat:.1f} > 2). "
            "The exponential null is only valid for an UNAVERAGED "
            "periodogram; p-values will be conservative. For Welch PSDs "
            "use the Gamma(K, 1/K) tail with K = effective segment count.",
            stacklevel=2,
        )

    # 4. Robust floor under the Exp(mu) null: median = mu * ln(2).
    #    The Gaussian MAD factor 1.4826 does not apply here: for Exp(mu),
    #    MAD = mu * ln(phi) and sd = mu, so 1.4826 * MAD = 0.713 * sd.
    median_noise = float(np.median(noise_psd))
    mad = float(np.median(np.abs(noise_psd - median_noise)))
    mad_std_noise = 1.4826 * mad            # diagnostic only
    mu_noise = max(median_noise / np.log(2.0), 1e-12)
    median_noise = max(median_noise, 1e-12)

    # 5. Exact chi2(2)/2 tail statistics
    I0 = peak_power / mu_noise               # Exp(1) ordinate at the peak
    log_p = -I0                              # ln p, exact, no underflow
    p_value = float(np.exp(log_p))           # 0.0 if I0 > ~745
    z_score = float(stats.norm.isf(p_value)) if p_value > 0.0 else float("inf")

    # 6. Scale-free power ratios (unchanged semantics)
    snr_peak_ratio = peak_power / median_noise
    snr_excess_ratio = (peak_power - median_noise) / median_noise
    snr_db = 10.0 * np.log10(max(snr_peak_ratio, 1e-12))

    return {
        'z_score': z_score,
        'p_value': p_value,
        'log_p_value': float(log_p),
        'I0': float(I0),
        'snr_peak_ratio': float(snr_peak_ratio),
        'snr_excess_ratio': float(snr_excess_ratio),
        'snr_db': float(snr_db),
        'peak_freq': float(actual_freq),
        'peak_power': peak_power,
        'mu_noise': float(mu_noise),
        'median_noise': median_noise,
        'mad_std_noise': float(mad_std_noise),
        'n_noise_bins': int(len(noise_psd)),
    }

# def calculate_spectral_snr_and_zscore(
#     freqs: np.ndarray,
#     psd_signal: np.ndarray,
#     analysis_freq: float,
#     freq_window: float,
#     exclude_window: float = None
# ) -> dict:
#     """
#     Calculates the robust Z-score and Peak-above-Median SNR for a specified target peak.
#
#     Parameters
#     ----------
#     freqs : np.ndarray
#         1D array of frequency values (Hz).
#     psd_signal : np.ndarray
#         1D array of Power Spectral Density values corresponding to `freqs`.
#     analysis_freq : float
#         Target frequency of interest f_0 (e.g., beat frequency).
#     freq_window : float
#         Half-width of the local noise analysis window around analysis_freq.
#         Local window spans [analysis_freq - freq_window, analysis_freq + freq_window].
#     exclude_window : float, optional
#         Half-width of the exclusion zone around analysis_freq to mask out the signal
#         peak itself. Defaults to 2 * frequency_step if None.
#
#     Returns
#     -------
#     dict
#         - 'z_score': Robust Z-score (peak height in standard deviations above median noise)
#         - 'snr_peak_ratio': Ratio of peak power to median noise (S_peak / mu_local)
#         - 'snr_excess_ratio': Relative excess power above median ((S_peak - mu_local) / mu_local)
#         - 'snr_db': Peak ratio in dB (10 * log10(snr_peak_ratio))
#         - 'peak_freq': Actual frequency bin location used for the peak
#         - 'peak_power': Power S(f_0) at peak bin
#         - 'median_noise': Local median noise floor (mu_local)
#         - 'mad_std_noise': Scaled MAD estimate of local noise standard deviation (sigma_local)
#     """
#     freqs = np.asarray(freqs)
#     psd_signal = np.asarray(psd_signal)
#
#     # 1. Locate closest frequency bin to target analysis frequency
#     peak_idx = np.argmin(np.abs(freqs - analysis_freq))
#     actual_freq = freqs[peak_idx]
#     peak_power = psd_signal[peak_idx]
#
#     # Frequency bin resolution
#     df = np.median(np.diff(freqs)) if len(freqs) > 1 else 1.0
#
#     if exclude_window is None:
#         exclude_window = 2.0 * df
#
#     # 2. Define local window and exclusion masks
#     in_local_window = (freqs >= actual_freq - freq_window) & (freqs <= actual_freq + freq_window)
#     in_exclude_window = (freqs >= actual_freq - exclude_window) & (freqs <= actual_freq + exclude_window)
#
#     # Noise region: inside local window, outside peak exclusion zone
#     noise_mask = in_local_window & (~in_exclude_window)
#     noise_psd = psd_signal[noise_mask]
#
#     if len(noise_psd) < 3:
#         raise ValueError(
#             f"Insufficient background noise bins ({len(noise_psd)} found). "
#             "Increase `freq_window` or decrease `exclude_window`."
#         )
#
#     # 3. Noise statistics under the chi2_2/2 (exponential) null.
#     #    For Exp(mu): median = mu*ln(2), hence mu = median/ln(2).
#     #    MAD = mu*ln(phi) and sd = mu, so 1.4826*MAD = 0.713*sd).
#     median_noise = np.median(noise_psd)
#     mu_noise = median_noise / np.log(2.0)
#
#     # Avoid division by zero
#     median_noise = max(median_noise, 1e-12)
#     mu_noise = max(mu_noise, 1e-12)
#
#     # 4. Compute metrics: exact chi-squared tail instead of a Gaussian z.
#     #    Single periodogram ordinate: I ~ Exp(1), p = exp(-I).
#     #    Welch-averaged over n_avg segments: I ~ Gamma(n_avg, 1/n_avg);
#     #    gamma.sf reduces to exp(-I) when n_avg = 1. In that case estimate
#     #    the floor with np.mean(noise_psd) instead of the median.
#     I = peak_power / mu_noise
#     p_value = stats.gamma.sf(I, a=n_avg, scale=1.0 / n_avg)  # exact one-sided p
#     z_score = stats.norm.isf(p_value)          # tail-equivalent Gaussian sigma
#     snr_peak_ratio = peak_power / median_noise
#     snr_excess_ratio = (peak_power - median_noise) / median_noise
#     snr_db = 10.0 * np.log10(max(snr_peak_ratio, 1e-12))
#     return {
#         'z_score': float(z_score),
#         'snr_peak_ratio': float(snr_peak_ratio),
#         'snr_excess_ratio': float(snr_excess_ratio),
#         'snr_db': float(snr_db),
#         'peak_freq': float(actual_freq),
#         'peak_power': float(peak_power),
#         'median_noise': float(median_noise),
#         'mad_std_noise': float(sigma_noise),
#         'n_noise_bins': int(len(noise_psd))
#     }


def compute_SNR(freqs, psd_values, f):
    """Computes and returns SNR given PSD_values and corresponding frequencies."""

    window = 5  # 5 Hz-window around f

    # Frequency closest to f
    arg_f = np.argmin(np.abs(freqs - f))
    print(f"SNR (old) frequency: {freqs[arg_f]} Hz")
    # Finding the indexes of frequencies around the input frequency
    noise_mask = (freqs >= freqs[arg_f] - window) & (freqs <= freqs[arg_f] + window) & (freqs != freqs[arg_f])

    # Local noise average
    noise_avg = np.mean(psd_values[noise_mask])

    # calculate SNR
    if noise_avg > 0:
        SNR = ((psd_values[arg_f]) / noise_avg)

    # Omit values that does not produce spikes
    else:
        SNR = np.nan

    return SNR


def run_single_cell_simulation(sim_time=10e3,
                               f_values=[10.0], target_stim_dVm=0.3,
                               noise_level_Vm=4.0,
                               noise_type="gaussian", noise_freqs=None,
                               syn_n_ex=800, syn_rate=10., syn_ampl=0.,
                               syn_freq=20., tau_syn=2.,
                               tau_ou=5.,
                               C=100,
                               V_th=-50.0, E_m=-60.0, tau_m=10,
                               seed=2, resolution=0.1, sim_name="test",
                               save_dir="results", force_rerun=False,
                               save_Vm="cut", description=""):
    """This function creates:
    -Single iaf_psc_alpha neuron (LIF w/alpha-shaped postsynaptic currents),
     or iaf_psc_exp for noise_type="ou" (see below)
    -noise using a noise_generator (Gaussian distribution, or low-pass filtered
     into an Ornstein-Uhlenbeck current), step_current_generator (multisine)
     or balanced excitatory/inhibitory Poisson synaptic input (syn_noise)
    -spike_recorder to get the spike times
    -multimeter to plot the membrane potential manually
    -deterministic sinusoidal inputs using AC_generators

    One or two sine currents are connected to the neuron, as well as noise,
    to stimulate the neuron.
    The simulation is run and the function returns
    the dataframe "results" containing:
    -spike_times : times when an action potential occurs
    -V_m : membrane potential
    -V_th : threshold potential
    -sim_time: Simulation time
    -times : times when Vm was recorded
    -noise_type: Type of noise applied ("gaussian", "multisine", "ou" or "syn_noise")

    For noise_type="ou" the neuron receives an Ornstein-Uhlenbeck (exponentially
    correlated, Lorentzian-spectrum) current with correlation time `tau_ou`
    (ms), whose std is set (find_ou_noise_std) so that it drives a
    `noise_level_Vm` mV Vm standard deviation. It is generated inside NEST
    (no precomputed current, so no memory cost): the neuron is an
    iaf_psc_exp with tau_syn_ex = `tau_ou`, and a noise_generator is connected
    to its filtered current port (receptor_type=1), which low-pass filters
    the white noise into an exact discrete OU process. For current inputs on
    the default port (the sines) iaf_psc_exp and iaf_psc_alpha are identical,
    and the neuron receives no synaptic input, so only the noise changes.

    For noise_type="syn_noise" the neuron receives `syn_n_ex` excitatory and
    syn_n_ex/4 inhibitory inputs (parrot_neurons relaying independent
    realisations of one sinusoidal_poisson_generator with mean rate
    `syn_rate`, modulation amplitude `syn_ampl` (spikes/s) and frequency
    `syn_freq` (Hz)). Inhibitory weights are 4 times stronger, so the mean
    input cancels, and the excitatory weight is set (find_syn_noise_weight)
    so that the input drives a `noise_level_Vm` mV Vm standard deviation.
    `tau_syn` (ms) is the alpha-PSC time constant of both synapse types.

    The results are saved to a pickle file (together with all input
    parameters) inside ``save_dir``. On subsequent calls the function will
    load the saved results instead of rerunning the simulation, provided the
    saved parameters exactly match the current input parameters. Set
    ``force_rerun=True`` to always rerun and overwrite the saved file.
    save_Vm can be "full" or "cut" (default: "full")"""

    # All input parameters that define the simulation. Saved together with the
    # results so that a cached run can be verified against the current request.
    params = {
        "sim_time": sim_time,
        "f_values": f_values,
        "target_stim_dVm": target_stim_dVm,
        "noise_level_Vm": noise_level_Vm,
        "noise_type": noise_type,
        "noise_freqs": noise_freqs if (noise_freqs is None or isinstance(noise_freqs, list)) else list(noise_freqs),
        "C": C,
        "V_th": V_th,
        "E_m": E_m,
        "tau_m": tau_m,
        "seed": seed,
        "resolution": resolution,
        "sim_name": sim_name,
    }
    if noise_type == "syn_noise":
        # Only added for syn_noise so existing cache files remain valid.
        params.update({
            "syn_n_ex": syn_n_ex,
            "syn_rate": syn_rate,
            "syn_ampl": syn_ampl,
            "syn_freq": syn_freq,
            "tau_syn": tau_syn,
        })
    elif noise_type == "ou":
        # neuron_model marks the in-NEST filtered-noise implementation, so
        # caches from the earlier precomputed-current version are rerun.
        params.update({"tau_ou": tau_ou, "neuron_model": "iaf_psc_exp"})

    save_path = os.path.join(save_dir, f"{sim_name}.pkl")

    # Try to load a previous run instead of simulating again.
    if not force_rerun and os.path.isfile(save_path):
        try:
            with open(save_path, "rb") as f:
                saved = pickle.load(f)
        except (pickle.UnpicklingError, EOFError, ValueError) as e:
            # A truncated/corrupt cache file (e.g. an interrupted write from a
            # previous run) - discard it and rerun the simulation.
            print(f"Could not load saved results from '{save_path}' ({e}) - "
                  f"rerunning simulation.")
            saved = None

        if saved is not None:
            saved_params = saved.get("params", {})
            params_match = (saved_params == params)
            # Support backwards compatibility with legacy cache files created before noise_type
            if not params_match and noise_type == "gaussian" and noise_freqs is None:
                legacy_params = {k: v for k, v in params.items() if k not in ("noise_type", "noise_freqs")}
                if saved_params == legacy_params:
                    params_match = True

            if params_match:
                print(f"Loading saved results from '{save_path}'")
                return saved["results"]

            print(f"Saved parameters in '{save_path}' differ from the requested "
                  f"parameters - rerunning simulation.")

    import nest

    nest.ResetKernel()
    nest.verbosity = nest.VerbosityLevel.INFO
    nest.SetKernelStatus({"print_time": True})
    nest.SetKernelStatus({"resolution": resolution})
    nest.rng_seed = seed

    cutoff = 1000

    neuron = nest.Create("iaf_psc_exp" if noise_type == "ou" else "iaf_psc_alpha")

    neuron.set(V_th=V_th)
    neuron.set(V_m=E_m)
    neuron.set(C_m=C)
    neuron.set(V_reset=E_m)
    neuron.set(E_L=E_m)
    neuron.set(I_e=0)
    neuron.set(tau_m=tau_m)

    if noise_type == "gaussian":
        # Convert the requested Vm noise level (mV std) into the noise_generator
        # current std (pA) via the neuron's subthreshold RC response, so the noise
        # alone drives a `noise_level_Vm` mV standard deviation of the membrane.
        I_noise = find_noise_std(noise_level_Vm, tau_m=tau_m, C_m=C, resolution=resolution)

        noise = nest.Create(
            "noise_generator",
            1,
            params=[
                {"mean": 0.0, "std": I_noise, "dt": resolution},
            ]
        )
    elif noise_type == "multisine":
        # Option B: Precomputed multisine noise via step_current_generator
        tvec_noise, I_t, noise_freqs_used, I_noise = generate_multisine_current(
            sim_time=sim_time,
            cutoff=cutoff,
            resolution=resolution,
            noise_level_Vm=noise_level_Vm,
            noise_freqs=noise_freqs,
            tau_m=tau_m,
            C_m=C,
            seed=seed,
        )
        amp_times = tvec_noise[tvec_noise >= resolution]
        amp_values = I_t[tvec_noise >= resolution]
        noise = nest.Create(
            "step_current_generator",
            params={
                "amplitude_times": list(amp_times),
                "amplitude_values": list(amp_values),
            }
        )
    elif noise_type == "ou":
        # White noise low-pass filtered by the neuron's tau_syn_ex = tau_ou
        # (receptor_type=1, connected below) into an OU current. I_noise is
        # the noise_generator std, I_ou the resulting OU current std.
        neuron.set(tau_syn_ex=tau_ou)
        I_noise, I_ou = find_ou_noise_std(noise_level_Vm, tau_ou, tau_m=tau_m,
                                          C_m=C, resolution=resolution)
        noise = nest.Create(
            "noise_generator",
            params={"mean": 0.0, "std": I_noise, "dt": resolution},
        )
    elif noise_type == "syn_noise":
        # Balanced synaptic noise: 4 times more excitatory than inhibitory
        # inputs, inhibitory weights 4 times stronger, so the mean input
        # current (and its rate modulation) cancels.
        ei_ratio = 4
        g = 4.
        syn_n_in = int(round(syn_n_ex / ei_ratio))
        neuron.set(tau_syn_ex=tau_syn, tau_syn_in=tau_syn)
        I_noise = find_syn_noise_weight(noise_level_Vm, syn_n_ex, syn_rate,
                                        ei_ratio=ei_ratio, g=g, tau_syn=tau_syn,
                                        tau_m=tau_m, C_m=C, resolution=resolution)
        # Each parrot relays its own realisation of the modulated rate.
        noise = nest.Create("sinusoidal_poisson_generator", params={
            "rate": syn_rate,
            "amplitude": syn_ampl,
            "frequency": syn_freq,
            "phase": 0.0,
        })
        parrots_ex = nest.Create("parrot_neuron", syn_n_ex)
        parrots_in = nest.Create("parrot_neuron", syn_n_in)
        nest.Connect(noise, parrots_ex)
        nest.Connect(noise, parrots_in)
        syn_delay = 1.5
        nest.Connect(parrots_ex, neuron,
                     syn_spec={"weight": I_noise, "delay": syn_delay})
        nest.Connect(parrots_in, neuron,
                     syn_spec={"weight": -g * I_noise, "delay": syn_delay})
    else:
        raise ValueError(f"Unknown noise_type '{noise_type}'. "
                         f"Must be 'gaussian', 'multisine', 'ou' or 'syn_noise'.")

    multimeter = nest.Create(
        "multimeter",
        params={
            "interval": resolution,
            "record_from": ["V_m"],
            "start": cutoff,
        }
    )

    # Convert the requested Vm-deviation target into a per-frequency current
    # amplitude (pA) using the neuron's subthreshold RC response, so that each
    # sine alone would drive a `target_stim_dVm` mV deviation at its frequency.
    I_amp = [find_I(target_stim_dVm, f_, tau_m=tau_m, C_m=C) for f_ in f_values]

    sine = nest.Create(
        "ac_generator",
        len(f_values),
        params=[{"amplitude": a_, "frequency": f_} for a_, f_ in zip(I_amp, f_values)]
    )

    spike_recorder = nest.Create("spike_recorder",
                                 params={"start": cutoff})

    # Connections
    nest.Connect(multimeter, neuron)
    nest.Connect(neuron, spike_recorder)
    nest.Connect(sine, neuron)
    if noise_type == "ou":  # filtered current port
        nest.Connect(noise, neuron, syn_spec={"receptor_type": 1})
    elif noise_type != "syn_noise":  # syn_noise is connected through parrots
        nest.Connect(noise, neuron)

    # Simulating and recording results
    nest.Simulate(sim_time + cutoff + 1)

    mm_data = multimeter.get("events")
    events = spike_recorder.get("events")
    ts = events["times"] - cutoff
    V_m = mm_data["V_m"]
    times = np.arange(len(V_m)) * resolution

    # Return results
    results = {
        "spike_times": ts,
        "firing_rate": len(ts) / sim_time * 1000,
        "target_stim_dVm": target_stim_dVm,
        "I_amp": I_amp,
        "noise_level_Vm": noise_level_Vm,
        "I_noise": I_noise,
        "noise_type": noise_type,
    }
    if noise_type == "ou":
        results.update({"tau_ou": tau_ou, "I_ou": I_ou})
    if save_Vm == "cut":
        savemask = times < 10000
        results.update({ "Vm": V_m[savemask], "times": times[savemask] ,})
    elif save_Vm == "full":
        results.update({ "Vm": V_m, "times": times ,})
    elif save_Vm == "none":
        pass
    else:
        raise ValueError("save_Vm must be 'full', 'cut' or 'none'")
    # Save the results together with all input parameters so the run can be
    # loaded (and verified) instead of rerun next time.
    os.makedirs(save_dir, exist_ok=True)
    # Write to a temporary file first and atomically replace the target, so an
    # interrupted write can never leave a truncated cache file behind.
    tmp_path = save_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump({"params": params, "results": results}, f)
    os.replace(tmp_path, save_path)
    print(f"Saved results to '{save_path}'")
    return results


def plot_single_cell_results(results, sim_params,
                             welch_segments=8, max_f=3000, tlim=[5, 6],
                             firing_rate_bin_size=None, use_welch=True, fig_folder="figures"):
    """Analyses and plots the output of run_single_cell_simulation.

    Computes the Vm and firing-rate spectra (with their SNR at stim_freq) and
    produces the membrane-potential trace and (zoomed) PSD panels, saving the
    figure to a PNG named after the simulation. Simulation-defining values
    that are not part of `results` (sim_time, V_th, resolution, sim_name) are
    read from `sim_params`.

    The panels of Figure S1 were made with this function (for sim_params_S1,
    sim_params_S2 and sim_params_S3) and combined by hand into
    supplementary/single_cell_inputs.pdf."""

    print("Plotting single cell results...")
    sim_time = sim_params["sim_time"]
    V_th = sim_params["V_th"]
    resolution = sim_params["resolution"]
    sim_name = sim_params["sim_name"]
    stim_freqs = sim_params["f_values"]
    if len(stim_freqs) == 2:
        stim_freq = np.abs(stim_freqs[1] - stim_freqs[0])
    elif len(stim_freqs) == 1:
        stim_freq = stim_freqs[0]
    else:
        raise ValueError("stim_freqs must be a list of length 1 or 2")

    if firing_rate_bin_size is None:
        firing_rate_bin_size = resolution

    if "Vm" in results:
        has_vm = True
        print(f"Max Vm deviation: ", np.max(np.abs(results["Vm"] - np.mean(results["Vm"]))))
    else:
        has_vm = False

    spike_rate, t_bins = find_spike_rate(results["spike_times"], firing_rate_bin_size, sim_time)

    print("Calculating PSDs...")
    if use_welch:
        # Sampling rate (measurements per sec)
        fs_fr = 1000. / firing_rate_bin_size
        # print(f"Sampling rate: {fs_fr} Hz")
        freqs_fr, fr_psd = welch(spike_rate, fs=fs_fr, nperseg=len(spike_rate) // welch_segments,
                                  noverlap=(len(spike_rate) // welch_segments) // 2)
        # print("len fr: ", len(freqs_fr), freqs_fr[:3])
        if has_vm:
            fs = 1000 / resolution
            freqs_vm, vm_psd = welch(results["Vm"], fs=fs, nperseg=len(results["Vm"]) // welch_segments,
                                     noverlap=(len(results["Vm"]) // welch_segments) // 2)

    else:
        freqs_fr, fr_psd = return_freq_and_psd(t_bins, spike_rate)
        fr_psd = fr_psd[0]


        if has_vm:
            freqs_vm, vm_psd = return_freq_and_psd(results["times"], results["Vm"])
            vm_psd = vm_psd[0]
            print(freqs_vm)
    fr_SNR_old = compute_SNR(freqs_fr, fr_psd, stim_freq)

    snr_results = calculate_spectral_snr_and_zscore(freqs_fr, fr_psd, stim_freq, freq_window=5)
    fr_SNR = snr_results['snr_peak_ratio']
    print("===========")
    print("Sim name: ", sim_name)
    print(f"Old SNR: {fr_SNR_old}")
    print(f"New SNR: {snr_results}")

    if has_vm:
        vm_SNR_old = compute_SNR(freqs_vm, vm_psd, stim_freq)
        snr_results_vm = calculate_spectral_snr_and_zscore(freqs_vm, vm_psd, stim_freq, freq_window=5)
        vm_SNR = snr_results_vm['snr_peak_ratio']

    print("Making plot...")

    plt.close("all")
    fig = plt.figure(figsize=(10, 9))
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.95, hspace=0.6)
    if has_vm:

        if np.std(results["Vm"]) > 1:
            ylim = [-75, -44]
        else:
            ylim = [-61, -59]

        ax_vm = fig.add_subplot(311, ylim=ylim,
                                xlabel="time (s)", ylabel=r"$V_{\rm m}$ (mV)",
                                title=r"Firing rate: {0:.2f} Hz; STD($V_m$): {1:.2f} mV; {2}".format(
                                    results["firing_rate"], np.std(results["Vm"]), sim_params["description"]))
        ax_vm_psd = fig.add_subplot(323, title=f"SNR = {vm_SNR:.2f}", xlim=[1, max_f],
                                    xlabel="frequency (Hz)", ylabel=r"|$V_{\rm m}$|²/Hz")
        ax_vm_psd_zoom = fig.add_subplot(325, title=f"SNR = {vm_SNR:.2f}",
                                         # xlim=[np.min(stim_freqs) - 10, np.max(stim_freqs) + 10],
                                         xlim=[stim_freq - 10, stim_freq + 10],
                                         ylim=[0, vm_psd[np.argmin(np.abs(freqs_vm - stim_freq))] * 5],
                                         xlabel="frequency (Hz)", ylabel=r"|$V_{\rm m}$|²/Hz")
        ax_vm.plot(results["times"] / 1000, results["Vm"], 'k')
        ax_vm.set_xlim(tlim)
        for t in results["spike_times"]:
            ax_vm.vlines(x=t / 1000, ymin=V_th, ymax=V_th + 5, color="r")

        ax_vm_psd.axvline(x=stim_freq, lw=0.5, ls='--', color='gray')
        ax_vm_psd_zoom.axvline(x=stim_freq, lw=0.5, ls='--', color='gray')

        ax_vm_psd_zoom.plot(freqs_vm[freqs_vm < max_f], vm_psd[freqs_vm < max_f], 'k')
        ax_vm_psd.loglog(freqs_vm[freqs_vm < max_f], vm_psd[freqs_vm < max_f], 'k')

    ax_fr_psd = fig.add_subplot(324, title=f"SNR = {fr_SNR:.2f}; z-score = {snr_results['z_score']:.2f}",
                                xlim=[1, max_f],
                                xlabel="frequency (Hz)", ylabel="|firing rate|²/Hz")


    if np.max(np.abs(fr_psd)) > 0:
        ax_fr_psd_zoom = fig.add_subplot(326,
                                         # xlim=[np.min(stim_freqs) - 10, np.max(stim_freqs) + 10],
                                         xlim=[stim_freq - 10, stim_freq + 10],
                                         ylim=[0, fr_psd[np.argmin(np.abs(freqs_fr - stim_freq))] * 1.2],
                                         xlabel="frequency (Hz)", ylabel="|firing rate|²/Hz")


        ax_fr_psd.axvline(x=stim_freq, lw=0.5, ls='--', color='gray')
        ax_fr_psd_zoom.axvline(x=stim_freq, lw=0.5, ls='--', color='gray')

        ax_fr_psd.loglog(freqs_fr[freqs_fr < max_f], fr_psd[freqs_fr < max_f], 'k')

        ax_fr_psd_zoom.plot(freqs_fr[freqs_fr < max_f], fr_psd[freqs_fr < max_f], 'k')

    simplify_axes(fig.axes)

    os.makedirs(fig_folder, exist_ok=True)
    plt.savefig(os.path.join(fig_folder,
                     f"{sim_name}_{welch_segments}_{int(sim_time / 1000)}s.pdf"))

    return fig


def _stim_freq_from_f_values(f_values):
    """Frequency at which the SNR is evaluated: the difference (beat) frequency
    for a two-carrier drive, or the single carrier otherwise."""
    if len(f_values) == 2:
        return np.abs(f_values[1] - f_values[0])
    elif len(f_values) == 1:
        return f_values[0]
    raise ValueError("f_values must be a list of length 1 or 2")


# Visual style borrowed from 'psd-single-neuron (3).ipynb'.
_NB_TEAL = "#006D5B"    # main traces / axis labels
_NB_FACE = 'w'#"#F5F5F5"    # panel background
_NB_SPINE = "#333333"   # spines / ticks / scale bars
_NB_GRID = "#B0B0B0"    # grid lines
_NB_CARRIER = "#2563EB"  # carrier-frequency markers (blue)


def _apply_nb_style(ax):
    """Apply the notebook's panel styling (background, spines, grid, colours)."""
    ax.set_facecolor(_NB_FACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_NB_SPINE)
    ax.spines["bottom"].set_color(_NB_SPINE)
    ax.tick_params(axis="both", colors=_NB_SPINE)
    ax.xaxis.label.set_color(_NB_TEAL)
    ax.yaxis.label.set_color(_NB_TEAL)
    #ax.grid(color=_NB_GRID, linestyle="-", linewidth=0.5)
    ax.grid(False)


def plot_combined_single_cell_examples(fig_1_list, max_f=2200, tlim=[6, 6.2],
                                       firing_rate_bin_size=None,
                                       vm_ylim=(-72, -44),
                                       time_scale_ms=50.0,
                                       amp_scale_mV=10.0,
                                       carrier_zoom_margin=10.0,
                                       colors=None,
                                       psd_segments=None,
                                       freq_resolution=0.005,
                                       band_halfwidth=0.05,
                                       freq_window=5.0,
                                       mark_beat_band=False,
                                       fig_folder="figures",
                                       save_name="combined_single_cell_examples.png"):
    """Plot several single-cell simulations overlaid in one figure, in the
    visual style of 'psd-single-neuron (3).ipynb' (light-grey background,
    DejaVu Serif, subtle grid), using one colour per entry throughout.

    `fig_1_list` is a list of `sim_params` dicts (each a valid keyword-argument
    set for run_single_cell_simulation, e.g. the fig_1_list built in __main__).
    Because the membrane potentials are almost identical across entries, all of
    them share a single, full-width top panel; their spectra are shown in the
    two columns below it:

        top (spanning both columns) : every entry's membrane potential, one
            colour per entry, with per-entry spike markers in a small raster
            band above the traces. The axes are removed; time and amplitude are
            indicated by scale bars (`time_scale_ms`, `amp_scale_mV`) instead.
        bottom-left  : PSD of the membrane potential, one colour per entry,
        bottom-right : PSD of the firing rate, one colour per entry.

    Panel/line titles are NOT drawn on the figure; the text (firing rate,
    STD(Vm), SNRs) is printed to stdout when the figure is made. A legend keyed
    by `sim_name` identifies the colours.

    A single zoom inset is added to the bottom-right panel (firing-rate PSD),
    spanning the two carrier frequencies (with `carrier_zoom_margin` Hz padding)
    to show that both carriers are present, deliberately excluding the beat
    frequency. It is drawn only if some entry has two carriers.

    `colors` optionally overrides the per-entry colours (a list at least
    `len(fig_1_list)` long); otherwise the tab10 palette is used. Runs are
    obtained through run_single_cell_simulation, so cached results are reused;
    each entry must have been run with save_Vm=True (the default) for the Vm
    panels to be available.

    Spectra are estimated with Welch at a *fixed* frequency resolution
    `freq_resolution` (Hz), i.e. nperseg = fs / freq_resolution, so the bin
    width is identical for all entries regardless of their duration and longer
    runs simply average more segments (set `freq_resolution=None` to fall back
    to the old `psd_segments` behaviour, or to the plain periodogram if
    `psd_segments` is None too). The SNR and z-score at the beat frequency are
    computed from the power *integrated* over a band of half-width
    `band_halfwidth` (Hz) around the line, compared with equally wide control
    bands within +/- `freq_window` Hz (calculate_band_snr_and_zscore). Unlike
    the peak-bin measure, this is invariant with respect to the frequency
    resolution, so a finer or coarser df no longer changes the SNR value.

    Note on the *visual* height of the beat peak: the beat is an essentially
    infinitely narrow line, so its PSD value scales as 1/df while the (white)
    shot-noise floor is independent of df. The peak's visibility above the
    floor in the plotted spectrum is therefore always proportional to 1/df,
    whatever units are plotted. To show the line as it really is, df must be
    fine enough to resolve it; the default `freq_resolution` is therefore
    small (0.005 Hz, i.e. 200 s segments - a 1000-5000 s recording still
    averages 10-50 segments). Because the reported SNR/z-score are
    band-integrated, they are unaffected by this choice, so the display
    resolution can be made fine without inflating the statistics. With
    `mark_beat_band` the integration band and the estimated noise level are
    drawn in the beat-zoom panel, so the reader can judge the line against
    its own noise floor rather than by eye alone."""

    n = len(fig_1_list)
    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(n)]

    plt.close("all")
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig = plt.figure(figsize=(13, 13), facecolor="white")
    gs = fig.add_gridspec(len(fig_1_list) + 2, 4, height_ratios=[1.0, 1.0] + [1.] * n,
                          hspace=0.42, wspace=0.30, left=0.06, right=0.98,
                          top=0.96, bottom=0.04)

    ax_vm = fig.add_subplot(gs[0, :])

    # Spike raster band across the top of the Vm panel: one thin sub-row per
    # entry, coloured to match, so overlaid spike trains stay legible.
    band_hi = vm_ylim[1] - 0.02 * (vm_ylim[1] - vm_ylim[0])
    band_lo = band_hi - 0.18 * (vm_ylim[1] - vm_ylim[0])
    slot = (band_hi - band_lo) / max(n, 1)

    fr_for_inset = []   # (freqs, psd, color) collected for the carrier zoom
    beat_stats = []     # (sim_name, color, band-SNR result) for the beat zoom
    carriers = None
    handles, labels = [], []

    for row, sim_params in enumerate(fig_1_list):
        ax_vm_psd = fig.add_subplot(gs[row + 1, :2], xlim=[1, max_f], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{mV}^2/\mathrm{Hz}$]", ylim=[1e-6, 1e1])
        ax_fr_psd = fig.add_subplot(gs[row + 1, 2:], xlim=[1, max_f], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{spikes}^2/\mathrm{Hz}$]", ylim=[1e-1, 1e3])

        results = run_single_cell_simulation(**sim_params)

        sim_time = sim_params["sim_time"]
        sim_name = sim_params.get("description", f"entry {row}")
        f_values = sim_params["f_values"]
        stim_freq = _stim_freq_from_f_values(f_values)
        color = colors[row]

        have_vm = "Vm" in results
        if not have_vm:
            print(f"'{sim_name}' has no saved Vm (save_Vm=False) - skipping its "
                  f"Vm trace/PSD.")

        # --- Spectra ----------------------------------------------------------
        spike_rate, t_bins = find_spike_rate(
            results["spike_times"], firing_rate_bin_size, sim_time)
        fs_fr = 1000 / sim_params["resolution"]
        if freq_resolution is not None:
            freqs_fr, fr_psd = welch_psd_fixed_resolution(
                spike_rate, fs_fr, freq_resolution=freq_resolution)
        elif psd_segments is None:
            freqs_fr, fr_psd = return_freq_and_psd(t_bins, spike_rate)
            fr_psd = fr_psd[0]
        else:
            freqs_fr, fr_psd = welch(spike_rate,
                                     fs=fs_fr,
                                     nperseg=len(spike_rate) // psd_segments,
                                      noverlap=(len(spike_rate) // psd_segments) // 2)

        # Band-integrated SNR/z-score (resolution independent, see
        # calculate_band_snr_and_zscore).
        fr_SNR_res = calculate_non_welch_snr_and_zscore(
            freqs_fr, fr_psd, stim_freq, #band_halfwidth=band_halfwidth,
            freq_window=freq_window)
        fr_SNR = fr_SNR_res['snr_peak_ratio']
        fr_z_score = fr_SNR_res['z_score']

        if have_vm:
            fs = 1000 / sim_params["resolution"]
            if freq_resolution is not None:
                freqs_vm, vm_psd = welch_psd_fixed_resolution(
                    results["Vm"], fs, freq_resolution=freq_resolution)
            elif psd_segments is None:
                freqs_vm, vm_psd = return_freq_and_psd(results["times"], results["Vm"])
                vm_psd = vm_psd[0]
            else:
                freqs_vm, vm_psd = welch(results["Vm"], fs=fs, nperseg=len(results["Vm"]) // psd_segments,
                                          noverlap=(len(results["Vm"]) // psd_segments) // 2)
            vm_SNR_res = calculate_non_welch_snr_and_zscore(
                freqs_vm, vm_psd, stim_freq,
                freq_window=freq_window)
            vm_z_score = vm_SNR_res['z_score']
            vm_SNR = vm_SNR_res['snr_peak_ratio']

        #ax_fr_psd.set_title(f"{sim_name} - PSD of fr: SNR at {stim_freq:.0f} Hz = {fr_SNR:.2f}; z-score = {fr_z_score:.2f}")

        # --- Titles: printed to stdout, NOT drawn on the figure ---------------
        vm_title = f"{sim_name} - Vm: firing rate {results['firing_rate']:.2f} Hz"
        if have_vm:
            vm_title += f", STD(Vm) {np.std(results['Vm']):.2f} mV"
        print(vm_title)
        if have_vm:
            print(f"{sim_name} - PSD of Vm: band SNR at {stim_freq:.0f} Hz = "
                  f"{vm_SNR:.2f} (z = {vm_z_score:.1f}, "
                  f"p = {vm_SNR_res['p_value']:.3g}, "
                  # f"df = {vm_SNR_res['df']:.3g} Hz, "
                  # f"{vm_SNR_res['n_band_bins']} band bins, "
                  # f"{vm_SNR_res['n_control_bands']} control bands)"
            )
        print(f"{sim_name} - PSD of firing rate: band SNR at {stim_freq:.0f} Hz = "
              f"{fr_SNR:.2f} (z = {fr_z_score:.1f}, "
              # f"p = {fr_SNR_res['p_value']:.3g}, "
              # f"df = {fr_SNR_res['df']:.3g} Hz, "
              # f"{fr_SNR_res['n_band_bins']} band bins, "
              # f"{fr_SNR_res['n_control_bands']} control bands)"
              )

        # --- Top panel: overlaid Vm traces + per-entry spike raster ----------
        if have_vm:
            tlim_mask = (results["times"] / 1000 >= tlim[0]) & (results["times"] / 1000 <= tlim[1])

            line, = ax_vm.plot(results["times"][tlim_mask] / 1000, results["Vm"][tlim_mask],
                               color=color, lw=2 - row*0.3, label=sim_name)
            handles.append(line)
            labels.append(sim_name)
        y_lo = band_lo + row * slot
        ax_vm.vlines(results["spike_times"] / 1000, y_lo, y_lo + 0.8 * slot,
                     color=color, lw=3)

        # --- Bottom-left: Vm PSD ---------------------------------------------
        if have_vm:
            mask = (freqs_vm >= 1) & (freqs_vm < max_f)
            ax_vm_psd.loglog(freqs_vm[mask], vm_psd[mask], color=color,
                             label=sim_name)

        # --- Bottom-right: firing-rate PSD -----------------------------------
        mask = (freqs_fr >= 1) & (freqs_fr < max_f)
        ax_fr_psd.loglog(freqs_fr[mask], fr_psd[mask], color=color,
                         label=sim_name)

        # Remember the two carriers (from any two-carrier entry) for the inset.
        if len(f_values) == 2:
            carriers = sorted(float(f) for f in f_values)
            fr_for_inset.append((freqs_fr[mask], fr_psd[mask], color))
        beat_stats.append((sim_name, color, fr_SNR_res))

        # --- Spectral-panel styling ----------------------------------------------
        for ax in (ax_vm_psd, ax_fr_psd):
            _apply_nb_style(ax)

    # --- Top-panel styling: no axes, scale bars, legend ----------------------
    ax_vm.set_xlim(tlim)
    ax_vm.set_ylim(vm_ylim)
    ax_vm.axis("off")

    x_span = tlim[1] - tlim[0]
    y_span = vm_ylim[1] - vm_ylim[0]
    x0 = tlim[0] + 0.02 * x_span
    y0 = vm_ylim[0] + 0.10 * y_span - 2
    t_len = time_scale_ms / 1000.0  # ms -> s (x-axis is in seconds)
    ax_vm.plot([x0, x0 + t_len], [y0, y0], color=_NB_TEAL, lw=2.5,
               solid_capstyle="butt")
    ax_vm.text(x0 + t_len / 2, y0 - 0.03 * y_span, f"{time_scale_ms:.0f} ms",
               ha="center", va="top", color=_NB_TEAL, fontsize=11)
    ax_vm.plot([x0, x0], [y0, y0 + amp_scale_mV], color=_NB_TEAL, lw=2.5,
               solid_capstyle="butt")
    ax_vm.text(x0 - 0.015 * x_span, y0 + amp_scale_mV / 2,
               f"{amp_scale_mV:.0f} mV", ha="right", va="center",
               rotation=90, color=_NB_TEAL, fontsize=11)

    ax_vm.text(tlim[0] + 2, -57,
               r"$V_{\rm m}$", ha="center", va="top")

    if handles:
        ax_vm.legend(handles, labels, loc=(0.3, -0.1),
                     frameon=False, fontsize=10, ncol=min(len(handles), 4))

        # ax.legend(framealpha=1, edgecolor=_NB_SPINE, fontsize=9)

    # --- Carrier zoom inset on the firing-rate PSD panel ---------------------
    use_inset = True
    if (carriers is not None) and use_inset:
        lo_carrier = carriers[0] - carrier_zoom_margin
        hi_carrier = carriers[-1] + carrier_zoom_margin

        lo_beat = stim_freq - 10
        hi_beat = stim_freq + 10

        ax_vm_zoom_1 = fig.add_subplot(gs[-1, 0], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{mV}^2/\mathrm{Hz}$]", )
        ax_vm_zoom_2 = fig.add_subplot(gs[-1, 1], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{mV}^2/\mathrm{Hz}$]", )

        ax_fr_zoom_1 = fig.add_subplot(gs[-1, 2], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{spikes}^2/\mathrm{Hz}$]", )
        ax_fr_zoom_2 = fig.add_subplot(gs[-1, 3], xlabel="frequency [Hz]",
                                    ylabel=r"PSD [$\mathrm{spikes}^2/\mathrm{Hz}$]", )

        for freqs_fr, fr_psd, color in fr_for_inset:
            m_carrier_fr = (freqs_fr >= lo_carrier) & (freqs_fr <= hi_carrier)
            m_beat_fr = (freqs_fr >= lo_beat) & (freqs_fr <= hi_beat)
            m_carrier_vm = (freqs_vm >= lo_carrier) & (freqs_vm <= hi_carrier)
            m_beat_vm = (freqs_vm >= lo_beat) & (freqs_vm <= hi_beat)

            ax_vm_zoom_1.plot(freqs_vm[m_beat_vm], vm_psd[m_beat_vm], color=color)
            ax_vm_zoom_1.set_xlim(lo_beat, hi_beat)
            ax_fr_zoom_1.plot(freqs_fr[m_beat_fr], fr_psd[m_beat_fr], color=color)
            ax_fr_zoom_1.set_xlim(lo_beat, hi_beat)

            ax_vm_zoom_2.plot(freqs_vm[m_carrier_vm], vm_psd[m_carrier_vm], color=color)
            ax_vm_zoom_2.set_xlim(lo_carrier, hi_carrier)
            ax_fr_zoom_2.plot(freqs_fr[m_carrier_fr], fr_psd[m_carrier_fr], color=color)
            ax_fr_zoom_2.set_xlim(lo_carrier, hi_carrier)

        # Mark the integration band and the estimated noise floor, so the beat
        # line can be judged against its own noise level instead of by eye.
        if mark_beat_band and beat_stats:
            f_lo, f_hi = beat_stats[0][2]['band_freqs']
            ax_fr_zoom_1.axvspan(f_lo, f_hi, color=_NB_CARRIER, alpha=0.12, lw=0)
            for sim_name, color, res in beat_stats:
                n_bins = max(res['n_band_bins'], 1)
                noise_level = res['noise_power'] / (n_bins * res['df'])
                ax_fr_zoom_1.axhline(noise_level, color=color, ls="--",
                                     dashes=(3, 3), lw=0.9)

        # for c in carriers:
        #     axin.axvline(c, ls="--", dashes=(2, 4), lw=0.9, color=_NB_CARRIER)

        # axin.tick_params(labelsize=7)
        for ax in [ax_fr_zoom_1, ax_fr_zoom_2, ax_vm_zoom_1, ax_vm_zoom_2]:
            _apply_nb_style(ax)

        print(f"    (carrier zoom inset on firing-rate PSD: carriers "
              f"{carriers[0]:.0f} & {carriers[-1]:.0f} Hz)")

    mark_subplots(fig.axes, xpos=-0.05, ypos=1.07)

    fig.savefig(join(fig_folder, save_name), dpi=150)
    print(f"Saved figure to '{save_name}'")
    return fig


def plot_compare_Vms(sim_list):

    tlim = [3850, 4150]

    tlim_1 = [4026, 4076]
    tlim_2 = [4087., 4088.5]

    fig = plt.figure(figsize=[12, 8])
    fig.subplots_adjust(hspace=0.5, wspace=0.3, left=0.07, right=0.97, top=0.82)
    ax1 = fig.add_subplot(211, xlim=tlim, ylim=[-71, -49],
                          xlabel="time (ms)", ylabel=r"$V_{\rm m}$ (mV)")
    ax2 = fig.add_subplot(223, ylim=[-0.65, 0.65],
                          xlabel="time (ms)", ylabel=r"difference from 'only noise' (mV)",
                          xlim=tlim_1)
    ax3 = fig.add_subplot(224, ylim=[-52, -49.5],
                          xlabel="time (ms)",  ylabel=r"$V_{\rm m}$ (mV)",
                          xlim=tlim_2)
    clrs = ["C0", "C1", "C2", "C4"]

    # ax3.axhline(y=-50, c='gray', ls='--')

    ax1.axvspan(tlim_1[0], tlim_1[1], color='pink', alpha=0.2, lw=0)
    ax1.axvspan(tlim_2[0], tlim_2[1], color='cyan', alpha=0.2, lw=0)

    ax3.set_xticks(np.arange(tlim_2[0], tlim_2[1] + 0.1, 0.5))

    default_Vm = None
    for row, sim_params in enumerate(sim_list):
        results = run_single_cell_simulation(**sim_params)

        if default_Vm is None:
            default_Vm = results["Vm"]
        t_mask = (results["times"] > tlim[0]) & (results["times"] < tlim[1])
        ax1.plot(results["times"][t_mask], results["Vm"][t_mask],
                 label=sim_params["description"], c=clrs[row], linewidth=2.5 - row/2)

        ax3.plot(results["times"][t_mask], results["Vm"][t_mask],
                 label=sim_params["description"], c=clrs[row], linewidth=2.5 - row/2)

        if row != 0:
            ax2.plot(results["times"][t_mask], (results["Vm"] - default_Vm)[t_mask],
                     c=clrs[row], linewidth=2.5 - row/2)

        spikes_mask = (results["spike_times"] > tlim[0]) & (results["spike_times"] < tlim[1])
        for t in results["spike_times"][spikes_mask]:

            ax1.plot([t, t], [-48 + row * 3, -46 + row * 3],
                        linestyle="-", linewidth=2., c=clrs[row], clip_on=False)

    ax1.legend(frameon=False, ncol=1, loc=(0.25,0.9))
    simplify_axes([ax1, ax2, ax3])
    # mark_subplots(ax1, "A", xpos=-0.05, ypos=1.03)
    mark_subplots([ax1, ax2, ax3], "ABC", xpos=-0.05, ypos=1.06)
    fig.savefig(join("figures", "vm_compare.pdf"))


def plot_Vm_histogram(sim_list, psd_segments=4, ):

    fig = plt.figure(figsize=[10, 5])
    fig.subplots_adjust(hspace=0.4)
    ax_vm = fig.add_subplot(211, ylabel=r"$V_{\rm m}$ (mV)", xlabel="time (s)", xlim=[5, 7])
    ax_psd = fig.add_subplot(223, xlim=[1, 2200], xlabel="frequency (Hz)", ylabel=r"$V_{\rm m}$ PSD (mV²/Hz)")
    ax_hist = fig.add_subplot(224, xlabel=r"$V_{\rm m}$ (mV)", ylabel="density", xlim=[-75, -45])

    for row, sim_params in enumerate(sim_list):
        results = run_single_cell_simulation(**sim_params)
        Vm = results["Vm"]
        spike_times = results["spike_times"]
        T = (results["times"][-1] - results["times"][0]) / 1000
        fr = len(spike_times) / T
        vm_std = np.std(Vm)
        ax_vm.plot(results["times"] / 1000, results["Vm"], linewidth=1.,
                   label=sim_params["description"] + f" (STD: {vm_std:.2f}; FR: {fr:.2f} Hz)")
        fs = 1000 / sim_params["resolution"]
        if psd_segments is None:
            freqs_vm, vm_psd = return_freq_and_psd(results["times"], results["Vm"])
            vm_psd = vm_psd[0]
        else:
            freqs_vm, vm_psd = welch(results["Vm"], fs=fs, nperseg=len(results["Vm"]) // psd_segments,
                                     noverlap=(len(results["Vm"]) // psd_segments) // 2)


        ax_psd.loglog(freqs_vm, vm_psd, linewidth=1.)
        ax_hist.hist(Vm, bins=100, histtype="step", density=True)

    ax_vm.legend(frameon=False, loc=(0.4, 1.))
    simplify_axes(fig.axes)
    plt.savefig(join("figures", "Vm_histogram_high_spike_threshold.pdf"))


if __name__ == "__main__":

    dt = 0.025
    force_rerun = False
    welch_segments = 4
    # noise_type = "multisine"
    # noise_type = "gaussian"
    # noise_type = "syn_noise"
    noise_type = "ou"

    noise_level_Vm = 5.

    carrier_f = 2000.
    beat_f = 20.

    sim_params_1ABC = dict(
        sim_time=5000e3,
        target_stim_dVm=0.0,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig1A-C_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="only noise",
        save_Vm="full",
        noise_type = noise_type,
    )

    sim_params_noisy = dict(
        sim_time=5000e3,
        target_stim_dVm=0.3,
        f_values=[beat_f],
        noise_level_Vm=15,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig_noisy_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="noisy",
        save_Vm="full",
        noise_type = noise_type,
    )


    sim_params_S0 = dict(
        sim_time=10e3,
        target_stim_dVm=0.0,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-00.,
        resolution=dt,
        sim_name=f"FigS0_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="only noise - high spike threshold",
        save_Vm="full",
        noise_type=noise_type,
    )


    sim_params_S0_syn = dict(
        sim_time=100e3,
        target_stim_dVm=0.0,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        noise_type="syn_noise",
        syn_n_ex=800,
        syn_rate=10.,
        syn_ampl=0.,
        syn_freq=beat_f,
        tau_syn=2.,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"FigS0_dt:{dt}_{carrier_f}_{beat_f}_syn_noise",
        force_rerun=force_rerun,
        description="only synaptic noise - high spike threshold",
        save_Vm="full",
    )

    tau_ou = 5.
    sim_params_S0_ou = dict(
        sim_time=1000e3,
        target_stim_dVm=0.0,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        noise_type="ou",
        tau_ou=tau_ou,
        seed=2,
        V_th=-20.,
        resolution=dt,
        sim_name=f"FigS0_dt:{dt}_ou_tau:{tau_ou}",
        force_rerun=force_rerun,
        description="only OU noise - high spike threshold",
        save_Vm="full",
    )
    sim_params_S0_gauss = dict(
        sim_time=1000e3,
        target_stim_dVm=0.0,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        noise_type="gaussian",
        seed=2,
        V_th=-20.,
        resolution=dt,
        sim_name=f"FigS0_dt:{dt}_gaussian",
        force_rerun=force_rerun,
        description="only gaussian noise - high spike threshold",
        save_Vm="full",
    )


    sim_params_S1 = dict(
        sim_time=10e3,
        target_stim_dVm=0.3,
        f_values=[beat_f],
        noise_level_Vm=0.,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"FigS1_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="only beat stimulation",
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_1DEF = dict(
        sim_time=5000e3,
        target_stim_dVm=0.3,
        f_values=[beat_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig1D-F_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="20 Hz stimulation",
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_S2 = dict(
        sim_time=10e3,
        target_stim_dVm=0.3,
        f_values=[carrier_f],
        noise_level_Vm=0.,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"FigS2_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        description="carrier stimulation, no noise",
        force_rerun=force_rerun,
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_1GHI = dict(
        sim_time=5000e3,
        target_stim_dVm=0.3,
        f_values=[carrier_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig1G-I_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description=f"{int(carrier_f)} Hz stimulation",
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_S3 = dict(
        sim_time=10e3,
        target_stim_dVm=0.3,
        f_values=[carrier_f, carrier_f + beat_f],
        noise_level_Vm=0.,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"FigS3b_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        description="TI stimulation, no noise",
        force_rerun=force_rerun,
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_1JKL = dict(
        sim_time=5000e3,
        target_stim_dVm=0.3,
        f_values=[carrier_f, carrier_f + beat_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig1J-L_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}",
        force_rerun=force_rerun,
        description="TI stimulation",
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_weak = dict(
        sim_time=3000e3,
        target_stim_dVm=0.1,
        f_values=[carrier_f, carrier_f + beat_f],
        noise_level_Vm=noise_level_Vm,
        seed=2,
        V_th=-50.,
        resolution=dt,
        sim_name=f"Fig_weak-L_dt:{dt}_{carrier_f}_{beat_f}_{noise_type}_0.3",
        force_rerun=force_rerun,
        description="TI stimulation",
        save_Vm="full",
        noise_type=noise_type,
    )

    sim_params_list = [sim_params_S0_ou, sim_params_S1, sim_params_S2, sim_params_S3]
    fig_1_list = [sim_params_1ABC, sim_params_1DEF, sim_params_1GHI, sim_params_1JKL]

#     for sim_params in [sim_params_noisy]: #sim_params_list:#fig_1_list:
#        results = run_single_cell_simulation(**sim_params)
#        if sim_params["sim_name"].startswith("FigS2"):
#            tlim = [5, 5.01]
#        elif sim_params["sim_name"].startswith("FigS3b"):
#            tlim = [5, 5.05]
#        else:
#            tlim = [3.8, 4.2]
# #
#        plot_single_cell_results(results, sim_params, use_welch=True,
#                                 welch_segments=welch_segments, tlim=tlim)

    #plot_Vm_histogram([sim_params_S0_ou, sim_params_S0_gauss])
    # for psd_segments in [None, 1, 2, 4, 8, 10, 16]:
    #    print("PSD segments: ", psd_segments, "")
    #    plot_combined_single_cell_examples(fig_1_list,
    #                                       firing_rate_bin_size=dt,
    #                                       psd_segments=psd_segments,
    #                                       tlim=[3.8, 4.200],
    #                                       save_name=f"Fig1_combined_{psd_segments}psd_segments.pdf")

    # Fixed frequency resolution (df) + band-integrated SNR/z-score, which is
    # independent of df (see calculate_band_snr_and_zscore).
    freq_resolution = None #0.005
    band_halfwidth = None #0.05
    # plot_combined_single_cell_examples(fig_1_list,
    #                                   freq_resolution=freq_resolution,
    #                                   band_halfwidth=band_halfwidth,
    #                                   firing_rate_bin_size=dt,
    #                                   tlim = [3.850, 4.150],
    #                                   psd_segments=4,
    #                                   save_name=f"Fig1_combined_df{freq_resolution}_band{band_halfwidth}.pdf")

    plot_compare_Vms(fig_1_list)
