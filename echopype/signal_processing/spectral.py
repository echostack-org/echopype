"""Broadband spectral signal processing.

Based on Andersen et al. (2024), https://doi.org/10.1111/2041-210X.14261
and CRIMAC's Core/Calculation.py:
https://github.com/CRIMAC-WP4-Machine-learning/CRIMAC-Raw-To-Svf-TSf
"""

import numpy as np

from .power import _compute_complex_power
from .pulse_compression import _normalized_autocorrelation


def _align_autocorrelation(
    mf_auto: np.ndarray,
    pc_target: np.ndarray,
    target_idx: int,
) -> np.ndarray:
    """Truncate matched-filter autocorrelation around the specified target."""
    idx_peak_auto = np.argmax(np.abs(mf_auto))
    left_samples = target_idx
    right_samples = len(pc_target) - target_idx

    idx_start = max(0, idx_peak_auto - left_samples)
    idx_stop = min(len(mf_auto), idx_peak_auto + right_samples)

    return mf_auto[idx_start:idx_stop]


def _get_frequency_grid(f_start, f_stop, fs_dec, n_fft):
    """Return physical FFT-bin frequencies and wrapped indices in the transmit band.

    Bandpass sampling can place the transmit band above the recorded sample rate.
    Use unwrapped bin numbers for physical frequencies and modulo for FFT indexing.
    """
    if not isinstance(n_fft, (int, np.integer)) or n_fft < 1:
        raise ValueError("NFFT must be a positive integer.")
    if not np.isfinite(fs_dec) or fs_dec <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    f_min, f_max = sorted((f_start, f_stop))
    if not np.isfinite([f_min, f_max]).all() or not 0 < f_min < f_max:
        raise ValueError("Transmit frequencies must define a positive, finite band.")
    if f_max - f_min >= fs_dec:
        raise ValueError("Transmit bandwidth must be smaller than the sample rate.")

    spacing = fs_dec / n_fft
    first = int(np.ceil(np.nextafter(f_min / spacing, -np.inf)))
    last = int(np.floor(np.nextafter(f_max / spacing, np.inf)))
    bins = np.arange(first, last + 1)
    if bins.size == 0:
        raise ValueError("No FFT bins in the transmit band; increase NFFT.")
    return bins * spacing, bins % n_fft


def _compute_ts_spectrum(
    pc_target: np.ndarray,
    mf_auto_red: np.ndarray,
    NFFT: int,
    frequency_index: np.ndarray,
):
    """Compute target, autocorrelation, and normalised DFTs for TS spectrum.

    Equivalent to CRIMAC ``calcDFTforTS``, with explicit NFFT.
    """
    pc_target_spectrum = np.fft.fft(pc_target, n=NFFT)[frequency_index]
    mf_auto_red_spectrum = np.fft.fft(mf_auto_red, n=NFFT)[frequency_index]

    normalized_spectrum = pc_target_spectrum / mf_auto_red_spectrum

    return pc_target_spectrum, mf_auto_red_spectrum, normalized_spectrum


def _get_autocorrelation(
    matched_filter: np.ndarray,
    n_window: int,
):
    """Get matched-filter autocorrelation spectrum.

    Equivalent to CRIMAC ``calcAutoCorrelation``.
    """
    mf_auto = _normalized_autocorrelation(matched_filter)
    mf_auto_spectrum = np.fft.fft(mf_auto, n=n_window)

    return mf_auto, mf_auto_spectrum


def _compute_volume_spectrum_power(
    sectors,
    ranges,
    z_et,
    z_er,
    starts,
    n_window,
    n_fft,
    frequency_index,
    auto_spectrum,
    replica_size,
    window,
    range_bounds=None,
):
    """Compute range-compensated sliding-window power for one ping.

    Andersen et al. (2024), Eqs. 31–36. The input is already pulse compressed.
    The window is RMS-normalized before this function is called.
    """
    power = np.full((starts.size, frequency_index.size), np.nan)
    center_range = np.full(starts.size, np.nan)
    active = np.isfinite(sectors).any(axis=0)
    n_beams = int(active.sum())
    if not n_beams or sectors.shape[0] < replica_size:
        return power, center_range
    sectors = sectors[:, active]
    valid = np.isfinite(sectors).all(axis=1)
    # Pulse compression uses a forward-looking replica; exclude windows affected
    # by missing samples or by convolution beyond the recorded range.
    valid_pc = np.zeros_like(valid)
    valid_pc[: valid.size - replica_size + 1] = np.lib.stride_tricks.sliding_window_view(
        valid, replica_size
    ).all(axis=-1)
    valid_pc &= np.isfinite(ranges) & (ranges >= 0)
    valid_windows = np.lib.stride_tricks.sliding_window_view(valid_pc, n_window)[starts].all(-1)
    if range_bounds is not None:
        window_ranges = ranges[starts + n_window // 2]
        valid_windows &= (window_ranges >= range_bounds[0]) & (window_ranges <= range_bounds[1])
    if not valid_windows.any():
        return power, center_range
    selected = starts[valid_windows]
    # CRIMAC uses a small positive range for the zero-range sample.
    mean_signal = sectors.mean(axis=1) * np.where(ranges == 0, 1e-20, ranges)
    samples = np.lib.stride_tricks.sliding_window_view(mean_signal, n_window)[selected]
    numerator = np.fft.fft(samples * window, n=n_fft, axis=-1)[:, frequency_index]
    denominator = auto_spectrum[frequency_index]
    normalized = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, out=normalized, where=np.abs(denominator) > 0)
    power[valid_windows] = _compute_complex_power(normalized, n_beams, z_et, z_er)
    center_range[valid_windows] = ranges[selected + n_window // 2]
    return power, center_range
