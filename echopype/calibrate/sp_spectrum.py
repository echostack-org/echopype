"""Target echo extraction and frequency-dependent Sp calibration."""

import numpy as np
import xarray as xr


def _extract_target_echo(
    pc_avg_1d: xr.DataArray,
    range_1d: xr.DataArray,
    target_range: float,
    target_range_min: float | None,
    target_range_max: float | None,
    fraction_before_point_location: float,
    n_fft: int,
):
    """Extract a pulse-compressed target echo using range bounds or a sample window."""
    if not np.isfinite(target_range) or target_range <= 0:
        raise ValueError("Target range must be positive and finite.")
    if (target_range_min is None) != (target_range_max is None):
        raise ValueError("Both target range bounds must be supplied together.")
    if target_range_min is not None and target_range_max is not None:
        target_mask = (range_1d >= target_range_min) & (range_1d <= target_range_max)
    else:
        idx_target = int(np.abs(range_1d - target_range).argmin("range_sample"))
        n_before = int(np.floor(fraction_before_point_location * n_fft))
        n_after = n_fft - n_before
        idx_start = max(0, idx_target - n_before)
        idx_stop = min(range_1d.size, idx_target + n_after)

        target_mask = xr.zeros_like(range_1d, dtype=bool)
        target_mask[{"range_sample": slice(idx_start, idx_stop)}] = True

    if not bool(target_mask.any()):
        raise ValueError("No samples found inside target range gate.")

    pc_target = pc_avg_1d.where(target_mask, drop=True)

    return pc_target, target_mask


def _compute_sp_spectrum_calibrated(
    power_spectrum: np.ndarray,
    target_range: float,
    frequency: np.ndarray,
    sound_speed: float,
    absorption_f: np.ndarray,
    transmit_power: float,
    gain_f: np.ndarray,
):
    """Compute uncompensated point scattering strength Sp(f).

    Based on Andersen et al. (2024), Eqs. (19) and (25),
    using frequency-dependent on-axis gain in linear units.
    https://doi.org/10.1111/2041-210X.14261

    Adapted from calcTSf() in CRIMAC's Core/Calculation.py:
    https://github.com/CRIMAC-WP4-Machine-learning/CRIMAC-Raw-To-Svf-TSf

    Geometric target range is used for spreading and absorption losses.
    Beam compensation is applied separately when computing TS(f).
    """
    wavelength_f = sound_speed / frequency

    return (
        10 * np.log10(power_spectrum)
        + 40 * np.log10(target_range)
        + 2 * absorption_f * target_range
        - 10 * np.log10(transmit_power * wavelength_f**2 * gain_f**2 / (16 * np.pi**2))
    )
