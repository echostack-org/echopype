"""Volume backscattering strength spectra for FM complex data.

Based on Andersen et al. (2024), Eqs. (31)-(37).
https://doi.org/10.1111/2041-210X.14261

Adapted from defHanningWindow(), calcDFTforSv() and related
functions in CRIMAC's Core/Calculation.py:
https://github.com/CRIMAC-WP4-Machine-learning/CRIMAC-Raw-To-Svf-TSf
"""

import numpy as np
import xarray as xr
from scipy.signal import get_window

from ..signal_processing.spectral import (
    _compute_volume_spectrum_power,
    _get_autocorrelation,
    _get_frequency_grid,
)
from ..utils import uwa
from ._preparation import _get_beam_compensated_gain, _get_gain_db
from .cal_params import _scale_equivalent_beam_angle
from .sv import _sv_simrad_complex


def _compute_sv_spectrum_calibrated(
    power_spectrum,
    range_center,
    frequency,
    sound_speed,
    absorption_f,
    transmit_power,
    gain_db,
    window_duration,
    equivalent_beam_angle_db,
):
    """Apply Andersen et al. (2024), Eq. 37, to range-compensated power."""
    return _sv_simrad_complex(
        power_spectrum,
        0,  # Spherical spreading was compensated before the FFT (Eq. 31).
        2 * absorption_f * range_center,
        sound_speed / frequency,
        transmit_power,
        sound_speed,
        gain_db,
        window_duration,
        equivalent_beam_angle_db,
    )


def _channel_param(value, channel):
    """Select a channel without discarding ping-dependent parameters."""
    if not isinstance(value, xr.DataArray):
        value = xr.DataArray(value)
    if "channel" in value.dims:
        value = value.sel(channel=channel, drop=True)
    return value


def _constant_positive_param(value, name, channel):
    values = np.asarray(value).ravel()
    values = np.unique(values[np.isfinite(values)])
    if values.size != 1 or values[0] <= 0:
        raise ValueError(f"Sv_spectrum requires constant positive {name} for {channel}.")
    return float(values[0])


def _volume_spectrum_grid(
    fs_dec,
    pulse_duration,
    replica_size,
    window_duration,
    step_samples,
    NFFT,
    range_step=None,
    sound_speed=None,
):
    """Determine window size, stride and FFT length in recorded samples."""
    if window_duration is None:
        # CRIMAC defHanningWindow: L = c * 2 * tau / dr, with dr = c / (2 * fs_dec).
        n_window = 2 ** int(np.ceil(np.log2(max(4, 4 * pulse_duration * fs_dec))))
    else:
        if not np.isfinite(window_duration) or window_duration <= 0:
            raise ValueError("window_duration must be positive and finite.")
        n_window = int(round(window_duration * fs_dec))
        if n_window < 4:
            raise ValueError("window_duration must contain at least four recorded samples.")
    if range_step is not None:
        if step_samples is not None:
            raise ValueError("Specify either range_step or step_samples, not both.")
        if not np.isfinite(range_step) or range_step <= 0:
            raise ValueError("range_step must be positive and finite.")
        speeds = np.asarray(sound_speed, dtype=float)
        speeds = speeds[np.isfinite(speeds) & (speeds > 0)]
        if not speeds.size:
            raise ValueError("range_step requires a finite positive sound speed.")
        # One stride per channel/filter-time slice keeps a rectangular range grid.
        step_samples = max(1, int(round(2 * fs_dec * range_step / np.median(speeds))))
    if step_samples is None:
        step_samples = n_window // 2
    if not isinstance(step_samples, (int, np.integer)) or step_samples < 1:
        raise ValueError("step_samples must be a positive integer.")
    # The full autocorrelation must fit in the transform, as must the data window.
    min_fft = max(n_window, 2 * replica_size - 1)
    if NFFT is None:
        NFFT = n_window if n_window >= min_fft else 2 ** int(np.ceil(np.log2(min_fft)))
    if not isinstance(NFFT, (int, np.integer)) or NFFT < min_fft:
        raise ValueError(f"NFFT must be an integer >= {min_fft} for this channel.")
    return n_window, step_samples, NFFT


def _cal_volume_spectrum(
    state,
    pc,
    matched_filter,
    window_duration=None,
    step_samples=None,
    NFFT=None,
    window="hann",
    range_step=None,
    range_bounds=None,
):
    """Calculate gridded volume spectra using range windows (Andersen et al., 2024)."""
    if range_bounds is not None:
        bounds = np.asarray(range_bounds, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1]:
            raise ValueError("range_bounds must contain two ordered nonnegative finite ranges.")
        range_bounds = tuple(bounds)
    output = []
    for channel in state.beam["channel"].values:
        beam = state.beam.sel(channel=channel, drop=True)
        pc_ch = pc.sel(channel=channel, drop=True)
        if pc_ch.sizes["ping_time"] == 0:
            continue
        replica = matched_filter[channel]
        interval = _constant_positive_param(beam["sample_interval"], "sample_interval", channel)
        pulse_duration = _constant_positive_param(
            beam["transmit_duration_nominal"], "transmit_duration_nominal", channel
        )
        fs_dec = 1 / interval
        sound_speed = _channel_param(state.env_params["sound_speed"], channel)
        n_window, step, n_fft = _volume_spectrum_grid(
            fs_dec,
            pulse_duration,
            replica.size,
            window_duration,
            step_samples,
            NFFT,
            range_step=range_step,
            sound_speed=sound_speed,
        )

        # Retain the full-slice grid (including the median sound speed used for
        # range_step), then align ping-dependent parameters to selected pings.
        def selected_param(value):
            value = _channel_param(value, channel)
            if "ping_time" in value.dims:
                value = value.sel(ping_time=pc_ch["ping_time"])
            return value

        beam = beam.sel(ping_time=pc_ch["ping_time"])
        sound_speed = selected_param(state.env_params["sound_speed"])
        # Preserve the symmetric, RMS-normalized CRIMAC Hann window by default.
        taper = get_window("boxcar" if window is None else window, n_window, fftbins=False)
        norm = np.linalg.norm(taper)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("window must have finite, nonzero energy.")
        taper *= np.sqrt(n_window) / norm
        n_samples = pc_ch.sizes["range_sample"]
        if n_window > n_samples:
            raise ValueError(f"Sv_spectrum window exceeds the recorded range for {channel}.")
        starts = np.arange(0, n_samples - n_window + 1, step)
        centers = starts + n_window // 2
        f_start = _constant_positive_param(
            beam["transmit_frequency_start"], "transmit_frequency_start", channel
        )
        f_stop = _constant_positive_param(
            beam["transmit_frequency_stop"], "transmit_frequency_stop", channel
        )
        frequency, frequency_index = _get_frequency_grid(f_start, f_stop, fs_dec, n_fft)
        if (
            "gain" not in state.vend
            or "cal_channel_id" not in state.vend
            or channel not in state.vend["cal_channel_id"]
        ):
            raise ValueError(f"Sv_spectrum requires frequency-dependent gain for {channel}.")
        # CRIMAC calc_g(0, 0, f) includes angular offsets for split-beam transducers.
        if "beam_type" in beam and int(beam["beam_type"].values.item()) != 0:
            gain_db = 10 * np.log10(_get_beam_compensated_gain(state, channel, 0, 0, frequency))
        else:
            gain_db = _get_gain_db(state, channel, frequency)
        gain_db = xr.DataArray(gain_db, coords={"frequency": frequency}, dims="frequency")
        _, auto_spectrum = _get_autocorrelation(replica, n_fft)
        z_et = selected_param(state.cal_params["impedance_transducer"])
        z_er = selected_param(state.cal_params["impedance_transceiver"])
        ranges = selected_param(state.range_meter)
        # RAW3 offset is stored as time in seconds by the EK80 converter.
        if "sample_time_offset" in beam:
            ranges = ranges + beam["sample_time_offset"] * sound_speed / 2
        range_bins = np.arange(starts.size)
        if range_bounds is not None:
            # Keep the union of window centres across selected pings. The
            # per-ping FFT kernel excludes any remaining out-of-bounds centres.
            candidate_ranges = ranges.isel(range_sample=centers)
            keep = (candidate_ranges >= range_bounds[0]) & (candidate_ranges <= range_bounds[1])
            other_dims = [dim for dim in keep.dims if dim != "range_sample"]
            keep = keep.any(dim=other_dims).values if other_dims else keep.values
            starts, centers, range_bins = starts[keep], centers[keep], range_bins[keep]
        if pc_ch.chunks is not None:
            pc_ch = pc_ch.chunk({"range_sample": -1, "beam": -1})
        if ranges.chunks is not None:
            ranges = ranges.chunk({"range_sample": -1})
        # Allow Dask to align the ping chunks of signal, ranges and calibration parameters.
        power, center_range = xr.apply_ufunc(
            _compute_volume_spectrum_power,
            pc_ch,
            ranges,
            z_et,
            z_er,
            input_core_dims=[["range_sample", "beam"], ["range_sample"], [], []],
            output_core_dims=[["range_bin", "frequency"], ["range_bin"]],
            kwargs={
                "starts": starts,
                "n_window": n_window,
                "n_fft": n_fft,
                "frequency_index": frequency_index,
                "auto_spectrum": auto_spectrum,
                "replica_size": replica.size,
                "window": taper,
                "range_bounds": range_bounds,
            },
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float, float],
            dask_gufunc_kwargs={
                "output_sizes": {"range_bin": starts.size, "frequency": frequency.size},
                "allow_rechunk": True,
            },
        )
        power = power.assign_coords(range_bin=range_bins, frequency=frequency)
        center_range = center_range.assign_coords(range_bin=power["range_bin"])
        freq = power["frequency"]
        env = [
            selected_param(state.env_params[p])
            for p in ("temperature", "salinity", "pressure", "pH")
        ]
        absorption_f = xr.apply_ufunc(
            uwa.calc_absorption,
            freq,
            *env,
            sound_speed,
            input_core_dims=[["frequency"], [], [], [], [], []],
            output_core_dims=[["frequency"]],
            kwargs={"formula_source": "FG"},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        # Preparation scales the equivalent beam angle to the centre frequency.
        psi_center_db = selected_param(state.cal_params["equivalent_beam_angle"])
        psi_f_db = _scale_equivalent_beam_angle(psi_center_db, (f_start + f_stop) / 2, freq)
        sv = _compute_sv_spectrum_calibrated(
            power.where(power > 0),
            center_range,
            freq,
            sound_speed,
            absorption_f,
            beam["transmit_power"],
            gain_db,
            n_window * interval,
            psi_f_db,
        )
        # Window grids may also differ between filter-time slices of a channel.
        # Keep window metadata indexed by ping to allow the existing outer merge.
        ping_template = xr.ones_like(beam["ping_time"], dtype=int)
        center_samples = xr.DataArray(
            beam["range_sample"].values[centers], coords={"range_bin": power["range_bin"]}
        )
        ds = xr.Dataset(
            {
                "Sv_spectrum": sv.transpose("ping_time", "range_bin", "frequency"),
                "echo_range": center_range,
                "range_sample": ping_template * center_samples,
                "frequency_nominal": beam["frequency_nominal"],
                "window_duration": (ping_template * (n_window * interval)).assign_attrs(units="s"),
                "window_samples": ping_template * n_window,
                "step_samples": ping_template * step,
                "range_step": (ping_template * step * interval * sound_speed / 2).assign_attrs(
                    units="m", long_name="Actual spacing between window centres"
                ),
                "fft_length": ping_template * n_fft,
            }
        )
        output.append(ds.expand_dims(channel=[channel]))
    if not output:
        raise ValueError("No valid channels for Sv_spectrum.")
    # Different channels can have different range and frequency grids.
    return xr.concat(output, dim="channel", join="outer")
