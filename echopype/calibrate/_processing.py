"""Shared calibration processing workflows operating on prepared calibration state."""

import warnings
from typing import Dict

import numpy as np
import xarray as xr
from scipy.signal import get_window

from ..instruments.simrad.angles import (
    SUPPORTED_BEAM_TYPES,
    _get_splitbeam_angles,
)
from ..instruments.simrad.transmit_signal import get_filter_coeff, get_transmit_signal
from ..signal_processing.power import (
    _compute_complex_power,
    _compute_power_from_complex_signal,
)
from ..signal_processing.pulse_compression import (
    _get_pulse_compressed_signal,
    _normalized_autocorrelation,
    get_tau_effective,
)
from ..signal_processing.spectral import (
    _align_autocorrelation,
    _compute_ts_spectrum,
    _get_frequency_grid,
)
from ._preparation import (
    _add_params_to_output,
    _compute_absorption_f,
    _compute_echo_range_azfp,
    _get_B_theta_phi_m,
    _get_beam_compensated_gain,
    _get_gain_db,
    _select_param,
)
from .range import range_mod_TVG_EK
from .sp import _sp_asl_power, _sp_simrad_complex, _sp_simrad_power
from .sp_spectrum import _compute_sp_spectrum_calibrated, _extract_target_echo
from .sv import _sv_asl_power, _sv_simrad_complex, _sv_simrad_power
from .sv_spectrum import _cal_volume_spectrum


def _add_pulse_metadata(state, out, cal_type, tau_effective):
    # Add tau_effective to output for Sv and single-target detection from Sp
    if cal_type in ("Sv", "Sp"):
        out["tau_effective"] = tau_effective
        out["tau_effective"].attrs.update(
            long_name="Effective pulse length",
            units="s",
            description=("Effective pulse length used for Sv. GPT uses transmit_duration_nominal."),
        )
    if cal_type == "Sp":
        out["tau_effective"].attrs["description"] = (
            "Effective pulse length used for single-target detection. "
            "GPT uses transmit_duration_nominal."
        )
        out["sample_interval"] = state.beam["sample_interval"]
        out["beam_type"] = state.beam["beam_type"]


def _get_tvg_range(state, range_mode: str) -> xr.DataArray:
    """Select the range used for spreading and absorption compensation."""
    if range_mode == "corrected":
        tvg_range = range_mod_TVG_EK(
            state.echodata.sonar_model,
            state.beam,
            state.vend,
            state.range_meter,
            state.env_params["sound_speed"],
        )
    elif range_mode == "geometric":
        tvg_range = state.range_meter
    else:
        raise ValueError(f"Unsupported range_mode: {range_mode}")
    return tvg_range.where(tvg_range > 0, np.nan)


def _cal_power_samples_simrad(state, cal_type: str, range_mode: str) -> xr.Dataset:
    """Calibrate power data from EK60 and EK80.

    Parameters
    ----------
    cal_type: str
        'Sv' for calculating volume backscattering strength, or
        'Sp' for calculating point scattering strength
    range_mode : str
        Range convention for spreading and absorption compensation.

    Returns
    -------
    xr.Dataset
        The calibrated dataset containing Sv or Sp
    """
    # Select source of backscatter data
    beam = state.beam
    vend = state.vend

    # Derived params
    wavelength = state.env_params["sound_speed"] / state.beam["frequency_nominal"]  # wavelength
    # TVG and absorption compensation
    absorption = state.env_params["sound_absorption"]
    tvg_mod_range = _get_tvg_range(state, range_mode)

    spreading_loss = 20 * np.log10(tvg_mod_range)
    absorption_loss = 2 * absorption * tvg_mod_range

    # GPT uses the nominal transmit duration.
    nominal_duration = beam["transmit_duration_nominal"].isel(ping_time=0)

    if state.sonar_type == "EK60":
        tau_effective = nominal_duration
    else:
        ch_GPT = (vend["transceiver_type"] == "GPT").compute()

        if ch_GPT.all():
            tau_effective = nominal_duration
        else:
            try:
                tx_coeff = get_filter_coeff(vend)
                fs = state.cal_params["receiver_sampling_frequency"]
                tx, tx_time = get_transmit_signal(beam, tx_coeff, state.waveform_mode, fs)

                tau_effective = get_tau_effective(
                    ytx_dict=tx,
                    fs_deci_dict={k: 1 / np.diff(v[:2]) for k, v in tx_time.items()},
                    waveform_mode=state.waveform_mode,
                    channel=beam["channel"],
                    ping_time=beam["ping_time"],
                )
            except Exception as e:
                warnings.warn(
                    "Could not compute tau_effective from transmit signal in power encoding mode; "
                    f"falling back to transmit_duration_nominal. Error: {e!r}",
                    category=RuntimeWarning,
                )
                tau_effective = nominal_duration.copy()

            tau_effective[ch_GPT] = nominal_duration[ch_GPT]

    if cal_type == "Sv":
        out = _sv_simrad_power(
            state.beam,
            state.cal_params,
            state.env_params,
            wavelength,
            tau_effective,
            spreading_loss,
            absorption_loss,
        )
        out.name = "Sv"

    elif cal_type == "Sp":
        out = _sp_simrad_power(
            state.beam,
            state.cal_params,
            wavelength,
            spreading_loss,
            absorption_loss,
        )

        out.name = "Sp"
    else:
        raise ValueError("cal_type not recognized!")

    # Attach calculated range (with units meter) into data set
    out = out.to_dataset()
    out = out.merge(state.range_meter)

    _add_pulse_metadata(state, out, cal_type, tau_effective)

    # Add frequency_nominal to data set
    out["frequency_nominal"] = state.beam["frequency_nominal"]

    # Add env and cal parameters
    out = _add_params_to_output(state, out)

    return out


def _get_power_from_complex(
    state,
    beam: xr.Dataset,
    chirp: Dict,
    z_et: float,
    z_er: float,
) -> xr.DataArray:
    """
    Get power from complex samples.

    Parameters
    ----------
    beam : xr.Dataset
        EchoData["Sonar/Beam_group1"] with selected channel slice
    chirp : dict
        a dictionary containing transmit chirp for FM channels
    z_et : float
        impedance of transducer [ohm]
    z_er : float
        impedance of transceiver [ohm]

    Returns
    -------
    prx : xr.DataArray
        Power computed from complex samples
    """

    if state.waveform_mode == "FM":
        signal = _get_pulse_compressed_signal(
            beam=beam,
            matched_filter=chirp,
        )
    else:
        signal = beam["backscatter_r"] + 1j * beam["backscatter_i"]

    prx = _compute_power_from_complex_signal(
        signal=signal,
        z_et=z_et,
        z_er=z_er,
    )

    return prx


def _cal_complex_samples(state, cal_type: str, range_mode: str) -> xr.Dataset:
    """Calibrate complex data from EK80.

    Parameters
    ----------
    cal_type : str
        'Sv' for volume backscattering strength, 'Sp' for point scattering
        strength. For FM complex data, these are band-averaged,
        center-frequency approximations.
    range_mode : str
        Range convention selected by the workflow registry.

    Returns
    -------
    xr.Dataset
        The calibrated dataset containing Sv or Sp
    """
    # Get transmit signal
    tx_coeff = get_filter_coeff(state.vend)
    fs = state.cal_params["receiver_sampling_frequency"]

    # Switch to use Andersen implementation for transmit chirp starting v0.6.4
    tx, tx_time = get_transmit_signal(
        state.beam, tx_coeff, state.waveform_mode, fs, state.drop_last_hanning_zero
    )

    # Params to clarity in use below
    z_er = state.cal_params["impedance_transceiver"]
    z_et = state.cal_params["impedance_transducer"]
    gain = state.cal_params["gain_correction"]

    # Transceiver gain compensation for FM mode
    if state.waveform_mode == "FM":
        gain = gain - _get_B_theta_phi_m(state)

    absorption = state.env_params["sound_absorption"]
    range_meter = state.range_meter
    sound_speed = state.env_params["sound_speed"]
    wavelength = sound_speed / state.freq_center
    transmit_power = state.beam["transmit_power"]

    tvg_mod_range = _get_tvg_range(state, range_mode)

    spreading_loss = 20 * np.log10(tvg_mod_range)
    absorption_loss = 2 * absorption * tvg_mod_range

    # Get power from complex samples
    prx = _get_power_from_complex(state, beam=state.beam, chirp=tx, z_et=z_et, z_er=z_er)

    # Compute based on cal_type
    if cal_type in ("Sv", "Sp"):
        # Effective pulse length
        # compute first assuming all channels are not GPT
        try:
            tau_effective = get_tau_effective(
                ytx_dict=tx,
                fs_deci_dict={k: 1 / np.diff(v[:2]) for (k, v) in tx_time.items()},
                waveform_mode=state.waveform_mode,
                channel=state.beam["channel"],
                ping_time=state.beam["ping_time"],
            )
        except Exception as e:
            warnings.warn(
                "Could not compute tau_effective "
                "from transmit signal in complex encoding mode; "
                f"falling back to transmit_duration_nominal. Error: {e!r}",
                category=RuntimeWarning,
            )
            tau_effective = state.beam["transmit_duration_nominal"].isel(ping_time=0)
        # Use pulse_duration in place of tau_effective for GPT channels
        # TODO: below assumes that all transmit parameters are identical
        # and needs to be changed when allowing transmit parameters to vary by ping
        ch_GPT = (state.vend["transceiver_type"] == "GPT").compute()
        tau_effective[ch_GPT] = state.beam["transmit_duration_nominal"][ch_GPT].isel(ping_time=0)

    if cal_type == "Sv":
        # equivalent_beam_angle
        # TODO: THIS ONE CARRIES THE BEAM DIMENSION AROUND
        psifc = state.cal_params["equivalent_beam_angle"]

        out = _sv_simrad_complex(
            prx,
            spreading_loss,
            absorption_loss,
            wavelength,
            transmit_power,
            sound_speed,
            gain,
            tau_effective,
            psifc,
        )

        # Correct for sa_correction if CW mode
        if state.waveform_mode == "CW":
            out = out - 2 * state.cal_params["sa_correction"]

        out.name = "Sv"
        # out = out.rename_vars({list(out.data_vars.keys())[0]: "Sv"})
    elif cal_type == "Sp":
        # Use the selected range for both spreading and absorption losses.
        out = _sp_simrad_complex(
            prx,
            spreading_loss,
            absorption_loss,
            wavelength,
            transmit_power,
            gain,
        )

        out.name = "Sp"
    else:
        raise ValueError("cal_type not recognized!")

    # Attach calculated range (with units meter) into data set
    out = out.to_dataset().merge(range_meter)

    _add_pulse_metadata(state, out, cal_type, tau_effective)

    if cal_type == "Sp" and state.waveform_mode == "CW" and state.echodata.sonar_model == "EK80":
        out["tvg_range"] = tvg_mod_range.transpose(*range_meter.dims)
        out["tvg_range"].attrs = {"long_name": "Range used for Sp TVG", "units": "m"}
        out["target_range_offset"] = sound_speed * state.beam["transmit_duration_nominal"] / 4
        out["target_range_offset"].attrs = {
            "long_name": "Half nominal pulse length in range",
            "units": "m",
        }

    # Add frequency_nominal to data set
    out["frequency_nominal"] = state.beam["frequency_nominal"]

    # Add env and cal parameters
    out = _add_params_to_output(state, out)

    return out


def _cal_complex_samples_target_spectrum(
    state,
    pc: xr.DataArray,
    matched_filter: Dict,
    point_locations: xr.Dataset,
    NFFT: int | None = None,
    fraction_before_point_location: float = 0.25,
    window: str | None = None,
) -> xr.Dataset:
    """Compute Sp(f) and retain the beam correction when available."""

    if not 0 <= fraction_before_point_location <= 1:
        raise ValueError("fraction_before_point_location must be between 0 and 1.")
    if ("target_range_min" in point_locations) != ("target_range_max" in point_locations):
        raise ValueError("Both target range bounds must be supplied together.")

    default_n_fft = 1024 if NFFT is None else NFFT
    if not isinstance(default_n_fft, (int, np.integer)) or default_n_fft < 1:
        raise ValueError("NFFT must be a positive integer.")

    ping_times = state.beam["ping_time"].values.astype("datetime64[ns]")
    out_by_target = []

    for channel in state.beam["channel"].values:
        points_ch = point_locations.where(
            point_locations["channel"] == channel,
            drop=True,
        )

        if points_ch.sizes["single_target"] == 0:
            continue

        if "cal_channel_id" not in state.vend or channel not in state.vend["cal_channel_id"].values:
            warnings.warn(f"Skipping Sp_spectrum targets without calibration for {channel}.")
            continue

        range_ch = state.range_meter.sel(channel=channel)

        for point_idx in range(points_ch.sizes["single_target"]):
            point_ping_time = points_ch["ping_time"].isel(single_target=point_idx).values
            target_range = float(points_ch["single_target_range"].isel(single_target=point_idx))

            target_id = points_ch["single_target"].isel(single_target=point_idx).values

            matches = np.flatnonzero(ping_times == np.datetime64(point_ping_time, "ns"))
            if matches.size != 1:
                warnings.warn(f"Skipping target {target_id}: no unique matching ping_time.")
                continue
            ping_idx = int(matches[0])

            # Work on one ping, including single-beam channels with NaN-padded sectors.
            sectors = pc.sel(channel=channel).isel(ping_time=ping_idx).compute()
            n_beams = int(np.isfinite(sectors).any("range_sample").sum().item())
            pc_avg_1d = sectors.mean(dim="beam")
            range_1d = range_ch.isel(ping_time=ping_idx).compute()

            valid = np.isfinite(pc_avg_1d) & np.isfinite(range_1d)

            if not bool(valid.any()):
                warnings.warn(f"Skipping target {target_id}: no finite echo and range samples.")
                continue

            pc_avg_1d = pc_avg_1d.where(valid, drop=True)
            range_1d = range_1d.where(valid, drop=True)

            sound_speed = float(_select_param(state.env_params["sound_speed"], channel, ping_idx))
            transmit_power = float(_select_param(state.beam["transmit_power"], channel, ping_idx))
            sample_interval = float(_select_param(state.beam["sample_interval"], channel, ping_idx))
            f_start = float(
                _select_param(state.beam["transmit_frequency_start"], channel, ping_idx)
            )
            f_stop = float(_select_param(state.beam["transmit_frequency_stop"], channel, ping_idx))

            n_fft = default_n_fft

            z_et = float(_select_param(state.cal_params["impedance_transducer"], channel, ping_idx))
            z_er = float(_select_param(state.cal_params["impedance_transceiver"], channel, None))

            fs_dec = 1 / sample_interval

            if {"target_range_min", "target_range_max"}.issubset(points_ch.data_vars):
                target_range_min = float(
                    points_ch["target_range_min"].isel(single_target=point_idx)
                )
                target_range_max = float(
                    points_ch["target_range_max"].isel(single_target=point_idx)
                )
            else:
                target_range_min = None
                target_range_max = None

            try:
                pc_target, target_mask = _extract_target_echo(
                    pc_avg_1d,
                    range_1d,
                    target_range,
                    target_range_min,
                    target_range_max,
                    fraction_before_point_location,
                    n_fft,
                )
            except ValueError as exc:
                warnings.warn(f"Skipping target {target_id}: {exc}")
                continue

            if pc_target.size > n_fft:
                if NFFT is not None:
                    raise ValueError("NFFT must be at least the target echo length.")
                n_fft = 2 ** int(np.ceil(np.log2(pc_target.size)))

            frequency, frequency_index = _get_frequency_grid(f_start, f_stop, fs_dec, n_fft)
            absorption_f = _compute_absorption_f(
                state,
                frequency=frequency,
                channel=channel,
                ping_idx=ping_idx,
                sound_speed=sound_speed,
            )

            # Estimate raw split-beam angles at the specified target location.
            theta_t = phi_t = np.nan
            beam_comp_db = np.full(frequency.shape, np.nan)
            beam_type = int(_select_param(state.beam["beam_type"], channel, ping_idx))
            if (
                beam_type in SUPPORTED_BEAM_TYPES
                and {"angle_sensitivity_alongship", "angle_sensitivity_athwartship"}
                <= state.cal_params.keys()
            ):
                gamma_alongship = float(
                    _select_param(
                        state.cal_params["angle_sensitivity_alongship"], channel, ping_idx
                    )
                )
                gamma_athwartship = float(
                    _select_param(
                        state.cal_params["angle_sensitivity_athwartship"], channel, ping_idx
                    )
                )
                peak_idx = int(np.abs(range_1d - target_range).argmin("range_sample"))
                if (
                    np.isfinite(gamma_alongship)
                    and np.isfinite(gamma_athwartship)
                    and gamma_alongship != 0
                    and gamma_athwartship != 0
                ):
                    theta_raw, phi_raw = _get_splitbeam_angles(
                        pc=sectors.where(valid, drop=True).isel(range_sample=peak_idx),
                        beam_type=beam_type,
                        gamma_alongship=gamma_alongship,
                        gamma_athwartship=gamma_athwartship,
                    )
                    theta_t, phi_t = float(theta_raw), float(phi_raw)

            target_idx = int(
                np.abs(range_1d.where(target_mask, drop=True) - target_range).argmin("range_sample")
            )

            pc_target = pc_target.to_numpy()
            if window is not None:
                pc_target = pc_target * get_window(window, pc_target.size)

            mf_auto = _normalized_autocorrelation(matched_filter[channel])

            mf_auto_red = _align_autocorrelation(
                mf_auto=mf_auto,
                pc_target=pc_target,
                target_idx=target_idx,
            )

            _, _, normalized_spectrum = _compute_ts_spectrum(
                pc_target=pc_target,
                mf_auto_red=mf_auto_red,
                NFFT=n_fft,
                frequency_index=frequency_index,
            )

            power_spectrum = _compute_complex_power(
                normalized_spectrum=normalized_spectrum,
                n_beams=n_beams,
                z_et=z_et,
                z_er=z_er,
            )

            gain_f = 10 ** (_get_gain_db(state, channel, frequency) / 10)
            if np.isfinite(theta_t) and np.isfinite(phi_t):
                try:
                    gain_compensated_f = _get_beam_compensated_gain(
                        state, channel=channel, theta=theta_t, phi=phi_t, frequency=frequency
                    )
                except (KeyError, ValueError) as exc:
                    # Missing angular calibration must not prevent on-axis Sp(f).
                    warnings.warn(f"No beam compensation for target {target_id}: {exc}")
                else:
                    beam_comp_db = 20 * np.log10(gain_f / gain_compensated_f)

            spectrum = _compute_sp_spectrum_calibrated(
                power_spectrum=power_spectrum,
                target_range=target_range,
                frequency=frequency,
                sound_speed=sound_speed,
                absorption_f=absorption_f,
                transmit_power=transmit_power,
                gain_f=gain_f,
            )

            # Keep one row per target, including its channel and actual frequency grid.
            out_by_target.append(
                xr.Dataset(
                    {
                        "Sp_spectrum": (
                            ("single_target", "frequency_bin"),
                            spectrum[None, :],
                        ),
                        "beam_comp_db": (
                            ("single_target", "frequency_bin"),
                            beam_comp_db[None, :],
                        ),
                        "single_target_range": ("single_target", [target_range]),
                        "angle_alongship": ("single_target", [theta_t]),
                        "angle_athwartship": ("single_target", [phi_t]),
                    },
                    coords={
                        "single_target": [target_id],
                        "channel": ("single_target", [channel]),
                        "ping_time": ("single_target", [point_ping_time]),
                        "frequency_bin": np.arange(frequency.size),
                        "frequency": (
                            ("single_target", "frequency_bin"),
                            frequency[None, :],
                        ),
                    },
                )
            )
    if not out_by_target:
        raise ValueError("No valid Sp_spectrum targets produced.")

    ds = xr.concat(out_by_target, dim="single_target", join="outer")

    ds["beam_comp_db"].attrs = {
        "long_name": "Two-way frequency-dependent beam compensation",
        "units": "dB",
    }
    for name in ("angle_alongship", "angle_athwartship"):
        ds[name].attrs = {
            "long_name": "Raw split-beam physical angle before angle-offset correction",
            "units": "degree",
        }
    return ds


def _prepare_fm_spectrum(state, ping_time_range=None):
    """Prepare the shared FM spectral signal and matched filter."""
    tx_coeff = get_filter_coeff(state.vend)
    fs = state.cal_params["receiver_sampling_frequency"]

    matched_filter, _ = get_transmit_signal(
        state.beam,
        tx_coeff,
        state.waveform_mode,
        fs,
        state.drop_last_hanning_zero,
    )

    beam = state.beam
    if ping_time_range is not None:
        start, end = ping_time_range
        times = beam["ping_time"]
        beam = beam.isel(ping_time=((times >= start) & (times <= end)).values)
    pc = _get_pulse_compressed_signal(
        beam=beam,
        matched_filter=matched_filter,
    )

    return pc, matched_filter


def _cal_complex_samples_sv_spectrum(
    state,
    window_duration=None,
    step_samples=None,
    NFFT=None,
    window="hann",
    range_step=None,
    ping_time_range=None,
    range_bounds=None,
):
    """Calibrate EK80 FM complex data to frequency-dependent Sv(f)."""
    pc, matched_filter = _prepare_fm_spectrum(state, ping_time_range=ping_time_range)
    return _cal_volume_spectrum(
        state,
        pc,
        matched_filter,
        window_duration=window_duration,
        step_samples=step_samples,
        NFFT=NFFT,
        window=window,
        range_step=range_step,
        range_bounds=range_bounds,
    )


def _cal_complex_samples_f(
    state,
    point_locations: xr.Dataset | None = None,
    NFFT: int | None = None,
    fraction_before_point_location: float = 0.25,
    window: str | None = None,
) -> xr.Dataset:
    """Calibrate EK80 FM complex data to frequency-dependent Sp(f)."""

    pc, matched_filter = _prepare_fm_spectrum(state)

    return _cal_complex_samples_target_spectrum(
        state,
        pc=pc,
        matched_filter=matched_filter,
        point_locations=point_locations,
        NFFT=NFFT,
        fraction_before_point_location=fraction_before_point_location,
        window=window,
    )


def _cal_power_samples_asl(state, cal_type, **kwargs):
    """Calibrate AZFP power data to volume or point scattering strength.

    The calibration formulae used here is based on Appendix G in
    the GU-100-AZFP-01-R50 Operator's Manual.
    Note a Sv_offset factor that varies depending on frequency is used
    in the calibration as documented on p.90.
    """

    # Compute range in meters
    # range computation differs for Sv and Sp (TS in the AZFP MATLAB code)
    _compute_echo_range_azfp(state, cal_type=cal_type)

    # Compute derived params
    # TODO: take care of dividing by zero encountered in log10
    spreading_loss = 20 * np.log10(state.range_meter)
    absorption_loss = 2 * state.env_params["sound_absorption"] * state.range_meter
    SL = state.cal_params["TVR"] + 20 * np.log10(state.cal_params["VTX0"])  # eq.(2)

    # scaling factor (slope) in Fig.G-1, units Volts/dB], see p.84
    a = state.cal_params["DS"]
    EL = (
        state.cal_params["EL"]
        - 2.5 / a
        + state.echodata["Sonar/Beam_group1"]["backscatter_r"] / (26214 * a)
    )  # eq.(5)

    if cal_type == "Sv":
        out = _sv_asl_power(
            EL,
            SL,
            spreading_loss,
            absorption_loss,
            state.env_params,
            state.echodata["Sonar/Beam_group1"],
            state.cal_params,
        )
        out.name = "Sv"

    elif cal_type == "Sp":
        out = _sp_asl_power(
            EL,
            SL,
            spreading_loss,
            absorption_loss,
        )
        out.name = "Sp"
    else:
        raise ValueError("cal_type not recognized!")

    # Attach calculated range (with units meter) into data set
    out = out.to_dataset()
    out = out.merge(state.range_meter)

    # Add frequency_nominal to data set
    out["frequency_nominal"] = state.echodata["Sonar/Beam_group1"]["frequency_nominal"]

    # Add env and cal parameters
    out = _add_params_to_output(state, out)

    return out
