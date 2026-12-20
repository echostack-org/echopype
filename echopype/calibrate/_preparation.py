"""Prepare calibration parameters and state without calibration objects."""

import warnings
from types import SimpleNamespace
from typing import Dict

import numpy as np
import xarray as xr

from ..echodata import EchoData
from ..echodata.simrad import retrieve_correct_beam_group
from ..instruments.asl.corrections import _calc_azfp_Sv_offset
from ..instruments.simrad.beam import _simrad_lobe_db
from ..utils import uwa
from .cal_params import (
    _get_interp_da,
    _interp_spectral_param,
    get_cal_params_AZFP,
    get_cal_params_EK,
)
from .ecs import ECSParser, conform_channel_order, ecs_ds2dict, ecs_ev2ep
from .env_params import get_env_params_AZFP, get_env_params_EK
from .range import compute_range_AZFP, compute_range_EK


def _initialize_base(state, echodata: EchoData, env_params=None, cal_params=None, ecs_file=None):
    state.echodata = echodata
    state.sonar_type = None
    state.ecs_file = ecs_file
    state.ecs_dict = {}

    # Set ECS to overwrite user-provided dict
    if state.ecs_file is not None:
        if env_params is not None or cal_params is not None:
            warnings.warn(
                "The ECS file takes precedence when it is provided. "
                "Parameter values provided in 'env_params' and 'cal_params' will not be used!",
                category=UserWarning,
            )

        # Parse ECS file to a dict
        ecs = ECSParser(state.ecs_file)
        ecs.parse()
        state.ecs_dict = ecs.get_cal_params()  # apply ECS hierarchy
        state.env_params = {}
        state.cal_params = {}

    else:
        if env_params is None:
            state.env_params = {}
        elif isinstance(env_params, dict):
            state.env_params = env_params
        else:
            raise ValueError("'env_params' has to be None or a dict")

        if cal_params is None:
            state.cal_params = {}
        elif isinstance(cal_params, dict):
            state.cal_params = cal_params
        else:
            raise ValueError("'cal_params' has to be None or a dict")

    # range_meter is computed during instrument-specific preparation or calibration
    state.range_meter = None


def _initialize_ek(state, echodata: EchoData, env_params, cal_params, ecs_file, **kwargs):
    _initialize_base(state, echodata, env_params, cal_params, ecs_file)

    state.ed_beam_group = None  # will be assigned in instrument-specific preparation
    state.slice_dict = {}
    state.beam = None
    state.vend = None


def _initialize_ek60(state, echodata: EchoData, env_params, cal_params, ecs_file, **kwargs):
    _initialize_ek(state, echodata, env_params, cal_params, ecs_file)

    # Set sonar_type and waveform/encode mode
    state.sonar_type = "EK60"

    # Set cal type
    state.waveform_mode = "CW"
    state.encode_mode = "power"

    # Get the right ed_beam_group for CW power samples
    state.ed_beam_group = retrieve_correct_beam_group(
        echodata=state.echodata, waveform_mode=state.waveform_mode, encode_mode=state.encode_mode
    )

    # Grab beam group and vendor specific dataset
    state.beam = state.echodata[state.ed_beam_group]
    state.vend = state.echodata["Vendor_specific"]

    # Convert env_params and cal_params if state.ecs_file exists
    # Note a warning if thrown out in _initialize_base()
    # to let user know cal_params and env_params are ignored if ecs_file is provided
    if state.ecs_file is not None:  # also means state.ecs_dict != {}
        ds_env_tmp, ds_cal_tmp, _ = ecs_ev2ep(state.ecs_dict, "EK60")
        state.cal_params = ecs_ds2dict(
            conform_channel_order(ds_cal_tmp, state.beam["frequency_nominal"])
        )
        state.env_params = ecs_ds2dict(
            conform_channel_order(ds_env_tmp, state.beam["frequency_nominal"])
        )

    # Regardless of the source cal and env params,
    # go through the same sanitization and organization process
    state.env_params = get_env_params_EK(
        sonar_type=state.sonar_type,
        beam=state.beam,
        env=state.echodata["Environment"],
        user_dict=state.env_params,
    )
    state.cal_params = get_cal_params_EK(
        waveform_mode=state.waveform_mode,
        freq_center=state.beam["frequency_nominal"],
        beam=state.beam,
        vend=state.vend,
        user_dict=state.cal_params,
        sonar_type=state.sonar_type,
    )

    # Compute range
    _compute_echo_range_ek(state)


def _initialize_ek80(
    state,
    echodata: EchoData,
    env_params,
    cal_params,
    waveform_mode,
    encode_mode,
    ecs_file=None,
    slice_dict=None,
    drop_last_hanning_zero=False,
    ed_beam_group=None,
    **kwargs,
):
    _initialize_ek(state, echodata, env_params, cal_params, ecs_file)

    # Set sonar_type
    state.sonar_type = "EK80"

    # The waveform and encode mode combination checked in calibrate/registry.py::resolve_workflow
    # so just doing assignment here
    state.waveform_mode = waveform_mode
    state.encode_mode = encode_mode
    state.slice_dict = {} if slice_dict is None else slice_dict

    # Set boolean to drop/keep the last hanning window zero value
    state.drop_last_hanning_zero = drop_last_hanning_zero

    # Reuse the beam group selected for filter-time slicing, if available.
    state.ed_beam_group = ed_beam_group
    if state.ed_beam_group is None:
        state.ed_beam_group = retrieve_correct_beam_group(
            echodata=state.echodata,
            waveform_mode=state.waveform_mode,
            encode_mode=state.encode_mode,
        )

    # Grab beam group and vendor specific dataset
    state.beam = state.echodata[state.ed_beam_group]  # TODO: return state.beam in if-else below
    state.vend = state.echodata["Vendor_specific"]

    # TODO: consider adding assume_single_filter_time to slice_dict
    #       so that intention is clearer and don't need to rely on implicit keys
    if "channel" in state.slice_dict:
        # when assume_single_filter_time=False
        # TODO: think about performance implications for this slicing
        #       do slicing only happen when used? is there some caching?
        state.beam, state.vend = _slice_beam_vend(state.beam, state.vend, state.slice_dict)
    if "first_valid_filter_time_per_channel" in state.slice_dict:
        # when assume_single_filter_time=True
        state.vend = _collapse_vend(state.vend, state.slice_dict)
    else:
        # TODO: remove this and select channel in _slice_beam_vend above
        state.vend = state.vend.sel(channel=state.beam.channel)

    # Use center frequency if in FM mode, else use nominal channel frequency
    if state.waveform_mode == "FM":
        # use true center frequency to interpolate for various cal params
        state.freq_center = (
            state.beam["transmit_frequency_start"] + state.beam["transmit_frequency_stop"]
        ) / 2
    else:
        # use nominal channel frequency for CW pulse
        state.freq_center = state.beam["frequency_nominal"]

    # Convert env_params and cal_params if state.ecs_file exists
    # Note a warning is raised in _initialize_base()
    # to let user know cal_params and env_params are ignored if ecs_file is provided
    if state.ecs_file is not None:  # also means state.ecs_dict != {}
        ds_env, ds_cal_NB, ds_cal_BB = ecs_ev2ep(state.ecs_dict, "EK80")
        state.env_params = ecs_ds2dict(
            conform_channel_order(ds_env, state.beam["frequency_nominal"])
        )
        ds_cal_NB = _scale_ecs_cal_params_NB(
            state,
            conform_channel_order(ds_cal_NB, state.beam["frequency_nominal"]),
            state.beam,
        )
        cal_params_dict = ecs_ds2dict(ds_cal_NB)

        if ds_cal_BB is not None:
            ds_cal_BB = conform_channel_order(ds_cal_BB, state.beam["frequency_nominal"])
            # get_cal_params_EK fill in empty params at param level, not channel level,
            # so need to do freq-dep interpolation here
            state.cal_params = _assimilate_ecs_cal_params(state, cal_params_dict, ds_cal_BB)
        else:
            state.cal_params = cal_params_dict

    # Get env_params: depends on waveform mode
    state.env_params = get_env_params_EK(
        sonar_type=state.sonar_type,
        beam=state.beam,
        env=state.echodata["Environment"],
        user_dict=state.env_params,
        freq=state.freq_center,
    )

    # Get cal_params: depends on waveform and encode mode
    state.cal_params = get_cal_params_EK(
        waveform_mode=state.waveform_mode,
        freq_center=state.freq_center,
        beam=state.beam,
        vend=state.vend,
        user_dict=state.cal_params,
        sonar_type="EK80",
    )

    # Compute echo range in meters
    _compute_echo_range_ek(state)


def _initialize_azfp(
    state, echodata: EchoData, env_params=None, cal_params=None, ecs_file=None, **kwargs
):
    _initialize_base(state, echodata, env_params, cal_params, ecs_file)

    # Set sonar_type
    state.sonar_type = "AZFP"  # ULS5 and ULS6 use the same calculations currently

    # Screen for ECS file: currently not support
    if state.ecs_file is not None:
        raise ValueError("Using ECS file for calibration is not currently supported for AZFP!")

    # load env and cal parameters
    state.env_params = get_env_params_AZFP(echodata=state.echodata, user_dict=state.env_params)
    state.cal_params = get_cal_params_AZFP(
        beam=state.echodata["Sonar/Beam_group1"],
        vend=state.echodata["Vendor_specific"],
        user_dict=state.cal_params,
    )

    # state.range_meter computed under _cal_power_samples_asl()
    # because the implementation is different for Sv and Sp
    _compute_Sv_offset(state)


def _compute_echo_range_ek(state):
    """
    Compute echo range for EK echosounders.

    Returns
    -------
    range_meter : xr.DataArray
        range in units meter
    """
    state.range_meter = compute_range_EK(
        sonar_model=state.echodata.sonar_model,
        beam=state.beam,
        env_params=state.env_params,
    )


def _compute_echo_range_azfp(state, cal_type):
    """Calculate range (``echo_range``) in meter using AZFP formula.

    Note the range calculation differs for Sv and Sp (TS in the AZFP MATLAB code).

    Parameters
    ----------
    cal_type : str
        'Sv' for calculating volume backscattering strength, or
        'Sp' for calculating point scattering strength
    """
    state.range_meter = compute_range_AZFP(
        echodata=state.echodata, env_params=state.env_params, cal_type=cal_type
    )


def _compute_Sv_offset(state):
    """
    If Sv_offset isn't in cal_params or the echodata then calculate it.
    """
    if state.cal_params["Sv_offset"] is None:
        Sv_offset = []
        for freq, pulse_len in zip(
            state.echodata["Vendor_specific"]["frequency_nominal"].values,
            state.echodata["Vendor_specific"]["XML_transmit_duration_nominal"].values[0],
        ):
            try:
                Sv_offset.append(_calc_azfp_Sv_offset(freq, pulse_len * 1e6))
            except ValueError:
                warnings.warn(
                    f"The Sv for {freq}Hz and pulse length {pulse_len}us "
                    "is uncalibrated (Sv_offset=0.0)",
                    category=UserWarning,
                )
                Sv_offset.append(0.0)

        Sv_offset = xr.DataArray(
            Sv_offset,
            coords=[("channel", state.echodata["Vendor_specific"].coords["channel"].values)],
            dims=["channel"],
            name="Sv_offset",
        )
        Sv_offset.channel.attrs = state.echodata["Vendor_specific"].coords["channel"].attrs.copy()
        state.cal_params["Sv_offset"] = Sv_offset


def _add_params_to_output(state, ds_out):
    """Add all cal and env parameters to output Sv dataset."""
    # Add env_params
    for key, val in state.env_params.items():
        ds_out[key] = val

    # Add cal_params
    for key, val in state.cal_params.items():
        ds_out[key] = val

    return ds_out


def _check_echodata_backscatter_size(state):
    """
    Extracts total size of `backscatter_r` and `backscatter_i` in a beam group.
    If the size is above 2 GiB, raises a warning showing a recommended workflow
    that will not overwhelm the system memory.
    """
    # Initialize total nbytes
    if state.echodata.sonar_model == "EK80":
        # Select source of backscatter data
        beam = state.echodata[state.ed_beam_group]

        # Go through waveform and encode cases
        if (state.waveform_mode == "FM") or (
            state.waveform_mode == "CW" and state.encode_mode == "complex"
        ):
            total_nbytes = beam["backscatter_r"].nbytes + beam["backscatter_i"].nbytes
        elif state.waveform_mode == "CW" and state.encode_mode == "power":
            total_nbytes = beam["backscatter_r"].nbytes
    else:
        total_nbytes = state.echodata["Sonar/Beam_group1"]["backscatter_r"].nbytes

    # Compute GigaBytes from Bytes
    total_gb = total_nbytes / (1024**3)

    # Raise Warning if above 2.0
    if total_gb > 2.0:
        warnings.warn(
            "The Echodata backscatter variables are large and can cause memory issues. "
            "Consider modifying the workflow that uses compute_Sv as below: "
            "Prior to `compute_Sv` run `echodata.chunk(CHUNK_DICTIONARY) "
            "and after `compute_Sv` run `ds_Sv.to_zarr(ZARR_STORE, compute=True)`. "
            "This will ensure that the computation is lazily evaluated, "
            "with the results stored directly in a Zarr store on disk, rather then in memory.",
            category=ResourceWarning,
        )


def _scale_ecs_cal_params_NB(state, ds_cal_NB: xr.Dataset, beam: xr.Dataset) -> xr.Dataset:
    """
    Scale narrowband parameters based on center frequency of each ping
    with respect to channel nominal frequency.
    """
    for p in ds_cal_NB:
        if p in ["angle_sensitivity_alongship", "angle_sensitivity_athwartship"]:
            ds_cal_NB[p] = ds_cal_NB[p] * state.freq_center / beam["frequency_nominal"]
        elif p in ["beamwidth_alongship", "beamwidth_athwartship"]:
            ds_cal_NB[p] = ds_cal_NB[p] * beam["frequency_nominal"] / state.freq_center
        elif p == "equivalent_beam_angle":
            ds_cal_NB[p] = ds_cal_NB[p] + 20 * np.log10(
                beam["frequency_nominal"] / state.freq_center
            )
        ds_cal_NB[p].attrs = {}  # drop any attributes inherited from frequency nominal
    return ds_cal_NB


def _assimilate_ecs_cal_params(state, cal_params_dict: Dict, ds_cal_BB: xr.Dataset):
    """
    Combine narrowband and broadband parameters derived from ECS.
    """
    if ds_cal_BB is not None:
        ds_cal_BB = ds_cal_BB.rename({"channel": "cal_channel_id"})

        for p in ds_cal_BB.data_vars:
            # For parameters where there is frequency-dependent values,
            # the corresponding narrowband (CW mode) values should exist for all channels
            if not np.all(
                [
                    ch in cal_params_dict[p]["channel"].values
                    for ch in ds_cal_BB["cal_channel_id"].values
                ]
            ):
                raise ValueError(
                    f"Narrowband (CW mode) parameter {p} should exist "
                    "for all channels with frequency-dependent parameter values."
                )

            # Assemble parameter data array with all channels
            # Either interpolate or pull from narrowband input
            # The ping_time dimension has to persist for FM case,
            # because center frequency may change across ping
            if "ping_time" in cal_params_dict[p].coords:
                ds_cal_BB[p] = _get_interp_da(
                    da_param=ds_cal_BB[p],  # freq-dep xr.DataArray
                    freq_center=state.freq_center,
                    alternative=cal_params_dict[p],
                )
            else:
                ds_cal_BB[p] = _get_interp_da(
                    da_param=ds_cal_BB[p],  # freq-dep xr.DataArray
                    freq_center=state.freq_center,
                    alternative=cal_params_dict[p].expand_dims(
                        dim={"ping_time": state.freq_center["ping_time"].size}, axis=1
                    ),
                )

        # Keep only 'channel' and 'ping_time' coorindates
        ds_cal_BB = ds_cal_BB.drop_dims(["cal_frequency", "cal_channel_id"])

        # Substitute params in narrowband dict
        return dict(cal_params_dict, **ecs_ds2dict(ds_cal_BB))

    else:
        # Do nothing if ds_cal_BB is None
        return cal_params_dict


def _get_B_theta_phi_m(state):
    """
    Get transceiver gain compensation for FM mode.

    Source: https://github.com/CRIMAC-WP4-Machine-learning/CRIMAC-Raw-To-Svf-TSf/blob/abd01f9c271bb2dbe558c80893dbd7eb0d06fe38/Core/EK80DataContainer.py#L261-L273
    From conversation with Lars Andersen, this correction is based on a longstanding
    empirical formula used for fitting beampattern during calibration, based on
    physically meaningful parameters such as the angle offset and beamwidth.
    """  # noqa: E501
    B_theta_phi_m = _simrad_lobe_db(
        -state.cal_params["angle_offset_alongship"],
        -state.cal_params["angle_offset_athwartship"],
        state.cal_params["beamwidth_alongship"],
        state.cal_params["beamwidth_athwartship"],
        coefficient=0.5 * 6.0206,
    )

    # Zero out NaNs that appear due to 1) multiplex ping patterns and 2) single beam transducer
    # systems that don't contain angle offset information.
    B_theta_phi_m = B_theta_phi_m.fillna(0)

    return B_theta_phi_m


def _select_param(
    da: xr.DataArray,
    channel=None,
    ping_idx=None,
):
    """Select channel- and ping-specific parameter values when dimensions exist."""
    if channel is not None and "channel" in da.dims:
        da = da.sel(channel=channel)
    if ping_idx is not None and "ping_time" in da.dims:
        da = da.isel(ping_time=ping_idx)
    return da


def _compute_absorption_f(
    state,
    frequency: np.ndarray,
    channel: str,
    ping_idx: int,
    sound_speed: float,
) -> np.ndarray:
    """Compute frequency-dependent absorption for broadband spectra.

    Uses the Francois & Garrison (1982) formulation, matching the
    absorption model used by CRIMAC ``calc_alpha``.
    """
    return uwa.calc_absorption(
        frequency=frequency,
        temperature=float(_select_param(state.env_params["temperature"], channel, ping_idx)),
        salinity=float(_select_param(state.env_params["salinity"], channel, ping_idx)),
        pressure=float(_select_param(state.env_params["pressure"], channel, ping_idx)),
        pH=float(_select_param(state.env_params["pH"], channel, ping_idx)),
        sound_speed=sound_speed,
        formula_source="FG",
    )


def _get_gain_db(state, channel, frequency):
    """Interpolate on-axis gain in dB onto the requested frequencies."""
    return _interp_spectral_param(state.vend, channel, frequency, "gain")


def _get_beam_compensated_gain(
    state,
    channel: str,
    theta: float,
    phi: float,
    frequency: np.ndarray,
) -> np.ndarray:
    """Calculate beam-compensated gain.

    Equivalent to CRIMAC ``calc_g(theta, phi, f)``.

    # NOTE:
    # For TS(f), theta and phi are expected to be CRIMAC-style split-beam
    # angles computed directly from the pulse-compressed sector signals.
    # These angles include the sensitivity conversion but do not include
    # the angle-offset correction.
    #
    # The frequency-dependent beam compensation is therefore applied here,
    # following CRIMAC ``calc_g(theta, phi, f)``: gain, beamwidths, and
    # angle offsets are interpolated onto the TS(f) frequency grid, and the
    # target angular distance from the beam axis is evaluated independently
    # at each frequency.
    #
    # This differs from ``add_splitbeam_angle()``, which returns conventional
    # echopype mechanical angles with the angle offsets already removed.

    """
    gain_db = _get_gain_db(state, channel, frequency)

    angle_offset_alongship = _interp_spectral_param(
        state.vend, channel, frequency, "angle_offset_alongship"
    )

    angle_offset_athwartship = _interp_spectral_param(
        state.vend, channel, frequency, "angle_offset_athwartship"
    )

    beamwidth_alongship = _interp_spectral_param(
        state.vend, channel, frequency, "beamwidth_alongship"
    )

    beamwidth_athwartship = _interp_spectral_param(
        state.vend, channel, frequency, "beamwidth_athwartship"
    )

    beam_correction_db = _simrad_lobe_db(
        theta - angle_offset_alongship,
        phi - angle_offset_athwartship,
        beamwidth_alongship,
        beamwidth_athwartship,
        coefficient=0.5 * 6.0206,
    )

    return 10 ** ((gain_db - beam_correction_db) / 10)


def _slice_beam_vend(beam, vend, slice_dict):
    beam = beam.sel(
        channel=[slice_dict["channel"]],
        ping_time=slice(
            slice_dict["beam_group_start_time"],
            slice_dict["beam_group_end_time"],
        ),
    )
    vend = vend.sel(filter_time=slice_dict["filter_time"])
    return beam, vend


def _collapse_vend(ds_vendor_in, slice_dict):
    # For each channel and filter time pairing in channel filter time, we
    # slice the vendor specific dataset and merge the sliced datasets. This
    # results in a vendor specific dataset with a collapsed filter dimension.
    collapsed_vend_list = []
    for channel, filter_time in slice_dict["first_valid_filter_time_per_channel"].items():
        ds_collapsed = ds_vendor_in.sel(channel=[channel], filter_time=filter_time).drop_vars(
            "filter_time"
        )
        collapsed_vend_list.append(ds_collapsed)
    ds_vendor_out = xr.merge(
        collapsed_vend_list,
        join="outer",
        compat="no_conflicts",
    )
    return ds_vendor_out


def prepare_ek60(echodata, **kwargs):
    state = SimpleNamespace()
    _initialize_ek60(state, echodata, **kwargs)
    return state


def prepare_ek80(echodata, **kwargs):
    state = SimpleNamespace()
    _initialize_ek80(state, echodata, **kwargs)
    return state


def prepare_azfp(echodata, **kwargs):
    state = SimpleNamespace()
    _initialize_azfp(state, echodata, **kwargs)
    return state
