"""Compute Simrad split-beam alongship and athwartship angles.

Broadband angle calculations follow the CRIMAC reference implementation
(calcTransducerHalves and calcAngles):
https://github.com/CRIMAC-WP4-Machine-learning/CRIMAC-Raw-To-Svf-TSf
"""

import warnings
from typing import List, Tuple

import dask.array as da
import numpy as np
import xarray as xr

from ...signal_processing.pulse_compression import _compress_and_normalize
from .transmit_signal import get_transmit_signal

# Beam type identifiers
BEAM_TYPE_SPLIT_4_SECTOR = 1  # 4-sector split-beam (common Simrad type)
BEAM_TYPE_SPLIT_3_SECTOR = 17  # 3-sector
BEAM_TYPE_SPLIT_3_PLUS_CENTER = 49  # 3-sector + center element
BEAM_TYPE_SPLIT_VARIANT_65 = 65  # Another 3+1 variant (vendor-specific)
BEAM_TYPE_SPLIT_VARIANT_81 = 81  # Another 3+1 variant (vendor-specific)

SUPPORTED_BEAM_TYPES = [
    BEAM_TYPE_SPLIT_4_SECTOR,
    BEAM_TYPE_SPLIT_3_SECTOR,
    BEAM_TYPE_SPLIT_3_PLUS_CENTER,
    BEAM_TYPE_SPLIT_VARIANT_65,
    BEAM_TYPE_SPLIT_VARIANT_81,
]


def _compute_angle_from_complex(
    bs: xr.DataArray, beam_type: int, sens: List[xr.DataArray], offset: List[xr.DataArray]
) -> Tuple[xr.DataArray, xr.DataArray]:
    """
    Compute split-beam angles from raw data from transducer sectors.

    Can be used for data from a single channel or multiple channels,
    depending on what is in ``bs``.

    Parameters
    ----------
    bs: xr.DataArray
        Complex backscatter samples from a single channel or multiple channels
    beam_type: int
        The type of beam being considered
    sens: list of xr.DataArray
        A list of length two where the first element corresponds to the
        angle sensitivity alongship and the second corresponds to the
        angle sensitivity athwartship
    offset: list of xr.DataArray
        A list of length two where the first element corresponds to the
        angle offset alongship and the second corresponds to the
        angle offset athwartship

    Returns
    -------
    theta: xr.DataArray
        The calculated split-beam alongship angle for a specific channel
    phi: xr.DataArray
        The calculated split-beam athwartship angle for a specific channel

    Notes
    -----
    This function should only be used for data with complex backscatter.
    """

    theta, phi = _get_electrical_angles(bs, beam_type)

    # The electrical-angle helper returns radians. The
    # Simrad mechanical-angle conversion uses degrees and subtracts offsets.
    theta = np.rad2deg(theta)
    phi = np.rad2deg(phi)

    if isinstance(sens[0].data, da.Array):
        theta = theta / float(sens[0].values) - float(offset[0].values)
        phi = phi / float(sens[1].values) - float(offset[1].values)
    else:
        theta = theta / sens[0] - offset[0]
        phi = phi / sens[1] - offset[1]

    return theta, phi


def get_angle_power_samples(
    ds_beam: xr.Dataset, angle_params: dict
) -> Tuple[xr.Dataset, xr.Dataset]:
    """
    Obtain split-beam angle from CW mode power samples.

    Parameters
    ----------
    ds_beam: xr.Dataset
        An ``EchoData`` Sonar/Beam_group1 group (complex samples always in Beam_group1)
    angle_params : dict
        A dictionary containing angle_offset/angle_sensitivity parameters
        from the calibrated dataset

    Returns
    -------
    theta: xr.Dataset
        Split-beam alongship angle
    phi: xr.Dataset
        Split-beam athwartship angle

    Notes
    -----
    Can be used on both EK60 and EK80 data

    Computation done for ``beam_type=1``:
    ``physical_angle = ((raw_angle * 180 / 128) / sensitivity) - offset``
    """

    # raw_angle scaling constant
    conversion_const = 180.0 / 128.0

    def _e2f(angle_type: str) -> xr.Dataset:
        """Convert electric angle to physical angle for split-beam data"""
        return (
            conversion_const
            * ds_beam[f"angle_{angle_type}"]
            / angle_params[f"angle_sensitivity_{angle_type}"]
            - angle_params[f"angle_offset_{angle_type}"]
        )

    # add split-beam angle if at least one channel is split-beam
    # in the case when some channels are split-beam and some single-beam
    # the single-beam channels will be all NaNs and _e2f would run through and output NaNs
    if not np.all(ds_beam["beam_type"].data == 0):
        theta = _e2f(angle_type="alongship")  # split-beam alongship angle
        phi = _e2f(angle_type="athwartship")  # split-beam athwartship angle

    else:
        raise ValueError(
            "Computing physical split-beam angle is only available for data "
            "from split-beam transducers!"
        )

    return theta, phi


def get_angle_complex_samples(
    ds_beam: xr.Dataset, angle_params: dict, pc_params: dict = None
) -> Tuple[xr.DataArray, xr.DataArray]:
    """
    Obtain split-beam angle from CW or FM mode complex samples.

    Parameters
    ----------
    ds_beam : xr.Dataset
        An ``EchoData`` Sonar/Beam_group1 group (complex samples always in Beam_group1)
    angle_params : dict
        A dictionary containing angle_offset/angle_sensitivity parameters
        from the calibrated dataset
    pc_params : dict
        Parameters needed for pulse compression
        This dict also serves as a flag for whether to apply pulse compression

    Returns
    -------
    theta : xr.Dataset
        Split-beam alongship angle
    phi : xr.Dataset
        Split-beam athwartship angle
    """

    # Get complex backscatter samples
    bs = ds_beam["backscatter_r"] + 1j * ds_beam["backscatter_i"]

    # Pulse compression if pc_params exists
    if pc_params is not None:
        tx, tx_time = get_transmit_signal(
            beam=ds_beam,
            coeff=pc_params,  # this is filter_coeff with fs added
            waveform_mode="FM",
            fs=pc_params["receiver_sampling_frequency"],  # this is the added fs
            drop_last_hanning_zero=pc_params["drop_last_hanning_zero"],
        )
        # normalization for each channel
        bs = _compress_and_normalize(backscatter=bs, chirp=tx)  # has beam dim

    # Compute angles
    # unique beam_type existing in the dataset
    beam_type_all_ch = np.unique(ds_beam["beam_type"].data)

    if beam_type_all_ch.size == 1:
        # If beam_type is the same for all channels, process all channels at once
        theta, phi = _compute_angle_from_complex(
            bs=bs,
            beam_type=beam_type_all_ch[0],  # beam_type for all channels
            sens=[
                angle_params["angle_sensitivity_alongship"],
                angle_params["angle_sensitivity_athwartship"],
            ],
            offset=[
                angle_params["angle_offset_alongship"],
                angle_params["angle_offset_athwartship"],
            ],
        )
    else:
        # beam_type different for some channels, process each channel separately
        theta_list, phi_list, valid_channels = [], [], []
        for ch_id in bs["channel"].data:
            beam_type = ds_beam["beam_type"].sel(channel=ch_id)
            beam_type = int(beam_type)
            if beam_type not in SUPPORTED_BEAM_TYPES:
                warnings.warn(
                    f"Skipping channel {ch_id}: unsupported beam_type {beam_type}",
                    category=UserWarning,
                )
                continue

            theta_ch, phi_ch = _compute_angle_from_complex(
                bs=bs.sel(channel=ch_id),
                beam_type=beam_type,
                sens=[
                    angle_params["angle_sensitivity_alongship"].sel(channel=ch_id),
                    angle_params["angle_sensitivity_athwartship"].sel(channel=ch_id),
                ],
                offset=[
                    angle_params["angle_offset_alongship"].sel(channel=ch_id),
                    angle_params["angle_offset_athwartship"].sel(channel=ch_id),
                ],
            )
            theta_list.append(theta_ch)
            phi_list.append(phi_ch)
            valid_channels.append(ch_id)

        # Combine angles from all channels
        theta = xr.DataArray(
            data=theta_list,
            coords={
                "channel": valid_channels,
                "ping_time": bs["ping_time"],
                "range_sample": bs["range_sample"],
            },
        )
        phi = xr.DataArray(
            data=phi_list,
            coords={
                "channel": valid_channels,
                "ping_time": bs["ping_time"],
                "range_sample": bs["range_sample"],
            },
        )

    return theta, phi


def _get_transducer_halves(
    pc: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """Calculate half-transducer pulse-compressed signals.

    Equivalent to CRIMAC ``calcTransducerHalves`` for 4-sector transducers.
    """
    if pc.sizes["beam"] != 4:
        raise NotImplementedError(
            "Transducer halves are only defined for 4-sector split-beam data."
        )

    pc_fore = 0.5 * (pc.isel(beam=2) + pc.isel(beam=3))  # forward
    pc_aft = 0.5 * (pc.isel(beam=0) + pc.isel(beam=1))  # aft
    pc_star = 0.5 * (pc.isel(beam=0) + pc.isel(beam=3))  # starboard
    pc_port = 0.5 * (pc.isel(beam=1) + pc.isel(beam=2))  # port

    return pc_fore, pc_aft, pc_star, pc_port


def _get_electrical_angles(bs: xr.DataArray, beam_type: int) -> Tuple[xr.DataArray, xr.DataArray]:
    """Compute alongship and athwartship electrical angles in radians."""

    # 4-sector transducer
    if beam_type == 1:
        bs_fore, bs_aft, bs_star, bs_port = _get_transducer_halves(bs.isel(beam=slice(0, 4)))

        bs_theta = bs_fore * np.conj(bs_aft)
        bs_phi = bs_star * np.conj(bs_port)

        theta = np.arctan2(np.imag(bs_theta), np.real(bs_theta))
        phi = np.arctan2(np.imag(bs_phi), np.real(bs_phi))

    # 3-sector transducer with or without center element
    elif beam_type in [17, 49, 65, 81]:
        # 3-sector
        if beam_type == 17:
            bs_star = bs.isel(beam=0)
            bs_port = bs.isel(beam=1)
            bs_fore = bs.isel(beam=2)
        else:
            # 3-sector + 1 center element
            bs_star = (bs.isel(beam=0) + bs.isel(beam=3)) / 2
            bs_port = (bs.isel(beam=1) + bs.isel(beam=3)) / 2
            bs_fore = (bs.isel(beam=2) + bs.isel(beam=3)) / 2

        bs_fac1 = bs_fore * np.conj(bs_star)
        bs_fac2 = bs_fore * np.conj(bs_port)

        fac1 = np.arctan2(np.imag(bs_fac1), np.real(bs_fac1))
        fac2 = np.arctan2(np.imag(bs_fac2), np.real(bs_fac2))

        theta = (fac1 + fac2) / np.sqrt(3)
        phi = fac2 - fac1

    # EC150–3C
    elif beam_type == 97:
        raise NotImplementedError

    else:
        raise ValueError("beam_type not recognized!")

    return theta, phi


def _get_splitbeam_angles(
    pc: xr.DataArray,
    gamma_alongship,
    gamma_athwartship,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculate raw split-beam physical angles before angle-offset correction.

    For 4-sector data this follows CRIMAC ``calcAngles``.
    Angle offsets are not applied here because TS(f) beam compensation applies
    frequency-dependent offsets later.
    """
    if pc.sizes["beam"] == 4:
        theta, phi = _get_electrical_angles(pc, beam_type=1)

        theta = np.rad2deg(np.arcsin(theta / gamma_alongship))
        phi = np.rad2deg(np.arcsin(phi / gamma_athwartship))
    else:
        raise NotImplementedError(
            f"Split-beam angle calculation is not implemented for {pc.sizes['beam']} sectors."
        )

    theta.name = "angle_alongship"
    phi.name = "angle_athwartship"

    return theta, phi
