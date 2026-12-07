from functools import partial
from typing import Dict

import numpy as np
import xarray as xr
from scipy import signal


def _get_pulse_compressed_signal(
    beam: xr.Dataset,
    matched_filter: Dict,
) -> xr.DataArray:
    """Calculate pulse-compressed complex samples for each transducer sector.

    Equivalent to CRIMAC ``calcPulseCompressedSignals``.
    """
    pc = _compress_and_normalize(
        backscatter=beam["backscatter_r"] + 1j * beam["backscatter_i"],
        chirp=matched_filter,
    )
    pc.name = "pulse_compressed_signal"

    return pc


def _normalized_autocorrelation(replica: np.ndarray) -> np.ndarray:
    """Compute transmit-replica autocorrelation normalized by its energy."""
    return signal.convolve(replica, np.flip(np.conj(replica))) / np.linalg.norm(replica) ** 2


def get_tau_effective(
    ytx_dict: Dict[str, np.array],
    fs_deci_dict: Dict[str, float],
    waveform_mode: str,
    channel: xr.DataArray,
    ping_time: xr.DataArray,
):
    """Compute effective pulse length.

    Parameters
    ----------
    ytx_dict : dict
        A dict of transmit signals, with keys being the ``channel`` and
        values being either a vector when the transmit signals are identical across all pings
        or a 2D array when the transmit signals vary across ping
    fs_deci_dict : dict
        A dict of sampling frequency of the decimated (recorded) signal,
        with keys being the ``channel``
    waveform_mode : str
        ``CW`` for CW-mode samples, either recorded as complex or power samples
        ``FM`` for FM-mode samples, recorded as complex samples
    """
    tau_effective = {}
    for ch, ytx in ytx_dict.items():
        if waveform_mode == "FM":
            ytxa = _normalized_autocorrelation(ytx)
            ptxa = np.abs(ytxa) ** 2
        elif waveform_mode == "CW":
            ptxa = np.abs(ytx) ** 2  # energy of transmit signal
        tau_effective[ch] = ptxa.sum() / (ptxa.max() * fs_deci_dict[ch])

    # set up coordinates
    if len(ytx.shape) == 1:  # ytx is a vector (transmit signals are identical across pings)
        coords = {"channel": channel}
    elif len(ytx.shape) == 2:  # ytx is a matrix (transmit signals vary across pings)
        coords = {"channel": channel, "ping_time": ping_time}

    vals = np.array(list(tau_effective.values())).squeeze()
    if vals.size == 1:
        vals = np.expand_dims(vals, axis=0)

    tau_effective = xr.DataArray(
        data=vals,
        coords=coords,
    )

    return tau_effective


def _convolve_per_channel(backscatter_subset: np.ndarray, replica_dict: dict, channels: dict):
    """
    Convolve `backscatter_subset` array along range sample dimension for each channel.
    The `backscatter_subset` array is a numpy array and has implicit dimensions
    `('range_sample', 'channel')`.

    When the `backscatter_subset` array is all 0s, we return it since the resulting
    convolution will be all 0s, irrespective of what the corresponding transmit
    signal is.

    When this function is used in `compress_pulse`, the array that is being sent
    as backscatter subset corresponds to a specific `ping_time` and `beam`, from
    the backscatter array.
    """
    # Return if all 0s
    if np.all(backscatter_subset == 0.0 + 0.0j):
        return backscatter_subset
    else:
        # Create zeros like array from `backscatter_subset`
        convolved = np.zeros_like(backscatter_subset, dtype=np.complex64)
        # Iterate over channels
        for ch_seq, channel in enumerate(channels):
            # Extract replica values
            replica = replica_dict[str(channel.values)]
            # Convolve backscatter and chirp replica
            convolved[:, ch_seq] = signal.convolve(
                backscatter_subset[:, ch_seq], replica, mode="full"
            )[replica.size - 1 :]
        return convolved


def compress_pulse(backscatter: xr.DataArray, chirp: Dict) -> xr.DataArray:
    """Perform pulse compression on the backscatter data.

    Parameters
    ----------
    backscatter : xr.DataArray
        complex backscatter samples
    chirp : dict
        transmit chirp replica indexed by ``channel``

    Returns
    -------
    xr.DataArray
        A data array containing pulse compression output.
    """
    # Calculate the transmit signal values from the chirp dictionary
    replica_dict = {
        # Compute conjugate and flip for each channel's transmit signal
        str(channel.values): np.flipud(np.conj(chirp[str(channel.values)]))
        for channel in backscatter["channel"]
    }

    # Zero out backscatter NaN values
    nan_mask = np.isnan(backscatter)
    backscatter_with_zeroed_nans = xr.where(nan_mask, 0.0 + 0.0j, backscatter)

    # Create a partial function of the convolve function to pass in chirp and channels
    _convolve_per_channel_partial = partial(
        _convolve_per_channel,
        replica_dict=replica_dict,
        channels=backscatter_with_zeroed_nans["channel"],
    )

    # Apply convolve on backscatter and replica (along range sample and channel dimension):
    # To enable parallelized computation with `dask='parallelized'`, we rechunk to ensure that
    #  the data is chunked with only one chunk along the core dimensions.
    if backscatter_with_zeroed_nans.chunks is not None:
        backscatter_with_zeroed_nans = backscatter_with_zeroed_nans.chunk(
            {"range_sample": -1, "channel": -1}
        )
    pc = xr.apply_ufunc(
        _convolve_per_channel_partial,
        backscatter_with_zeroed_nans,
        input_core_dims=[["range_sample", "channel"]],
        output_core_dims=[["range_sample", "channel"]],
        dask="parallelized",
        vectorize=True,
        output_dtypes=[np.complex64],
    )

    # Restore NaN values in the pulse compressed array
    pc = xr.where(nan_mask, np.nan, pc)

    return pc


def get_norm_fac(chirp: Dict) -> xr.DataArray:
    """
    Get normalization factor from the chirp dictionary.

    Parameters
    ----------
    chirp : dict
        transmit chirp replica indexed by ``channel``

    Returns
    -------
    xr.DataArray
        A data array containing the normalization factor, with channel coordinate
    """
    norm_fac = []
    ch_all = []
    for ch, tx in chirp.items():
        norm_fac.append(np.linalg.norm(tx) ** 2)
        ch_all.append(ch)
    return xr.DataArray(norm_fac, coords={"channel": ch_all})


def _compress_and_normalize(backscatter: xr.DataArray, chirp: Dict) -> xr.DataArray:
    """Matched-filter convolution divided by transmit-replica energy.

    The normalization is channel-specific, as in EK80 calibration
    and split-beam angle processing.
    """
    pc = compress_pulse(backscatter=backscatter, chirp=chirp)
    return pc / get_norm_fac(chirp=chirp)
