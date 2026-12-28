import datetime
import pathlib
import sys
import warnings
from numbers import Number
from pathlib import Path
from typing import Optional, Union

import numpy as np
import xarray as xr

from ..core import SONAR_MODELS
from ..echodata import EchoData
from ..echodata.simrad import retrieve_correct_beam_group
from ..instruments.simrad.angles import get_angle_complex_samples, get_angle_power_samples
from ..instruments.simrad.transmit_signal import get_filter_coeff
from ..instruments.simrad.validation import normalize_waveform_mode
from ..utils.align import align_to_ping_time
from ..utils.io import get_file_format, open_source
from ..utils.prov import add_processing_level
from .ek_depth_utils import (
    ek_use_beam_angles,
    ek_use_platform_angles,
    ek_use_platform_vertical_offsets,
)
from .loc_utils import check_and_drop_loc_time_dim_duplicates, check_loc_vars_validity, sel_nmea

POSITION_VARIABLES = ["latitude", "longitude"]


def swap_dims_channel_frequency(ds: Union[xr.Dataset, str, pathlib.Path]) -> xr.Dataset:
    """
    Use frequency_nominal in place of channel to be dataset dimension and coorindate.

    This is useful because the nominal transducer frequencies are commonly used to
    refer to data collected from a specific transducer.

    Parameters
    ----------
    ds : xr.Dataset or str or pathlib.Path
        Dataset or path to a file containing the Dataset
        for which the dimension will be swapped

    Returns
    -------
    The input dataset with the dimension swapped

    Notes
    -----
    This operation is only possible when there are no duplicated frequencies present in the file.
    """
    ds = open_source(ds, "dataset", {})
    # Only possible if no duplicated frequencies
    if np.unique(ds["frequency_nominal"]).size == ds["frequency_nominal"].size:
        return (
            ds.set_coords("frequency_nominal")
            .swap_dims({"channel": "frequency_nominal"})
            .reset_coords("channel")
        )
    else:
        raise ValueError(
            "Duplicated transducer nominal frequencies exist in the file. "
            "Operation is not valid."
        )


@add_processing_level("L2A")
def add_depth(
    ds: Union[xr.Dataset, str, pathlib.Path],
    echodata: Optional[Union[EchoData, str, pathlib.Path]] = None,
    depth_offset: Optional[Union[Number, xr.DataArray]] = None,
    tilt: Optional[Union[Number, xr.DataArray]] = None,
    downward: bool = True,
    use_platform_vertical_offsets: bool = False,
    use_platform_angles: bool = False,
    use_beam_angles: bool = False,
) -> xr.Dataset:
    """
    Create a depth data variable based on data in Sv dataset, Echodata object, and/or
    user input depth offset and tilt data.

    Parameters
    ----------
    ds : xr.Dataset or str or pathlib.Path
        Source Sv dataset to which a depth variable will be added.
    echodata : Optional[EchoData, str, pathlib.Path], default `None`
        `EchoData` object from which the `Sv` dataset originated.
    depth_offset : Optional[Union[Number, xr.DataArray]], default None
        Offset along the vertical (depth) dimension to account for actual transducer
        position in water, since `echo_range` is counted from transducer surface.
        If provided as an xr.DataArray, it must have a single dimension corresponding to time.
        The data array should represent the depth offset in meters at each time step.
    tilt : Optional[Union[Number, xr.DataArray]], default None.
        Transducer tilt angle [degree]. 0 corresponds to a transducer pointing vertically.
        If provided as an xr.DataArray, it must have a single dimension corresponding to time.
        The data array should represent the tilt angle in degrees at each time step.
    downward : bool, default `True`
        The transducers point downward.
    use_platform_vertical_offsets: bool, default `False`
        If True, use Echodata Platform group vertical offset values to compute transducer depth.
        Currently only implemented for EK60/EK80 sonar models.
        If `depth_offset` is specified, Platform vertical offset values will not be used.
    use_platform_angles: bool, `False`
        If True, use Echodata Platform group angle values to compute `echo_range` scaling values.
        Currently only implemented for EK60/EK80 sonar models.
        If `tilt` is specified, Platform group angle values will not be used.
        In the current implementation cannot be used in tandem with `use_beam_angles`.
    use_beam_angles: bool `False`
        If True, use Echodata Beam group angle values to compute `echo_range` scaling values.
        Currently only implemented for EK60/EK80 sonar models.
        If `tilt` is specified, Beam group angle values will not be used.
        In the current implementation cannot be used in tandem with `use_platform_angles`.

    Returns
    -------
    The input dataset with a `depth` variable (in meters) added.
    """
    # Open Sv dataset
    ds = open_source(ds, "dataset", {})

    # Raise `ValueError` if `echodata` is needed but not passed in
    if (not echodata) and (use_platform_vertical_offsets or use_platform_angles or use_beam_angles):
        raise ValueError(
            "If any of `use_platform_vertical_offsets`, "
            + "`use_platform_angles` "
            + "or `use_beam_angles` is `True`, "
            + "then `echodata` cannot be `None`."
        )

    # Raise `NotImplementedError` if `use_platform_angles` and `use_beam_angles` are
    # both true.
    if use_platform_angles and use_beam_angles:
        raise NotImplementedError(
            "Computing depth with both platform and beam angles is not implemented yet."
        )

    # Log warnings when group variables are not used
    if depth_offset is not None and use_platform_vertical_offsets:
        warnings.warn(
            "When `depth_offset` is specified, platform vertical offset "
            "variables will not be used.",
            category=UserWarning,
        )
    if tilt is not None and (use_beam_angles or use_platform_angles):
        warnings.warn(
            "When `tilt` is specified, beam/platform angle variables will " "not be used.",
            category=UserWarning,
        )

    if echodata:
        # Open Echodata
        echodata = open_source(echodata, "echodata", {})

        # Grab sonar model
        sonar_model = echodata["Sonar"].attrs["sonar_model"]

        # Raise value error if sonar model is not supported for `use_platform/beam_...` arguments
        if sonar_model not in ["EK60", "EK80"] and (
            use_platform_vertical_offsets or use_platform_angles or use_beam_angles
        ):
            raise NotImplementedError(
                f"`use_platform/beam_...` not implemented yet for `{sonar_model}`."
            )

    # Initialize transducer depth to 0.0 (no effect on depth)
    transducer_depth = 0.0
    if isinstance(depth_offset, Number):
        # Set transducer depth to user specified depth offset
        transducer_depth = depth_offset
    if isinstance(depth_offset, xr.DataArray):
        # Will not accept data variables that don't have a single dimension
        if len(depth_offset.dims) != 1:
            raise ValueError(
                "If depth_offset is passed in as an xr.DataArray, "
                "it must contain a single dimension."
            )
        else:
            # Align `depth_offset` to `ping_time`
            transducer_depth = align_to_ping_time(
                depth_offset, depth_offset.dims[0], ds["ping_time"]
            )
    elif echodata and sonar_model in ["EK60", "EK80"]:
        if use_platform_vertical_offsets:
            # Compute transducer depth in EK systems using platform vertical offset data
            transducer_depth = ek_use_platform_vertical_offsets(
                echodata["Platform"], ds["ping_time"]
            )

    # Initialize echo range scaling to 1.0 (no effect on depth)
    echo_range_scaling = 1.0
    if isinstance(tilt, Number):
        # Set echo range scaling (angular scaling) using user specified tilt
        echo_range_scaling = np.cos(np.deg2rad(tilt))
    if isinstance(tilt, xr.DataArray):
        # Will not accept data variables that don't have a single dimension
        if len(tilt.dims) != 1:
            raise ValueError(
                "If tilt is passed in as an xr.DataArray, it must contain a single dimension."
            )
        else:
            # Align `tilt` to `ping_time`
            echo_range_scaling = np.cos(
                np.deg2rad(align_to_ping_time(tilt, tilt.dims[0], ds["ping_time"]))
            )
    elif echodata and sonar_model in ["EK60", "EK80"]:
        if use_platform_angles:
            # Compute echo range scaling in EK systems using platform angle data
            echo_range_scaling = ek_use_platform_angles(echodata["Platform"], ds["ping_time"])
        elif use_beam_angles:
            # Identify beam group name by checking channel values of `ds`
            if echodata["Sonar/Beam_group1"]["channel"].equals(ds["channel"]):
                beam_group_name = "Beam_group1"
            else:
                beam_group_name = "Beam_group2"

            # Compute echo range scaling in EK systems using beam angle data
            echo_range_scaling = ek_use_beam_angles(echodata[f"Sonar/{beam_group_name}"])

    # Set orientation multiplier. 1 if facing downwards, -1 if facing upwards
    orientation_mult = 1 if downward else -1

    # Compute `depth`
    ds["depth"] = transducer_depth + (orientation_mult * ds["echo_range"] * echo_range_scaling)

    # Add history attribute
    used_platform_vertical_offsets = use_platform_vertical_offsets and not depth_offset
    used_platform_angles = use_platform_angles and not tilt
    used_beam_angles = use_beam_angles and not tilt
    history_attr = (
        f"{datetime.datetime.utcnow()}+00:00. `depth` calculated using:"
        if sys.version_info < (3, 11, 0)
        else f"{datetime.datetime.now(datetime.UTC)}. `depth` calculated using:"
    )
    history_attr = (
        history_attr + f" Sv `echo_range`"
        f"{', Echodata `Platform` Vertical Offsets' if (used_platform_vertical_offsets) else ''}"
        f"{', Echodata `Platform` Angles' if (used_platform_angles) else ''}"
        f"{', Echodata `%s` Angles' % (beam_group_name) if (used_beam_angles) else ''}"
        "."
    )
    ds["depth"] = ds["depth"].assign_attrs({"history": history_attr})

    return ds


@add_processing_level("L2A")
def add_location(
    ds: Union[xr.Dataset, str, pathlib.Path],
    echodata: Union[EchoData, str, pathlib.Path],
    datagram_type: Optional[str] = None,
    nmea_sentence: Optional[str] = None,
):
    """
    Add geographical location (latitude/longitude) to the Sv dataset.

    This function interpolates the location from the Platform group in the original data file
    based on the time when the latitude/longitude data are recorded and the time the acoustic
    data are recorded (`ping_time`).

    Parameters
    ----------
    ds : xr.Dataset or str or pathlib.Path
        An Sv or MVBS dataset or path to a file containing the Sv or MVBS
        dataset for which the geographical locations will be added to
    echodata : EchoData or str or pathlib.Path
        An ``EchoData`` object or path to a file containing the ``EchoData``
        object holding the raw data
    datagram_type : Optional[str], default None
        Datagram type to use for latitude and longitude.
        If `None` (default), latitude and longitude derived
        from NMEA datagrams will be used.
        Can be `"MRU1"` or `"IDX"`.
        Can only be used for data for EK sonar models.
    nmea_sentence : Optional[str], default None
        NMEA sentence to select a subset of location data.
        Only applied if latitude and longitude derived from
        NMEA datagram are used (default).

    Returns
    -------
    The input dataset with the location data added

    Notes
    -----
    If duplicated time values are found in the latitude/longitude data, only the first entry is kept
    for the interpolation operation, and a warning is issued.
    """
    # Open dataset and echodata object
    ds = open_source(ds, "dataset", {})
    echodata = open_source(echodata, "echodata", {})

    # Grab lat lon names
    if echodata.sonar_model.startswith("EK") and datagram_type in ["MRU1", "IDX"]:
        lat_name = f"latitude_{datagram_type.lower()}"
        lon_name = f"longitude_{datagram_type.lower()}"
    elif not echodata.sonar_model.startswith("EK") and datagram_type:
        raise ValueError("Sonar Model must be EK in order to specify datagram_type.")
    else:
        lat_name = "latitude"
        lon_name = "longitude"

    # Check if any latitude/longitude values are missing or are all NaN. Will raise Error.
    check_loc_vars_validity(echodata, lat_name, lon_name, datagram_type, "missing")
    check_loc_vars_validity(echodata, lat_name, lon_name, datagram_type, "all_nan")

    # Check if any latitude/longitude value is NaN/0. Will log warning.
    check_loc_vars_validity(echodata, lat_name, lon_name, datagram_type, "some_nan")
    check_loc_vars_validity(echodata, lat_name, lon_name, datagram_type, "some_zero")

    # Grab time dimension name
    time_dim_name = list(echodata["Platform"][lon_name].dims)[0]

    # Copy dataset
    interp_ds = ds.copy()

    # Build contextual warning message for duplicate timestamps.
    # In the default NMEA case, multiple sentence types may be mixed,
    # which can produce duplicate timestamps due to differing resolution.
    extra_msg = ""

    if nmea_sentence is None and datagram_type is None and "sentence_type" in echodata["Platform"]:
        sentence_types = np.unique(echodata["Platform"]["sentence_type"].values)
        sentence_types = [str(s) for s in sentence_types]

        if len(sentence_types) > 1:
            extra_msg = (
                f" Multiple NMEA sentence types detected ({', '.join(sentence_types)}), "
                "which may have different resolution and produce duplicate timestamps. "
                "Consider specifying `nmea_sentence` to select a single GPS message type. "
                "Only the first entry with the same timestamp will be used for interpolation."
            )
        elif len(sentence_types) == 1:
            extra_msg = (
                f"Duplicate timestamps found within NMEA sentence type {sentence_types[0]}. "
                "Only the first entry with the same timestamp will be used for interpolation."
            )

    # Select NMEA subset (if applicable) and interpolate location variables and place
    # into `interp_ds`.
    for loc_name, interp_loc_name in [(lat_name, "latitude"), (lon_name, "longitude")]:
        loc_var = sel_nmea(
            echodata=echodata,
            loc_name=loc_name,
            nmea_sentence=nmea_sentence,
            datagram_type=datagram_type,
        )

        # Deduplicate time dimension if needed (e.g. multiple NMEA sentences
        # at the same timestamp); required for downstream interpolation.
        loc_var = check_and_drop_loc_time_dim_duplicates(loc_var, time_dim_name, extra_msg)

        interp_ds[interp_loc_name] = align_to_ping_time(
            loc_var, time_dim_name, ds["ping_time"], "linear"
        )

    # Most attributes are attached automatically via interpolation
    # here we add the history
    history_attr = (
        f"{datetime.datetime.utcnow()}+00:00. `depth` calculated using:"
        if sys.version_info < (3, 11, 0)
        else f"{datetime.datetime.now(datetime.UTC)}. `depth` calculated using:"
    )
    history_attr = (
        history_attr + f"Interpolated or propagated from Platform {lat_name}/{lon_name}."  # noqa
    )
    for da_name in POSITION_VARIABLES:
        interp_ds[da_name] = interp_ds[da_name].assign_attrs({"history": history_attr})

    if time_dim_name in interp_ds:
        interp_ds = interp_ds.drop_vars(time_dim_name)

    return interp_ds


def add_splitbeam_angle(
    source_Sv: Union[xr.Dataset, str, pathlib.Path],
    echodata: Union[EchoData, str, pathlib.Path],
    waveform_mode: str,
    encode_mode: str,
    pulse_compression: bool = False,
    storage_options: dict = {},
    to_disk: bool = True,
    drop_last_hanning_zero: bool = False,
) -> xr.Dataset:
    """
    Add split-beam (alongship/athwartship) angles into the Sv dataset.
    This function calculates the alongship/athwartship angle using data stored
    in the Sonar/Beam_groupX groups of an EchoData object.

    In cases when angle data does not already exist or cannot be computed from the data,
    an error is issued and no angle variables are added to the dataset.

    Parameters
    ----------
    source_Sv: xr.Dataset or str or pathlib.Path
        The Sv Dataset or path to a file containing the Sv Dataset,
        to which the split-beam angles will be added
    echodata: EchoData or str or pathlib.Path
        An ``EchoData`` object or path to a file containing the ``EchoData``
        object holding the raw data
    waveform_mode : {"CW", "FM"}
        Type of transmit waveform

        - ``"CW"`` for narrowband transmission,
          returned echoes recorded either as complex or power/angle samples
        - ``"FM"`` for broadband transmission (legacy ``"BB"`` is deprecated),
          returned echoes recorded as complex samples

    encode_mode : {"complex", "power"}
        Type of encoded return echo data

        - ``"complex"`` for complex samples
        - ``"power"`` for power/angle samples, only allowed when
          the echosounder is configured for narrowband transmission
    pulse_compression: bool, False
        Whether pulse compression should be used (only valid for
        ``waveform_mode="FM"`` and ``encode_mode="complex"``)
    storage_options: dict, default={}
        Any additional parameters for the storage backend, corresponding to the
        path provided for ``source_Sv``
    to_disk: bool, default=True
        If ``False``, ``to_disk`` with split-beam angles added will be returned.
        ``to_disk=True`` is useful when ``source_Sv`` is a path and
        users only want to write the split-beam angle data to this path.

    drop_last_hanning_zero: bool, default False
        If true, uses the pyEcholab implementation of dropping the hanning window's
        last index value (which is zero). Else, follows the CRIMAC implementation and
        keeps the last zero. This is here for CI test purposes.

    Returns
    -------
    xr.Dataset or None
        If ``to_disk=False``, nothing will be returned.
        If ``to_disk=True``, either the input dataset ``source_Sv``
        or a lazy-loaded Dataset (from the path ``source_Sv``)
        with split-beam angles added will be returned.


    Raises
    ------
    ValueError
        If ``echodata`` has a sonar model that is not analogous to either EK60 or EK80
    ValueError
        If the input ``source_Sv`` does not have a ``channel`` dimension
    ValueError
        If ``source_Sv`` does not have appropriate dimension lengths in
        comparison to ``echodata`` data
    ValueError
        If the provided ``waveform_mode``, ``encode_mode``, and ``pulse_compression`` are not valid
    NotImplementedError
        If an unknown ``beam_type`` is encountered during the split-beam calculation

    Notes
    -----
    Split-beam angle data potentially exist for the Simrad EK60 or EK80 echosounders
    with split-beam transducers and configured to store angle data (along with power samples)
    or store raw complex samples.

    In most cases where the type of samples collected by the echosounder (power/angle
    samples or complex samples) and the transmit waveform (broadband or narrowband)
    are identical across all channels, the channels existing in ``source_Sv`` and `
    `echodata`` will be identical. If this is not the case, only angle data corresponding
    to channels existing in ``source_Sv`` will be added.
    """
    # ensure that when source_Sv is a Dataset then to_disk should be False
    if not isinstance(source_Sv, (str, Path)) and to_disk:
        raise ValueError(
            "The input source_Sv must be a path when to_disk=True, "
            "so that the split-beam angles can be written to disk!"
        )

    # obtain the file format of source_Sv if it is a path
    if isinstance(source_Sv, (str, Path)):
        source_Sv_type = get_file_format(source_Sv)

    source_Sv = open_source(source_Sv, "dataset", storage_options)
    echodata = open_source(echodata, "echodata", storage_options)

    # ensure that echodata was produced by EK60 or EK80-like sensors
    model_family = SONAR_MODELS[echodata.sonar_model]["family"]
    if model_family not in ["Ex60", "Ex80"]:
        raise ValueError(
            "The sonar model that produced echodata does not have split-beam "
            "transducers, split-beam angles cannot be added to source_Sv!"
        )

    # raise not implemented error if source_Sv corresponds to MVBS
    if source_Sv.attrs["processing_function"] == "commongrid.compute_MVBS":
        raise NotImplementedError("Adding split-beam data to MVBS has not been implemented!")

    # check that the appropriate waveform and encode mode have been given
    # and obtain the echodata group path corresponding to encode_mode
    waveform_mode = normalize_waveform_mode(waveform_mode, stacklevel=3)
    ed_beam_group = retrieve_correct_beam_group(echodata, waveform_mode, encode_mode)

    # check that source_Sv at least has a channel dimension
    if "channel" not in source_Sv.variables:
        raise ValueError("The input source_Sv Dataset must have a channel dimension!")

    # Select ds_beam channels from source_Sv
    ds_beam = echodata[ed_beam_group].sel(channel=source_Sv["channel"].values)

    # Assemble angle param dict
    angle_param_list = [
        "angle_sensitivity_alongship",
        "angle_sensitivity_athwartship",
        "angle_offset_alongship",
        "angle_offset_athwartship",
    ]
    angle_params = {}
    for p_name in angle_param_list:
        if p_name in source_Sv:
            angle_params[p_name] = source_Sv[p_name]
        else:
            raise ValueError(f"source_Sv does not contain the necessary parameter {p_name}!")

    # fail if source_Sv and ds_beam do not have the same lengths
    # for ping_time, range_sample, and channel
    same_size_lens = [
        ds_beam.sizes[dim] == source_Sv.sizes[dim]
        for dim in ["channel", "ping_time", "range_sample"]
    ]
    if not same_size_lens:
        raise ValueError(
            "The 'source_Sv' dataset does not have the same dimensions as data in 'echodata'!"
        )

    # obtain split-beam angles from
    # CW mode data
    if waveform_mode == "CW":
        if encode_mode == "power":  # power data
            theta, phi = get_angle_power_samples(ds_beam, angle_params)
        else:  # complex data
            # operation is identical with FM complex data
            theta, phi = get_angle_complex_samples(ds_beam, angle_params)
    # FM mode data
    else:
        if pulse_compression:  # with pulse compression
            # put receiver fs into the same dict for simplicity
            pc_params = get_filter_coeff(
                echodata["Vendor_specific"].sel(channel=source_Sv["channel"].values)
            )
            pc_params["receiver_sampling_frequency"] = source_Sv["receiver_sampling_frequency"]

            # Add dictionary entry to keep/drop last hanning window's zero value
            pc_params["drop_last_hanning_zero"] = drop_last_hanning_zero

            theta, phi = get_angle_complex_samples(ds_beam, angle_params, pc_params)
        else:  # without pulse compression
            # operation is identical with CW complex data
            theta, phi = get_angle_complex_samples(ds_beam, angle_params)

    # add theta and phi to source_Sv input
    theta.attrs["long_name"] = "split-beam alongship angle"
    phi.attrs["long_name"] = "split-beam athwartship angle"

    # add the split-beam angles to the provided Dataset
    source_Sv["angle_alongship"] = theta
    source_Sv["angle_athwartship"] = phi
    if to_disk:
        if source_Sv_type == "netcdf4":
            source_Sv.to_netcdf(mode="a", **storage_options)
        else:
            source_Sv.to_zarr(mode="a", **storage_options)
        source_Sv = open_source(source_Sv, "dataset", storage_options)

    # Add history attribute
    history_attr = (
        f"{datetime.datetime.utcnow()}+00:00. `depth` calculated using:"
        if sys.version_info < (3, 11, 0)
        else f"{datetime.datetime.now(datetime.UTC)}. `depth` calculated using:"
    )
    history_attr = (
        history_attr
        + "Calculated using data stored in the Beam groups of the echodata object."  # noqa
    )
    for da_name in ["angle_alongship", "angle_athwartship"]:
        source_Sv[da_name] = source_Sv[da_name].assign_attrs({"history": history_attr})

    return source_Sv
