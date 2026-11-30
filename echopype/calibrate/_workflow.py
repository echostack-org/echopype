import warnings

import numpy as np
import xarray as xr

from ..core import SONAR_MODELS
from ..echodata import EchoData
from ..echodata.simrad import (
    check_input_args_combination,
    normalize_waveform_mode,
    retrieve_correct_beam_group,
)
from ..utils.prov import echopype_prov_attrs, source_files_vars
from ._preparation import _check_echodata_backscatter_size
from .registry import PREPARATION_REGISTRY, resolve_workflow
from .ts_spectrum import _normalize_spectral_targets


def _compute_cal(
    cal_type: str,
    echodata: EchoData,
    env_params=None,
    cal_params=None,
    ecs_file=None,
    waveform_mode=None,
    encode_mode=None,
    assume_single_filter_time=None,
    drop_last_hanning_zero=False,
    **kwargs,
):
    # Accept legacy BB only at the API boundary (issue #1651).
    waveform_mode = normalize_waveform_mode(waveform_mode, stacklevel=4)

    # TODO: consolidate the below block with simrad.py::check_input_args_combination()
    # Check on waveform_mode, encode_mode inputs, and assumption on single filter time
    if echodata.sonar_model == "EK80":
        if waveform_mode is None or encode_mode is None:
            raise ValueError("waveform_mode and encode_mode must be specified for EK80 calibration")
        check_input_args_combination(waveform_mode=waveform_mode, encode_mode=encode_mode)
    elif echodata.sonar_model in ("EK60", "AZFP", "AZFP6"):
        if waveform_mode is not None and waveform_mode != "CW":
            warnings.warn(
                "This sonar model transmits only narrowband signals (waveform_mode='CW'). "
                "Calibration will be in CW mode",
                category=UserWarning,
            )
        if encode_mode is not None and encode_mode != "power":
            warnings.warn(
                "This sonar model only record data as power or power/angle samples "
                "(encode_mode='power'). Calibration will be done on the power samples.",
                category=UserWarning,
            )

    # Check that assume_single_filter_time is correctly passed in.
    if (
        echodata.sonar_model != "EK80" or encode_mode != "complex"
    ) and assume_single_filter_time is not None:
        raise ValueError("assume_single_filter_time can only be used on complex EK80 data.")

    model_family = SONAR_MODELS[echodata.sonar_model]["family"]
    workflow = resolve_workflow(
        cal_type, echodata.sonar_model, model_family, waveform_mode, encode_mode
    )

    detector_targets = cal_type == "Sp_spectrum"
    if detector_targets:
        points = _normalize_spectral_targets(kwargs.get("point_locations"))
        kwargs["point_locations"] = points

    # Compute calibration dataset
    def _compute_cal_ds(echodata, slice_dict):
        # Prepare calibration parameters
        state = PREPARATION_REGISTRY[model_family](
            echodata,
            env_params=env_params,
            cal_params=cal_params,
            ecs_file=ecs_file,
            waveform_mode=waveform_mode,
            encode_mode=encode_mode,
            drop_last_hanning_zero=drop_last_hanning_zero,
            slice_dict=slice_dict,
        )

        # For alternative implementation in _compute_cal
        # # Skip calibration if Ex80 data and state.beam has no valid ping_time
        # if hasattr(state, "beam") and state.beam["ping_time"].size == 0:
        #     return None

        # Check Echodata backscatter data size and recommend chunking if data is too large
        _check_echodata_backscatter_size(state)

        if model_family in ("Ex60", "AZFP"):
            return workflow(state)
        if detector_targets and "beam_group_start_time" in slice_dict:
            selected = points["channel"].isin(state.beam["channel"]) & points["ping_time"].isin(
                state.beam["ping_time"]
            )
            if not bool(selected.any()):
                return None
            return workflow(
                state, **{**kwargs, "point_locations": points.isel(single_target=selected.values)}
            )
        return workflow(state, **kwargs)

    # Calibrate as a single dataset if not Ex80
    if model_family not in ["Ex80"]:
        cal_ds = _compute_cal_ds(echodata, slice_dict={})

    # If Ex80
    else:
        # if only 1 filter_time exists
        if len(echodata["Vendor_specific"]["filter_time"]) == 1:
            cal_ds = _compute_cal_ds(echodata, slice_dict={})

        # if multiple filter_time exists
        else:
            if assume_single_filter_time:
                # Will use the first encountered filter coeffs

                # TODO: move below to within calibration preparation
                ed_beam_group = retrieve_correct_beam_group(
                    echodata=echodata, waveform_mode=waveform_mode, encode_mode=encode_mode
                )
                transmit_duration_nominal = echodata[ed_beam_group]["transmit_duration_nominal"]
                # Grab the first valid filter time for each channel
                first_valid_filter_time_per_channel = {}
                for channel in transmit_duration_nominal.channel.values:
                    valid_ping_times = (
                        transmit_duration_nominal.sel(channel=[channel])
                        .dropna(dim="ping_time")
                        .ping_time.values
                    )
                    first_valid_filter_time_per_channel[channel] = valid_ping_times[0]

                slice_dict = {
                    "first_valid_filter_time_per_channel": first_valid_filter_time_per_channel
                }

                cal_ds = _compute_cal_ds(echodata, slice_dict=slice_dict)

            # TODO: check why below does not work when only 1 filter_time exists
            else:
                # Will loop through filter_time for each channel and calibrate separately then merge
                cal_ds_list = []  # List to accumulate calibration output

                ed_beam_group = retrieve_correct_beam_group(
                    echodata=echodata, waveform_mode=waveform_mode, encode_mode=encode_mode
                )

                # Calibrate each valid channel and filter/ping time pairing
                valid = (
                    echodata[ed_beam_group]["transmit_duration_nominal"]
                    .stack(pairs=("channel", "ping_time"))
                    .dropna("pairs")
                )
                filter_times_all = np.sort(echodata["Vendor_specific"]["filter_time"].data)
                for channel, group in valid.groupby("channel"):
                    filter_times = np.intersect1d(group["ping_time"].values, filter_times_all)

                    for start_time, next_time in zip(
                        filter_times,
                        # set again as datetime64[ns] since np.append sets times to int
                        np.append(filter_times[1:], None).astype("datetime64[ns]"),
                    ):
                        end_time = (
                            None if next_time is None else next_time - np.timedelta64(1, "ns")
                        )

                        # TODO: filter_time=beam_group_start_time: consolidate
                        slice_dict = {}
                        slice_dict["filter_time"] = start_time
                        slice_dict["channel"] = channel
                        slice_dict["beam_group_start_time"] = start_time
                        slice_dict["beam_group_end_time"] = end_time

                        # Calibrate and drop filter_time
                        cal_ds_iteration = _compute_cal_ds(echodata, slice_dict)
                        if cal_ds_iteration is None:
                            continue
                        # A scalar filter_time from the sliced vendor parameters may
                        # survive in the output (e.g. gridded calibration), but target
                        # spectra need not carry any vendor coordinates.
                        if "filter_time" in cal_ds_iteration:
                            cal_ds_iteration = cal_ds_iteration.drop_vars("filter_time")

                        cal_ds_list.append(cal_ds_iteration)

                # # Alternative?
                # for channel in echodata[ed_beam_group]["channel"].values:
                #     # get all filter_time for this channel
                #     filter_time_ch = (
                #         echodata["Vendor_specific"]["WBT_coeffs_real"].sel(channel=channel)
                #         .dropna("filter_time", how='all')["filter_time"].data
                #     )
                #     for f_seq, filter_time in enumerate(filter_time_ch):
                #         # If last filter_time, set end_time to None
                #         if f_seq == len(filter_time_ch) - 1:
                #             end_time = None
                #         else:
                #             end_time = filter_time_ch[f_seq + 1] - np.timedelta64(1, "ns")

                #         # TODO: filter_time=beam_group_start_time: consolidate
                #         slice_dict = {}
                #         slice_dict["filter_time"] = filter_time
                #         slice_dict["channel"] = channel
                #         slice_dict["beam_group_start_time"] = filter_time
                #         slice_dict["beam_group_end_time"] = end_time

                #         # Calibrate and drop filter_time
                #         cal_ds_iteration = _compute_cal_ds(echodata, slice_dict)
                #         if cal_ds_iteration is not None:
                #             cal_ds_list.append(cal_ds_iteration.drop_vars("filter_time"))

                if detector_targets:
                    if not cal_ds_list:
                        raise ValueError(f"No valid {cal_type} targets produced.")
                    cal_ds = xr.concat(cal_ds_list, dim="single_target", join="outer")
                else:
                    # Merge across both channel and ping time dimensions
                    cal_ds = xr.merge(
                        cal_ds_list,
                        join="outer",
                        compat="no_conflicts",
                    )

    if detector_targets:
        if not cal_ds.get_index("single_target").is_unique:
            raise ValueError(f"{cal_type} produced duplicate single_target identifiers.")
        ids = points.get_index("single_target")
        produced = ids.isin(cal_ds.get_index("single_target"))
        if not produced.all():
            warnings.warn(
                f"{cal_type} skipped {int((~produced).sum())} requested single_target entries; "
                f"missing identifiers: {ids[~produced].tolist()}.",
                UserWarning,
                stacklevel=2,
            )
        cal_ds = cal_ds.sel(single_target=ids[produced])

    # Add attributes  # TODO: move outside of _compute_cal
    _add_attrs(cal_type, cal_ds, echodata.sonar_model, waveform_mode, encode_mode)

    # Add provinance
    # Provenance source files may originate from raw files (echodata.source_files)
    # or converted files (echodata.converted_raw_path)
    if echodata.source_file is not None:
        source_file = echodata.source_file
    elif echodata.converted_raw_path is not None:
        source_file = echodata.converted_raw_path
    else:
        source_file = "SOURCE FILE NOT IDENTIFIED"

    prov_dict = echopype_prov_attrs(process_type="processing")
    prov_dict["processing_function"] = f"calibrate.compute_{cal_type}"
    files_vars = source_files_vars(source_file)
    cal_ds = (
        cal_ds.assign(**files_vars["source_files_var"])
        .assign_coords(**files_vars["source_files_coord"])
        .assign_attrs(prov_dict)
    )

    # Add water_level to the created xr.Dataset
    if "water_level" in echodata["Platform"].data_vars.keys():
        cal_ds["water_level"] = echodata["Platform"].water_level

    return cal_ds


def _add_attrs(cal_type, ds, sonar_model, waveform_mode, encode_mode):
    """Add attributes to backscattering strength dataset.
    cal_type: calibration product
    """
    if cal_type in ("Sv", "Sp", "Sv_spectrum"):
        ds["range_sample"].attrs = {"long_name": "Along-range sample number, base 0"}
        ds["echo_range"].attrs = {
            "long_name": "Range distance",
            "units": "m",
        }

    if cal_type == "Sp_spectrum":
        ds["frequency_bin"].attrs = {"long_name": "Position within target frequency grid, base 0"}

    if cal_type in ("Sv_spectrum", "Sp_spectrum"):
        ds["frequency"].attrs = {
            "long_name": "Frequency",
            "units": "Hz",
        }

    ds[cal_type].attrs = {
        "long_name": {
            "Sp": "Point scattering strength (Sp re 1 m^2)",
            "Sv": "Volume backscattering strength (Sv re 1 m-1)",
            "Sv_spectrum": "Frequency-dependent volume backscattering strength (Sv(f) re 1 m-1)",
            "Sp_spectrum": (
                "Frequency-dependent point scattering strength spectrum (Sp(f) re 1 m^2)"
            ),
        }[cal_type],
        "units": "dB",
    }
    if sonar_model == "EK80":
        ds[cal_type] = ds[cal_type].assign_attrs(
            {
                "waveform_mode": waveform_mode,
                "encode_mode": encode_mode,
            }
        )
