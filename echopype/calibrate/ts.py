"""Single-target strength (TS) computation from point scattering strength (Sp)."""

import numpy as np
import xarray as xr


def _with_target_frequency(result: xr.Dataset, source_Sp: xr.Dataset) -> xr.Dataset:
    """Represent scalar TS at each target's nominal channel frequency."""
    if result.sizes["single_target"] == 0:
        frequency = np.empty(0, dtype=float)
    elif "frequency_nominal" in source_Sp:
        frequency = source_Sp["frequency_nominal"].sel(channel=result["channel"]).values
    elif "frequency_nominal" in result:
        frequency = result["frequency_nominal"].values
    else:
        raise ValueError("A nominal frequency is required for each target.")

    result = result.assign_coords(
        frequency_bin=[0],
        frequency=(("single_target", "frequency_bin"), frequency[:, None]),
    )
    for name in ("uncompensated_TS", "compensated_TS", "beam_comp_db"):
        result[name] = result[name].expand_dims(frequency_bin=[0], axis=-1)
    result["frequency"].attrs = {"long_name": "Nominal channel frequency", "units": "Hz"}
    result["frequency_bin"].attrs = {"long_name": "Frequency bin index, base 0"}
    return result.set_coords([name for name in ("channel", "ping_time") if name in result])


def _compute_TS_from_Sp(
    source_Sp: xr.Dataset,
    point_locations: xr.Dataset,
) -> xr.Dataset:
    """Compute single-target TS from Sp using two-way beam compensation in dB."""

    if "Sp" not in source_Sp:
        raise ValueError("source_Sp must contain an 'Sp' variable.")
    if set(source_Sp["Sp"].dims) != {"channel", "ping_time", "range_sample"}:
        raise ValueError("Sp must have dimensions channel, ping_time and range_sample.")

    target_dim = "single_target"

    if target_dim not in point_locations.dims:
        raise ValueError("point_locations must use the 'single_target' dimension.")

    if "channel" not in point_locations:
        raise ValueError("point_locations must contain a 'channel' variable.")

    if "beam_comp_db" not in point_locations:
        raise ValueError("point_locations must contain a 'beam_comp_db' variable.")

    if point_locations.sizes[target_dim] == 0:
        result = point_locations.assign(
            uncompensated_TS=(
                target_dim,
                np.array([], dtype=np.float64),
            ),
            compensated_TS=(
                target_dim,
                np.array([], dtype=np.float64),
            ),
        )
        return _with_target_frequency(result, source_Sp)

    target_dsets = []
    target_positions = []

    for channel in np.unique(point_locations["channel"].values):
        targets_channel = point_locations.where(
            point_locations["channel"] == channel,
            drop=True,
        )

        source_channel = source_Sp.sel(channel=channel)

        if "ping_time" in targets_channel:
            ping_index = source_channel.get_index("ping_time").get_indexer(
                targets_channel["ping_time"].values
            )
            if np.any(ping_index < 0):
                raise ValueError("point_locations contains ping_time values absent from source_Sp.")
        else:
            ping_index = targets_channel["ping_index"].values.astype(int)
        range_sample = targets_channel["range_sample"].values.astype(int)

        uncompensated_ts_raw = source_channel["Sp"].isel(
            ping_time=xr.DataArray(
                ping_index,
                dims=target_dim,
            ),
            range_sample=xr.DataArray(
                range_sample,
                dims=target_dim,
            ),
        )

        if "tvg_range" in source_channel and "single_target_range" in targets_channel:
            indexers = {
                "ping_time": xr.DataArray(ping_index, dims=target_dim),
                "range_sample": xr.DataArray(range_sample, dims=target_dim),
            }
            peak_range = source_channel["tvg_range"].isel(indexers).values
            alpha = (
                source_channel["sound_absorption"]
                .broadcast_like(source_channel["Sp"])
                .isel(indexers)
                .values
            )
            target_range = targets_channel["single_target_range"].values
            target_range = np.where(target_range > 0, target_range, np.nan)
            # Remove the peak's calibration TVG and apply TVG at the target range.
            delta_tvg = 40 * np.log10(target_range / peak_range) + 2 * alpha * (
                target_range - peak_range
            )
            uncompensated_ts_raw = uncompensated_ts_raw + xr.DataArray(delta_tvg, dims=target_dim)

        uncompensated_ts = xr.DataArray(
            uncompensated_ts_raw.values,
            dims=(target_dim,),
            coords={
                target_dim: targets_channel[target_dim],
            },
            name="uncompensated_TS",
        )

        compensated_ts = xr.DataArray(
            (uncompensated_ts.values + targets_channel["beam_comp_db"].values),
            dims=(target_dim,),
            coords={
                target_dim: targets_channel[target_dim],
            },
            name="compensated_TS",
        )

        targets_channel = targets_channel.assign(
            uncompensated_TS=uncompensated_ts,
            compensated_TS=compensated_ts,
        )

        target_dsets.append(targets_channel)
        target_positions.extend(np.flatnonzero(point_locations["channel"].values == channel))

    # Restore the input target order after processing by channel.
    result = xr.concat(
        target_dsets,
        dim=target_dim,
    ).isel(single_target=np.argsort(target_positions))

    result["uncompensated_TS"].attrs = {
        "long_name": ("Calculated target strength (re 1 m2) uncompensated for off-axis angle"),
        "units": "dB",
    }

    result["compensated_TS"].attrs = {
        "long_name": ("Calculated target strength (re 1 m2) after compensation for off-axis angle"),
        "units": "dB",
    }

    return _with_target_frequency(result, source_Sp)
