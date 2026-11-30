"""Single-target detection from point scattering strength (Sp).

Based on Echoview single-target detection, split-beam Method 2,
adapted for Sp and pulse-compressed FM data.

References
----------
https://support.echoview.com/WebHelp/Reference/Algorithms/Operators/Single_Target_Detection/Single_target_detection_split_beam_method_2.htm
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from ...instruments.simrad.angles import SUPPORTED_BEAM_TYPES
from ...instruments.simrad.beam import _simrad_lobe_db

REQUIRED_PARAMS = {
    "pulse_length_determination_level_db",
    "min_normalized_pulse_length",
    "max_normalized_pulse_length",
}

ANGLE_PARAMS = {
    "beam_comp_model",
    "max_beam_comp_db",
    "max_athwartship_angle_sd_deg",
    "max_alongship_angle_sd_deg",
}

OPTIONAL_PARAMS = {
    "transducer_impulse_response_samples",
    "bottom_offset_m",
    "exclude_above_m",
    "exclude_below_m",
    "allow_nans_inside_envelope",
}


def _validate_params(params: dict, angles: bool) -> None:
    if params is None:
        raise ValueError("No parameters given.")

    unknown = set(params.keys()) - (REQUIRED_PARAMS | ANGLE_PARAMS | OPTIONAL_PARAMS)
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")

    missing = (REQUIRED_PARAMS | (ANGLE_PARAMS if angles else set())) - set(params)
    if missing:
        raise ValueError(f"Missing required parameters: {sorted(missing)}")

    if params["min_normalized_pulse_length"] > params["max_normalized_pulse_length"]:
        raise ValueError("min_normalized_pulse_length must be <= max_normalized_pulse_length")

    if angles and params["beam_comp_model"] not in ("simrad", "provided"):
        raise ValueError("beam_comp_model must be 'simrad' or 'provided'.")


def _validate_from_Sp_dataset(ds_sp: xr.Dataset, angles: bool) -> xr.Dataset:
    must = [
        "Sp",
        "echo_range",
        "sound_absorption",
        "sample_interval",
        "tau_effective",
        "frequency_nominal",
    ]
    angle_vars = ["angle_alongship", "angle_athwartship"] if angles else []
    must += angle_vars
    for v in must:
        if v not in ds_sp:
            raise ValueError(f"ds_sp missing required variable: {v}")

    dims = {"ping_time", "range_sample"}
    for v in ("Sp", "echo_range", *angle_vars):
        if set(ds_sp[v].dims) != dims:
            raise ValueError(f"ds_sp['{v}'] must have dimensions ping_time and range_sample.")

    alpha_dims = set(ds_sp["sound_absorption"].dims)
    if alpha_dims not in (set(), {"ping_time"}, dims):
        raise ValueError(
            "sound_absorption must be a scalar, a 1D vector with dimension ping_time, "
            "or a 2D array with the same dimensions as Sp."
        )

    return ds_sp.transpose("ping_time", "range_sample", ...)


def _plike_from_sp(
    sp_db: xr.DataArray,
    r_m: xr.DataArray,
    alpha_db_m: xr.DataArray,
) -> xr.DataArray:
    r = xr.where(r_m > 0, r_m, np.nan)
    return sp_db - 40.0 * xr.apply_ufunc(np.log10, r) - 2.0 * alpha_db_m * r_m


def _local_max_first_plateau(plike_mat: xr.DataArray) -> xr.DataArray:
    prev = plike_mat.shift(range_sample=1)
    nxt = plike_mat.shift(range_sample=-1)

    peak = (plike_mat > prev) & (plike_mat >= nxt)
    peak = peak & xr.apply_ufunc(np.isfinite, prev)
    peak = peak & xr.apply_ufunc(np.isfinite, nxt)
    peak = peak & xr.apply_ufunc(np.isfinite, plike_mat)

    return peak


def _effective_pulse_length_samples(ds_sp: xr.Dataset) -> np.ndarray:
    """Return the effective pulse duration in samples for each ping (tau / dt)."""
    tau = ds_sp["tau_effective"]
    dt = ds_sp["sample_interval"]

    if tau.ndim == 0:
        tau_vec = np.full(ds_sp.sizes["ping_time"], float(tau.data), dtype=float)
    elif tau.ndim == 1 and tau.dims == ("ping_time",):
        tau_vec = tau.data.astype(float)
    else:
        tau_vec = tau.isel(range_sample=0).data.astype(float)

    if dt.ndim == 0:
        dt_vec = np.full(ds_sp.sizes["ping_time"], float(dt.data), dtype=float)
    elif dt.ndim == 1 and dt.dims == ("ping_time",):
        dt_vec = dt.data.astype(float)
    else:
        dt_vec = dt.isel(range_sample=0).data.astype(float)

    return tau_vec / dt_vec


def _envelope_bounds_1d(
    plike_row: np.ndarray,
    p: int,
    thr: float,
    allow_nans: bool,
) -> tuple[int | None, int | None]:
    m = p
    while m > 0:
        v = plike_row[m - 1]
        if not np.isfinite(v):
            return (None, None) if not allow_nans else (m, p)
        if v >= thr:
            m -= 1
        else:
            break

    last = p
    while last < plike_row.size - 1:
        v = plike_row[last + 1]
        if not np.isfinite(v):
            return (None, None) if not allow_nans else (m, last)
        if v >= thr:
            last += 1
        else:
            break

    return m, last


def _beam_comp_db(ds_sp: xr.Dataset, params: dict) -> xr.DataArray:
    model = params["beam_comp_model"]

    if model == "provided":
        return ds_sp["beam_comp_db"].broadcast_like(ds_sp["Sp"])

    # Angles from add_splitbeam_angle() are already offset-corrected.
    # Use the two-way correction because Sp contains transmit and receive losses.
    beam_comp_db = _simrad_lobe_db(
        ds_sp["angle_alongship"],
        ds_sp["angle_athwartship"],
        ds_sp["beamwidth_alongship"],
        ds_sp["beamwidth_athwartship"],
        coefficient=6.0206,
    )
    return beam_comp_db.broadcast_like(ds_sp["Sp"])


def _detect_candidates(
    ds_sp: xr.Dataset,
    params: dict,
    beam_comp_db: xr.DataArray | None,
) -> xr.Dataset:
    # Echoview Method 2 detects peaks on power-like data obtained by
    # removing TVG/range and absorption from the TS operand.
    #
    # In echopype, Sp is already the uncompensated TS-like quantity,
    # so reconstruct the power-like signal directly from Sp.
    #
    # Beam compensation is NOT part of the detection signal; it is only
    # used as a peak-selection criterion and later for the final TS.
    plike_mat = _plike_from_sp(
        ds_sp["Sp"],
        ds_sp.get("tvg_range", ds_sp["echo_range"]),
        ds_sp["sound_absorption"].broadcast_like(ds_sp["Sp"]),
    )

    cand_mask = _local_max_first_plateau(plike_mat)
    angles = beam_comp_db is not None
    if angles:
        cand_mask = cand_mask & (beam_comp_db <= float(params["max_beam_comp_db"]))

    if params.get("transducer_impulse_response_samples") is not None:
        excluded_samples = int(params["transducer_impulse_response_samples"])
        idx = xr.DataArray(
            np.arange(plike_mat.sizes["range_sample"]),
            dims=("range_sample",),
            coords={"range_sample": plike_mat["range_sample"]},
        )
        cand_mask = cand_mask & (idx >= excluded_samples)

    if params.get("exclude_above_m") is not None:
        cand_mask = cand_mask & (ds_sp["echo_range"] >= float(params["exclude_above_m"]))

    if params.get("exclude_below_m") is not None:
        cand_mask = cand_mask & (ds_sp["echo_range"] <= float(params["exclude_below_m"]))

    if "bottom" in ds_sp and params.get("bottom_offset_m") is not None:
        off = float(params["bottom_offset_m"])
        bottom2d = ds_sp["bottom"].broadcast_like(ds_sp["Sp"])
        cand_mask = cand_mask & (ds_sp["echo_range"] <= (bottom2d - off))

    # The scheduler has already materialized this block; no eager loading here.
    plike_np = plike_mat.data
    cand_np = cand_mask.data
    if angles:
        al_np = ds_sp["angle_alongship"].data
        ath_np = ds_sp["angle_athwartship"].data
        beam_comp_np = beam_comp_db.data
    range_np = ds_sp["echo_range"].data
    range_offset = (
        ds_sp["target_range_offset"].broadcast_like(ds_sp["ping_time"]).data
        if "target_range_offset" in ds_sp
        else None
    )

    effective_pulse_samples = _effective_pulse_length_samples(ds_sp)

    pulse_length_determination_level_db = float(params["pulse_length_determination_level_db"])
    min_normalized_pulse_length = float(params["min_normalized_pulse_length"])
    max_normalized_pulse_length = float(params["max_normalized_pulse_length"])
    if angles:
        max_athwartship_angle_sd_deg = float(params["max_athwartship_angle_sd_deg"])
        max_alongship_angle_sd_deg = float(params["max_alongship_angle_sd_deg"])
    allow_nans = bool(params.get("allow_nans_inside_envelope", False))

    targets = []

    # Arrays have shape (ping_time, range_sample). Examine candidate peaks in
    # increasing range order within each ping, then keep only non-overlapping echoes.
    for it in range(plike_np.shape[0]):
        peaks = np.flatnonzero(cand_np[it])
        if peaks.size == 0:
            continue

        pulse_samples = effective_pulse_samples[it]
        if not np.isfinite(pulse_samples) or pulse_samples <= 0:
            continue

        plike_row = plike_np[it]
        if angles:
            ali = al_np[it]
            athi = ath_np[it]
        accepted = []

        for p in peaks:
            plike_peak = plike_row[p]
            iinf, isup = _envelope_bounds_1d(
                plike_row,
                int(p),
                plike_peak - pulse_length_determination_level_db,
                allow_nans=allow_nans,
            )
            if iinf is None:
                continue

            pulse_len_samples = isup - iinf + 1
            norm_pulse_len = (isup - iinf) / pulse_samples
            if (
                norm_pulse_len < min_normalized_pulse_length
                or norm_pulse_len > max_normalized_pulse_length
            ):
                continue

            angle_minor_sd_deg = angle_major_sd_deg = np.nan
            if angles:
                # Missing peak angles cannot support split-beam target detection.
                if not (np.isfinite(ali[p]) and np.isfinite(athi[p])):
                    continue
                angle_minor_sd_deg = float(np.nanstd(athi[iinf : isup + 1]))
                angle_major_sd_deg = float(np.nanstd(ali[iinf : isup + 1]))
                if angle_minor_sd_deg > max_athwartship_angle_sd_deg:
                    continue
                if angle_major_sd_deg > max_alongship_angle_sd_deg:
                    continue

            target_range = range_np[it, p]
            if range_offset is not None:
                target_range = (range_np[it, iinf] + range_np[it, isup]) / 2 - range_offset[it]

            candidate = dict(
                ping_index=it,
                range_sample=p,
                iinf=iinf,
                isup=isup,
                pulse_len_samples=pulse_len_samples,
                norm_pulse_len=norm_pulse_len,
                plike_peak=plike_peak,
                single_target_range=target_range,
                beam_comp_db=beam_comp_np[it, p] if angles else np.nan,
                single_target_athwartship_angle_sd=angle_minor_sd_deg,
                single_target_alongship_angle_sd=angle_major_sd_deg,
            )

            # Screen in peak order, retaining the stronger reconstructed peak
            # when two pulse envelopes overlap (the later peak wins ties).
            if not accepted or iinf > accepted[-1]["isup"]:
                accepted.append(candidate)
            elif plike_peak >= accepted[-1]["plike_peak"]:
                accepted[-1] = candidate

        targets.extend(accepted)

    return _pack_targets(targets, ds_sp, angles)


def _pack_targets(targets: list[dict], ds_sp: xr.Dataset, angles: bool) -> xr.Dataset:
    """Build the target dataset once, after overlap rejection."""
    n_targets = len(targets)
    fields = {
        "ping_index": np.int64,
        "range_sample": np.int64,
        "iinf": np.int64,
        "isup": np.int64,
        "pulse_len_samples": np.int64,
        "norm_pulse_len": np.float64,
        "plike_peak": np.float64,
        "single_target_range": np.float64,
        "beam_comp_db": np.float64,
        "single_target_athwartship_angle_sd": np.float64,
        "single_target_alongship_angle_sd": np.float64,
    }
    data = {
        name: np.array([target[name] for target in targets], dtype=dtype)
        for name, dtype in fields.items()
    }
    it = data["ping_index"]
    p = data["range_sample"]
    frequency_nominal = np.empty(n_targets, dtype=np.float64)
    if n_targets:
        fn = ds_sp["frequency_nominal"]
        frequency_nominal.fill(float(fn.data if fn.ndim == 0 else fn.data[0]))

    data.update(
        channel=np.full(n_targets, ds_sp["channel"].item(), dtype=object),
        ping_time=ds_sp["ping_time"].data[it],
        frequency_nominal=frequency_nominal,
        single_target_alongship_angle=(
            ds_sp["angle_alongship"].data[it, p].astype(float)
            if angles
            else np.full(n_targets, np.nan)
        ),
        single_target_athwartship_angle=(
            ds_sp["angle_athwartship"].data[it, p].astype(float)
            if angles
            else np.full(n_targets, np.nan)
        ),
    )
    return xr.Dataset(
        data_vars={name: ("single_target", values) for name, values in data.items()},
        coords={"single_target": np.arange(n_targets, dtype=np.int64)},
        attrs=dict(method="from_Sp"),
    )


def _detect_ping_block(block: xr.Dataset, params: dict, start: int, angles: bool) -> xr.Dataset:
    """Detect targets in a materialized ping block and restore global ping indices."""
    out = _detect_candidates(block, params, _beam_comp_db(block, params) if angles else None)
    out["ping_index"] = out["ping_index"] + start
    return out


def detect_from_Sp(ds_sp: xr.Dataset, params: dict, angles: bool = True) -> xr.Dataset:
    """Detect single-target candidates from Sp, based on Echoview Method 2.

    Detection returns locations and beam compensation, not calibrated TS.
    Apply the compensated TS threshold separately after computing TS.

    Parameters
    ----------
    ds_sp : xr.Dataset
        One channel of calibrated Sp with echo_range, sound_absorption,
        sample_interval, tau_effective and frequency_nominal. With angles enabled,
        supported split-beam geometry and offset-corrected angles in degrees are
        required. For FM, Sp and angles must be pulse-compressed and
        tau_effective must describe the compressed pulse response.
    params : dict
        Required parameters:

        - pulse_length_determination_level_db: drop from the echo peak in dB
          used to find the pulse envelope.
        - min_normalized_pulse_length, max_normalized_pulse_length: limits on
          envelope length divided by the effective pulse length.

        With angles enabled, the following parameters are also required:

        - beam_comp_model: "simrad" (requires beamwidth_alongship and
          beamwidth_athwartship) or "provided" (requires beam_comp_db).
        - max_beam_comp_db: maximum two-way beam compensation in dB.
        - max_athwartship_angle_sd_deg, max_alongship_angle_sd_deg: maximum
          angular standard deviation across the pulse envelope, in degrees.

        Optional parameters:

        - transducer_impulse_response_samples: exclude peaks within the first
          specified number of range samples (counted from zero).
        - exclude_above_m, exclude_below_m: minimum and maximum echo range in m.
        - bottom_offset_m: exclude peaks closer than this distance above bottom
          when the dataset contains bottom.
        - allow_nans_inside_envelope: allow missing samples to terminate the
          envelope instead of rejecting the candidate (default False).

    angles : bool
        Enable angular filtering and beam compensation (default True).
        Otherwise angular outputs and beam compensation are NaN.

    Returns
    -------
    xr.Dataset
        One row per detected target on the single_target dimension, including
        channel, ping time and index, range, pulse bounds, angle statistics
        and two-way beam compensation in dB. An empty result has the same schema.
    """
    if angles:
        if "beam_type" not in ds_sp:
            raise ValueError("beam_type variable is missing from dataset.")
        beam_type = ds_sp["beam_type"].compute().item()
        if beam_type not in SUPPORTED_BEAM_TYPES:
            raise ValueError(f"Unsupported split-beam type: {beam_type}")
    _validate_params(params, angles)
    ds_sp = _validate_from_Sp_dataset(ds_sp, angles)

    if angles and params["beam_comp_model"] == "simrad":
        for v in ["beamwidth_alongship", "beamwidth_athwartship"]:
            if v not in ds_sp:
                raise ValueError(f"ds_sp missing required variable for beam compensation: {v}")

    # Process complete range profiles using the Sp ping chunks, when present.
    fields = [
        "Sp",
        "echo_range",
        "sound_absorption",
        "sample_interval",
        "tau_effective",
        "frequency_nominal",
        "channel",
    ]
    if angles:
        fields += ["angle_alongship", "angle_athwartship"]
    if angles and params["beam_comp_model"] == "simrad":
        fields += ["beamwidth_alongship", "beamwidth_athwartship"]
    if angles and params["beam_comp_model"] == "provided":
        if "beam_comp_db" not in ds_sp:
            raise ValueError("beam_comp_db must exist if beam_comp_model='provided'")
        fields.append("beam_comp_db")
    if "bottom" in ds_sp and params.get("bottom_offset_m") is not None:
        fields.append("bottom")

    fields += [v for v in ("tvg_range", "target_range_offset") if v in ds_sp]
    source = ds_sp[fields]
    if source["Sp"].chunks is None:
        return _detect_ping_block(source.compute(), params, 0, angles)

    # Each task receives one complete ping block. Compute all detection tasks
    # together so Dask can schedule them concurrently, rather than materializing
    # the whole echogram or computing one block at a time.
    from dask import compute, delayed

    tasks = []
    start = 0
    for size in source["Sp"].chunksizes["ping_time"]:
        block = source.isel(ping_time=slice(start, start + size))
        tasks.append(delayed(_detect_ping_block)(block, params, start, angles))
        start += size

    out = xr.concat(compute(*tasks), dim="single_target")
    return out.assign_coords(single_target=np.arange(out.sizes["single_target"]))
