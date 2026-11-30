"""Validate EK80 CW single-target detection and TS against Echoview Method 2."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.optimize import linear_sum_assignment

import echopype as ep


def _read_export(path, prefix):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    time = pd.to_datetime(
        frame[f"{prefix}_date"].astype(str) + " " + frame[f"{prefix}_time"].astype(str),
        utc=True,
    )
    time += pd.to_timedelta(pd.to_numeric(frame[f"{prefix}_milliseconds"]), unit="ms")
    frame["ev_time"] = time.dt.tz_convert(None).astype("datetime64[ns]")
    return frame.sort_values("ev_time")


def _match_targets(actual, reference, sample_step, tolerance_samples):
    pairs = []
    ev_groups = dict(tuple(reference.groupby("ping_index")))
    for ping, a in actual.groupby("ping_index"):
        if ping not in ev_groups:
            continue
        b = ev_groups[ping]
        distance = np.abs(a.target_range.to_numpy()[:, None] - b.Target_range.to_numpy())
        tolerance = tolerance_samples * sample_step[ping]
        valid = distance <= tolerance
        n, m = distance.shape
        penalty = (min(n, m) + 1) * (tolerance + 1)
        cost = np.concatenate(
            [np.where(valid, distance, 2 * penalty), np.full((n, n), penalty)], axis=1
        )
        ii, jj = linear_sum_assignment(cost)
        pairs.extend((a.index[i], b.index[j]) for i, j in zip(ii, jj) if j < m and valid[i, j])
    assert pairs, "No targets matched the Echoview reference"
    ep_idx, ev_idx = np.asarray(pairs).T
    return (
        actual.loc[ep_idx].reset_index(drop=True),
        reference.loc[ev_idx].reset_index(drop=True),
    )


@pytest.mark.integration
def test_ek80_cw_single_targets_echoview(test_path):
    root = test_path["ROOT"] / "ek80_cw_single_targets"
    settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    channel = settings["channel"]
    tolerance = pd.Timedelta(settings["ping_tolerance"])
    ed = ep.open_raw(root / "D20230626-T235835.raw", sonar_model="EK80")
    sp = ep.calibrate.compute_Sp(ed, waveform_mode="CW", encode_mode="complex")
    sp = ep.consolidate.add_splitbeam_angle(
        sp.sel(channel=[channel]), ed, waveform_mode="CW", encode_mode="complex", to_disk=False
    )
    assert {"tvg_range", "target_range_offset"}.issubset(sp)
    pings = pd.DataFrame(
        {
            "ping_time": pd.to_datetime(sp.ping_time.values).astype("datetime64[ns]"),
            "ping_index": np.arange(sp.sizes["ping_time"]),
        }
    )
    bottom = _read_export(root / "bottom_line.depth.csv", "Depth")
    bottom["bottom_range"] = (
        pd.to_numeric(bottom["Depth_meters"], errors="coerce") - settings["bottom_depth_offset_m"]
    )
    bottom["bottom_range"] = bottom.bottom_range.where(bottom.bottom_range.between(0, 1e6))
    bottom_on_ping = pd.merge_asof(
        pings,
        bottom[["ev_time", "bottom_range"]],
        left_on="ping_time",
        right_on="ev_time",
        direction="nearest",
        tolerance=tolerance,
    )
    assert bottom_on_ping.bottom_range.notna().all()
    sp["bottom"] = xr.DataArray(
        bottom_on_ping.bottom_range.to_numpy(), dims="ping_time", coords={"ping_time": sp.ping_time}
    )
    reference = _read_export(root / "single_targets_method2.target.csv", "Ping")
    reference = pd.merge_asof(
        reference,
        pings,
        left_on="ev_time",
        right_on="ping_time",
        direction="nearest",
        tolerance=tolerance,
    )
    reference["Target_range"] = pd.to_numeric(reference["Target_range"])
    assert len(reference) == settings["reference_target_count"]
    assert len(pings) == settings["ping_count"]
    assert np.isfinite(reference["Target_range"]).all()
    assert reference.ping_index.notna().all()
    reference["ping_index"] = reference.ping_index.astype(int)

    targets = ep.mask.detect_single_targets(sp, method="from_Sp", params=settings["params"])
    ts = ep.calibrate.compute_TS(sp, point_locations=targets).isel(frequency_bin=0)
    keep = ts.compensated_TS.values >= settings["ts_threshold_db"]
    ts = ts.isel(single_target=np.flatnonzero(keep))
    actual = pd.DataFrame(
        {
            "ping_index": ts.ping_index.values.astype(int),
            "target_range": ts.single_target_range.values,
            "TS_comp": ts.compensated_TS.values,
            "TS_uncomp": ts.uncompensated_TS.values,
            "angle_alongship": ts.single_target_alongship_angle.values,
            "angle_athwartship": ts.single_target_athwartship_angle.values,
            "norm_pulse_len": ts.norm_pulse_len.values,
            "pulse_len_samples": ts.pulse_len_samples.values,
        }
    )
    step = (
        sp.sel(channel=channel).echo_range.diff("range_sample").median("range_sample", skipna=True)
    )
    matched, expected = _match_targets(
        actual,
        reference,
        step.broadcast_like(sp.ping_time).values,
        settings["range_tolerance_samples"],
    )
    assert len(matched) / len(actual) >= 0.98  # Precision
    assert len(matched) / len(reference) >= 0.99  # Recall

    # RMSE limits are slightly above the measured baseline, not exact float equality.
    for ep_name, ev_name, limit in [
        ("target_range", "Target_range", 0.005),
        ("TS_comp", "TS_comp", 0.01),
        ("TS_uncomp", "TS_uncomp", 0.01),
        ("angle_alongship", "Angle_minor_axis", 0.002),
        ("angle_athwartship", "Angle_major_axis", 0.002),
        ("norm_pulse_len", "PulseLength_Normalized_PLDL", 0.002),
    ]:
        delta = matched[ep_name].to_numpy() - pd.to_numeric(expected[ev_name]).to_numpy()
        assert np.isfinite(delta).all(), ep_name
        assert np.sqrt(np.mean(delta**2)) < limit, ep_name
    np.testing.assert_array_equal(matched.pulse_len_samples, expected.Samples_above_PLDL)
