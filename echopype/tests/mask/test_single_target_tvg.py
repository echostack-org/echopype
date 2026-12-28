"""Regression tests for CW single-target TVG and range corrections."""

import numpy as np
import pytest
import xarray as xr

from echopype.calibrate import compute_TS
from echopype.mask import detect_single_targets


@pytest.fixture
def cw_sp():
    dims = ("channel", "ping_time", "range_sample")
    echo_range = 1.0 + 0.1 * np.arange(12)
    tvg_range = echo_range - 0.25
    power = np.array([-100, -99, -98, -97, -85, -80, -80.02, -83, -85, -97, -98, -99])
    alpha = 0.01
    sp = power + 40 * np.log10(tvg_range) + 2 * alpha * tvg_range
    return xr.Dataset(
        {
            "Sp": (dims, sp[None, None, :]),
            "echo_range": (dims, echo_range[None, None, :]),
            "tvg_range": (dims, tvg_range[None, None, :]),
            "target_range_offset": 0.25,
            "sound_absorption": alpha,
            "sample_interval": 0.0001,
            "tau_effective": 0.0004,
            "frequency_nominal": ("channel", [38000.0]),
            "beam_type": ("channel", [1]),
            "angle_alongship": (dims, np.zeros((1, 1, 12))),
            "angle_athwartship": (dims, np.zeros((1, 1, 12))),
            "beam_comp_db": (dims, np.full((1, 1, 12), 2.0)),
        },
        coords={
            "channel": ["38 kHz"],
            "ping_time": [np.datetime64("2023-06-26T23:59:50", "ns")],
            "range_sample": np.arange(12),
        },
    )


@pytest.fixture
def cw_targets(cw_sp):
    params = {
        "pulse_length_determination_level_db": 6.0,
        "min_normalized_pulse_length": 0.7,
        "max_normalized_pulse_length": 1.5,
        "beam_comp_model": "provided",
        "max_beam_comp_db": 4.0,
        "max_athwartship_angle_sd_deg": 0.6,
        "max_alongship_angle_sd_deg": 0.6,
    }
    return detect_single_targets(cw_sp, method="from_Sp", params=params)


@pytest.mark.unit
def test_tvg_removal(cw_targets):
    # The near-equal next sample becomes the peak if geometric range is used.
    assert cw_targets.sizes["single_target"] == 1
    np.testing.assert_array_equal(cw_targets["range_sample"], [5])
    np.testing.assert_allclose(cw_targets["plike_peak"], [-80.0], atol=1e-10, rtol=0)


@pytest.mark.unit
def test_cw_target_range(cw_targets):
    np.testing.assert_array_equal(cw_targets["iinf"], [4])
    np.testing.assert_array_equal(cw_targets["isup"], [8])
    np.testing.assert_array_equal(cw_targets["range_sample"], [5])
    # Midpoint of 1.4 and 1.8 m, minus 0.25 m; neither the first nor the peak sample.
    np.testing.assert_allclose(cw_targets["single_target_range"], [1.35], atol=1e-10, rtol=0)


@pytest.mark.unit
def test_ts_target_range_correction(cw_sp):
    locations = xr.Dataset(
        {
            "channel": ("single_target", ["38 kHz"]),
            "ping_index": ("single_target", [0]),
            "range_sample": ("single_target", [5]),
            "single_target_range": ("single_target", [1.35]),
            "beam_comp_db": ("single_target", [2.0]),
        },
        coords={"single_target": [0]},
    )
    ts = compute_TS(cw_sp, point_locations=locations)
    expected = -80.0 + 40 * np.log10(1.35) + 2 * 0.01 * 1.35
    np.testing.assert_allclose(ts["uncompensated_TS"], [[expected]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(ts["compensated_TS"], [[expected + 2.0]], atol=1e-10, rtol=0)
