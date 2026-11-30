from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

from echopype.calibrate import api, compute_TS
from echopype.echodata import EchoData


@pytest.mark.unit
def test_compute_TS_from_Sp_returns_expected_values():
    ds_sp = xr.Dataset(
        data_vars={
            "frequency_nominal": ("channel", [38_000.0]),
            "Sp": (
                ("channel", "ping_time", "range_sample"),
                np.array(
                    [
                        [
                            [-90.0, -80.0, -70.0],
                            [-60.0, -50.0, -40.0],
                        ]
                    ]
                ),
            ),
        },
        coords={
            "channel": ["chan1"],
            "ping_time": [0, 1],
            "range_sample": [0, 1, 2],
        },
    )

    point_locations = xr.Dataset(
        data_vars={
            "channel": (
                "single_target",
                np.array(["chan1", "chan1"], dtype=object),
            ),
            "ping_index": (
                "single_target",
                np.array([0, 1], dtype=np.int64),
            ),
            "range_sample": (
                "single_target",
                np.array([2, 1], dtype=np.int64),
            ),
            "beam_comp_db": (
                "single_target",
                np.array([1.5, 2.0], dtype=np.float64),
            ),
        },
        coords={
            "single_target": np.arange(2),
        },
    )

    out = compute_TS(
        ds_sp,
        point_locations=point_locations,
    )

    np.testing.assert_allclose(
        out["uncompensated_TS"].values,
        [[-70.0], [-50.0]],
    )

    np.testing.assert_allclose(
        out["compensated_TS"].values,
        [[-68.5], [-48.0]],
    )

    assert out["uncompensated_TS"].dims == ("single_target", "frequency_bin")
    assert out["compensated_TS"].dims == ("single_target", "frequency_bin")
    np.testing.assert_array_equal(out["frequency"], [[38_000.0], [38_000.0]])
    assert out["beam_comp_db"].dims == ("single_target", "frequency_bin")
    assert point_locations["beam_comp_db"].dims == ("single_target",)


@pytest.mark.unit
def test_compute_TS_from_Sp_multiple_channel_frequencies():
    ds_sp = xr.Dataset(
        {
            "Sp": (("channel", "ping_time", "range_sample"), [[[-70.0]], [[-50.0]]]),
            "frequency_nominal": ("channel", [38_000.0, 120_000.0]),
        },
        coords={"channel": ["a", "b"], "ping_time": [0], "range_sample": [0]},
    )
    points = xr.Dataset(
        {
            "channel": ("single_target", ["a", "b"]),
            "ping_time": ("single_target", [0, 0]),
            "range_sample": ("single_target", [0, 0]),
            "beam_comp_db": ("single_target", [1.0, 2.0]),
        },
        coords={"single_target": [10, 20]},
    )
    out = compute_TS(ds_sp, point_locations=points)
    assert out.sizes["frequency_bin"] == 1
    np.testing.assert_array_equal(out.frequency, [[38_000.0], [120_000.0]])
    np.testing.assert_array_equal(out.single_target, [10, 20])
    np.testing.assert_allclose(out["compensated_TS"], [[-69.0], [-48.0]])
    np.testing.assert_array_equal(out.channel, points.channel)
    assert {"channel", "ping_time"} <= set(out.coords)


@pytest.mark.unit
def test_compute_TS_from_Sp_requires_point_locations():
    ds_sp = xr.Dataset(
        {
            "Sp": (
                ("channel", "ping_time", "range_sample"),
                np.zeros((1, 2, 3)),
            )
        },
        coords={
            "channel": ["chan1"],
            "ping_time": [0, 1],
            "range_sample": [0, 1, 2],
        },
    )

    with pytest.raises(
        ValueError,
        match="point_locations must be provided",
    ):
        compute_TS(ds_sp)


@pytest.mark.unit
def test_compute_TS_from_Sp_empty_targets():
    ds_sp = xr.Dataset(
        {
            "Sp": (
                ("channel", "ping_time", "range_sample"),
                np.zeros((1, 2, 3)),
            )
        },
        coords={
            "channel": ["chan1"],
            "ping_time": [0, 1],
            "range_sample": [0, 1, 2],
        },
    )

    point_locations = xr.Dataset(
        data_vars={
            "channel": (
                "single_target",
                np.array([], dtype=object),
            ),
            "ping_index": (
                "single_target",
                np.array([], dtype=np.int64),
            ),
            "range_sample": (
                "single_target",
                np.array([], dtype=np.int64),
            ),
            "beam_comp_db": (
                "single_target",
                np.array([], dtype=np.float64),
            ),
        },
        coords={
            "single_target": np.array([], dtype=np.int64),
        },
    )

    out = compute_TS(
        ds_sp,
        point_locations=point_locations,
    )

    assert out.sizes["single_target"] == 0
    assert out.sizes["frequency_bin"] == 1
    assert out["frequency"].shape == (0, 1)
    assert out["uncompensated_TS"].shape == (0, 1)
    assert out["compensated_TS"].shape == (0, 1)


@pytest.mark.unit
@pytest.mark.parametrize("use_keyword", [False, True])
def test_compute_TS_from_Sp_legacy_echodata(monkeypatch, use_keyword):
    ed = Mock(spec=EchoData)
    compute_sp = Mock()
    monkeypatch.setattr(api, "compute_Sp", compute_sp)
    options = {"waveform_mode": "CW", "encode_mode": "power"}

    with pytest.raises(TypeError, match=r"compute_TS\(EchoData\) is deprecated"):
        if use_keyword:
            compute_TS(echodata=ed, **options)
        else:
            compute_TS(ed, **options)
    compute_sp.assert_not_called()


@pytest.mark.unit
def test_compute_TS_from_Sp_rejects_calibration_options():
    with pytest.raises(TypeError, match="Calibration options must be passed to compute_Sp"):
        compute_TS(xr.Dataset(), point_locations=xr.Dataset(), waveform_mode="CW")
