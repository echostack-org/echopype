"""Regression tests for complex-sample calibration."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from echopype.calibrate import _processing

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("waveform_mode", ["CW", "FM"])
@pytest.mark.parametrize("cal_type", ["Sv", "Sp"])
def test_complex_calibration_matches_reference_equations(monkeypatch, waveform_mode, cal_type):
    # A one-sample unit replica makes FM pulse compression an identity operation.
    # Use real power, range, pulse and calibration functions; stub only replica
    # generation and output metadata, which are not under test here.
    channel = ["test"]
    ping_time = [np.datetime64("2020-01-01", "ns")]
    ranges = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0])
    samples = np.array([2.0, 2.0, 2.0, 2.0, 0.0, np.nan, 2.0])
    beam = xr.Dataset(
        {
            "backscatter_r": (
                ("channel", "ping_time", "range_sample", "beam"),
                np.broadcast_to(samples[None, None, :, None], (1, 1, 7, 4)).copy(),
            ),
            "backscatter_i": (
                ("channel", "ping_time", "range_sample", "beam"),
                np.zeros((1, 1, 7, 4)),
            ),
            "transmit_power": (("channel", "ping_time"), [[1000.0]]),
            "transmit_duration_nominal": (("channel", "ping_time"), [[0.001]]),
            "sample_interval": (("channel", "ping_time"), [[1e-4]]),
            "frequency_nominal": ("channel", [120000.0]),
            "beam_type": ("channel", [1]),
        },
        coords={"channel": channel, "ping_time": ping_time, "range_sample": np.arange(7)},
    )
    vend = xr.Dataset({"transceiver_type": ("channel", ["WBT"])}, coords={"channel": channel})
    echo_range = xr.DataArray(
        ranges[None, None, :],
        dims=("channel", "ping_time", "range_sample"),
        coords={"channel": channel, "ping_time": ping_time, "range_sample": np.arange(7)},
        name="echo_range",
    )
    state = SimpleNamespace(
        echodata=SimpleNamespace(sonar_model="EK80"),
        beam=beam,
        vend=vend,
        waveform_mode=waveform_mode,
        drop_last_hanning_zero=False,
        range_meter=echo_range,
        freq_center=120000.0,
        env_params={"sound_speed": 1500.0, "sound_absorption": 0.04},
        cal_params={
            "receiver_sampling_frequency": 10000.0,
            "impedance_transceiver": 5400.0,
            "impedance_transducer": 75.0,
            "gain_correction": 20.0,
            "sa_correction": -0.3,
            "equivalent_beam_angle": -20.0,
            "angle_offset_alongship": xr.DataArray(0.0),
            "angle_offset_athwartship": xr.DataArray(0.0),
            "beamwidth_alongship": 7.0,
            "beamwidth_athwartship": 7.0,
        },
    )
    monkeypatch.setattr(_processing, "get_filter_coeff", lambda vend: {})
    monkeypatch.setattr(
        _processing,
        "get_transmit_signal",
        lambda *args, **kwargs: ({"test": np.array([1.0])}, {"test": np.array([0.0, 1e-4])}),
    )
    monkeypatch.setattr(_processing, "_add_params_to_output", lambda state, out: out)

    out = _processing._cal_complex_samples(state, cal_type)

    # Independent reference from main's CalibrateEK80._cal_complex_samples.
    # WBT TVG range = geometric range - c * transmitted pulse duration / 4.
    tvg_range = ranges - 1500.0 * 0.001 / 4
    tvg_range[tvg_range <= 0] = np.nan
    power = 4 * samples**2 / 8 * ((5400 + 75) / 5400) ** 2 / 75
    power[power <= 0] = np.nan
    spreading = 20 * np.log10(tvg_range)
    absorption = 2 * 0.04 * tvg_range
    wavelength = 1500.0 / 120000.0
    if cal_type == "Sp":
        expected = (
            10 * np.log10(power)
            + 2 * spreading
            + absorption
            - 10 * np.log10(wavelength**2 * 1000.0 / (16 * np.pi**2))
            - 2 * 20.0
        )
    else:
        expected = (
            10 * np.log10(power)
            + spreading
            + absorption
            - 10 * np.log10(wavelength**2 * 1000.0 * 1500.0 / (32 * np.pi**2))
            - 2 * 20.0
            - 10 * np.log10(1e-4)
            - (-20.0)
        )
        if waveform_mode == "CW":
            expected -= 2 * (-0.3)
    np.testing.assert_allclose(out[cal_type].values.squeeze(), expected, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(out.echo_range.values.squeeze(), ranges)
