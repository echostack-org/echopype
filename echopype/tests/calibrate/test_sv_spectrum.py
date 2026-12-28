from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from scipy.signal import get_window

from echopype.calibrate.sv_spectrum import _cal_volume_spectrum, _volume_spectrum_grid
from echopype.utils.uwa import calc_absorption


@pytest.mark.parametrize("window", ["default", None, "boxcar", "hann", "hamming", ("tukey", 0.25)])
@pytest.mark.parametrize("use_range_step", [False, True])
def test_sv_spectrum_native_fft_grid(window, use_range_step):
    """Check physical frequencies and calibrated power against a direct DFT."""
    fs_dec = 125_000
    interval = 1 / fs_dec
    channel = "120 kHz"
    coords = {
        "channel": [channel],
        "ping_time": [np.datetime64("2021-12-15", "ns")],
        "range_sample": np.arange(8),
    }
    samples = np.arange(1.0, 9.0) + 1j
    pc = xr.DataArray(
        samples[None, None, :, None],
        dims=("channel", "ping_time", "range_sample", "beam"),
        coords={**coords, "beam": [1]},
    )
    ranges = 1.0 + np.arange(8) * 1500 * interval / 2
    env = dict(temperature=10.0, salinity=35.0, pressure=10.0, pH=8.0, sound_speed=1500.0)
    state = SimpleNamespace(
        beam=xr.Dataset(
            {
                "beam_type": 0,
                "frequency_nominal": 125_000.0,
                "sample_interval": interval,
                "transmit_duration_nominal": 1e-4,
                "transmit_frequency_start": 90_000.0,
                "transmit_frequency_stop": 170_000.0,
                "transmit_power": 100.0,
            },
            coords=coords,
        ),
        vend=xr.Dataset(
            {"gain": (("cal_channel_id", "cal_frequency"), [[25.0, 25.0]])},
            coords={"cal_channel_id": [channel], "cal_frequency": [90_000.0, 170_000.0]},
        ),
        range_meter=xr.DataArray(ranges[None, None, :], dims=tuple(coords), coords=coords),
        env_params=env,
        cal_params={
            "impedance_transducer": 75.0,
            "impedance_transceiver": 5400.0,
            "equivalent_beam_angle": -20.0,
        },
    )
    stride = {"range_step": 4 * 1500 * interval / 2} if use_range_step else {"step_samples": 4}
    window_kwargs = {} if window == "default" else {"window": window}
    ds = _cal_volume_spectrum(
        state,
        pc,
        {channel: np.ones(1)},
        window_duration=4 * interval,
        NFFT=8,
        **stride,
        **window_kwargs,
    )
    np.testing.assert_array_equal(ds.step_samples, [[4]])
    np.testing.assert_allclose(ds.range_step, [[4 * 1500 * interval / 2]])
    frequency = np.arange(93_750, 156_251, 15_625)
    np.testing.assert_array_equal(ds.frequency, frequency)
    np.testing.assert_array_equal(ds.echo_range.values, [[ranges[[2, 6]]]])
    assert ds.Sv_spectrum.dims == ("channel", "ping_time", "range_bin", "frequency")

    regional = _cal_volume_spectrum(
        state,
        pc,
        {channel: np.ones(1)},
        window_duration=4 * interval,
        NFFT=8,
        range_bounds=(ranges[5], ranges[7]),
        **stride,
        **window_kwargs,
    )
    xr.testing.assert_identical(regional, ds.isel(range_bin=[1]))

    # Direct FFT of the first range-compensated, RMS-normalized window.
    if window in ("default", "hann"):
        window = np.hanning(4)
    else:
        window = get_window("boxcar" if window is None else window, 4, fftbins=False)
    window /= np.sqrt(np.mean(window**2))
    dft = np.fft.fft(samples[:4] * ranges[:4] * window, n=8)[[6, 7, 0, 1, 2]]
    power = np.abs(dft) ** 2 / 8 * ((5400 + 75) / 5400) ** 2 / 75
    alpha = calc_absorption(frequency=frequency, formula_source="FG", **env)
    psi = 10 ** (-20 / 10) * (130_000 / frequency) ** 2
    wavelength = 1500 / frequency
    expected = (
        10 * np.log10(power)
        + 2 * alpha * ranges[2]
        - 10 * np.log10(100 * wavelength**2 * 1500 * (4 * interval) * psi * 10**5 / (32 * np.pi**2))
    )
    np.testing.assert_allclose(ds.Sv_spectrum.isel(channel=0, ping_time=0, range_bin=0), expected)


@pytest.mark.parametrize("range_step", [0, -1, np.nan, np.inf])
def test_sv_spectrum_invalid_range_step(range_step):
    with pytest.raises(ValueError, match="range_step must be positive and finite"):
        _volume_spectrum_grid(125_000, 1e-4, 1, None, None, None, range_step, 1500)


def test_sv_spectrum_range_step_conversion():
    # Different sample rates give different strides for the same spacing.
    for fs_dec, expected in [(125_000, 83), (62_500, 42)]:
        _, stride, _ = _volume_spectrum_grid(
            fs_dec,
            1e-4,
            1,
            None,
            None,
            None,
            range_step=0.5,
            sound_speed=[1400, 1600, np.nan],
        )
        assert stride == expected
    _, stride, _ = _volume_spectrum_grid(
        125_000, 1e-4, 1, None, None, None, range_step=1e-6, sound_speed=1500
    )
    assert stride == 1
    with pytest.raises(ValueError, match="either range_step or step_samples"):
        _volume_spectrum_grid(125_000, 1e-4, 1, None, 10, None, 0.5, 1500)
    with pytest.raises(ValueError, match="finite positive sound speed"):
        _volume_spectrum_grid(125_000, 1e-4, 1, None, None, None, 0.5, np.nan)
