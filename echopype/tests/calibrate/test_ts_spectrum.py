import numpy as np
import pytest
import xarray as xr

from echopype.calibrate import compute_TS_spectrum
from echopype.signal_processing.spectral import _get_frequency_grid


@pytest.fixture
def sp_spectrum():
    return xr.Dataset(
        {
            "Sp_spectrum": (("single_target", "frequency_bin"), [[-50.0, -52.0], [-60.0, -62.0]]),
            "beam_comp_db": (("single_target", "frequency_bin"), [[2.0, 3.0], [np.nan, np.nan]]),
        },
        coords={
            "single_target": [10, 20],
            "frequency_bin": [0, 1],
            "frequency": (
                ("single_target", "frequency_bin"),
                [[100_000.0, 120_000.0], [90_000.0, 95_000.0]],
            ),
        },
    )


def test_ts_spectrum_applies_correction_without_mutation(sp_spectrum):
    original = sp_spectrum.copy(deep=True)
    result = compute_TS_spectrum(sp_spectrum)
    np.testing.assert_allclose(result["TS_spectrum"], [[-48.0, -49.0], [np.nan, np.nan]])
    xr.testing.assert_identical(result["Sp_spectrum"], original["Sp_spectrum"])
    xr.testing.assert_identical(sp_spectrum, original)
    assert result["TS_spectrum"].dims == ("single_target", "frequency_bin")


def test_ts_spectrum_requires_valid_compensation(sp_spectrum):
    with pytest.raises(ValueError, match="No valid split-beam compensation"):
        compute_TS_spectrum(sp_spectrum.sel(single_target=[20]))
    with pytest.raises(ValueError, match="beam_comp_db"):
        compute_TS_spectrum(sp_spectrum.drop_vars("beam_comp_db"))


def test_ts_spectrum_requires_target_dataset():
    with pytest.raises(TypeError, match="compute_Sp_spectrum"):
        compute_TS_spectrum(None)


def test_ts_spectrum_rejects_broadcast_compensation(sp_spectrum):
    sp_spectrum["beam_comp_db"] = sp_spectrum["beam_comp_db"].isel(frequency_bin=0, drop=True)
    with pytest.raises(ValueError, match="same dimensions"):
        compute_TS_spectrum(sp_spectrum)


def test_ts_spectrum_requires_physical_frequency(sp_spectrum):
    with pytest.raises(ValueError, match="frequency must be a coordinate"):
        compute_TS_spectrum(sp_spectrum.drop_vars("frequency"))


def test_ts_spectrum_rejects_shared_frequency_dimension(sp_spectrum):
    source = (
        sp_spectrum.drop_vars("frequency")
        .rename(frequency_bin="frequency")
        .assign_coords(frequency=[100_000.0, 120_000.0])
    )
    with pytest.raises(ValueError, match="target and frequency dimensions"):
        compute_TS_spectrum(source)


def test_ts_spectrum_rejects_channel_target_id_dimensions(sp_spectrum):
    source = (
        sp_spectrum.drop_vars("frequency")
        .rename(single_target="target_id", frequency_bin="frequency")
        .assign_coords(frequency=[100_000.0, 120_000.0])
        .expand_dims(channel=["120 kHz"])
    )
    with pytest.raises(ValueError, match="target and frequency dimensions"):
        compute_TS_spectrum(source)


def test_spectral_targets_require_single_target_dimension():
    from echopype.calibrate.ts_spectrum import _normalize_spectral_targets

    points = xr.Dataset({"target_range": ("target_id", [4.0])})
    with pytest.raises(ValueError, match="single_target"):
        _normalize_spectral_targets(points)


@pytest.mark.parametrize("varying_grid", [False, True])
def test_sp_spectrum_retains_compensation_for_supported_targets(varying_grid):
    """Compare separate beam compensation with direct compensated gain."""
    from types import SimpleNamespace

    from echopype.calibrate import _processing
    from echopype.calibrate._preparation import _get_beam_compensated_gain
    from echopype.calibrate.sp_spectrum import _compute_sp_spectrum_calibrated
    from echopype.signal_processing.power import _compute_complex_power
    from echopype.utils.uwa import calc_absorption

    channels = ["split", "single", "other_geometry"]
    ping_time = np.array(["2021-12-15"], dtype="datetime64[ns]")
    ranges = np.arange(1.0, 8.0)
    echo = np.array([0.05, 0.05, 0.2, 1.0, 0.3, 0.05, 0.01])
    sector_phase = np.array([0.0, 0.15, 0.4, 0.25])
    samples = echo[:, None] * np.exp(1j * sector_phase)
    data = np.stack([samples, samples.copy(), samples])[:, None, :, :]
    data[1, :, :, 1:] = np.nan
    pc = xr.DataArray(
        data,
        dims=("channel", "ping_time", "range_sample", "beam"),
        coords={"channel": channels, "ping_time": ping_time, "beam": [1, 2, 3, 4]},
    )
    beam = xr.Dataset(
        {
            "beam_type": ("channel", [1, 0, 49]),
            "transmit_power": 100.0,
            "sample_interval": 8e-6,
            "transmit_frequency_start": 90_000.0,
            "transmit_frequency_stop": 170_000.0,
        },
        coords={"channel": channels, "ping_time": ping_time, "beam": [1, 2, 3, 4]},
    )
    vend = xr.Dataset(
        {
            name: (("cal_channel_id", "cal_frequency"), np.tile(values, (3, 1)))
            for name, values in {
                "gain": [25.0, 26.0],
                "angle_offset_alongship": [0.1, 0.2],
                "angle_offset_athwartship": [-0.1, -0.2],
                "beamwidth_alongship": [7.0, 6.0],
                "beamwidth_athwartship": [7.0, 6.0],
            }.items()
        },
        coords={"cal_channel_id": channels, "cal_frequency": [90_000.0, 170_000.0]},
    )
    if varying_grid:
        beam["transmit_frequency_start"] = ("channel", [90_000.0, 100_000.0, 110_000.0])
        beam["transmit_frequency_stop"] = ("channel", [170_000.0, 150_000.0, 150_000.0])
    state = SimpleNamespace(
        beam=beam,
        vend=vend,
        range_meter=xr.DataArray(
            np.broadcast_to(ranges, (3, 1, ranges.size)),
            dims=("channel", "ping_time", "range_sample"),
            coords={"channel": channels, "ping_time": ping_time},
        ),
        env_params={
            "sound_speed": xr.DataArray(1500.0),
            "temperature": xr.DataArray(10.0),
            "salinity": xr.DataArray(35.0),
            "pressure": xr.DataArray(4.0),
            "pH": xr.DataArray(8.0),
        },
        cal_params={
            "impedance_transducer": xr.DataArray(75.0),
            "impedance_transceiver": xr.DataArray(5400.0),
            "angle_sensitivity_alongship": xr.DataArray(20.0),
            "angle_sensitivity_athwartship": xr.DataArray(20.0),
        },
    )
    points = xr.Dataset(
        {
            "single_target_range": ("single_target", [4.0] * 3),
            "target_range_min": ("single_target", [3.0] * 3),
            "target_range_max": ("single_target", [5.0] * 3),
        },
        coords={
            "single_target": [0, 1, 2],
            "channel": ("single_target", channels),
            "ping_time": ("single_target", np.repeat(ping_time, 3)),
        },
    )
    with pytest.raises(ValueError, match="NFFT must be at least the target echo length"):
        _processing._cal_complex_samples_target_spectrum(
            state, pc, dict.fromkeys(channels, np.ones(1)), points, NFFT=2
        )
    sp = _processing._cal_complex_samples_target_spectrum(
        state,
        pc,
        dict.fromkeys(channels, np.ones(1)),
        points,
        NFFT=8,
    )
    assert sp["Sp_spectrum"].dims == ("single_target", "frequency_bin")
    assert sp["frequency"].dims == ("single_target", "frequency_bin")
    assert sp.sizes["frequency_bin"] == 5
    np.testing.assert_array_equal(
        sp.frequency.isel(single_target=0), np.arange(93_750, 156_251, 15_625)
    )
    if varying_grid:
        np.testing.assert_array_equal(
            sp.frequency.isel(single_target=1, frequency_bin=slice(0, 3)),
            np.arange(109_375, 140_626, 15_625),
        )
        assert sp.frequency.isel(single_target=1, frequency_bin=slice(3, None)).isnull().all()
        assert sp["Sp_spectrum"].isel(single_target=1, frequency_bin=slice(3, None)).isnull().all()
    else:
        np.testing.assert_array_equal(sp.frequency.isel(single_target=1), sp.frequency[0])
    assert np.isfinite(sp["Sp_spectrum"].where(sp.frequency.notnull(), 0)).all()
    assert sp["beam_comp_db"].isel(single_target=1).isnull().all()

    for i in (0, 2):
        comp = sp["beam_comp_db"].isel(single_target=i)
        assert np.isfinite(comp.where(comp.frequency.notnull(), 0)).all()
    split = sp.isel(single_target=0)
    f = split.frequency.values
    gain = _get_beam_compensated_gain(
        state, "split", float(split.angle_alongship), float(split.angle_athwartship), f
    )
    # Unit impulse matched filter -> normalized spectrum is the echo FFT itself.
    idx = np.mod(np.rint(f / 15_625).astype(int), 8)
    power = _compute_complex_power(np.fft.fft(samples[2:5].mean(axis=1), n=8)[idx], 4, 75.0, 5400.0)
    absorption = calc_absorption(
        f,
        temperature=10.0,
        salinity=35.0,
        pressure=4.0,
        pH=8.0,
        sound_speed=1500.0,
        formula_source="FG",
    )
    expected = _compute_sp_spectrum_calibrated(power, 4.0, f, 1500.0, absorption, 100.0, gain)
    result = compute_TS_spectrum(sp)
    np.testing.assert_allclose(result["TS_spectrum"].isel(single_target=0), expected, atol=1e-10)
    assert result["TS_spectrum"].isel(single_target=1).isnull().all()

    ts = result["TS_spectrum"].isel(single_target=2)
    assert np.isfinite(ts.where(ts.frequency.notnull(), 0)).all()
    assert ts.where(ts.frequency.isnull()).isnull().all()

    # Invalid gates must be reported rather than silently dropped.
    invalid = points.copy(deep=True)
    invalid["target_range_min"][1] = 100.0
    invalid["target_range_max"][1] = 101.0
    with pytest.warns(UserWarning, match="Skipping target 1: No samples found"):
        partial = _processing._cal_complex_samples_target_spectrum(
            state, pc, dict.fromkeys(channels, np.ones(1)), invalid, NFFT=8
        )
    np.testing.assert_array_equal(partial.single_target, [0, 2])


@pytest.mark.parametrize(
    "f_start, f_stop, expected_frequency, expected_indices",
    [
        (90_000, 170_000, [93_750, 109_375, 125_000, 140_625, 156_250], [6, 7, 0, 1, 2]),
        (170_000, 90_000, [93_750, 109_375, 125_000, 140_625, 156_250], [6, 7, 0, 1, 2]),
        (125_000, 156_250, [125_000, 140_625, 156_250], [0, 1, 2]),
        (250_000, 281_250, [250_000, 265_625, 281_250], [0, 1, 2]),
    ],
)
def test_native_fft_frequency_grid(f_start, f_stop, expected_frequency, expected_indices):
    frequency, indices = _get_frequency_grid(f_start, f_stop, 125_000, 8)
    np.testing.assert_array_equal(frequency, expected_frequency)
    np.testing.assert_array_equal(indices, expected_indices)
    assert np.unique(indices).size == indices.size


@pytest.mark.parametrize(
    "f_start, f_stop, fs_dec, n_fft, error",
    [
        (90_000, 170_000, 125_000, 0, "NFFT"),
        (90_000, 170_000, 0, 8, "Sample rate"),
        (90_000, 215_000, 125_000, 8, "bandwidth"),
        (90_000, 91_000, 125_000, 8, "No FFT bins"),
        (90_000, np.nan, 125_000, 8, "positive, finite band"),
    ],
)
def test_native_fft_frequency_grid_invalid(f_start, f_stop, fs_dec, n_fft, error):
    with pytest.raises(ValueError, match=error):
        _get_frequency_grid(f_start, f_stop, fs_dec, n_fft)
