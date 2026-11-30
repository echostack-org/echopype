import numpy as np
import pytest
import xarray as xr

import echopype as ep
from echopype.calibrate._preparation import (
    _compute_absorption_f,
    _get_beam_compensated_gain,
    prepare_ek80,
)
from echopype.calibrate.sp_spectrum import _extract_target_echo

pytestmark = pytest.mark.integration

# TS

CRIMAC_CHANNEL = "WBT 747022-15 ES120-7CD_ES"
CRIMAC_PING_INDEX = 509


@pytest.fixture(scope="module")
def ts_spectrum_example_path(test_path):
    return test_path["TS_SPECTRUM_EXAMPLE"]


@pytest.fixture(scope="module")
def ts_raw_path(ts_spectrum_example_path):
    return ts_spectrum_example_path / "IMR-D20211215-T143432-TSf.raw"


@pytest.fixture(scope="module")
def ts_ref(ts_spectrum_example_path):
    return np.load(
        ts_spectrum_example_path / "crimac_tsf_reference_outputs.npz",
        allow_pickle=True,
    )


@pytest.fixture(scope="module")
def ts_echodata(ts_raw_path):
    return ep.open_raw(ts_raw_path, sonar_model="EK80")


def _target_locations_from_crimac(ed, ref, channel, ping_index):
    """Build point-location input from the CRIMAC reference target."""
    ping_time = ed["Sonar/Beam_group1"]["ping_time"].isel(ping_time=ping_index).values

    return xr.Dataset(
        data_vars={
            "single_target_range": ("single_target", [float(ref["r_t"])]),
            "angle_alongship": ("single_target", [float(ref["theta_t"])]),
            "angle_athwartship": ("single_target", [float(ref["phi_t"])]),
            "target_range_min": ("single_target", [float(ref["dum_r"][0])]),
            "target_range_max": ("single_target", [float(ref["dum_r"][-1])]),
        },
        coords={
            "single_target": [0],
            "ping_time": ("single_target", [ping_time]),
            "channel": ("single_target", [channel]),
        },
    )


def test_extract_target_echo_preserves_range_coordinates():
    """Check that the echo gate retains the original range-sample labels."""
    samples = [10, 20, 30, 40, 50]
    pc = xr.DataArray([0.0, 1.0, 5.0, 2.0, 0.0], coords={"range_sample": samples})
    ranges = xr.DataArray([1.0, 2.0, 3.0, 4.0, 5.0], coords=pc.coords)
    target, mask = _extract_target_echo(pc, ranges, 3.0, 2.0, 4.0, 0.25, 4)
    xr.testing.assert_identical(target, pc.isel(range_sample=slice(1, 4)))
    np.testing.assert_array_equal(mask, [False, True, True, True, False])
    assert int((np.abs(target) ** 2).idxmax("range_sample")) == 30
    target, _ = _extract_target_echo(pc, ranges, 3.0, None, None, 0.25, 4)
    xr.testing.assert_identical(target, pc.isel(range_sample=slice(1, 5)))


def test_compute_sp_fm_complex_runs(ts_echodata):
    """Check that broadband complex Sp calibration runs and returns finite data."""
    ds = ep.calibrate.compute_Sp(
        ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
    )

    assert "Sp" in ds
    assert set(("channel", "ping_time", "range_sample")).issubset(ds["Sp"].dims)
    assert np.isfinite(ds["Sp"]).any()


def test_frequency_dependent_absorption_matches_crimac(ts_echodata, ts_ref):
    """Check that echopype frequency-dependent absorption matches CRIMAC."""
    cal_obj = prepare_ek80(
        echodata=ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        env_params=None,
        cal_params=None,
    )

    sound_speed = float(cal_obj.env_params["sound_speed"])

    absorption_f = _compute_absorption_f(
        cal_obj,
        frequency=ts_ref["f_m"],
        channel=CRIMAC_CHANNEL,
        ping_idx=CRIMAC_PING_INDEX,
        sound_speed=sound_speed,
    )

    np.testing.assert_allclose(
        absorption_f,
        ts_ref["alpha_m"],
        atol=1e-8,
        rtol=0.0,
    )


def test_beam_compensated_gain_matches_crimac(ts_echodata, ts_ref):
    """Check that echopype g(theta, phi, f) matches CRIMAC beam compensation."""
    cal_obj = prepare_ek80(
        echodata=ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        env_params=None,
        cal_params=None,
    )

    frequency = ts_ref["f_m"]

    g_ep = _get_beam_compensated_gain(
        cal_obj,
        channel=CRIMAC_CHANNEL,
        theta=float(ts_ref["theta_t"]),
        phi=float(ts_ref["phi_t"]),
        frequency=frequency,
    )

    g2_db_ep = 10 * np.log10(g_ep**2)

    np.testing.assert_allclose(
        g2_db_ep,
        ts_ref["g_theta_phi_m_db"],
        atol=1e-3,
        rtol=0.0,
    )


def test_compute_ts_spectrum_matches_crimac(ts_echodata, ts_ref):
    """Check that echopype TS(f) matches the CRIMAC reference target."""
    point_locations = _target_locations_from_crimac(
        ed=ts_echodata,
        ref=ts_ref,
        channel=CRIMAC_CHANNEL,
        ping_index=CRIMAC_PING_INDEX,
    )

    ds_Spf = ep.calibrate.compute_Sp_spectrum(
        ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        point_locations=point_locations,
        NFFT=1024,
    )

    ds = ep.calibrate.compute_TS_spectrum(ds_Spf)

    assert ds["TS_spectrum"].dims == ("single_target", "frequency_bin")
    frequency = ds.frequency.isel(single_target=0).values
    ts = ds["TS_spectrum"].isel(single_target=0).values

    beam = ts_echodata["Sonar/Beam_group1"].sel(channel=CRIMAC_CHANNEL)
    interval = beam["sample_interval"]
    if "ping_time" in interval.dims:
        interval = interval.isel(ping_time=CRIMAC_PING_INDEX)
    fs_dec = 1 / float(interval)
    spacing = fs_dec / 1024
    reference_frequency = ts_ref["f_m"]
    expected_bins = np.arange(
        int(np.ceil(reference_frequency.min() / spacing)),
        int(np.floor(reference_frequency.max() / spacing)) + 1,
    )
    np.testing.assert_allclose(frequency, expected_bins * spacing, rtol=0, atol=1e-8)

    # CRIMAC samples a dense requested grid using floor-based FFT indexing.
    # Compare to the first reference sample in each identical FFT bin, without
    # interpolating across sharp spectral nulls. Calibration frequencies differ
    # by less than one FFT bin, so retain the original numerical tolerance.
    reference_bins = np.floor(reference_frequency / fs_dec * 1024).astype(int)
    reference_idx = np.searchsorted(reference_bins, expected_bins)
    np.testing.assert_array_equal(reference_bins[reference_idx], expected_bins)
    assert np.all(np.abs(reference_frequency[reference_idx] - frequency) < spacing)

    xr.testing.assert_allclose(ds["TS_spectrum"], ds_Spf["Sp_spectrum"] + ds_Spf["beam_comp_db"])
    assert "TS_spectrum" not in ds_Spf
    np.testing.assert_allclose(ts, ts_ref["TS_m"][reference_idx], atol=0.35, rtol=0.0)


@pytest.mark.parametrize("window", [None, "boxcar", "hann", "hamming", ("tukey", 0.25)])
def test_compute_ts_spectrum_accepts_scipy_windows(ts_echodata, ts_ref, window):
    """Check that TS(f) accepts valid scipy window specifications."""
    point_locations = _target_locations_from_crimac(
        ed=ts_echodata,
        ref=ts_ref,
        channel=CRIMAC_CHANNEL,
        ping_index=CRIMAC_PING_INDEX,
    )

    ds_Spf = ep.calibrate.compute_Sp_spectrum(
        ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        point_locations=point_locations,
        NFFT=1024,
        window=window,
    )

    ds = ep.calibrate.compute_TS_spectrum(ds_Spf)

    assert "TS_spectrum" in ds
    assert np.isfinite(ds["TS_spectrum"]).any()


def test_compute_ts_spectrum_none_window_matches_boxcar(ts_echodata, ts_ref):
    """Check that window=None is equivalent to a boxcar window."""
    point_locations = _target_locations_from_crimac(
        ed=ts_echodata,
        ref=ts_ref,
        channel=CRIMAC_CHANNEL,
        ping_index=CRIMAC_PING_INDEX,
    )

    kwargs = dict(
        echodata=ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        point_locations=point_locations,
        NFFT=1024,
    )

    ds_none = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, window=None)
    )
    ds_boxcar = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, window="boxcar")
    )

    xr.testing.assert_allclose(ds_none["TS_spectrum"], ds_boxcar["TS_spectrum"])


def test_compute_ts_spectrum_explicit_range_ignores_fraction(ts_echodata, ts_ref):
    """Check that explicit target range bounds override fraction_before_point_location."""
    point_locations = _target_locations_from_crimac(
        ed=ts_echodata,
        ref=ts_ref,
        channel=CRIMAC_CHANNEL,
        ping_index=CRIMAC_PING_INDEX,
    )

    kwargs = dict(
        echodata=ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        point_locations=point_locations,
        NFFT=1024,
    )

    ds_025 = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, fraction_before_point_location=0.25)
    )
    ds_075 = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, fraction_before_point_location=0.75)
    )

    xr.testing.assert_allclose(ds_025["TS_spectrum"], ds_075["TS_spectrum"])


def test_compute_ts_spectrum_target_range_only_uses_fraction(ts_echodata, ts_ref):
    """Check that the segment position affects TS(f) without explicit range bounds."""
    point_locations = _target_locations_from_crimac(
        ed=ts_echodata,
        ref=ts_ref,
        channel=CRIMAC_CHANNEL,
        ping_index=CRIMAC_PING_INDEX,
    ).drop_vars(["target_range_min", "target_range_max"])

    kwargs = dict(
        echodata=ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
        point_locations=point_locations,
        NFFT=1024,
    )

    ds_025 = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, fraction_before_point_location=0.25)
    )
    ds_075 = ep.calibrate.compute_TS_spectrum(
        ep.calibrate.compute_Sp_spectrum(**kwargs, fraction_before_point_location=0.75)
    )

    assert not np.allclose(
        ds_025["TS_spectrum"].values,
        ds_075["TS_spectrum"].values,
        equal_nan=True,
    )


# Sv


def test_compute_Sv_spectrum_runs(ts_echodata):
    """Check that broadband complex Sv(f) returns finite volume spectra."""
    ds = ep.calibrate.compute_Sv_spectrum(
        ts_echodata,
        waveform_mode="FM",
        encode_mode="complex",
    )

    assert "Sv_spectrum" in ds
    assert set(ds["Sv_spectrum"].dims) == {"channel", "ping_time", "range_bin", "frequency"}
    assert np.isfinite(ds["Sv_spectrum"]).any()
    assert set(ds["echo_range"].dims) == {"channel", "ping_time", "range_bin"}
    assert ds.sizes["frequency"] > 1
    assert ds.sizes["range_bin"] > 0
