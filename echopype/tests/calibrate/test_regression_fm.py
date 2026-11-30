import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import echopype as ep
from echopype.calibrate._preparation import (
    _compute_absorption_f,
    _get_beam_compensated_gain,
    prepare_ek80,
)
from echopype.calibrate.sp_spectrum import _extract_target_echo
from echopype.instruments.simrad.beam import _simrad_lobe_db

pytestmark = pytest.mark.integration

# TS

CRIMAC_CHANNEL = "WBT 747022-15 ES120-7CD_ES"
CRIMAC_PING_INDEX = 2


@pytest.fixture(scope="module")
def ts_spectrum_test_path(test_path):
    return test_path["TS_SPECTRUM_TEST"]


@pytest.fixture(scope="module")
def ts_raw_path(ts_spectrum_test_path):
    return ts_spectrum_test_path / "IMR-D20211215-T143432-TSf.raw"


@pytest.fixture(scope="module")
def ts_ref(ts_spectrum_test_path):
    return np.load(
        ts_spectrum_test_path / "crimac_tsf_reference_outputs.npz",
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


def test_sv_spectrum_region_matches_full(ts_echodata):
    kwargs = dict(waveform_mode="FM", encode_mode="complex", step_samples=128)
    full = ep.calibrate.compute_Sv_spectrum(ts_echodata, **kwargs)
    times = full.ping_time.values
    start, end = times[0], times[1]
    bounds = (4.0, 8.0)
    regional = ep.calibrate.compute_Sv_spectrum(
        ts_echodata, ping_time_range=(start, end), range_bounds=bounds, **kwargs
    )
    expected = full.sel(ping_time=slice(start, end), range_bin=regional.range_bin)
    inside = (expected.echo_range >= bounds[0]) & (expected.echo_range <= bounds[1])
    assert regional.sizes["range_bin"] > 0
    assert regional.sizes["range_bin"] < full.sizes["range_bin"]
    assert regional.sizes["ping_time"] == 2
    xr.testing.assert_allclose(regional.Sv_spectrum, expected.Sv_spectrum.where(inside))
    xr.testing.assert_allclose(regional.echo_range, expected.echo_range.where(inside))

@pytest.fixture(scope="module")
def sv_spectrum_test_path(test_path):
    return test_path["SV_SPECTRUM_TEST"]


def test_compute_sv_spectrum_matches_crimac(sv_spectrum_test_path):
    """Compare the reference Sv(f) ping on common FFT bins and window centres."""
    channel = "WBT 723844-15 ES120-7C_ES"
    ping_index = 2  # CRIMAC ping 514 in the original recording
    n_fft = 1024
    ed = ep.open_raw(
        sv_spectrum_test_path / "IMR-D20210507-T074652-Svf.raw",
        sonar_model="EK80",
    )
    beam = ed["Sonar/Beam_group1"].sel(channel=channel)
    target_time = beam.ping_time.isel(ping_time=ping_index).values
    interval = beam.sample_interval
    if "ping_time" in interval.dims:
        interval = interval.isel(ping_time=ping_index)

    ds = ep.calibrate.compute_Sv_spectrum(
        ed,
        waveform_mode="FM",
        encode_mode="complex",
        NFFT=n_fft,
        step_samples=1,
        window="hann",
        ping_time_range=(target_time, target_time),
    ).sel(channel=channel, ping_time=target_time).compute()

    with np.load(sv_spectrum_test_path / "crimac_svf_reference_outputs.npz") as ref:
        reference_frequency = ref["f_m"]
        reference_range = ref["svf_range"]
        reference_sv = ref["Sv_m_n"]
        window_samples = ref["w_tilde_i"].size

    assert ds["window_samples"].item() == window_samples == 1024
    assert ds["fft_length"].item() == n_fft
    assert ds["step_samples"].item() == 1

    # CRIMAC's dense requested frequencies use floor-based FFT indexing.
    spacing = 1 / (float(interval) * n_fft)
    expected_bins = np.arange(
        int(np.ceil(reference_frequency.min() / spacing)),
        int(np.floor(reference_frequency.max() / spacing)) + 1,
    )
    np.testing.assert_allclose(ds.frequency.values, expected_bins * spacing, rtol=0, atol=1e-8)
    reference_bins = np.floor(reference_frequency / spacing).astype(int)
    reference_idx = np.searchsorted(reference_bins, expected_bins)
    assert np.all(reference_idx < reference_frequency.size)
    np.testing.assert_array_equal(reference_bins[reference_idx], expected_bins)
    assert np.all(np.abs(reference_frequency[reference_idx] - ds.frequency.values) < spacing)

    # CRIMAC omits the last complete window. Match all its window centres by sample index.
    centers = np.arange(reference_range.size) + window_samples // 2
    common, _, i_api = np.intersect1d(centers, ds.range_sample.values, return_indices=True)
    np.testing.assert_array_equal(common, centers)
    actual = ds.Sv_spectrum.isel(range_bin=i_api).values
    ranges = ds.echo_range.isel(range_bin=i_api).values
    expected = reference_sv[:, reference_idx]
    assert actual.shape == expected.shape

    # Incomplete pulse-compression windows are intentionally masked by Echopype.
    valid = np.isfinite(ranges)
    assert valid.sum() == 8113
    np.testing.assert_allclose(ranges[valid], reference_range[valid], rtol=0, atol=1e-5)
    assert np.isfinite(actual[valid]).all()
    assert np.isnan(actual[~valid]).all()
    assert np.isfinite(expected[valid]).all()

    residual = actual[valid] - expected[valid]
    # Provisional tolerances from the notebook: preserve agreement over the entire
    # valid grid, while allowing rare large errors at sharp spectral nulls.
    assert abs(residual.mean()) < 0.03
    assert np.sqrt(np.mean(residual**2)) < 0.5
    assert np.percentile(np.abs(residual), 95) < 0.10


# Echoview FM: compare calibration at exported target locations independently
# of automatic detection (the full per-ping bottom line is not available).
@pytest.fixture(scope="module")
def ev_fm(test_path):
    root = test_path["EK80_FM_SINGLE_TARGETS"]
    settings = json.loads((root / "settings.json").read_text())
    ed = ep.open_raw(next(root.glob("*.raw")), sonar_model="EK80")
    beam = ed["Sonar/Beam_group1"].sel(channel=settings["channel"])
    targets = pd.read_csv(root / "single_targets.target.csv")
    assert beam.sizes["ping_time"] == settings["ping_count"]
    assert len(targets) == settings["reference_target_count"]
    local = targets.Ping_number.to_numpy(dtype=int)
    times = beam.ping_time.values[local]
    ev_time = pd.to_datetime(targets.Ping_date + " " + targets.Ping_time)
    ev_time += pd.to_timedelta(targets.Ping_milliseconds, unit="ms")
    assert np.all(abs(times - ev_time.to_numpy(dtype="datetime64[ns]")) <= np.timedelta64(2, "ms"))
    text = (root / "EchoviewCalibrationGotland190711.ecs").read_text(encoding="utf-8-sig")

    def ecs_array(name):
        match = re.search(rf"{name}\s*=\s*([^\n#]+)", text)
        assert match is not None, name
        return np.array([float(x) for x in re.split(r"[;\s]+", match[1].strip()) if x])

    f = ecs_array("FrequencyTableWideband")
    tables = {
        "gain": ecs_array("GainTableWideband"),
        "beamwidth_athwartship": ecs_array("MajorAxisBeamWidthTableWideband"),
        "beamwidth_alongship": ecs_array("MinorAxisBeamWidthTableWideband"),
        "angle_offset_athwartship": np.full(f.size, 0.03),
        "angle_offset_alongship": np.full(f.size, -0.09),
    }
    cal = {k: float(np.interp(220_000, f, v)) for k, v in tables.items()}
    cal["gain_correction"] = cal.pop("gain")
    cal["sa_correction"] = -0.2070
    return root, settings, ed, targets, times, cal, f, tables


def test_fm_scalar_ts_matches_echoview(ev_fm):
    _, settings, ed, targets, _, cal, _, _ = ev_fm
    sp = ep.calibrate.compute_Sp(
        ed, waveform_mode="FM", encode_mode="complex", cal_params=cal,
        assume_single_filter_time=True,
    )
    sp = ep.consolidate.add_splitbeam_angle(
        sp, ed, waveform_mode="FM", encode_mode="complex", pulse_compression=True,
        to_disk=False,
    ).sel(channel=settings["channel"]).compute()
    p = xr.DataArray(targets.Ping_number.to_numpy(dtype=int), dims="single_target")
    r = xr.DataArray(targets.Target_range.to_numpy(), dims="single_target")
    sample = abs(sp.echo_range.isel(ping_time=p) - r).argmin("range_sample")
    ix = {"ping_time": p, "range_sample": sample}
    peak = sp.Sp.isel(ix).values
    comp = _simrad_lobe_db(
        sp.angle_alongship.isel(ix), sp.angle_athwartship.isel(ix),
        sp.beamwidth_alongship.broadcast_like(sp.Sp).isel(ix),
        sp.beamwidth_athwartship.broadcast_like(sp.Sp).isel(ix), coefficient=6.0206,
    ).values
    for actual, expected in [(peak, targets.TS_uncomp), (peak + comp, targets.TS_comp)]:
        residual = actual - expected.to_numpy()
        assert np.isfinite(residual).all()
        assert np.sqrt(np.mean(residual**2)) < 0.2


def test_fm_ts_spectrum_matches_echoview(ev_fm):
    root, settings, ed, targets, times, cal, f, tables = ev_fm
    # Open independently so spectral calibration does not mutate the scalar fixture.
    ed = ep.open_raw(next(root.glob("*.raw")), sonar_model="EK80")
    channel = settings["channel"]
    vend = ed["Vendor_specific"].assign_coords(
        cal_channel_id=("cal_channel_id", [channel]),
        cal_frequency=("cal_frequency", f),
    )
    for key, values in tables.items():
        vend[key] = (("cal_channel_id", "cal_frequency"), values[None, :])
    ed["Vendor_specific"] = vend
    raw = pd.read_csv(root / "single_targets_wideband_freq_resp.csv", header=None)
    meta = raw.iloc[:7, 1:].T.copy()
    meta.columns = raw.iloc[:7, 0].astype(str).str.strip().values
    meta = meta.loc[pd.to_numeric(meta.Target_index, errors="coerce").notna()]
    np.testing.assert_array_equal(meta.Ping_index.astype(int), targets.Ping_number)
    np.testing.assert_allclose(meta.Range.astype(float), targets.Target_range, atol=0.005, rtol=0)
    freq = pd.to_numeric(raw[0], errors="coerce")
    rows = freq.notna()
    expected = raw.loc[rows, meta.index].astype(float).to_numpy().T
    frequency = freq[rows].to_numpy() * 1000
    assert expected.shape == (len(targets), settings["frequency_bins"])
    r = targets.Target_range.to_numpy()
    points = xr.Dataset(
        {"single_target_range": ("single_target", r),
         "target_range_min": ("single_target", r - 0.2),
         "target_range_max": ("single_target", r + 0.2)},
        coords={"single_target": np.arange(len(r)),
                "channel": ("single_target", np.repeat(channel, len(r))),
                "ping_time": ("single_target", times)},
    )
    spf = ep.calibrate.compute_Sp_spectrum(
        ed, waveform_mode="FM", encode_mode="complex", cal_params=cal,
        point_locations=points, NFFT=settings["NFFT"], window="boxcar",
        assume_single_filter_time=True,
    )
    ts = ep.calibrate.compute_TS_spectrum(spf).sortby("single_target")
    np.testing.assert_array_equal(ts.single_target, points.single_target)
    np.testing.assert_allclose(ts.frequency.values, np.broadcast_to(frequency, expected.shape),
                               atol=1e-6, rtol=0)
    residual = ts.TS_spectrum.values - expected
    assert np.isfinite(residual).all()
    assert np.sqrt(np.mean(residual**2)) < 0.1
