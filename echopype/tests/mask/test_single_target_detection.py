import numpy as np
import pytest
import xarray as xr

from echopype.mask import detect_single_targets


# Single-target detection tests
# ---------------------------------------------------------------------

FROM_SP_REQ = {
    "pulse_length_determination_level_db": 6.0,
    "min_normalized_pulse_length": 0.7,
    "max_normalized_pulse_length": 1.5,
    "beam_comp_model": "simrad",
    "max_beam_comp_db": 4.0,
    "max_athwartship_angle_sd_deg": 0.6,
    "max_alongship_angle_sd_deg": 0.6,
}


def _make_ds_from_Sp_minimal(
    n_ping: int = 5,
    n_range: int = 30,
    background_db: float = -90.0,
) -> xr.Dataset:
    """Create a minimal single-channel Sp dataset for detector tests."""
    ping_time = np.arange(n_ping)
    range_sample = np.arange(n_range)

    coords = {
        "ping_time": ping_time,
        "range_sample": range_sample,
    }

    sp = xr.DataArray(
        np.full(
            (n_ping, n_range),
            background_db,
            dtype=np.float64,
        ),
        dims=("ping_time", "range_sample"),
        coords=coords,
        name="Sp",
    )

    echo_range = xr.DataArray(
        np.tile(
            np.linspace(1.0, float(n_range), n_range)[None, :],
            (n_ping, 1),
        ),
        dims=("ping_time", "range_sample"),
        coords=coords,
        name="echo_range",
    )

    angle_alongship = xr.DataArray(
        np.zeros((n_ping, n_range), dtype=np.float64),
        dims=("ping_time", "range_sample"),
        coords=coords,
        name="angle_alongship",
    )

    angle_athwartship = xr.DataArray(
        np.zeros((n_ping, n_range), dtype=np.float64),
        dims=("ping_time", "range_sample"),
        coords=coords,
        name="angle_athwartship",
    )

    return xr.Dataset(
        data_vars={
            "Sp": sp,
            "echo_range": echo_range,
            "angle_alongship": angle_alongship,
            "angle_athwartship": angle_athwartship,
            "sound_absorption": xr.DataArray(
                0.003,
                name="sound_absorption",
            ),
            "sample_interval": xr.DataArray(
                4e-5,
                name="sample_interval",
            ),
            "tau_effective": xr.DataArray(
                8e-4,
                name="tau_effective",
            ),
            "frequency_nominal": xr.DataArray(
                38000.0,
                name="frequency_nominal",
            ),
            "beamwidth_alongship": xr.DataArray(
                7.0,
                name="beamwidth_alongship",
            ),
            "beamwidth_athwartship": xr.DataArray(
                7.0,
                name="beamwidth_athwartship",
            ),
            "angle_offset_alongship": xr.DataArray(
                0.0,
                name="angle_offset_alongship",
            ),
            "angle_offset_athwartship": xr.DataArray(
                0.0,
                name="angle_offset_athwartship",
            ),
            "beam_type": xr.DataArray(
                np.int16(1),
                name="beam_type",
            ),
            "channel": xr.DataArray(
                "chan1",
                name="channel",
            ),
        },
        coords=coords,
    )


# ---------------------------------------------------------------------
# Dispatcher validation
# ---------------------------------------------------------------------


@pytest.mark.unit
def test_detect_single_targets_unknown_method_raises():
    ds = _make_ds_from_Sp_minimal()

    with pytest.raises(
        ValueError,
        match="Unsupported single-target method",
    ):
        detect_single_targets(
            ds,
            method="__bad__",
            params=dict(FROM_SP_REQ),
        )


def _make_detector_echo(n_ping=3, waveform_mode="CW"):
    ds = _make_ds_from_Sp_minimal(n_ping=n_ping, n_range=100)
    # Synthetic isolated pulse. For FM, use the matched-filter response of a chirp.
    if waveform_mode == "FM":
        n = np.arange(32)
        tx = np.exp(2j * np.pi * (0.05 * n + 0.4 * n**2 / (2 * n.size)))
        response = np.correlate(tx, tx, mode="full") / np.vdot(tx, tx).real
        pulse_power = np.abs(response) ** 2
    else:
        n = np.arange(-20, 21)
        pulse_power = np.exp(-0.5 * (n / 5) ** 2)
    tau_samples = pulse_power.sum() / pulse_power.max()
    ds["tau_effective"] = ds["sample_interval"] * tau_samples
    power = np.full((n_ping, 100), 1e-12)
    start = 20
    power[:, start : start + pulse_power.size] += pulse_power
    ds["Sp"] = (("ping_time", "range_sample"), 10 * np.log10(power))
    ds["Sp"] = (
        ds["Sp"] + 40 * np.log10(ds["echo_range"]) + 2 * ds["sound_absorption"] * ds["echo_range"]
    )
    ds["Sp"].attrs["waveform_mode"] = waveform_mode
    return ds, start + pulse_power.size // 2


@pytest.mark.unit
@pytest.mark.parametrize("beam_type", [1, 17, 49, 65, 81])
def test_detect_single_targets_fm(beam_type):
    ds, peak = _make_detector_echo(waveform_mode="FM")
    ds["beam_type"] = beam_type
    params = dict(FROM_SP_REQ, min_normalized_pulse_length=0.1, max_normalized_pulse_length=3.0)
    # Restrict the synthetic test to the main lobe, not its sidelobes.
    params.update(exclude_above_m=peak + 1, exclude_below_m=peak + 1)
    out = detect_single_targets(ds, method="from_Sp", params=params)
    assert out.sizes["single_target"] == 3
    np.testing.assert_array_equal(out["range_sample"], [peak] * 3)
    np.testing.assert_array_equal(out["ping_index"], np.arange(3))
    ds["Sp"].attrs.pop("waveform_mode")
    xr.testing.assert_identical(out, detect_single_targets(ds, method="from_Sp", params=params))
    assert "beam_comp_db" in out


@pytest.mark.unit
@pytest.mark.parametrize("model", ["simrad_lobe", "none", None])
def test_detect_single_targets_invalid_beam_model(model):
    ds, _ = _make_detector_echo()
    with pytest.raises(ValueError, match="beam_comp_model must be"):
        detect_single_targets(ds, method="from_Sp", params=dict(FROM_SP_REQ, beam_comp_model=model))


@pytest.mark.unit
@pytest.mark.parametrize("ping_chunk", [None, 128, 73])
def test_detect_single_targets_ping_blocks(ping_chunk):
    ds, _ = _make_detector_echo(n_ping=260)
    params = dict(FROM_SP_REQ)
    expected = detect_single_targets(
        ds.isel(ping_time=slice(0, 1)), method="from_Sp", params=params
    )
    assert expected.sizes["single_target"] == 1
    if ping_chunk is not None:
        ds = ds.chunk({"ping_time": ping_chunk, "range_sample": 40})
    out = detect_single_targets(ds, method="from_Sp", params=params)
    assert out.sizes["single_target"] == 260
    np.testing.assert_array_equal(out["ping_index"], np.arange(260))
    np.testing.assert_array_equal(out["ping_time"], np.arange(260))
    np.testing.assert_array_equal(out["single_target"], np.arange(260))
    for name in ("range_sample", "iinf", "isup", "norm_pulse_len", "beam_comp_db"):
        np.testing.assert_allclose(out[name], expected[name].item())


@pytest.mark.unit
def test_detect_single_targets_missing_peak_angles():
    ds, _ = _make_detector_echo()
    ds["angle_alongship"][:] = np.nan
    ds["beam_comp_db"] = xr.zeros_like(ds["Sp"])
    params = dict(FROM_SP_REQ, beam_comp_model="provided")
    out = detect_single_targets(ds, method="from_Sp", params=params)
    assert out.sizes["single_target"] == 0
    out = detect_single_targets(ds, method="from_Sp", params=params, angles=False)
    assert out.sizes["single_target"] == 3
    assert out.beam_comp_db.isnull().all()


@pytest.mark.unit
def test_detect_single_targets_params_required_raises():
    ds = _make_ds_from_Sp_minimal()

    with pytest.raises(
        ValueError,
        match="No parameters given",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=None,
        )


@pytest.mark.unit
def test_detect_single_targets_beam_type_missing_raises():
    ds = _make_ds_from_Sp_minimal().drop_vars("beam_type")

    with pytest.raises(
        ValueError,
        match="beam_type variable is missing",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=dict(FROM_SP_REQ),
        )


@pytest.mark.unit
@pytest.mark.parametrize("beam_type", [0, 2])
def test_detect_single_targets_beam_type_not_split_raises(beam_type):
    ds = _make_ds_from_Sp_minimal()
    ds["beam_type"] = xr.DataArray(
        np.int16(beam_type),
        name="beam_type",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported split-beam type",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=dict(FROM_SP_REQ),
        )


# ---------------------------------------------------------------------
# Detector input validation
# ---------------------------------------------------------------------


@pytest.mark.unit
def test_detect_single_targets_from_Sp_missing_required_param_raises():
    ds = _make_ds_from_Sp_minimal()
    params = dict(FROM_SP_REQ)
    params.pop("pulse_length_determination_level_db")

    with pytest.raises(
        ValueError,
        match="Missing required parameters",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=params,
        )


@pytest.mark.unit
def test_detect_single_targets_from_Sp_unknown_param_raises():
    ds = _make_ds_from_Sp_minimal()
    params = dict(FROM_SP_REQ)
    params["unknown_parameter"] = 42

    with pytest.raises(
        ValueError,
        match="Unknown parameters",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=params,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "missing_variable",
    [
        "Sp",
        "echo_range",
        "angle_alongship",
        "angle_athwartship",
        "tau_effective",
        "sample_interval",
        "sound_absorption",
        "frequency_nominal",
    ],
)
def test_detect_single_targets_from_Sp_missing_required_ds_var_raises(
    missing_variable,
):
    ds = _make_ds_from_Sp_minimal().drop_vars(missing_variable)

    with pytest.raises(
        ValueError,
        match="missing required variable",
    ):
        detect_single_targets(
            ds,
            method="from_Sp",
            params=dict(FROM_SP_REQ),
        )


@pytest.mark.unit
@pytest.mark.parametrize("alpha_dims", [(), ("ping_time",), ("ping_time", "range_sample")])
def test_detect_single_targets_dimension_order(alpha_dims):
    ds, _ = _make_detector_echo()
    ds["sound_absorption"] = ds["sound_absorption"].broadcast_like(ds["Sp"])
    for dim in ("ping_time", "range_sample"):
        if dim not in alpha_dims:
            ds["sound_absorption"] = ds["sound_absorption"].isel({dim: 0}, drop=True)
    expected = detect_single_targets(ds, method="from_Sp", params=FROM_SP_REQ)
    transposed = ds.transpose("range_sample", "ping_time", ...)
    original = transposed.copy(deep=True)
    actual = detect_single_targets(transposed, method="from_Sp", params=FROM_SP_REQ)
    xr.testing.assert_identical(actual, expected)
    xr.testing.assert_identical(transposed, original)


@pytest.mark.unit
def test_detect_single_targets_invalid_absorption_dimension():
    ds, _ = _make_detector_echo()
    ds["sound_absorption"] = xr.ones_like(ds["range_sample"]) * 0.003
    with pytest.raises(ValueError, match="sound_absorption must be a scalar"):
        detect_single_targets(ds, method="from_Sp", params=FROM_SP_REQ)


@pytest.mark.unit
def test_detect_single_targets_provided_beam_compensation():
    ds, _ = _make_detector_echo()
    ds["angle_alongship"] = xr.full_like(ds["Sp"], 1.0)
    expected = detect_single_targets(ds, method="from_Sp", params=FROM_SP_REQ)
    correction = 6.0206 * (2.0 / 7.0) ** 2
    np.testing.assert_allclose(expected["beam_comp_db"], correction)
    ds["beam_comp_db"] = xr.full_like(ds["Sp"], correction)
    actual = detect_single_targets(
        ds, method="from_Sp", params=dict(FROM_SP_REQ, beam_comp_model="provided")
    )
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.unit
@pytest.mark.parametrize("second_peak", [1.0, -1.0])
def test_detect_single_targets_overlapping_echoes(second_peak):
    ds = _make_ds_from_Sp_minimal(n_ping=2)
    power_db = np.full((2, 30), -90.0)
    power_db[:, 9:16] = [-4, 0, -2, -3, -2, second_peak, -4]
    ds["Sp"] = (
        xr.DataArray(power_db, dims=("ping_time", "range_sample"))
        + 40 * np.log10(ds["echo_range"])
        + 2 * ds["sound_absorption"] * ds["echo_range"]
    )
    params = dict(FROM_SP_REQ, min_normalized_pulse_length=0.1, max_normalized_pulse_length=3.0)
    out = detect_single_targets(ds, method="from_Sp", params=params)
    expected_peak = 14 if second_peak >= 0 else 10
    np.testing.assert_array_equal(out["range_sample"], [expected_peak, expected_peak])
    np.testing.assert_array_equal(out["ping_index"], [0, 1])


# ---------------------------------------------------------------------
# Empty output and schema
# ---------------------------------------------------------------------


@pytest.mark.unit
def test_detect_single_targets_from_Sp_returns_empty_schema():
    ds = _make_ds_from_Sp_minimal()

    out = detect_single_targets(
        ds,
        method="from_Sp",
        params=dict(FROM_SP_REQ),
    )

    assert isinstance(out, xr.Dataset)
    assert "single_target" in out.dims
    assert out.sizes["single_target"] == 0

    required_variables = (
        "channel",
        "ping_time",
        "range_sample",
        "frequency_nominal",
        "ping_index",
        "iinf",
        "isup",
        "pulse_len_samples",
        "norm_pulse_len",
        "single_target_range",
        "single_target_alongship_angle",
        "single_target_athwartship_angle",
        "single_target_alongship_angle_sd",
        "single_target_athwartship_angle_sd",
        "beam_comp_db",
        "plike_peak",
    )

    for variable in required_variables:
        assert variable in out
        assert out[variable].dims == ("single_target",)
        assert out[variable].sizes["single_target"] == 0


@pytest.mark.unit
def test_detect_single_targets_concat_empty_is_stable():
    ds = _make_ds_from_Sp_minimal()

    out1 = detect_single_targets(
        ds,
        method="from_Sp",
        params=dict(FROM_SP_REQ),
    )
    out2 = detect_single_targets(
        ds,
        method="from_Sp",
        params=dict(FROM_SP_REQ),
    )

    combined = xr.concat(
        [out1, out2],
        dim="single_target",
    )

    assert combined.sizes["single_target"] == 0

    for variable in out1.data_vars:
        assert combined[variable].dims == ("single_target",)


@pytest.mark.unit
@pytest.mark.parametrize("waveform_mode", ["CW", "FM"])
@pytest.mark.parametrize("ping_chunk", [None, 2])
def test_detect_single_targets_without_angles(waveform_mode, ping_chunk):
    ds, peak = _make_detector_echo(waveform_mode=waveform_mode)
    params = dict(FROM_SP_REQ, min_normalized_pulse_length=0.1, max_normalized_pulse_length=3.0)
    params.update(exclude_above_m=peak + 1, exclude_below_m=peak + 1)
    expected = detect_single_targets(ds, method="from_Sp", params=params)
    assert expected.sizes["single_target"] == 3
    ds = ds.drop_vars(
        [
            "angle_alongship",
            "angle_athwartship",
            "beam_type",
            "beamwidth_alongship",
            "beamwidth_athwartship",
        ]
    )
    for name in (
        "beam_comp_model",
        "max_beam_comp_db",
        "max_alongship_angle_sd_deg",
        "max_athwartship_angle_sd_deg",
    ):
        params.pop(name)
    if ping_chunk is not None:
        ds = ds.chunk({"ping_time": ping_chunk})
    for beam_type in (None, 0, 2):
        source = ds if beam_type is None else ds.assign(beam_type=beam_type)
        out = detect_single_targets(source, method="from_Sp", params=params, angles=False)
        for name in expected.data_vars:
            if name == "beam_comp_db" or "angle" in name:
                assert out[name].isnull().all()
            else:
                xr.testing.assert_equal(out[name], expected[name])
