import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat
import echopype as ep
from echopype.calibrate.env_params_old import EnvParams  # noqa: F401
from echopype.calibrate.cal_params import get_vend_cal_params_power
import xarray as xr
from xarray.testing import assert_identical
import dask.array as da


@pytest.fixture
def azfp_path(test_path):
    return test_path['AZFP']

@pytest.fixture
def azfp6_path(test_path):
    return test_path['AZFP6']

@pytest.fixture
def ek60_path(test_path):
    return test_path['EK60']

@pytest.fixture
def ek60_cal_chunks_path(test_path):
    return test_path['EK60_CAL_CHUNKS']

@pytest.fixture
def ek80_path(test_path):
    return test_path['EK80']


@pytest.fixture
def ek80_cal_path(test_path):
    return test_path['EK80_CAL']


@pytest.fixture
def ek80_ext_path(test_path):
    return test_path['EK80_EXT']


@pytest.mark.integration
def test_compute_Sv_returns_water_level(ek60_path):

    # get EchoData object that has the water_level variable under platform and compute Sv of it
    ed = ep.open_raw(ek60_path / "ncei-wcsd" / "Summer2017-D20170620-T011027.raw", "EK60")
    ds_Sv = ep.calibrate.compute_Sv(ed)

    # make sure the returned Dataset has water_level and throw an assertion error if the
    # EchoData object does not have water_level (just in case we remove it from the file
    # used in the future)
    assert 'water_level' in ed["Platform"].data_vars.keys()
    assert 'water_level' in ds_Sv.data_vars


@pytest.mark.integration
def test_compute_Sv_ek60_echoview(ek60_path):
    # constant range_sample
    ek60_raw_path = str(
        ek60_path.joinpath('DY1801_EK60-D20180211-T164025.raw')
    )
    ek60_echoview_path = ek60_path.joinpath('from_echoview')

    # Convert file
    echodata = ep.open_raw(ek60_raw_path, sonar_model='EK60')

    # Calibrate to get Sv
    ds_Sv = ep.calibrate.compute_Sv(echodata)

    # Compare with EchoView outputs
    channels = []
    for freq in [18, 38, 70, 120, 200]:
        fname = str(
            ek60_echoview_path.joinpath(
                'DY1801_EK60-D20180211-T164025-Sv%d.csv' % freq
            )
        )
        channels.append(
            pd.read_csv(fname, header=None, skiprows=[0]).iloc[:, 13:]
        )
    test_Sv = np.stack(channels)

    # Echoview data is shifted by 1 sample along range (missing the first sample)
    # TODO: resolve: pydevd warning: Computing repr of channels (list) was slow (took 0.29s)
    assert np.allclose(
        test_Sv[:, :, 7:],
        ds_Sv.Sv.isel(ping_time=slice(None, 10), range_sample=slice(8, None)),
        atol=1e-8
    )


@pytest.mark.integration
def test_compute_Sv_ek60_matlab(ek60_path):
    ek60_raw_path = str(
        ek60_path.joinpath('DY1801_EK60-D20180211-T164025.raw')
    )
    ek60_matlab_path = str(
        ek60_path.joinpath('from_matlab', 'DY1801_EK60-D20180211-T164025.mat')
    )

    # Convert file
    echodata = ep.open_raw(ek60_raw_path, sonar_model='EK60')

    # Calibrate to get Sv
    ds_Sv = ep.calibrate.compute_Sv(echodata)
    ds_TS = ep.calibrate.compute_TS(echodata)

    # Load matlab outputs and test

    # matlab outputs were saved using
    #   save('from_matlab/DY1801_EK60-D20180211-T164025.mat', 'data')
    ds_base = loadmat(ek60_matlab_path)

    def check_output(da_cmp, cal_type):
        # ds_base["data"]["pings"][0][0]["Sv"].shape = (1, 5)  [5 channels]
        for seq, ch in enumerate(ds_base["data"]["config"][0][0]["channelid"][0]):
            ep_vals = da_cmp.sel(channel=ch).squeeze().data[:, 8:]  # ignore the first 8 samples
            pyel_vals = ds_base['data']['pings'][0][0][cal_type][0, seq].T[:, 8:]
            assert np.allclose(pyel_vals, ep_vals)

    # Check Sv
    check_output(ds_Sv['Sv'], 'Sv')

    # Check TS
    check_output(ds_TS['TS'], 'Sp')


@pytest.mark.integration
def test_compute_Sv_ek60_duplicated_freq(ek60_path):

    # TODO: add comparison of actual values in this test

    ek60_raw_path = str(
        ek60_path.joinpath('DY1002_EK60-D20100318-T023008_rep_freq.raw')
    )

    # Convert file
    echodata = ep.open_raw(ek60_raw_path, sonar_model='EK60')

    # Calibrate to get Sv
    ds_Sv = ep.calibrate.compute_Sv(echodata)
    ds_TS = ep.calibrate.compute_TS(echodata)

    assert isinstance(ds_Sv, xr.Dataset)
    assert isinstance(ds_TS, xr.Dataset)


@pytest.mark.integration
def test_compute_Sv_azfp(azfp_path):
    azfp_01a_path = str(azfp_path.joinpath('17082117.01A'))
    azfp_xml_path = str(azfp_path.joinpath('17041823.XML'))
    azfp_matlab_Sv_path = str(
        azfp_path.joinpath('from_matlab', '17082117_matlab_Output_Sv.mat')
    )
    azfp_matlab_TS_path = str(
        azfp_path.joinpath('from_matlab', '17082117_matlab_Output_TS.mat')
    )

    # Convert to .nc file
    echodata = ep.open_raw(
        raw_file=azfp_01a_path, sonar_model='AZFP', xml_path=azfp_xml_path
    )

    # Calibrate using identical env params as in Matlab ParametersAZFP.m
    # AZFP Matlab code uses average temperature
    avg_temperature = echodata["Environment"]['temperature'].values.mean()

    env_params = {
        'temperature': avg_temperature,
        'salinity': 27.9,
        'pressure': 59,
    }

    ds_Sv = ep.calibrate.compute_Sv(echodata=echodata, env_params=env_params)
    ds_TS = ep.calibrate.compute_TS(echodata=echodata, env_params=env_params)

    # Load matlab outputs and test
    # matlab outputs were saved using
    #   save('from_matlab/17082117_matlab_Output.mat', 'Output')  # data variables
    #   save('from_matlab/17082117_matlab_Par.mat', 'Par')  # parameters

    def check_output(base_path, ds_cmp, cal_type):
        ds_base = loadmat(base_path)
        # print(f"ds_base = {ds_base}")
        cal_type_in_ds_cmp = {
            'Sv': 'Sv',
            'TS': 'TS',  # TS here is TS in matlab outputs
        }
        for fidx in range(4):  # loop through all freq
            assert np.all(
                ds_cmp.echo_range.isel(channel=fidx, ping_time=0).values[None, :]
                == ds_base['Output'][0]['Range'][fidx]
            )

            assert np.allclose(
                ds_cmp[cal_type_in_ds_cmp[cal_type]].isel(channel=fidx).values,
                ds_base['Output'][0][cal_type][fidx],
                atol=1e-13,
                rtol=0,
            )

    # Check Sv
    check_output(base_path=azfp_matlab_Sv_path, ds_cmp=ds_Sv, cal_type='Sv')

    # Check TS
    check_output(base_path=azfp_matlab_TS_path, ds_cmp=ds_TS, cal_type='TS')

def test_compute_Sv_offset_azfp(azfp_path):
    # Test frequency/pulse length combinations not in known Sv_offset dict
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(70000.0, 500) == 1.1
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(38000.0, 700) == 0.9
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(38000.0, 900) == 0.8
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(120000.0, 175) == 1.4
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(120000.0, 400) == 1.0
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(125000.0, 190) == 1.4
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(769000.0, 1000) == 0.3
    assert ep.calibrate.calibrate_azfp._calc_azfp_Sv_offset(769000.0, 150) == 1.4

    env_params = {
        'temperature': 20.,
        'salinity': 27.9,
        'pressure': 59,
    }

    #Check loading an ULS5 file that has and pulse length not in dictionary
    azfp_01a_path = str(azfp_path.joinpath('Sv_offset/23110713_2ping.01A'))
    azfp_xml_path = str(azfp_path.joinpath('Sv_offset/23110713.XML'))
    echodata = ep.open_raw(
        raw_file=azfp_01a_path, sonar_model='AZFP', xml_path=azfp_xml_path
    )

    chan = echodata["Sonar/Beam_group1"]["channel"]
    Sv_ext = xr.DataArray([0.4, 0.4, 0., 0.], dims=["channel"], coords={"channel": chan}, name="Sv_offset")
    ds_Sv = ep.calibrate.compute_Sv(echodata=echodata, env_params=env_params)
    assert_identical(ds_Sv["Sv_offset"], Sv_ext)

def test_compute_sv_azfp6_matlab(azfp6_path):
    azfp_asp_path = str(azfp6_path.joinpath('25040412_01A_2ping.azfp'))
    azfp_matlab_sv_path = str(
        azfp6_path.joinpath('from_matlab', '25040412_01A_2ping_sv.mat')
    )
    azfp_matlab_range_path = str(
        azfp6_path.joinpath('from_matlab', '25040412_01A_2ping_range.mat')
    )

    # convert to .nc file
    echodata = ep.open_raw(
        raw_file=azfp_asp_path, sonar_model='azfp6'
    )

    # calibrate using identical env params as in matlab parametersazfp.m
    # azfp matlab code uses average temperature
    env_params = {
        'temperature': 15,
        'salinity': 30,
        'pressure': 54.7,
    }

    ds_sv = ep.calibrate.compute_Sv(echodata=echodata, env_params=env_params)

    ds_base = loadmat(azfp_matlab_sv_path)
    ds_range = loadmat(azfp_matlab_range_path)

    assert np.allclose(
        ds_sv.echo_range.isel(channel=0, ping_time=0).values[None, :],
        ds_range['range'],
        atol=1e-13,
    )

    assert np.allclose(
        ds_sv["Sv"].isel(channel=0).values,
        ds_base["sv"],
        atol=1e-13,
    )



@pytest.mark.integration
def test_compute_Sv_ek80_CW_complex(ek80_path):
    """Test calibrate CW mode data encoded as complex samples."""
    ek80_raw_path = str(
        ek80_path.joinpath('ar2.0-D20201210-T000409.raw')
    )  # CW complex
    echodata = ep.open_raw(ek80_raw_path, sonar_model='EK80')
    ds_Sv = ep.calibrate.compute_Sv(
        echodata, waveform_mode='CW', encode_mode='complex'
    )
    assert isinstance(ds_Sv, xr.Dataset) is True
    ds_TS = ep.calibrate.compute_TS(
        echodata, waveform_mode='CW', encode_mode='complex'
    )
    assert isinstance(ds_TS, xr.Dataset) is True


@pytest.mark.integration
def test_compute_Sv_ek80_BB_complex(ek80_path):
    """Test calibrate BB mode data encoded as complex samples."""
    ek80_raw_path = str(
        ek80_path.joinpath('ar2.0-D20201209-T235955.raw')
    )  # CW complex
    echodata = ep.open_raw(ek80_raw_path, sonar_model='EK80')
    ds_Sv = ep.calibrate.compute_Sv(
        echodata, waveform_mode='BB', encode_mode='complex'
    )
    assert isinstance(ds_Sv, xr.Dataset) is True
    ds_TS = ep.calibrate.compute_TS(
        echodata, waveform_mode='BB', encode_mode='complex'
    )
    assert isinstance(ds_TS, xr.Dataset) is True


@pytest.mark.integration
def test_compute_Sv_ek80_CW_power_BB_complex(ek80_path):
    """
    Tests calibration in CW mode data encoded as power samples
    and calibration in BB mode data encoded as complex samples,
    while the file contains both CW power and BB complex samples.
    """
    ek80_raw_path = ek80_path / "Summer2018--D20180905-T033113.raw"
    ed = ep.open_raw(ek80_raw_path, sonar_model="EK80")
    ds_Sv = ep.calibrate.compute_Sv(
        ed, waveform_mode="CW", encode_mode="power"
    )
    assert isinstance(ds_Sv, xr.Dataset)
    ds_Sv = ep.calibrate.compute_Sv(
        ed, waveform_mode="BB", encode_mode="complex"
    )
    assert isinstance(ds_Sv, xr.Dataset)


@pytest.mark.integration
def test_compute_Sv_ek80_CW_complex_BB_complex(ek80_cal_path, ek80_path):
    """
    Tests calibration for file containing both BB and CW mode data
    with both encoded as complex samples.
    """
    ek80_raw_path = ek80_cal_path / "2018115-D20181213-T094600.raw"  # rx impedance / rx fs / tcvr type  # noqa: E501
    # ek80_raw_path = ek80_path / "D20170912-T234910.raw"  # rx impedance / rx fs / tcvr type
    # ek80_raw_path = ek80_path / "Summer2018--D20180905-T033113.raw"  # BB only, rx impedance / rx fs / tcvr type  # noqa: E501
    # ek80_raw_path = ek80_path / "ar2.0-D20201210-T000409.raw"  # CW only, rx impedance / rx fs / tcvr type  # noqa: E501
    # ek80_raw_path = ek80_path / "saildrone/SD2019_WCS_v05-Phase0-D20190617-T125959-0.raw"  # rx impedance / tcvr type  # noqa: E501
    # ek80_raw_path = ek80_path / "D20200528-T125932.raw"  # CW only,  WBT MINI, rx impedance / rx fs / tcvr type  # noqa: E501
    ed = ep.open_raw(ek80_raw_path, sonar_model="EK80")
    # ds_Sv = ep.calibrate.compute_Sv(
    #     ed, waveform_mode="CW", encode_mode="complex"
    # )
    # assert isinstance(ds_Sv, xr.Dataset)
    ds_Sv = ep.calibrate.compute_Sv(
        ed, waveform_mode="BB", encode_mode="complex"
    )
    assert isinstance(ds_Sv, xr.Dataset)


@pytest.mark.integration
def test_compute_Sv_combined_ed_ping_time_extend_past_time1(ek80_path):
    """
    Test computing combined Echodata object when ping time dimension in Beam group
    extends past time1 dimension in Environment group.
    The output Sv dataset should not have any NaN values within any of the time1
    variables derived from the Environment group. Additionally, the output Sv dataset
    should not contain the time1 dimension.
    """
    # Parse RAW files and combine Echodata objects
    raw_list = [
        ek80_path / "pifsc_saildrone/SD_TPOS2023_v03-Phase0-D20230530-T001150-0.raw",
        ek80_path / "pifsc_saildrone/SD_TPOS2023_v03-Phase0-D20230530-T002350-0.raw",
    ]
    ed_list = []
    for raw_file in raw_list:
        ed = ep.open_raw(raw_file, sonar_model="EK80")
        # Modify environment variables so that they are non-uniform across Echodata objects
        ed["Environment"]["acidity"].values = [np.random.uniform(low=7.9, high=8.1)]
        ed["Environment"]["salinity"].values = [np.random.uniform(low=34.0, high=35.0)]
        ed["Environment"]["temperature"].values = [np.random.uniform(low=25.0, high=26.0)]
        ed_list.append(ed)
    ed_combined = ep.combine_echodata(ed_list)

    # Compute Sv
    ds_Sv = ep.calibrate.compute_Sv(
        ed_combined,
        waveform_mode="CW",
        encode_mode="complex"
    )

    # Check that Sv doesn't have time1 coordinate
    assert "time1" not in ds_Sv.coords

    # Define environment related variables
    environment_related_variable_names = [
        "sound_absorption",
        "temperature",
        "salinity",
        "pH",
    ]

    # Iterate through vars
    for env_var_name in environment_related_variable_names:
        env_var = ds_Sv[env_var_name]
        # Check that no NaNs exist
        assert not np.any(np.isnan(env_var.data))


@pytest.mark.integration
@pytest.mark.parametrize(
    "raw_path, sonar_model, xml_path, waveform_mode, encode_mode",
    [
        ("17031001.01A", "AZFP", "17030815.XML", None, None),
        ("DY1801_EK60-D20180211-T164025.raw", "EK60", None, None, None),
        ("D20170912-T234910.raw", "EK80", None, "BB", "complex"),
        ("D20230804-T083032.raw", "EK80", None, "CW", "complex"),
        ("Summer2018--D20180905-T033113.raw", "EK80", None, "CW", "power")
    ]
)
def test_check_echodata_backscatter_size(
    raw_path,
    sonar_model,
    xml_path,
    waveform_mode,
    encode_mode,
    recwarn,
    azfp_path,
    ek60_path,
    ek80_path
):
    """Tests for _check_echodata_backscatter_size warning."""
    # Parse Echodata Object
    if sonar_model == "AZFP":
        ed = ep.open_raw(
            raw_file=azfp_path / raw_path,
            sonar_model=sonar_model,
            xml_path=azfp_path / xml_path,
        )
    elif sonar_model == "EK60":
        ed = ep.open_raw(
            raw_file=ek60_path / raw_path,
            sonar_model=sonar_model,
        )
    else: # EK80
        ed = ep.open_raw(
            raw_file=ek80_path / raw_path,
            sonar_model=sonar_model,
        )

    # Compute environment parameters if AZFP
    env_params = None
    if sonar_model == "AZFP":
        avg_temperature = ed["Environment"]['temperature'].values.mean()
        env_params = {
            'temperature': avg_temperature,
            'salinity': 27.9,
            'pressure': 59,
        }

    # Create calibration object
    cal_obj = ep.calibrate.api.CALIBRATOR[ed.sonar_model](
        ed,
        env_params=env_params,
        cal_params=None,
        ecs_file=None,
        waveform_mode=waveform_mode,
        encode_mode=encode_mode,
    )

    # Replace Beam Group 1 with a mock Dataset with a large (more than 2 GB)
    # backscatter_r array
    if sonar_model == "EK80" and encode_mode == "complex":
        cal_obj.echodata[cal_obj.ed_beam_group] = xr.Dataset(
            {
                "backscatter_r": (
                    ("channel", "beam", "ping_time", "range_sample"),
                    da.random.random((3, 4, 100000, 1000)),
                ),
                "backscatter_i": (
                    ("channel", "beam", "ping_time", "range_sample"),
                    da.random.random((3, 4, 100000, 1000)).astype(np.complex128),
                )
            }
        )
    elif sonar_model == "EK80" and encode_mode == "power":
        cal_obj.echodata[cal_obj.ed_beam_group] = xr.Dataset(
            {
                "backscatter_r": (
                    ("channel", "ping_time", "range_sample"),
                    da.random.random((3, 100000, 1000))
                )
            }
        )
    elif sonar_model in ["EK60", "AZFP"]:
        cal_obj.echodata["Sonar/Beam_group1"] = xr.Dataset(
            {
                "backscatter_r": (
                    ("channel", "ping_time", "range_sample"),
                    da.random.random((3, 100000, 1000))
                )
            }
        )

    # Run Backscatter Size check
    cal_obj._check_echodata_backscatter_size()

    # Check that warning message is called
    warning_message = (
        "The Echodata backscatter variables are large and can cause memory issues. "
        "Consider modifying the workflow that uses compute_Sv as below: "
        "Prior to `compute_Sv` run `echodata.chunk(CHUNK_DICTIONARY) "
        "and after `compute_Sv` run `ds_Sv.to_zarr(ZARR_STORE, compute=True)`. "
        "This will ensure that the computation is lazily evaluated, "
        "with the results stored directly in a Zarr store on disk, rather then in memory."
    )
    assert any(warning_message == str(record.message) for record in recwarn)


@pytest.mark.integration
def test_fm_equals_bb(ek80_path):
    """Check that waveform_mode='BB' and waveform_mode='FM' result in the same Sv/TS."""
    # Open Raw and Compute both Sv and both TS
    ed = ep.open_raw(ek80_path / "D20170912-T234910.raw", sonar_model = "EK80")
    ds_Sv_bb = ep.calibrate.compute_Sv(ed, waveform_mode="BB", encode_mode="complex")
    ds_Sv_fm = ep.calibrate.compute_Sv(ed, waveform_mode="FM", encode_mode="complex")
    ds_TS_bb = ep.calibrate.compute_TS(ed, waveform_mode="BB", encode_mode="complex")
    ds_TS_fm = ep.calibrate.compute_TS(ed, waveform_mode="FM", encode_mode="complex")

    # Check that they are equal
    assert ds_Sv_bb.equals(ds_Sv_fm)
    assert ds_TS_bb.equals(ds_TS_fm)


@pytest.mark.integration
def test_calibrate_ek60_chunks(ek60_cal_chunks_path):
    """
    Tests that the correct chunks are generated in the intermediate 'get_vend_cal_params_power'
    output and in the final 'compute_Sv' output.
    """
    # Lazy-load the Zarr stores
    ed = ep.open_converted(ek60_cal_chunks_path / "ed_ek60_chunk_test.zarr", chunks={})
    beam = xr.open_zarr(ek60_cal_chunks_path / "beam_ek60_chunk_test.zarr", chunks={})
    vend = xr.open_zarr(ek60_cal_chunks_path / "vend_ek60_chunk_test.zarr", chunks={})

    # Get gain correction parameters stored in the Vendor_specific group
    da_param = get_vend_cal_params_power(beam=beam, vend=vend, param="gain_correction")

    # Check that only two dimensions (and coords) exist: channel and ping time
    assert len(da_param.dims) == 2
    assert len(da_param.coords) == 2
    assert "channel" in da_param.dims
    assert "ping_time" in da_param.dims

    # Check that only one large chunk exists per dimension
    for chunk in da_param.chunks:
        assert len(chunk) == 1

    # Compute Sv
    ds_Sv = ep.calibrate.compute_Sv(ed)

    # Check that backscatter_r and Sv chunks are equal
    assert ed["Sonar/Beam_group1"]["backscatter_r"].chunks == ds_Sv["Sv"].chunks


@pytest.mark.unit
@pytest.mark.parametrize("quantity", ["Sv", "TS"])
@pytest.mark.parametrize("source_file", ["test-data.raw", None])
def test_calibrated_strings_roundtrip(tmp_path, monkeypatch, recwarn, quantity, source_file):
    from echopype.calibrate import api

    class SyntheticEchoData(dict):
        sonar_model = "EK60"
        converted_raw_path = None

    class SyntheticCalibrator:
        def __init__(self, *args, **kwargs):
            pass

        def _check_echodata_backscatter_size(self):
            pass

        def compute_Sv(self):
            return calibrated.rename({"backscatter": "Sv"})

        def compute_TS(self):
            return calibrated.rename({"backscatter": "TS"})

    calibrated = xr.Dataset(
        {
            "backscatter": (("channel", "ping_time", "range_sample"), np.ones((2, 2, 1), dtype="f4")),
            "echo_range": ("range_sample", [1.0]),
        },
        coords={
            "channel": ["ch α", "ch B"],
            "ping_time": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]"),
            "range_sample": [0],
        },
    )
    echodata = SyntheticEchoData(Platform=xr.Dataset())
    echodata.source_file = source_file
    monkeypatch.setitem(api.CALIBRATOR, "EK60", SyntheticCalibrator)
    result = getattr(api, f"compute_{quantity}")(echodata)

    path = tmp_path / "calibrated.zarr"
    result.chunk({"channel": 1}).to_zarr(path, consolidated=False, zarr_format=3)
    with xr.open_zarr(path, consolidated=False) as restored:
        assert restored.channel.dtype.kind in ("O", "T")
        assert restored.source_filenames.dtype.kind in ("O", "T")
        np.testing.assert_array_equal(restored.channel, calibrated.channel)
        np.testing.assert_array_equal(
            restored.source_filenames, [source_file or "SOURCE FILE NOT IDENTIFIED"]
        )
        np.testing.assert_array_equal(restored.ping_time, calibrated.ping_time)
        np.testing.assert_array_equal(restored[quantity], calibrated.backscatter)
        assert restored[quantity].dtype == calibrated.backscatter.dtype
    assert not any(type(warning.message).__name__ == "UnstableSpecificationWarning" for warning in recwarn)

    path = tmp_path / "calibrated.nc"
    result.to_netcdf(path)
    with xr.open_dataset(path) as restored:
        assert_identical(restored, result)
