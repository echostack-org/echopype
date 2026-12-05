import numpy as np
import pytest
import xarray as xr

from echopype.tests.echodata.utils import get_mock_echodata


@pytest.fixture
def synthetic_depth_dataset():
    return xr.Dataset(
        {"echo_range": (("channel", "ping_time", "range_sample"), [[[0.0, 0.5, 1.0]]])},
        coords={"channel": ["demo"], "ping_time": [np.datetime64("2024-07-04T12:00:00")]},
    )


@pytest.fixture
def mock_ek80_echodata(synthetic_depth_dataset):
    ed = get_mock_echodata(sonar_model="EK80")
    ed["Sonar"] = ed["Sonar"].assign(beam_group=("beam_group", ["Beam_group1"]))
    ed["Sonar/Beam_group1"] = ed["Sonar/Beam_group1"].assign_coords(
        channel=synthetic_depth_dataset.channel
    )
    return ed
