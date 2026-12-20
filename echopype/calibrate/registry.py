"""Calibration workflow and preparation registries"""

import warnings
from functools import partial

from ..instruments.simrad.validation import check_input_args_combination
from ._preparation import prepare_azfp, prepare_ek60, prepare_ek80
from ._processing import (
    _cal_complex_samples,
    _cal_complex_samples_f,
    _cal_complex_samples_sv_spectrum,
    _cal_power_samples_asl,
    _cal_power_samples_simrad,
)

# Product, instrument family, waveform, encoding
WORKFLOW_REGISTRY = {
    ("Sv", "Ex60", "CW", "power"): partial(
        _cal_power_samples_simrad, cal_type="Sv", range_mode="corrected"
    ),
    ("Sp", "Ex60", "CW", "power"): partial(
        _cal_power_samples_simrad, cal_type="Sp", range_mode="corrected"
    ),
    ("Sv", "Ex80", "CW", "power"): partial(
        _cal_power_samples_simrad, cal_type="Sv", range_mode="corrected"
    ),
    ("Sp", "Ex80", "CW", "power"): partial(
        _cal_power_samples_simrad, cal_type="Sp", range_mode="corrected"
    ),
    ("Sv", "Ex80", "CW", "complex"): partial(
        _cal_complex_samples, cal_type="Sv", range_mode="corrected"
    ),
    ("Sp", "Ex80", "CW", "complex"): partial(
        _cal_complex_samples, cal_type="Sp", range_mode="geometric"
    ),
    ("Sv", "Ex80", "FM", "complex"): partial(
        _cal_complex_samples, cal_type="Sv", range_mode="geometric"
    ),
    ("Sp", "Ex80", "FM", "complex"): partial(
        _cal_complex_samples, cal_type="Sp", range_mode="geometric"
    ),
    ("Sv_spectrum", "Ex80", "FM", "complex"): _cal_complex_samples_sv_spectrum,
    ("Sp_spectrum", "Ex80", "FM", "complex"): _cal_complex_samples_f,
    ("Sv", "AZFP", "CW", "power"): partial(_cal_power_samples_asl, cal_type="Sv"),
    ("Sp", "AZFP", "CW", "power"): partial(_cal_power_samples_asl, cal_type="Sp"),
}

PREPARATION_REGISTRY = {
    "Ex60": prepare_ek60,
    "Ex80": prepare_ek80,
    "AZFP": prepare_azfp,
}


def resolve_workflow(
    cal_type, sonar_model, model_family, waveform_mode, encode_mode, assume_single_filter_time=None
):
    """Validate calibration options and select the supported workflow."""
    # Check on waveform_mode, encode_mode inputs, and assumption on single filter time
    if sonar_model == "EK80":
        if waveform_mode is None or encode_mode is None:
            raise ValueError("waveform_mode and encode_mode must be specified for EK80 calibration")
        check_input_args_combination(waveform_mode=waveform_mode, encode_mode=encode_mode)
    elif sonar_model in ("EK60", "AZFP", "AZFP6"):
        if waveform_mode is not None and waveform_mode != "CW":
            warnings.warn(
                "This sonar model transmits only narrowband signals (waveform_mode='CW'). "
                "Calibration will be in CW mode",
                category=UserWarning,
            )
        if encode_mode is not None and encode_mode != "power":
            warnings.warn(
                "This sonar model only record data as power or power/angle samples "
                "(encode_mode='power'). Calibration will be done on the power samples.",
                category=UserWarning,
            )

    # Check that assume_single_filter_time is correctly passed in.
    if (
        sonar_model != "EK80" or encode_mode != "complex"
    ) and assume_single_filter_time is not None:
        raise ValueError("assume_single_filter_time can only be used on complex EK80 data.")

    if model_family in ("Ex60", "AZFP"):
        waveform_mode, encode_mode = "CW", "power"

    key = (cal_type, model_family, waveform_mode, encode_mode)
    if key not in WORKFLOW_REGISTRY:
        raise ValueError(
            f"{cal_type} computation is not supported for {sonar_model} "
            f"with {waveform_mode}/{encode_mode} data."
        )
    return WORKFLOW_REGISTRY[key]
