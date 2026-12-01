"""Calibration workflow and preparation registries"""

from functools import partial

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
    ("Sv", "Ex60", "CW", "power"): partial(_cal_power_samples_simrad, cal_type="Sv"),
    ("Sp", "Ex60", "CW", "power"): partial(_cal_power_samples_simrad, cal_type="Sp"),
    ("Sv", "Ex80", "CW", "power"): partial(_cal_power_samples_simrad, cal_type="Sv"),
    ("Sp", "Ex80", "CW", "power"): partial(_cal_power_samples_simrad, cal_type="Sp"),
    ("Sv", "Ex80", "CW", "complex"): partial(_cal_complex_samples, cal_type="Sv"),
    ("Sp", "Ex80", "CW", "complex"): partial(_cal_complex_samples, cal_type="Sp"),
    ("Sv", "Ex80", "FM", "complex"): partial(_cal_complex_samples, cal_type="Sv"),
    ("Sp", "Ex80", "FM", "complex"): partial(_cal_complex_samples, cal_type="Sp"),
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


def resolve_workflow(cal_type, sonar_model, model_family, waveform_mode, encode_mode):
    """Select the workflow for the requested product and acquisition configuration."""
    if model_family in ("Ex60", "AZFP"):
        waveform_mode, encode_mode = "CW", "power"

    key = (cal_type, model_family, waveform_mode, encode_mode)
    if key not in WORKFLOW_REGISTRY:
        raise ValueError(
            f"{cal_type} computation is not supported for {sonar_model} "
            f"with {waveform_mode}/{encode_mode} data."
        )
    return WORKFLOW_REGISTRY[key]
