"""Point scattering strength (Sp) calibration equations.

Adapted from the original Echopype calibration methods in
calibrate_ek.py and calibrate_azfp.py, where Sp was referred to as TS.
"""

import numpy as np


def _sp_simrad_power(beam, cal_params, wavelength, spreading_loss, absorption_loss):
    """Calibrate power data from EK60 and EK80 to obtain Sp."""
    # Calc gain
    CSp = (
        10 * np.log10(beam["transmit_power"])
        + 2 * cal_params["gain_correction"]
        + 10 * np.log10(wavelength**2 / (16 * np.pi**2))
    )

    # Calibration and echo integration
    out = beam["backscatter_r"] + spreading_loss * 2 + absorption_loss - CSp
    return out


def _sp_simrad_complex(prx, spreading_loss, absorption_loss, wavelength, transmit_power, gain):
    """Calibrate complex data from EK80 to obtain Sp."""
    out = (
        10 * np.log10(prx)
        + 2 * spreading_loss
        + absorption_loss
        - 10 * np.log10(wavelength**2 * transmit_power / (16 * np.pi**2))
        - 2 * gain
    )
    return out


def _sp_asl_power(EL, SL, spreading_loss, absorption_loss):
    """Calibrate AZFP power data to obtain Sp.

    Based on Appendix G of the GU-100-AZFP-01-R50 Operator's Manual.
    """
    # eq.(10)
    out = EL - SL + 2 * spreading_loss + absorption_loss
    return out
