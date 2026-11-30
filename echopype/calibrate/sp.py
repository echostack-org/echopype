import numpy as np


def _sp_simrad_power(beam, cal_params, wavelength, spreading_loss, absorption_loss):
    """Apply the EK60/EK80 power-sample Sp equation.

    The result is uncompensated point scattering strength; target-level beam
    compensation is performed separately. Both losses use TVG-modified range.
    """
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
    """Apply the EK80 complex-sample Sp equation.

    Received power is linear (W), gain is in dB, and the spreading and
    absorption losses use the selected TVG range. No target beam compensation
    is applied here.
    """
    out = (
        10 * np.log10(prx)
        + 2 * spreading_loss
        + absorption_loss
        - 10 * np.log10(wavelength**2 * transmit_power / (16 * np.pi**2))
        - 2 * gain
    )
    return out


def _sp_asl_power(EL, SL, spreading_loss, absorption_loss):
    """Apply the AZFP point-scattering equation.

    GU-100-AZFP-01-R50 Operator's Manual, Appendix G, Eq. (10), called TS
    in the manual. Sp and Sv use different AZFP range calculations.
    """
    # eq.(10), called TS in the AZFP manual
    out = EL - SL + 2 * spreading_loss + absorption_loss
    return out
