"""Volume backscattering strength (Sv) calibration equations.

Adapted from the original Echopype calibration methods in
calibrate_ek.py and calibrate_azfp.py.
"""

import numpy as np


def _sv_simrad_power(
    beam, cal_params, env_params, wavelength, tau_effective, spreading_loss, absorption_loss
):
    """Calibrate power data from EK60 and EK80 to obtain Sv."""
    # Calc gain
    CSv = (
        10 * np.log10(beam["transmit_power"])
        + 2 * cal_params["gain_correction"]
        + cal_params["equivalent_beam_angle"]
        + 10 * np.log10(wavelength**2 * tau_effective * env_params["sound_speed"] / (32 * np.pi**2))
    )

    # Calibration and echo integration
    out = (
        beam["backscatter_r"]  # has beam dim
        + spreading_loss
        + absorption_loss
        - CSv
        - 2 * cal_params["sa_correction"]
    )
    return out


def _sv_simrad_complex(
    prx,
    spreading_loss,
    absorption_loss,
    wavelength,
    transmit_power,
    sound_speed,
    gain,
    tau_effective,
    psifc,
):
    """Calibrate complex data from EK80 to obtain Sv.

    Received power is in W, gain and equivalent beam angle are in dB.
    The CW-specific Sa correction is applied separately.
    For Sv(f), use range-compensated spectral power and zero spreading loss.
    """
    out = (
        10 * np.log10(prx)
        + spreading_loss
        + absorption_loss
        - 10 * np.log10(wavelength**2 * transmit_power * sound_speed / (32 * np.pi**2))
        - 2 * gain
        - 10 * np.log10(tau_effective)
        - psifc
    )
    return out


def _sv_asl_power(EL, SL, spreading_loss, absorption_loss, env_params, beam, cal_params):
    """Calibrate AZFP power data to obtain Sv.

    Based on Appendix G of the GU-100-AZFP-01-R50 Operator's Manual.
    """
    # eq.(9)
    out = (
        EL
        - SL
        + spreading_loss
        + absorption_loss
        - 10
        * np.log10(
            0.5
            * env_params["sound_speed"]
            * beam["transmit_duration_nominal"]
            * cal_params["equivalent_beam_angle"]
        )
        + cal_params["Sv_offset"]
    )  # see p.90-91 for this correction to Sv
    return out
