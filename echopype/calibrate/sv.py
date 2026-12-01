import numpy as np


def _sv_simrad_power(
    beam, cal_params, env_params, wavelength, tau_effective, spreading_loss, absorption_loss
):
    """Apply the EK60/EK80 power-sample Sv equation.

    Spreading and absorption losses use the TVG-modified range. The
    equivalent two-way beam angle and Sa correction are in dB; tau_effective
    is the effective pulse duration in seconds.
    """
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
    """Apply the EK80 complex-sample Sv equation.

    Received power is linear (W), gain and equivalent beam angle are in dB.
    The caller applies the CW-specific Sa correction. For Sv(f), the caller
    supplies range-compensated spectral power and zero spreading loss.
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
    """Apply the AZFP Sv equation (GU-100-AZFP-01-R50 manual, Appendix G).

    Equation (9), with the frequency/pulse-dependent Sv_offset correction
    documented on pp. 90–91 of the manual.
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
