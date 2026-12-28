def _simrad_lobe_db(
    theta,
    phi,
    beamwidth_alongship,
    beamwidth_athwartship,
    coefficient,
):
    """Compute the empirical Simrad LOBE correction in dB.

    Angles are in degrees relative to the acoustic axis; beamwidths are full
    one-way half-power beamwidths in degrees. The coefficient is 3.0103 for
    a one-way gain correction or 6.0206 for two-way beam compensation.
    This empirical main-lobe approximation is shared with the CRIMAC gain
    correction described in calibrate._preparation._get_B_theta_phi_m.
    """
    fac_along = (theta / (beamwidth_alongship / 2)) ** 2
    fac_athwart = (phi / (beamwidth_athwartship / 2)) ** 2

    return coefficient * (fac_along + fac_athwart - 0.18 * fac_along * fac_athwart)
