import numpy as np
import xarray as xr


def _compute_power_from_complex_signal(
    signal: xr.DataArray,
    z_et,
    z_er,
) -> xr.DataArray:
    """Calculate received electrical power from sector-level complex samples.

    The input is expected to retain the ``beam`` dimension. The function
    averages over transducer sectors internally before converting the
    complex signal to received electrical power.

    Equivalent to CRIMAC ``calcPower`` for positive real impedances.
    The impedance parameters are in ohms; the result is in watts.
    """
    prx = _compute_complex_power(
        normalized_spectrum=signal.mean(dim="beam"),
        n_beams=signal.sizes["beam"],
        z_et=z_et,
        z_er=z_er,
    )

    # Represent missing and nonpositive power as NaN.
    prx = prx.where(prx > 0, np.nan)
    prx.name = "received_power"

    return prx


def _compute_complex_power(
    normalized_spectrum: np.ndarray,
    n_beams: int,
    z_et: float,
    z_er: float,
):
    """Convert sector-averaged complex voltage to received electrical power.

    n_beams is the number of transducer sectors, z_et is the transducer
    impedance and z_er is the transceiver impedance (ohms). The expression
    is the EK80 power equation for positive real
    impedances; it also serves the spectral processing routines.
    """
    impedance_factor = (np.abs(z_er + z_et) / np.abs(z_er)) ** 2 / np.abs(z_et)

    return n_beams * (np.abs(normalized_spectrum) / (2 * np.sqrt(2))) ** 2 * impedance_factor
