import numpy as np
from scipy.interpolate import LinearNDInterpolator

# Common Sv_offset values for frequency > 38 kHz
SV_OFFSET_HF = {
    150: 1.4,
    200: 1.4,
    250: 1.3,
    300: 1.1,
    500: 0.8,
    700: 0.5,
    900: 0.3,
    1000: 0.3,
}
SV_OFFSET_LF = {
    500: 1.1,
    1000: 0.7,
}
SV_OFFSET = {
    38000.0: {**SV_OFFSET_LF},
    67000.0: {
        **SV_OFFSET_HF,
        500: 1.1,
    },
    120000.0: {
        **SV_OFFSET_HF,
        150: 1.4,
        250: 1.3,
    },
    125000.0: {
        **SV_OFFSET_HF,
        150: 1.4,
        250: 1.3,
    },
    130000.0: {
        **SV_OFFSET_HF,
        150: 1.4,
        250: 1.3,
    },
    200000.0: {
        **SV_OFFSET_HF,
        150: 1.4,
        250: 1.3,
    },
    417000.0: {
        **SV_OFFSET_HF,
    },
    455000.0: {
        **SV_OFFSET_HF,
        250: 1.3,
    },
    769000.0: {
        **SV_OFFSET_HF,
        150: 1.4,
    },
}


def _calc_azfp_Sv_offset(
    frequency: float | int,
    pulse_length: float | int,
) -> float:
    """

    Based on code provided by @IanTBlack

    Linearly interpolate an SV offset for a given pulse length and frequency.
    The predefined offsets used in this function can be found in Table 3 of
    the AZFP Operator's Manual.

    :param pulse_length: A pulse length value (in microseconds) from an
        AZFP config file for a given frequency channel.
    :param frequency: The AZFP frequency channel.
    :return: Either the known Sv offset if it is predefined, or an interpolated
        value for less common pulse lengths.
    """

    pulse_length = int(pulse_length)  # Convert to an integer for consistency.
    frequency = int(frequency)

    # Check if the specified freq is known values
    if frequency in SV_OFFSET.keys() and pulse_length in SV_OFFSET[frequency]:
        return SV_OFFSET[frequency][pulse_length]

    # convert dict to a grid
    xs, ys, zs = [], [], []
    for x_val, inner in SV_OFFSET.items():  # frequencies
        for y_val, z_val in inner.items():  # phases
            xs.append(x_val)
            ys.append(y_val)
            zs.append(z_val)  # known offsets
    xs, ys, zs = np.array(xs), np.array(ys), np.array(zs)
    points = np.column_stack([xs, ys])
    interp = LinearNDInterpolator(points, zs)
    zq = interp(frequency, pulse_length)

    # Check if outside of calibration grid
    if np.isnan(zq):
        raise ValueError(
            f"Pulse lengths less than 150 or greater than 1000 usecs for {frequency}Hz "
            "are not supported. Set cal_params={'Sv_offset' : VALUES} "
            "to provide your own Sv_offset."
        )

    return np.round(zq, 1)
