"""Shared Simrad acquisition-mode validation."""

import warnings


def normalize_waveform_mode(waveform_mode: str | None, *, stacklevel: int = 2):
    """Translate the deprecated BB spelling at the API boundary."""
    if waveform_mode == "BB":
        warnings.warn(
            "'BB' is deprecated and will be removed in a future release. Please use 'FM' instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return "FM"
    return waveform_mode


def check_input_args_combination(
    waveform_mode: str, encode_mode: str, pulse_compression: bool = None
) -> None:
    """
    Checks that the ``waveform_mode`` and ``encode_mode`` have
    the correct values and that the combination of input arguments are valid, without
    considering the actual data.

    Parameters
    ----------
    waveform_mode: str
        Type of transmit waveform
    encode_mode: str
        Type of encoded return echo data
    pulse_compression: bool
        States whether pulse compression should be used
    """

    if waveform_mode not in ["CW", "FM"]:
        raise ValueError("The input waveform_mode must be either 'CW' or 'FM'!")

    if encode_mode not in ["complex", "power"]:
        raise ValueError("The input encode_mode must be either 'complex' or 'power'!")

    # FM has complex data only, but CW can have complex or power data
    if (waveform_mode == "FM") and (encode_mode == "power"):
        raise ValueError(
            "Data from broadband ('FM') transmission must be recorded as complex samples"
        )

    # make sure that we have FM and complex inputs, if pulse compression is selected
    if pulse_compression is not None:
        if pulse_compression and ((waveform_mode != "FM") or (encode_mode != "complex")):
            raise RuntimeError(
                "Pulse compression can only be used with "
                "waveform_mode='FM' and encode_mode='complex'"
            )
