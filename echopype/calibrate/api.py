import xarray as xr

from ..echodata import EchoData
from ._workflow import _compute_cal
from .ts import _compute_TS_from_Sp
from .ts_spectrum import _compute_TS_spectrum_from_Sp


def compute_Sv(echodata: EchoData, **kwargs) -> xr.Dataset:
    """
    Compute volume backscattering strength (Sv) from raw data.

    The calibration routine varies depending on the sonar type.
    Currently this operation is supported for the following ``sonar_model``:
    EK60, AZFP, EK80 (see Notes below for detail).

    Parameters
    ----------
    echodata : EchoData
        An `EchoData` object created by using `open_raw` or `open_converted`

    env_params : dict, optional
        Environmental parameters needed for calibration.
        Users can supply `"sound speed"` and `"absorption"` directly,
        or specify other variables that can be used to compute them,
        including `"temperature"`, `"salinity"`, and `"pressure"`.

        For EK60 and EK80 echosounders, by default echopype uses
        environmental variables stored in the data files.
        For AZFP echosounder, all environmental parameters need to be supplied.
        AZFP echosounders typically are equipped with an internal temperature
        sensor, and some are equipped with a pressure sensor, but automatically
        using these pressure data is not currently supported.

    cal_params : dict, optional
        Intrument-dependent calibration parameters.

        For EK60, EK80, and AZFP echosounders, by default echopype uses
        environmental variables stored in the data files.
        Users can optionally pass in custom values shown below.

        - for EK60 echosounder, allowed parameters include:
          `"sa_correction"`, `"gain_correction"`, `"equivalent_beam_angle"`
        - for AZFP echosounder, allowed parameters include:
          `"EL"`, `"DS"`, `"TVR"`, `"VTX0"`, `"equivalent_beam_angle"`, `"Sv_offset"`

        Passing in calibration parameters for other echosounders
        are not currently supported.

    waveform_mode : {"CW", "BB", "FM"}, optional
        Type of transmit waveform.
        Required only for data from the EK80 echosounder
        and not used with any other echosounder.

        - `"CW"` for narrowband transmission,
          returned echoes recorded either as complex or power/angle samples
        - `"FM"` for broadband transmission (legacy `"BB"` is deprecated),
          returned echoes recorded as complex samples

    encode_mode : {"complex", "power"}, optional
        Type of encoded return echo data.
        Required only for data from the EK80 echosounder
        and not used with any other echosounder.

        - `"complex"` for complex samples
        - `"power"` for power/angle samples, only allowed when
          the echosounder is configured for narrowband transmission

    assume_single_filter_time : boolean, optional
        If true, filter coefficients and decimation values will be used from the first
        filter time. If false, all filter times will be used.
        This can only be used for complex EK80 calibration.

    drop_last_hanning_zero: bool, default False
        If true, uses the pyEcholab implementation of dropping the hanning window's
        last index value (which is zero). Else, follows the CRIMAC implementation and
        keeps the last zero. This is here for CI test purposes.

    Returns
    -------
    xr.Dataset
        The calibrated Sv dataset, including calibration parameters
        and environmental variables used in the calibration operations.

    Notes
    -----
    The EK80 echosounder can be configured to transmit
    either broadband/frequency modulated (``waveform_mode="FM"``)
    or narrowband (``waveform_mode="CW"``) signals.
    When transmitting in broadband mode, the returned echoes are
    encoded as complex samples (``encode_mode="complex"``).
    When transmitting in narrowband mode, the returned echoes can be encoded
    either as complex samples (``encode_mode="complex"``)
    or as power/angle combinations (``encode_mode="power"``) in a format
    similar to those recorded by EK60 echosounders.

    The current calibration implemented for EK80 broadband complex data
    uses band-integrated Sv with the gain computed at the center frequency
    of the transmit signal.

    The returned xr.Dataset will contain the variable `water_level` from the
    EchoData object provided, if it exists. If `water_level` is not returned,
    it must be set using `EchoData.update_platform()`.
    """
    return _compute_cal(cal_type="Sv", echodata=echodata, **kwargs)


def compute_Sv_spectrum(
    echodata: EchoData,
    *,
    NFFT: int | None = None,
    window: str | tuple | float | None = "hann",
    window_duration: float | None = None,
    step_samples: int | None = None,
    range_step: float | None = None,
    ping_time_range: tuple | None = None,
    range_bounds: tuple[float, float] | None = None,
    **kwargs,
) -> xr.Dataset:
    """
    Compute frequency-dependent volume backscattering strength Sv(f)
    from broadband EK80 complex data.

    Parameters
    ----------
    echodata : EchoData
        EK80 FM complex data.
    window_duration : float, optional
        Analysis window duration in seconds, rounded to recorded samples.
        By default, use the next power of two in samples at or above four
        times the nominal transmit duration (CRIMAC defHanningWindow).
    window : str, tuple, float or None, default "hann"
        Symmetric SciPy window (``scipy.signal.get_window``, ``fftbins=False``).
        None selects a rectangular window. The window is RMS-normalized.
    step_samples : int, optional
        Window stride in recorded samples (default: half the window length).
        Cannot be specified together with range_step.
    range_step : float, optional
        Requested spacing between window centres in metres. Converted to the nearest
        positive sample stride for each channel and filter-time slice using its
        median finite positive sound speed. The actual spacing can vary by ping and
        is returned as range_step in the output dataset.
    ping_time_range : tuple, optional
        Inclusive start and end ping times (datetime-like). Only selected pings
        are pulse compressed and transformed.
    range_bounds : tuple of float, optional
        Inclusive minimum and maximum window-centre ranges in metres. Windows
        retain their full signal support. The original range grid is preserved;
        bins outside the bounds for individual pings are NaN.
    NFFT : int, optional
        FFT length, at least the window and full autocorrelation lengths.
        By default, use the window length when the autocorrelation fits,
        otherwise the next power of two satisfying both conditions.
        Output frequencies are native FFT bins within the transmit band, with
        spacing equal to the recorded sample rate divided by NFFT.
        Shorter signals are zero-padded to NFFT, increasing frequency sampling
        density but not spectral resolution.

    Returns
    -------
    xr.Dataset
        Sv_spectrum(channel, ping_time, range_bin, frequency), with echo_range
        and range_sample identifying window centres. Different channel grids
        are outer-aligned and unsupported frequencies are NaN.

    Notes
    -----
    Implements Andersen et al. (2024), Eqs. 29 and 31–37
    (https://doi.org/10.1111/2041-210X.14261). Uses vendor gain with the
    CRIMAC zero-angle correction for split-beam transducers, frequency-scaled
    equivalent beam angle and FG absorption. Incomplete
    windows are excluded. Custom gain, equivalent beam angle, ECS calibration
    and directly supplied absorption are not supported by this implementation.
    """
    cal_params = kwargs.get("cal_params") or {}
    env_params = kwargs.get("env_params") or {}
    if kwargs.get("ecs_file") is not None or any(
        cal_params.get(p) is not None for p in ("gain_correction", "equivalent_beam_angle")
    ):
        raise ValueError("Sv_spectrum currently requires vendor gain and equivalent beam angle.")
    if env_params.get("sound_absorption") is not None or env_params.get(
        "formula_absorption"
    ) not in (None, "FG"):
        raise ValueError("Sv_spectrum currently requires FG frequency-dependent absorption.")
    return _compute_cal(
        cal_type="Sv_spectrum",
        echodata=echodata,
        NFFT=NFFT,
        window=window,
        window_duration=window_duration,
        step_samples=step_samples,
        range_step=range_step,
        ping_time_range=ping_time_range,
        range_bounds=range_bounds,
        **kwargs,
    )


def compute_Sp(echodata: EchoData, **kwargs) -> xr.Dataset:
    """
    Compute point scattering strength (Sp) from raw data.

    For both CW and FM data, Sp is computed on the range grid. For CW it uses
    received power; for EK80 FM complex data it uses pulse-compressed power
    and calibration parameters evaluated at the centre frequency.
    For AZFP and AZFP6, this is the gridded quantity formerly returned by
    compute_TS, using the manufacturer's point-scattering range correction.

    Parameters
    ----------
    echodata : EchoData
        An EchoData object created by open_raw or open_converted.
    **kwargs
        Calibration and environmental parameters, waveform and encoding modes,
        and filter options as described in compute_Sv.

    Returns
    -------
    Sp : xr.Dataset
        Dataset containing point scattering strength (``Sp``) and the
        corresponding range (``echo_range``) in metres.
    """
    return _compute_cal(cal_type="Sp", echodata=echodata, **kwargs)


def compute_TS(
    source_Sp: xr.Dataset | EchoData | None = None,
    *,
    point_locations: xr.Dataset | None = None,
    **kwargs,
) -> xr.Dataset:
    """Compute target strength (TS) at individual target locations.

    Parameters
    ----------
    source_Sp : xr.Dataset
        Output of compute_Sp, containing Sp on the channel, ping_time and
        range_sample grid. EchoData input is no longer supported.
    point_locations : xr.Dataset
        Single-target locations with beam_comp_db in dB, such as the output
        of detect_single_targets(method="from_Sp"). Required.
    **kwargs
        Legacy calibration options are not supported. The echodata keyword
        is recognized only to provide a migration error.

    Returns
    -------
    xr.Dataset
        Target locations and uncompensated_TS, compensated_TS and beam_comp_db
        on (single_target, frequency_bin), with one bin at the nominal channel
        frequency per target.

    Notes
    -----
    TS is defined as 10 * log10(sigma_bs), where sigma_bs is the backscattering
    cross-section. See MacLennan et al. (2002),
    https://doi.org/10.1006/jmsc.2001.1158.
    For gridded point scattering strength, use compute_Sp instead.
    For broadband target spectra, use compute_Sp_spectrum and compute_TS_spectrum.
    """
    # Reject legacy calls with an explicit migration message.
    if "echodata" in kwargs or isinstance(source_Sp, EchoData):
        raise TypeError(
            "compute_TS(EchoData) is deprecated and no longer supported. "
            "Use compute_Sp(echodata, ...) for gridded point scattering strength, "
            "or compute_TS(ds_Sp, point_locations=...) for individual targets."
        )

    if kwargs:
        raise TypeError("Calibration options must be passed to compute_Sp(), not compute_TS().")
    if not isinstance(source_Sp, xr.Dataset):
        raise TypeError("compute_TS requires an Sp dataset from compute_Sp().")
    if point_locations is None:
        raise ValueError("point_locations must be provided when computing single-target TS.")
    return _compute_TS_from_Sp(source_Sp=source_Sp, point_locations=point_locations)


def compute_TS_spectrum(source_Sp: xr.Dataset) -> xr.Dataset:
    """Compute beam-compensated TS(f) from an Sp(f) target dataset.

    Parameters
    ----------
    source_Sp : xr.Dataset
        Output of compute_Sp_spectrum, containing Sp_spectrum and the
        frequency-dependent two-way beam_comp_db on the same target grid.

    Returns
    -------
    xr.Dataset
        Input target spectra and metadata with TS_spectrum added, retaining
        the (single_target, frequency_bin) grid of modern Sp(f) datasets. Targets
        without valid angular compensation have NaN TS(f). Raises ValueError
        if no target has a valid compensation. No pulse compression or FFT
        is repeated, and the input dataset is not modified.
    """
    if not isinstance(source_Sp, xr.Dataset):
        raise TypeError("compute_TS_spectrum requires a dataset from compute_Sp_spectrum().")
    return _compute_TS_spectrum_from_Sp(source_Sp)


def compute_Sp_spectrum(echodata: EchoData, **kwargs) -> xr.Dataset:
    """
    Compute broadband frequency-dependent point scattering strength, Sp(f),
    from EK80 broadband/FM complex data.

    Parameters
    ----------
    point_locations : xr.Dataset
        Locations of targets for which Sp(f) should be computed.
        Accepts detector output with ``channel``, ``ping_time``, and
        ``single_target_range`` for each ``single_target``.
        If ``target_range_min`` and ``target_range_max`` are
        provided, they define the target echo segment. Otherwise, the segment
        is built around ``single_target_range`` using ``NFFT`` and
        ``fraction_before_point_location``.

    NFFT : int, optional
        Number of FFT points. Defaults to 1024, increased to the next power of
        two if an explicit target gate is longer. An explicitly supplied NFFT
        must be at least the echo segment length. Output frequencies are native
        FFT bins in the transmit band, spaced by the recorded sample rate / NFFT.
        Shorter signals are zero-padded to NFFT, increasing frequency sampling
        density but not spectral resolution.

    fraction_before_point_location : float, default 0.25
        Fraction of the NFFT-length echo segment before the target location
        when no explicit range bounds are provided. Ignored when both bounds
        are supplied.

    window : str, tuple, float or None, default None
        Window passed directly to ``scipy.signal.get_window``. If ``None``,
        a rectangular/boxcar window is used.

    Returns
    -------
    xr.Dataset
        Dataset containing uncompensated Sp(f), target locations, raw split-beam
        angles and frequency-dependent two-way beam compensation (beam_comp_db)
        when available. For unsupported beam geometries or missing angular
        calibration, the beam compensation is NaN; Sp(f) remains usable.
        Spectra use (single_target, frequency_bin)
        with a physical frequency coordinate in Hz on both dimensions. Shorter
        frequency grids are padded with NaN, without interpolation.
    """
    return _compute_cal(cal_type="Sp_spectrum", echodata=echodata, **kwargs)
