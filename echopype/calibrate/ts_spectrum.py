"""Frequency-dependent target strength (TS(f)) computation from Sp(f)."""

import numpy as np
import xarray as xr

from ..utils.prov import echopype_prov_attrs


def _normalize_spectral_targets(point_locations: xr.Dataset) -> xr.Dataset:
    """Validate target locations and provide target identifiers if absent."""
    if point_locations is None:
        raise ValueError("A target spectrum requires a point_locations dataset.")
    if "single_target" not in point_locations.dims:
        raise ValueError("point_locations must use the 'single_target' dimension.")
    if not point_locations.get_index("single_target").is_unique:
        raise ValueError("single_target identifiers must be unique.")
    for name in ("channel", "ping_time", "single_target_range"):
        if name not in point_locations or point_locations[name].dims != ("single_target",):
            raise ValueError(f"point_locations must contain '{name}' with one value per target.")
    if "single_target" not in point_locations.coords:
        point_locations = point_locations.assign_coords(
            single_target=np.arange(point_locations.sizes["single_target"])
        )
    return point_locations


def _compute_TS_spectrum_from_Sp(source_Sp: xr.Dataset) -> xr.Dataset:
    """Apply stored two-way beam compensation without repeating spectral processing."""
    for name in ("Sp_spectrum", "beam_comp_db"):
        if name not in source_Sp:
            raise ValueError(f"source_Sp must contain '{name}'.")

    sp = source_Sp["Sp_spectrum"]
    correction = source_Sp["beam_comp_db"]
    if set(sp.dims) != {"single_target", "frequency_bin"}:
        raise ValueError("Sp_spectrum must contain target and frequency dimensions.")
    if "frequency" not in sp.coords or sp["frequency"].dims != ("single_target", "frequency_bin"):
        raise ValueError("frequency must be a coordinate on single_target and frequency_bin.")
    if set(correction.dims) != set(sp.dims):
        raise ValueError("beam_comp_db must have the same dimensions as Sp_spectrum.")
    if not bool((np.isfinite(sp) & np.isfinite(correction)).any()):
        raise ValueError("No valid split-beam compensation is available for TS_spectrum.")

    ts = (sp + correction.where(np.isfinite(correction))).assign_attrs(
        {**sp.attrs, "long_name": "Frequency-dependent target strength spectrum (TS(f) re 1 m^2)"}
    )
    return source_Sp.assign(TS_spectrum=ts).assign_attrs(
        **echopype_prov_attrs(process_type="processing"),
        processing_function="calibrate.compute_TS_spectrum",
    )
