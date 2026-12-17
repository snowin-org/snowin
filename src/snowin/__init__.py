"""SnowIn: snow-focused SAR and InSAR analysis tools."""

from __future__ import annotations

from snowin.corrections import apply_phase_corrections
from snowin.phase_reference import (
    extract_station_contributors,
    reference_phase,
    reference_to_snow_free_mask,
)
from snowin.snow import (
    compute_guneriussen_dswe,
    compute_guneriussen_phase,
    compute_leinss_dswe,
    compute_leinss_phase,
    compute_oveisgharan_2026_dswe,
    compute_oveisgharan_2026_phase,
    compute_oveisgharan_dswe,
    compute_oveisgharan_phase,
)
from snowin.support import (
    build_support_dataset,
    compose_support_mask,
    summarize_support,
)
from snowin.temporal import accumulate_dswe

__version__ = "0.1.0"


__all__ = [
    "__version__",
    "accumulate_dswe",
    "apply_phase_corrections",
    "build_support_dataset",
    "compose_support_mask",
    "compute_guneriussen_dswe",
    "compute_guneriussen_phase",
    "compute_leinss_dswe",
    "compute_leinss_phase",
    "compute_oveisgharan_2026_dswe",
    "compute_oveisgharan_2026_phase",
    "compute_oveisgharan_dswe",
    "compute_oveisgharan_phase",
    "extract_station_contributors",
    "reference_phase",
    "reference_to_snow_free_mask",
    "summarize_support",
]
