"""Structured bound 3DGS splat character pipeline integrated into puppet-studio.

Shares upstream authoring concepts (workspaces, per-character manifests, interior RGB edge
inpainting, Laplacian heat-diffusion skinning, pre-bake visual gates, spatial defect tickets,
and distributed remote runners) while keeping Rust/Catchlight crates untouched.
"""
from .pipeline import (
    PIPELINE_FILE,
    SPLAT_STAGES,
    adopt_dagger_character,
    discover_splat_characters,
    init_splat_character,
    load_pipeline,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    save_pipeline,
)

__all__ = [
    "PIPELINE_FILE",
    "SPLAT_STAGES",
    "adopt_dagger_character",
    "discover_splat_characters",
    "init_splat_character",
    "load_pipeline",
    "mark_stage_done",
    "mark_stage_failed",
    "mark_stage_running",
    "save_pipeline",
]
