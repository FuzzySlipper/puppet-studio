"""Per-character splat pipeline manifest (`splat_pipeline.json`), recipes, and workspace discovery."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

PIPELINE_FILE = "splat_pipeline.json"
SPLAT_STAGES = ("source", "rig", "prep", "bake", "export")

DEFAULT_RECIPE: dict[str, Any] = {
    "height_m": 1.78,
    "voxel_size": 0.008,
    "skin_smooth": 0.85,
    "inpaint_alpha_thresh": 230,
    "inpaint_radius_px": 12.0,
    "seed_count": 200000,
    "shell_reach_m": 0.025,
    "shell_voxel": 0.003,
    "loose_bones": ["LeftHand", "RightHand"],
    "loose_factor": 2.4,
    "bake_mode": "fast",  # "fast" (72-frame r0, 10k steps) or "r1" (315-frame r1, 15k steps)
    "bake_steps_fast": 10000,
    "bake_steps_r1": 15000,
    "bake_cap": 400000,
    "normal_init": True,
    "gpu_host": "gpu-lab",
    "clips_dir": None,
    "export_target": None,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_stages() -> dict[str, dict[str, Any]]:
    return {
        st: {
            "status": "pending",
            "host": None,
            "started_at": None,
            "finished_at": None,
            "seconds": None,
            "metrics": {},
            "artifacts": {},
            "error": None,
        }
        for st in SPLAT_STAGES
    }


def load_pipeline(char_dir: Path) -> dict[str, Any]:
    path = Path(char_dir) / PIPELINE_FILE
    if not path.exists():
        raise FileNotFoundError(f"No {PIPELINE_FILE} in {char_dir}; run `puppet-studio splat init` or `adopt` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_pipeline(char_dir: Path, doc: dict[str, Any]) -> Path:
    char_dir = Path(char_dir)
    char_dir.mkdir(parents=True, exist_ok=True)
    doc["updated_at"] = _now_iso()
    path = char_dir / PIPELINE_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def init_splat_character(
    char_dir: Path,
    *,
    name: str | None = None,
    source_mesh: Path | None = None,
    r0_data: Path | None = None,
    r1_data: Path | None = None,
    reference_splat: Path | None = None,
    template_joints: Path | None = None,
    clips_dir: Path | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    project_profile: str | None = None,
) -> dict[str, Any]:
    """Create or update a splat character workspace with an explicit recipe & stage manifest."""
    char_dir = Path(char_dir).resolve()
    char_dir.mkdir(parents=True, exist_ok=True)

    recipe = dict(DEFAULT_RECIPE)
    if clips_dir is not None:
        recipe["clips_dir"] = str(Path(clips_dir).resolve())
    if recipe_overrides:
        recipe.update({k: v for k, v in recipe_overrides.items() if v is not None})

    inputs = {
        "source_mesh": str(Path(source_mesh).resolve()) if source_mesh else None,
        "r0_data": str(Path(r0_data).resolve()) if r0_data else None,
        "r1_data": str(Path(r1_data).resolve()) if r1_data else None,
        "reference_splat": str(Path(reference_splat).resolve()) if reference_splat else None,
        "template_joints": str(Path(template_joints).resolve()) if template_joints else None,
    }

    stages = _empty_stages()
    if inputs["source_mesh"] and (inputs["r0_data"] or inputs["r1_data"]):
        stages["source"]["status"] = "done"
        stages["source"]["finished_at"] = _now_iso()
        stages["source"]["artifacts"] = {k: v for k, v in inputs.items() if v}

    doc: dict[str, Any] = {
        "schema_version": 1,
        "kind": "splat-character",
        "id": name or char_dir.name,
        "project_profile": project_profile,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "inputs": inputs,
        "recipe": recipe,
        "stages": stages,
    }
    save_pipeline(char_dir, doc)
    return doc


def adopt_dagger_character(
    char_dir: Path,
    dagger_dir: Path,
    *,
    template_joints: Path | None = None,
    clips_dir: Path | None = None,
    bake_mode: str = "fast",
    gpu_host: str = "gpu-lab",
) -> dict[str, Any]:
    """Adopt an existing `dagger-characters/<id>` folder without duplicating gigabytes of frames."""
    dagger_dir = Path(dagger_dir).resolve()
    if not dagger_dir.is_dir():
        raise FileNotFoundError(f"Dagger character directory not found: {dagger_dir}")

    # Locate clay/mesher source mesh
    mesh_candidates = [
        dagger_dir / "02-guide/wip/mesh-tripo/model.glb",
        dagger_dir / "02-guide/wip/mesh-clay/model.glb",
        dagger_dir / "02-guide/scaffold/scaffold.glb",
    ]
    source_mesh = next((p for p in mesh_candidates if p.exists()), None)

    # Locate r0 (`bake/data`) and r1 (`bake/r1-data`) training datasets under work/
    r0_data = None
    r1_data = None
    ref_splat = None
    work_dir = dagger_dir / "work"
    if work_dir.is_dir():
        for bake_dir in sorted(work_dir.glob("*/*/bake")):
            if (bake_dir / "data/cameras.npz").exists() and r0_data is None:
                r0_data = bake_dir / "data"
            if (bake_dir / "r1-data/cameras.npz").exists() and r1_data is None:
                r1_data = bake_dir / "r1-data"
            if (bake_dir / "r1/splat.npz").exists() and ref_splat is None:
                ref_splat = bake_dir / "r1/splat.npz"
            elif (bake_dir / "r0/splat.npz").exists() and ref_splat is None:
                ref_splat = bake_dir / "r0/splat.npz"

    # Locate clips directory (character's own or shared 385 Mixamo clips)
    if clips_dir is None:
        own_clips = dagger_dir / "09-game/bound/clips"
        shared_clips = dagger_dir.parent / "385/09-game/bound/clips"
        if (own_clips / "walking.json").exists():
            clips_dir = own_clips
        elif (shared_clips / "walking.json").exists():
            clips_dir = shared_clips

    # Default pose-locked template joints if available beside dev checkout
    if template_joints is None:
        default_tj = Path("/home/agent/dev/asset-pipeline/live-evidence/animated-rest-pose-20261123-r01/joints.json")
        if default_tj.exists():
            template_joints = default_tj

    return init_splat_character(
        char_dir,
        name=dagger_dir.name,
        source_mesh=source_mesh,
        r0_data=r0_data,
        r1_data=r1_data,
        reference_splat=ref_splat,
        template_joints=template_joints,
        clips_dir=clips_dir,
        project_profile="rusty-dagger",
        recipe_overrides={
            "bake_mode": bake_mode,
            "gpu_host": gpu_host,
            "export_target": str((dagger_dir / "09-game/bound/playable").resolve()),
        },
    )


def mark_stage_running(char_dir: Path, stage: str, *, host: str = "local") -> dict[str, Any]:
    doc = load_pipeline(char_dir)
    st = doc["stages"][stage]
    st["status"] = "running"
    st["host"] = host
    st["started_at"] = _now_iso()
    st["finished_at"] = None
    st["error"] = None
    save_pipeline(char_dir, doc)
    return doc


def mark_stage_done(
    char_dir: Path,
    stage: str,
    *,
    host: str = "local",
    seconds: float | None = None,
    metrics: dict[str, Any] | None = None,
    artifacts: dict[str, str] | None = None,
    invalidate_downstream: bool = True,
) -> dict[str, Any]:
    doc = load_pipeline(char_dir)
    st = doc["stages"][stage]
    st["status"] = "done"
    st["host"] = host
    st["finished_at"] = _now_iso()
    if seconds is not None:
        st["seconds"] = round(float(seconds), 2)
    if metrics is not None:
        st["metrics"] = metrics
    if artifacts is not None:
        st["artifacts"] = artifacts
    st["error"] = None

    if invalidate_downstream and stage in SPLAT_STAGES:
        idx = SPLAT_STAGES.index(stage)
        for later in SPLAT_STAGES[idx + 1 :]:
            if doc["stages"][later]["status"] == "done":
                doc["stages"][later]["status"] = "stale"

    save_pipeline(char_dir, doc)
    return doc


def mark_stage_failed(char_dir: Path, stage: str, error: str, *, host: str = "local") -> dict[str, Any]:
    doc = load_pipeline(char_dir)
    st = doc["stages"][stage]
    st["status"] = "failed"
    st["host"] = host
    st["finished_at"] = _now_iso()
    st["error"] = str(error)[:2000]
    save_pipeline(char_dir, doc)
    return doc


def discover_splat_characters(workspace: Path) -> list[dict[str, Any]]:
    """Find all splat character directories inside a workspace."""
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        return []
    found: list[dict[str, Any]] = []
    # Support passing either a single character directory or a parent workspace directory
    candidates = [workspace] if (workspace / PIPELINE_FILE).exists() else sorted(p.parent for p in workspace.glob(f"*/{PIPELINE_FILE}"))
    for cdir in candidates:
        try:
            doc = load_pipeline(cdir)
        except Exception:
            continue
        playable_manifest = cdir / "playable/character.json"
        rig_gate = cdir / "rig/rig_check.png"
        found.append({
            "id": doc.get("id", cdir.name),
            "dir": cdir.relative_to(workspace).as_posix() if cdir != workspace else ".",
            "project_profile": doc.get("project_profile"),
            "bake_mode": doc.get("recipe", {}).get("bake_mode"),
            "updated_at": doc.get("updated_at"),
            "stages": {k: v.get("status", "pending") for k, v in doc.get("stages", {}).items()},
            "has_playable": playable_manifest.exists(),
            "has_rig_gate": rig_gate.exists(),
        })
    return found
