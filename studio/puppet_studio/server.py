"""Embeddable Monkey+Agent Hybrid Studio HTTP server (zero external framework dependencies).

Designed to run standalone (`puppet-studio serve <workspace>`) OR embedded inside
an iframe tab in another tool such as Rusty Tales Workbench (`rusty-goldbox`).
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import unquote, urlparse
import uuid

from . import ALL_PARTS, PART_COLORS
from .splat.bake import run_bake_stage
from .splat.export import run_export_stage
from .splat.pipeline import PIPELINE_FILE, discover_splat_characters, load_pipeline
from .splat.prep import run_prep_stage
from .splat.rig import run_rig_stage
from .pipeline import (
    add_review_flag,
    apply_mask_brush_edit,
    auto_heal_character,
    bake_character,
    build_character,
    list_workspace_characters,
    set_flag_resolved,
    update_character_controls,
)
from .generate import close_round, drafts_summary, note_round, review_draft
from .wardrobe import WARDROBE_FILE, bake_look, bake_looks, load_wardrobe, looks

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def _safe_child(base: Path, rel: str) -> Path | None:
    try:
        candidate = (base / rel).resolve()
        candidate.relative_to(base.resolve())
        return candidate
    except Exception:
        return None


def _splat_vendor_roots() -> list[Path]:
    """Candidate `node_modules` roots providing `@viggle/splat-engine`, `playcanvas`, and `three`."""
    roots: list[Path] = []
    env = os.environ.get("PUPPET_STUDIO_SPLAT_VENDOR")
    if env:
        roots.append(Path(env))
    roots.append(WEB_DIR / "splat-viewer" / "node_modules")
    roots.append(Path(__file__).resolve().parents[2] / "node_modules")
    roots.append(Path("/home/agent/dev/asset-pipeline/src/AssetWorkbench.Web/web/node_modules"))
    return [r for r in roots if r.is_dir()]


def _resolve_splat_vendor_file(rel: str) -> Path | None:
    """Map `/vendor/<pkg>/<subpath>` to the underlying npm package directory."""
    pkg_map = {
        "viggle-splat/": "@viggle/splat-engine/dist/",
        "playcanvas/": "playcanvas/build/",
        "three/": "three/",
        "spz-js/": "spz-js/dist/",
    }
    mapped = None
    for prefix, target_prefix in pkg_map.items():
        if rel.startswith(prefix):
            mapped = target_prefix + rel[len(prefix) :]
            break
    if mapped is None:
        return None
    for root in _splat_vendor_roots():
        cand = _safe_child(root, mapped)
        if cand is not None and cand.is_file():
            return cand
    return None


def _decode_data_url_png(data_url: str | None) -> bytes | None:
    if not data_url or not isinstance(data_url, str):
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        return base64.b64decode(data_url)
    except Exception:
        return None


def _save_splat_ticket(char_dir: Path, cid: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist a spatial splat defect ticket from `splat-viewer/annotate.js` and bridge into `review-flags.json`."""
    now = datetime.now(timezone.utc)
    tid = f"ticket-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    tdir = char_dir / "splat-tickets" / tid
    tdir.mkdir(parents=True, exist_ok=True)

    saved_files: dict[str, str] = {}
    for field, fname in (
        ("beforePng", "before.png"),
        ("overlayPng", "overlay.png"),
        ("targetMaskPng", "target-mask.png"),
        ("sampleMaskPng", "sample-mask.png"),
    ):
        raw = _decode_data_url_png(payload.get(field))
        if raw:
            (tdir / fname).write_bytes(raw)
            saved_files[field] = f"splat-tickets/{tid}/{fname}"

    ticket = {
        "id": tid,
        "createdAt": now.isoformat(),
        "status": "open",
        "character": cid,
        "kind": str(payload.get("kind") or "color_smear"),
        "note": str(payload.get("note") or "").strip(),
        "pose": payload.get("pose"),
        "camera": payload.get("camera"),
        "anchors": payload.get("anchors") or [],
        "jointFilter": payload.get("jointFilter"),
        "files": saved_files,
    }
    (tdir / "ticket.json").write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")

    # Mirror summary into puppet-studio's unified `review-flags.json`
    flags_path = char_dir / "review-flags.json"
    flags_doc = json.loads(flags_path.read_text(encoding="utf-8")) if flags_path.exists() else {"flags": []}
    flags_doc.setdefault("flags", []).append({
        "id": tid,
        "source": "splat-viewer",
        "created_at": ticket["createdAt"],
        "tag": ticket["kind"],
        "note": ticket["note"],
        "resolved": False,
        "ticket_path": f"splat-tickets/{tid}/ticket.json",
        "overlay": saved_files.get("overlayPng"),
    })
    flags_path.write_text(json.dumps(flags_doc, indent=2) + "\n", encoding="utf-8")
    return ticket


def _list_splat_tickets(char_dir: Path) -> list[dict[str, Any]]:
    troot = char_dir / "splat-tickets"
    if not troot.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(troot.glob("*/ticket.json"), reverse=True):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def _resolve_splat_ticket(char_dir: Path, tid: str, resolved: bool = True) -> dict[str, Any] | None:
    tpath = _safe_child(char_dir / "splat-tickets", f"{tid}/ticket.json")
    if tpath is None or not tpath.is_file():
        return None
    ticket = json.loads(tpath.read_text(encoding="utf-8"))
    ticket["status"] = "resolved" if resolved else "open"
    tpath.write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")
    flags_path = char_dir / "review-flags.json"
    if flags_path.is_file():
        try:
            fdoc = json.loads(flags_path.read_text(encoding="utf-8"))
            for fl in fdoc.get("flags", []):
                if fl.get("id") == tid:
                    fl["resolved"] = resolved
            flags_path.write_text(json.dumps(fdoc, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
    return ticket


_SPLAT_JOBS_LOCK = threading.Lock()
_SPLAT_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def _start_splat_stage_job(char_dir: Path, cid: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    stage = str(body.get("stage") or "").strip()
    if stage not in ("rig", "prep", "bake", "export"):
        return 400, {"error": f"invalid stage '{stage}' (expected rig, prep, bake, export)"}
    key = str(char_dir.resolve())
    with _SPLAT_JOBS_LOCK:
        cur = _SPLAT_ACTIVE_JOBS.get(key)
        if cur and cur.get("running"):
            return 409, {"error": f"stage '{cur['stage']}' is already running for '{cid}'"}
        _SPLAT_ACTIVE_JOBS[key] = {"running": True, "stage": stage, "character": cid}

    mode = body.get("mode")
    gpu = body.get("gpu")
    publish_target = bool(body.get("publish_target", False))

    def _worker() -> None:
        try:
            if stage == "rig":
                run_rig_stage(char_dir)
            elif stage == "prep":
                run_prep_stage(char_dir, mode=mode)
            elif stage == "bake":
                run_bake_stage(char_dir, mode=mode, gpu_host=gpu)
            elif stage == "export":
                modes = [mode] if mode else None
                run_export_stage(char_dir, modes=modes, publish_target=publish_target)
        except Exception:
            # Stage runners already record failure into splat_pipeline.json
            pass
        finally:
            with _SPLAT_JOBS_LOCK:
                _SPLAT_ACTIVE_JOBS[key] = {"running": False, "stage": stage, "character": cid}

    threading.Thread(target=_worker, daemon=True).start()
    return 202, {"ok": True, "character": cid, "stage": stage, "status": "running"}


def _discover_vdtm_files(root: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Find `.rvdtm` assets for a single file, character directory, or workspace."""
    resolved = root.resolve()
    if resolved.is_file() and resolved.suffix.lower() == ".rvdtm":
        base = resolved.parent
        files = [resolved]
    elif resolved.is_dir():
        base = resolved
        files = sorted(
            p for p in resolved.rglob("*.rvdtm")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(resolved).parts)
        )
    else:
        return resolved, []

    items: list[dict[str, Any]] = []
    for p in files:
        rel = p.relative_to(base).as_posix()
        parts = p.relative_to(base).parts
        # Readable label: e.g. `adventurer_f` for `adventurer_f/build/vdtm.rvdtm`, else `char/stem`
        if len(parts) >= 3 and parts[-2] == "build" and p.stem == "vdtm":
            label = parts[-3]
        elif len(parts) >= 2 and parts[-2] == "build":
            label = f"{parts[-3]}/{p.stem}" if len(parts) >= 3 else p.stem
        else:
            label = rel[:-len(".rvdtm")] if rel.endswith(".rvdtm") else rel
        items.append(
            {
                "name": p.stem,
                "label": label,
                "rel": rel,
                "path": str(p),
                "url": f"/api/vdtm/file/{rel}",
                "size_bytes": p.stat().st_size,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
            }
        )
    return base, items


def _discover_prop_files(target: Path) -> list[dict[str, Any]]:
    base = target.resolve()
    if base.is_file():
        base = base.parent
    props: list[dict[str, Any]] = []
    for sub_name in ("_props", "props"):
        pdir = base / sub_name
        if not pdir.is_dir():
            continue
        for p in sorted(pdir.glob("*.glb")):
            rel = p.relative_to(base).as_posix()
            item: dict[str, Any] = {
                "id": p.stem,
                "label": p.stem,
                "socket": "weapon_r",
                "file": rel,
                "path": str(p),
                "url": f"/api/vdtm/file/{rel}",
                "scale": 1.0,
            }
            meta_p = p.with_suffix(".prop.json")
            if meta_p.exists():
                try:
                    m = json.loads(meta_p.read_text())
                    for k in ("label", "socket", "offset", "rot_deg", "scale", "hand_pose"):
                        if k in m:
                            item[k] = m[k]
                except Exception:
                    pass
            props.append(item)
    return props


def make_handler(workspace_dir: Path):
    ws_input = workspace_dir.resolve()
    ws = ws_input.parent if ws_input.is_file() else ws_input

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output quiet unless debugging.
            pass

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json({"error": "not found"}, 404)
                return
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                self._send_json({"ok": True, "workspace": str(ws)})
                return

            if path == "/api/workspace":
                self._send_json(
                    {
                        "workspace": str(ws),
                        "part_names": ALL_PARTS,
                        "part_colors": PART_COLORS,
                        "characters": list_workspace_characters(ws),
                    }
                )
                return

            if path == "/api/drafts":
                self._send_json({"workspace": str(ws), "characters": list_drafts(ws)})
                return

            if path == "/api/splat/characters":
                self._send_json({"workspace": str(ws), "characters": discover_splat_characters(ws)})
                return

            if path.startswith("/api/splat/") and path.endswith("/pipeline"):
                cid = path[len("/api/splat/") : -len("/pipeline")].strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not (cdir / PIPELINE_FILE).exists():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                doc = load_pipeline(cdir)
                media_prefix = "../media/." if cid == "." else f"../media/{cid}"
                viewer_url = None
                if (cdir / "playable/character.json").exists():
                    viewer_url = (
                        f"splat-viewer/embed.html?manifest={media_prefix}/playable/character.json"
                        f"&tickets=../api/splat/{cid}/tickets&char={cid}"
                    )
                with _SPLAT_JOBS_LOCK:
                    active_job = _SPLAT_ACTIVE_JOBS.get(str(cdir.resolve()))
                self._send_json({
                    "pipeline": doc,
                    "viewer_url": viewer_url,
                    "tickets": _list_splat_tickets(cdir),
                    "active_job": active_job,
                })
                return

            if path.startswith("/api/splat/") and path.endswith("/tickets"):
                cid = path[len("/api/splat/") : -len("/tickets")].strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not cdir.is_dir():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                self._send_json({"character": cid, "tickets": _list_splat_tickets(cdir)})
                return

            if path.startswith("/api/splat/") and path.endswith("/log"):
                cid = path[len("/api/splat/") : -len("/log")].strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not cdir.is_dir():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                qs = dict(p.split("=", 1) for p in parsed.query.split("&") if "=" in p)
                stage = qs.get("stage", "bake")
                mode = qs.get("mode", "fast")
                candidates = [cdir / "rig/rig.log"] if stage == "rig" else [cdir / f"bake/{mode}/bake.log", cdir / "bake/r1/bake.log", cdir / "bake/fast/bake.log"]
                log_file = next((p for p in candidates if p.is_file()), None)
                text = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]) if log_file else ""
                self._send_json({"character": cid, "stage": stage, "file": str(log_file) if log_file else None, "tail": text})
                return

            if path.startswith("/vendor/"):
                vendor_file = _resolve_splat_vendor_file(path[len("/vendor/") :])
                if vendor_file is None or not vendor_file.is_file():
                    self._send_json({"error": "vendor asset not found"}, 404)
                    return
                self._send_file(vendor_file)
                return

            if path == "/api/vdtm/list":
                _, items = _discover_vdtm_files(ws_input)
                props = _discover_prop_files(ws_input)
                pub = [{k: v for k, v in it.items() if k != "path"} for it in items]
                pub_props = [{k: v for k, v in it.items() if k != "path"} for it in props]
                self._send_json({"root": str(ws_input), "items": pub, "props": pub_props})
                return

            if path.startswith("/api/vdtm/file/"):
                rel = path[len("/api/vdtm/file/") :]
                _, items = _discover_vdtm_files(ws_input)
                match = next((it for it in items if it["rel"] == rel), None)
                if match is None:
                    props = _discover_prop_files(ws_input)
                    pmatch = next((it for it in props if it["file"] == rel), None)
                    if pmatch is not None:
                        self._send_file(Path(pmatch["path"]))
                        return
                    self._send_json({"error": "invalid rvdtm file"}, 404)
                    return
                self._send_file(Path(match["path"]))
                return

            # Serve character media: /media/<char_id>/<rel_path>
            if path.startswith("/media/"):
                rest = path[len("/media/") :]
                parts = rest.split("/", 1)
                if len(parts) != 2:
                    self._send_json({"error": "bad media path"}, 400)
                    return
                cdir = _safe_child(ws, parts[0])
                if cdir is None:
                    self._send_json({"error": "invalid character"}, 400)
                    return
                target = _safe_child(cdir, parts[1])
                if target is None:
                    self._send_json({"error": "invalid media file"}, 400)
                    return
                self._send_file(target)
                return

            # Serve Studio Web UI static files
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            static = _safe_child(WEB_DIR, rel)
            if static is None or not static.is_file():
                self._send_json({"error": "not found"}, 404)
                return
            self._send_file(static)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"bad json: {exc}"}, 400)
                return

            # /api/splat/<id>/run — trigger a splat pipeline stage asynchronously
            if path.startswith("/api/splat/") and path.endswith("/run"):
                cid = path[len("/api/splat/") : -len("/run")].strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not (cdir / PIPELINE_FILE).exists():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                code, resp = _start_splat_stage_job(cdir, cid, body)
                self._send_json(resp, code)
                return

            # /api/splat/<id>/tickets/<tid>/resolve — toggle ticket resolved state
            if path.startswith("/api/splat/") and "/tickets/" in path and path.endswith("/resolve"):
                rest = path[len("/api/splat/") : -len("/resolve")]
                cid, _, tid = rest.partition("/tickets/")
                cid, tid = cid.strip("/"), tid.strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not cdir.is_dir():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                updated = _resolve_splat_ticket(cdir, tid, bool(body.get("resolved", True)))
                if updated is None:
                    self._send_json({"error": f"ticket '{tid}' not found"}, 404)
                    return
                self._send_json({"ok": True, "ticket": updated})
                return

            # /api/splat/<id>/tickets — save spatial splat defect ticket & bridge into review-flags.json
            if path.startswith("/api/splat/") and path.endswith("/tickets"):
                cid = path[len("/api/splat/") : -len("/tickets")].strip("/")
                cdir = ws if cid == "." else _safe_child(ws, cid)
                if cdir is None or not cdir.is_dir():
                    self._send_json({"error": f"unknown splat character '{cid}'"}, 404)
                    return
                ticket = _save_splat_ticket(cdir, cid, body)
                self._send_json({"ok": True, "ticket": ticket}, 201)
                return

            # /api/characters/<id>/<action>
            if not path.startswith("/api/characters/"):
                self._send_json({"error": "unknown endpoint"}, 404)
                return
            segs = path[len("/api/characters/") :].split("/")
            if len(segs) < 2:
                self._send_json({"error": "missing action"}, 400)
                return
            cid, action = segs[0], segs[1]
            cdir = _safe_child(ws, cid)
            if action in ("draft", "round-note", "round-close"):
                self._review_drafts(cdir, cid, action, body)
                return
            is_wardrobe = cdir is not None and (cdir / WARDROBE_FILE).exists()
            if cdir is None or not ((cdir / "character.json").exists() or is_wardrobe):
                self._send_json({"error": f"unknown character '{cid}'"}, 404)
                return
            if is_wardrobe and action not in ("flag", "flag-resolve", "bake"):
                base = load_wardrobe(cdir)["base"]
                self._send_json({"error": f"'{cid}' is a wardrobe: '{action}' edits its base character ({base}), so open that one."}, 400)
                return

            try:
                if is_wardrobe and action == "bake":
                    # One look ({"outfit", "head"}) or, without one, every look (missing: only those not baked yet).
                    if body.get("look"):
                        look = {"outfit": str(body["look"]["outfit"]), "head": str(body["look"]["head"])}
                        self._send_json({"ok": True, "bake": bake_look(cdir, look)})
                    else:
                        self._send_json({"ok": True, "bake": bake_looks(cdir, missing_only=bool(body.get("missing", False)))})
                elif action == "mask-brush":
                    audit = apply_mask_brush_edit(
                        cdir,
                        target_part=str(body["part"]),
                        strokes=list(body.get("strokes", [])),
                        rebake=bool(body.get("rebake", True)),
                    )
                    self._send_json({"ok": True, "audit": audit})
                elif action == "auto-heal":
                    audit = auto_heal_character(cdir, rebake=bool(body.get("rebake", True)))
                    self._send_json({"ok": True, "audit": audit})
                elif action == "controls":
                    audit = update_character_controls(
                        cdir,
                        pivot_overrides=body.get("pivot_overrides"),
                        weapon_patch=body.get("weapon"),
                        z_order=body.get("z_order"),
                        viewport=body.get("viewport"),
                        rebake=bool(body.get("rebake", True)),
                    )
                    self._send_json({"ok": True, "audit": audit})
                elif action == "flag":
                    if is_wardrobe and body.get("look") not in looks(load_wardrobe(cdir)):
                        self._send_json({"error": f"a flag on wardrobe '{cid}' names one of its looks: {{\"outfit\", \"head\"}}."}, 400)
                        return
                    flag = add_review_flag(cdir, body)
                    self._send_json({"ok": True, "flag": flag})
                elif action == "flag-resolve":
                    flag = set_flag_resolved(
                        cdir,
                        flag_id=str(body["id"]),
                        resolved=bool(body.get("resolved", True)),
                    )
                    self._send_json({"ok": True, "flag": flag})
                elif action == "rebuild":
                    audit = build_character(
                        cdir,
                        bake=bool(body.get("bake", True)),
                        save_frames=bool(body.get("frames", True)),
                    )
                    self._send_json({"ok": True, "audit": audit})
                elif action == "bake":
                    summary, dt = bake_character(
                        cdir,
                        animation=str(body.get("animation", "combat_reel")),
                        scale=body.get("scale"),
                        pot=bool(body.get("pot", False)),
                        save_frames=bool(body.get("frames", True)),
                    )
                    summary["elapsed_s"] = round(dt, 3)
                    self._send_json({"ok": True, "bake": summary})
                else:
                    self._send_json({"error": f"unknown action '{action}'"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def _review_drafts(self, cdir: Path | None, cid: str, action: str, body: dict[str, Any]) -> None:
            """Patch's verdicts on the review page: a draft's mark, note or pick; a round's note, or closing it."""
            if cdir is None or not (cdir / "generation.json").exists():
                self._send_json({"error": f"'{cid}' has no drafts (generation.json)"}, 404)
                return
            try:
                if action == "draft":
                    review = review_draft(
                        cdir, int(body["seed"]),
                        mark=body.get("mark"), note=body.get("note"), chosen=body.get("chosen"),
                    )
                elif action == "round-note":
                    review = note_round(cdir, int(body["round"]), str(body.get("note", "")))
                else:
                    review = close_round(cdir, int(body["round"]), bool(body.get("closed", True)))
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json({"ok": True, "review": review})

    return StudioHandler


def list_drafts(ws: Path) -> list[dict[str, Any]]:
    """Every character with drafts; those waiting for Patch's pick come first."""
    out = [drafts_summary(sub) for sub in sorted(ws.iterdir()) if (sub / "generation.json").is_file()]
    out = [c for c in out if c["rounds"]]
    out.sort(key=lambda c: c["settled"])
    return out


def create_server(workspace_dir: Path, host: str = "127.0.0.1", port: int = 8975) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(workspace_dir))


def serve_studio(workspace_dir: Path, host: str = "127.0.0.1", port: int = 8975) -> None:
    srv = create_server(workspace_dir, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"puppet-studio UI listening on http://{host}:{actual_port} (workspace: {workspace_dir.resolve()})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def serve_vdtm_viewer(
    target: Path,
    host: str = "127.0.0.1",
    port: int = 8976,
    open_browser: bool = True,
) -> None:
    """Serve the interactive WebGL2 VDTM 3D Runtime Orbit Viewer for one `.rvdtm` file or directory."""
    import webbrowser

    srv = create_server(target, host=host, port=port)
    actual_port = srv.server_address[1]
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{actual_port}/vdtm.html?standalone=1"
    _, items = _discover_vdtm_files(target)
    print(
        f"puppet-studio VDTM 3D Orbit Viewer listening on {url} "
        f"(bound {host}:{actual_port}, {len(items)} .rvdtm asset(s) under {target.resolve()})",
        flush=True,
    )
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
