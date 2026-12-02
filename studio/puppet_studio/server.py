"""Embeddable Monkey+Agent Hybrid Studio HTTP server (zero external framework dependencies).

Designed to run standalone (`puppet-studio serve <workspace>`) OR embedded inside
an iframe tab in another tool such as Rusty Tales Workbench (`rusty-goldbox`).
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from . import ALL_PARTS, PART_COLORS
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

            if path == "/api/vdtm/list":
                _, items = _discover_vdtm_files(ws_input)
                pub = [{k: v for k, v in it.items() if k != "path"} for it in items]
                self._send_json({"root": str(ws_input), "items": pub})
                return

            if path.startswith("/api/vdtm/file/"):
                rel = path[len("/api/vdtm/file/") :]
                _, items = _discover_vdtm_files(ws_input)
                match = next((it for it in items if it["rel"] == rel), None)
                if match is None:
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
