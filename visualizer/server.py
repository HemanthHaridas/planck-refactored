"""Zero-dependency Python stdlib HTTP server for the Planck Visualizer."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import tempfile
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .bundle import PLANCK_EXTENSIONS, RunBundle
from .chemistry import element_symbol
from .hfinp import build_hfinp
from .runner import JobManager
from .volumetric import VolumetricCache

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$")


def _safe_header_value(value: str) -> str:
    """Remove characters that could corrupt an HTTP header."""
    return "".join(
        ch if ord(ch) >= 32 and ord(ch) != 127 and ch not in "\r\n" else "_"
        for ch in value
    )


def _is_path_within(directory: Path, candidate: Path) -> bool:
    """Return whether candidate resolves beneath directory."""
    try:
        candidate.resolve().relative_to(directory.resolve())
        return True
    except (FileNotFoundError, RuntimeError, ValueError):
        return False

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


class WorkbenchState:
    """Thread-safe-enough local session state for loaded runs & uploaded bundles."""

    def __init__(self, workspace_root: str | Path, initial_paths: list[str | Path] | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.runs: dict[str, RunBundle] = {}
        self.run_order: list[str] = []
        self.volumetric = VolumetricCache()
        self.jobs = JobManager(on_complete=lambda path: self.open_path(path).run_id)
        self._upload_dir = Path(tempfile.mkdtemp(prefix="planck_vis_uploads_"))

        for p in initial_paths or []:
            self.open_path(p)

    def open_path(self, path: str | Path) -> RunBundle:
        bundle = RunBundle.from_path(path)
        self.runs[bundle.run_id] = bundle
        if bundle.run_id not in self.run_order:
            self.run_order.append(bundle.run_id)
        return bundle

    def upload_files(self, files: list[dict[str, Any]]) -> RunBundle:
        """Persist uploaded files (base64 or text) into a session subdir and open them."""
        if not files:
            raise ValueError("No files uploaded")
        batch_dir = Path(tempfile.mkdtemp(dir=self._upload_dir, prefix="bundle_"))
        saved: list[Path] = []
        for item in files:
            raw_name = Path(str(item.get("name", "upload.log"))).name
            if not raw_name or raw_name in (".", ".."):
                continue
            dest = batch_dir / raw_name
            if item.get("encoding") == "base64":
                dest.write_bytes(base64.b64decode(item["content"]))
            else:
                dest.write_text(str(item.get("content", "")), encoding="utf-8")
            saved.append(dest)
        if not saved:
            raise ValueError("No valid files in upload payload")
        # Prefer .json > .hfchk > .log > .cube > .xyz as primary entry
        priority = {".json": 0, ".hfchk": 1, ".log": 2, ".out": 2, ".cube": 3, ".xyz": 4}
        saved.sort(key=lambda p: (priority.get(p.suffix.lower(), 9), p.name))
        return self.open_path(saved[0])

    def list_directory(self, rel_or_abs: str | None = None) -> dict[str, Any]:
        target = Path(rel_or_abs).resolve() if rel_or_abs else self.workspace_root
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {target}")

        dirs: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError as exc:
            raise PermissionError(f"Cannot read directory: {target}") from exc

        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file() and entry.suffix.lower() in PLANCK_EXTENSIONS:
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0
                files.append({
                    "name": entry.name,
                    "path": str(entry),
                    "ext": entry.suffix.lower(),
                    "size": size,
                })

        parent = str(target.parent) if target.parent != target else None
        return {
            "path": str(target),
            "parent": parent,
            "workspace_root": str(self.workspace_root),
            "dirs": dirs,
            "files": files,
        }

    def run_summaries(self) -> list[dict[str, Any]]:
        out = []
        for rid in self.run_order:
            b = self.runs.get(rid)
            if not b:
                continue
            d = b.to_api_dict()
            out.append({
                "run_id": d["run_id"],
                "name": d["name"],
                "status": d["status"],
                "formula": d["molecule"]["formula"],
                "natoms": d["molecule"]["natoms"],
                "calculation": d["identity"]["calculation"],
                "reference": d["identity"]["reference"],
                "method": d["identity"]["method"],
                "functional": d["identity"]["functional"],
                "basis": d["identity"]["basis"],
                "total_energy": d["energies"].get("total_energy"),
                "has_hfchk": d["artifacts"]["hfchk"] is not None,
                "has_json": d["artifacts"]["json"] is not None,
                "has_log": d["artifacts"]["log"] is not None,
            })
        return out


def _make_handler(state: WorkbenchState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep terminal clean

        def _send_bytes(
            self,
            payload: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    if _HEADER_NAME_RE.fullmatch(k):
                        self.send_header(k, _safe_header_value(v))
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _send_error_json(self, message: str, status: int = 400) -> None:
            self._send_json({"error": message}, status=status)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, rel_path: str) -> None:
            clean = Path(urllib.parse.unquote(rel_path)).as_posix().lstrip("/")
            full = (_STATIC_DIR / clean).resolve()
            if not _is_path_within(_STATIC_DIR, full) or not full.is_file():
                self._send_error_json("Static asset not found", HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(full))
            self._send_bytes(full.read_bytes(), ctype or "application/octet-stream")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/" or path == "/index.html":
                    self._serve_static("index.html")
                    return
                if path.startswith("/static/"):
                    self._serve_static(path[len("/static/"):])
                    return

                if path == "/api/workspace":
                    dir_arg = qs.get("path", [None])[0]
                    self._send_json(state.list_directory(dir_arg))
                    return

                if path == "/api/runs":
                    self._send_json({
                        "runs": state.run_summaries(),
                        "has_chkdump": state.volumetric.chkdump is not None,
                        "binaries": state.jobs.available_binaries(),
                    })
                    return

                if path == "/api/jobs":
                    self._send_json({
                        "jobs": state.jobs.list_jobs(),
                        "binaries": state.jobs.available_binaries(),
                    })
                    return

                if path.startswith("/api/jobs/"):
                    parts = path.strip("/").split("/")
                    jid = parts[2]
                    rec = state.jobs.get_job(jid)
                    if not rec:
                        self._send_error_json(f"Job not found: {jid}", HTTPStatus.NOT_FOUND)
                        return
                    if len(parts) == 3:
                        data = rec.summary()
                        with rec._cond:
                            data["lines"] = list(rec.lines)
                        self._send_json(data)
                        return
                    if len(parts) == 4 and parts[3] == "stream":
                        self._stream_job_sse(rec)
                        return

                if path.startswith("/api/runs/"):
                    parts = path.strip("/").split("/")
                    # /api/runs/<id> or /api/runs/<id>/<sub...>
                    rid = parts[2]
                    bundle = state.runs.get(rid)
                    if not bundle:
                        self._send_error_json(f"Run not found: {rid}", HTTPStatus.NOT_FOUND)
                        return

                    if len(parts) == 3:
                        self._send_json(bundle.to_api_dict())
                        return

                    sub = parts[3]
                    if sub == "log":
                        text = bundle.raw_log_text or ""
                        self._send_bytes(text.encode("utf-8"), "text/plain; charset=utf-8")
                        return

                    if sub == "export" and len(parts) == 5 and parts[4] == "xyz":
                        d = bundle.to_api_dict()
                        mol = d["molecule"]
                        all_frames = qs.get("frames", [""])[0] == "all"
                        chunks: list[str] = []
                        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", d["name"])
                        safe_name = safe_name[:128].strip("._") or "run"

                        def _fmt_frame(coords: list[list[float]], comment: str) -> str:
                            ls = [str(mol["natoms"]), comment]
                            for z, (x, y, zc) in zip(mol["atomic_numbers"], coords):
                                ls.append(f"{element_symbol(z):<2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
                            return "\n".join(ls) + "\n"

                        if all_frames and d.get("irc") and d["irc"].get("points"):
                            for pt in d["irc"]["points"]:
                                chunks.append(_fmt_frame(pt["coords_ang"], f"IRC arc={pt['arc']:.6f} E={pt['energy']:.10f}"))
                        elif all_frames and d.get("geopt") and d["geopt"].get("steps"):
                            for st in d["geopt"]["steps"]:
                                if st.get("coords_ang"):
                                    chunks.append(_fmt_frame(st["coords_ang"], f"Opt step={st['step']} E={st['energy']:.10f}"))
                        if not chunks:
                            chunks.append(_fmt_frame(mol["coords_ang"], f"{d['name']} ({d['identity']['basis']})"))
                        xyz = "".join(chunks)
                        suffix = "_traj.xyz" if (all_frames and len(chunks) > 1) else ".xyz"
                        self._send_bytes(
                            xyz.encode("utf-8"),
                            "chemical/x-xyz; charset=utf-8",
                            extra_headers={"Content-Disposition": f'attachment; filename="{safe_name}{suffix}"'},
                        )
                        return

                    if sub == "surface":
                        kind = qs.get("kind", ["mo"])[0]
                        if kind == "cube":
                            cube_path = qs.get("path", [None])[0]
                            if not cube_path:
                                self._send_error_json("Missing cube path")
                                return
                            meta, data = state.volumetric.load_cube_file(cube_path)
                        else:
                            if not bundle.chk_path:
                                self._send_error_json("No .hfchk checkpoint attached to this run")
                                return
                            idx = int(qs.get("index", ["1"])[0])
                            spin = qs.get("spin", ["alpha"])[0]
                            spacing = float(qs.get("spacing", ["0.25"])[0])
                            casscf = qs.get("casscf", ["false"])[0].lower() in ("1", "true", "yes")
                            meta, data = state.volumetric.generate_from_chk(
                                bundle.chk_path, kind, index=idx, spin=spin, spacing=spacing, casscf=casscf
                            )
                        self._send_bytes(
                            data,
                            "application/octet-stream",
                            extra_headers={"X-Grid-Meta": json.dumps(meta)},
                        )
                        return

                self._send_error_json(f"Unknown endpoint: {path}", HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

        def _stream_job_sse(self, rec: Any) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            cursor = 0
            try:
                while True:
                    with rec._cond:
                        if cursor < len(rec.lines):
                            batch = rec.lines[cursor:]
                            cursor = len(rec.lines)
                        else:
                            batch = []
                            if rec.status != "running":
                                summary = rec.summary()
                                msg = f"event: status\ndata: {json.dumps(summary)}\n\n"
                                self.wfile.write(msg.encode("utf-8"))
                                self.wfile.flush()
                                break
                            rec._cond.wait(timeout=1.0)
                    if batch:
                        payload = json.dumps({"lines": batch})
                        self.wfile.write(f"event: log\ndata: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            try:
                if path == "/api/hfinp/generate":
                    body = self._read_json_body()
                    self._send_json({"text": build_hfinp(body)})
                    return

                if path == "/api/jobs":
                    body = self._read_json_body()
                    text = body.get("hfinp_text")
                    if not text:
                        text = build_hfinp(body)
                    rec = state.jobs.start_job(
                        text,
                        name=str(body.get("name") or "planck_job"),
                        workdir=body.get("workdir"),
                    )
                    self._send_json(rec.summary(), status=HTTPStatus.ACCEPTED)
                    return

                if path.startswith("/api/jobs/") and path.endswith("/stop"):
                    jid = path.strip("/").split("/")[2]
                    rec = state.jobs.stop_job(jid)
                    self._send_json(rec.summary())
                    return

                if path == "/api/runs/open":
                    body = self._read_json_body()
                    target = body.get("path")
                    if not target:
                        self._send_error_json("Missing 'path'")
                        return
                    bundle = state.open_path(target)
                    self._send_json(bundle.to_api_dict())
                    return

                if path == "/api/runs/upload":
                    body = self._read_json_body()
                    bundle = state.upload_files(body.get("files") or [])
                    self._send_json(bundle.to_api_dict())
                    return

                if path.startswith("/api/runs/") and path.endswith("/reload"):
                    rid = path.strip("/").split("/")[2]
                    bundle = state.runs.get(rid)
                    if not bundle:
                        self._send_error_json(f"Run not found: {rid}", HTTPStatus.NOT_FOUND)
                        return
                    bundle.reload()
                    self._send_json(bundle.to_api_dict())
                    return

                self._send_error_json(f"Unknown endpoint: {path}", HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "runs":
                rid = parts[2]
                state.runs.pop(rid, None)
                if rid in state.run_order:
                    state.run_order.remove(rid)
                self._send_json({"deleted": rid})
                return
            self._send_error_json("Not found", HTTPStatus.NOT_FOUND)

    return Handler


def create_server(
    workspace_root: str | Path,
    initial_paths: list[str | Path] | None = None,
    host: str = "127.0.0.1",
    port: int = 5050,
) -> tuple[ThreadingHTTPServer, WorkbenchState]:
    state = WorkbenchState(workspace_root=workspace_root, initial_paths=initial_paths)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    return server, state
