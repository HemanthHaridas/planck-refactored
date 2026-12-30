"""Local subprocess job runner for hartree-fock / planck-dft with live log capture."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent


def find_binary(name: str) -> Path | None:
    for cand in (_REPO_ROOT / "build" / name, _REPO_ROOT / "bin" / name):
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


@dataclass
class JobRecord:
    job_id: str
    name: str
    program: str
    workdir: Path
    input_path: Path
    json_path: Path
    log_path: Path
    status: str = "running"  # running | done | failed | stopped
    returncode: int | None = None
    run_id: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    lines: list[str] = field(default_factory=list)
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "program": self.program,
            "status": self.status,
            "returncode": self.returncode,
            "run_id": self.run_id,
            "workdir": str(self.workdir),
            "input_path": str(self.input_path),
            "json_path": str(self.json_path),
            "log_path": str(self.log_path),
            "line_count": len(self.lines),
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 2),
        }


class JobManager:
    """Manages local Planck runs and notifies SSE subscribers as log lines arrive."""

    def __init__(self, on_complete: Callable[[Path], str] | None = None) -> None:
        self.hf_bin = find_binary("hartree-fock")
        self.dft_bin = find_binary("planck-dft")
        self._jobs_root = Path(tempfile.mkdtemp(prefix="planck_vis_jobs_"))
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._on_complete = on_complete

    def available_binaries(self) -> dict[str, str | None]:
        return {
            "hartree-fock": str(self.hf_bin) if self.hf_bin else None,
            "planck-dft": str(self.dft_bin) if self.dft_bin else None,
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].summary() for jid in reversed(self._order) if jid in self._jobs]

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start_job(self, hfinp_text: str, name: str = "planck_job", workdir: str | None = None) -> JobRecord:
        safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (name or "planck_job")).strip("_") or "planck_job"
        is_dft = "%begin_dft" in hfinp_text.lower()
        program = "planck-dft" if is_dft else "hartree-fock"
        exe = self.dft_bin if is_dft else self.hf_bin
        if exe is None:
            raise RuntimeError(f"{program} binary not found in build/ or PATH")

        job_id = uuid.uuid4().hex[:10]
        if workdir:
            run_dir = Path(workdir).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = self._jobs_root / f"{safe_stem}_{job_id}"
            run_dir.mkdir(parents=True, exist_ok=True)

        input_path = run_dir / f"{safe_stem}.hfinp"
        json_path = run_dir / f"{safe_stem}.json"
        log_path = run_dir / f"{safe_stem}.log"
        input_path.write_text(hfinp_text, encoding="utf-8")

        rec = JobRecord(
            job_id=job_id,
            name=safe_stem,
            program=program,
            workdir=run_dir,
            input_path=input_path,
            json_path=json_path,
            log_path=log_path,
        )
        with self._lock:
            self._jobs[job_id] = rec
            self._order.append(job_id)

        thread = threading.Thread(target=self._run_worker, args=(rec, exe), daemon=True)
        thread.start()
        return rec

    def _run_worker(self, rec: JobRecord, exe: Path) -> None:
        try:
            proc = subprocess.Popen(
                [str(exe), str(rec.input_path), "--json", str(rec.json_path)],
                cwd=str(_REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            rec._proc = proc
            with rec.log_path.open("w", encoding="utf-8") as lf:
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    with rec._cond:
                        rec.lines.append(line.rstrip("\r\n"))
                        rec._cond.notify_all()
            rc = proc.wait()
            with rec._cond:
                rec.returncode = rc
                if rec.status != "stopped":
                    rec.status = "done" if rc == 0 else "failed"
                rec.finished_at = time.time()
                if rec.status == "done" and self._on_complete:
                    target = rec.json_path if rec.json_path.is_file() else rec.log_path
                    try:
                        rec.run_id = self._on_complete(target)
                    except Exception as exc:
                        rec.lines.append(f"[workbench] Failed to auto-load run: {exc}")
                rec._cond.notify_all()
        except Exception as exc:
            with rec._cond:
                rec.lines.append(f"[workbench] Runner error: {exc}")
                rec.status = "failed"
                rec.returncode = -1
                rec.finished_at = time.time()
                rec._cond.notify_all()

    def stop_job(self, job_id: str) -> JobRecord:
        rec = self.get_job(job_id)
        if not rec:
            raise KeyError(f"Job not found: {job_id}")
        with rec._cond:
            if rec.status == "running" and rec._proc is not None:
                rec.status = "stopped"
                try:
                    rec._proc.terminate()
                except OSError:
                    pass
                rec._cond.notify_all()
        return rec
