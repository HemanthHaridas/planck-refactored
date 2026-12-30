"""On-demand volumetric grid generation via chkdump + LRU caching."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .readers.cube import read_cube

_REPO_ROOT = Path(__file__).resolve().parent.parent


def find_chkdump(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    for cand in (
        _REPO_ROOT / "build" / "chkdump",
        _REPO_ROOT / "bin" / "chkdump",
    ):
        if cand.is_file():
            return cand
    found = shutil.which("chkdump")
    return Path(found) if found else None


class VolumetricCache:
    """In-memory LRU cache of parsed (meta, float32_bytes) volumetric grids."""

    def __init__(self, max_entries: int = 24, chkdump_path: Path | None = None) -> None:
        self._max = max_entries
        self._cache: OrderedDict[str, tuple[dict[str, Any], bytes]] = OrderedDict()
        self.chkdump = find_chkdump(chkdump_path)

    def _put(self, key: str, value: tuple[dict[str, Any], bytes]) -> tuple[dict[str, Any], bytes]:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return value

    def load_cube_file(self, cube_path: str | Path) -> tuple[dict[str, Any], bytes]:
        p = Path(cube_path).resolve()
        stat = p.stat()
        key = f"cube:{p}:{stat.st_mtime_ns}:{stat.st_size}"
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return self._put(key, read_cube(p))

    def generate_from_chk(
        self,
        chk_path: str | Path,
        kind: str,
        *,
        index: int = 1,
        spin: str = "alpha",
        spacing: float = 0.25,
        pad: float = 4.5,
        casscf: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Invoke chkdump to generate a .cube and return (meta, float32_bytes)."""
        if self.chkdump is None:
            raise RuntimeError("chkdump binary not found (build target `chkdump` first)")

        p = Path(chk_path).resolve()
        stat = p.stat()
        sig = f"chk:{p}:{stat.st_mtime_ns}:{kind}:{index}:{spin}:{spacing:.3f}:{pad:.2f}:{casscf}"
        key = hashlib.sha1(sig.encode("utf-8")).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        with tempfile.TemporaryDirectory(prefix="planck_vis_cube_") as tmpdir:
            out_cube = Path(tmpdir) / "grid.cube"
            cmd = [str(self.chkdump), str(p)]
            if kind == "density":
                cmd.extend(["--density", str(out_cube)])
            elif kind == "spin_density":
                cmd.extend(["--spin-density", str(out_cube)])
            elif kind == "mo":
                cmd.extend(["--mo", str(int(index)), str(out_cube)])
                if spin in ("alpha", "beta"):
                    cmd.extend(["--spin", spin])
                if casscf:
                    cmd.append("--casscf")
            elif kind == "natural":
                cmd.extend(["--natural", str(int(index)), str(out_cube)])
            else:
                raise ValueError(f"Unsupported surface kind: {kind!r}")

            cmd.extend(["--spacing", f"{spacing:.3f}", "--pad", f"{pad:.2f}"])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0 or not out_cube.is_file():
                err = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"chkdump failed (exit {proc.returncode}): {err}")

            meta, data = read_cube(out_cube)
            meta["source"] = f"chkdump:{kind}"
            if kind in ("mo", "natural"):
                meta["orbital_index"] = int(index)
                meta["spin"] = spin
            return self._put(key, (meta, data))
