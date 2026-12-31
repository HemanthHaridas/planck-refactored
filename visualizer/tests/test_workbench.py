"""End-to-end stdlib unittest suite for the rebuilt Planck Visualizer Workbench."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from visualizer.bundle import RunBundle
from visualizer.chemistry import detect_bonds, element_symbol, formula_from_z
from visualizer.readers.cube import read_cube
from visualizer.readers.hfchk import read_hfchk
from visualizer.readers.results_json import read_results_json
from visualizer.server import _is_path_within, _safe_header_value, create_server

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_HF_BIN = _REPO_ROOT / "build" / "hartree-fock"
_DFT_BIN = _REPO_ROOT / "build" / "planck-dft"
_CHKDUMP_BIN = _REPO_ROOT / "build" / "chkdump"


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(url_or_req):
    return _DIRECT_OPENER.open(url_or_req)


class TestChemistry(unittest.TestCase):
    def test_periodic_table_heavy_and_ghost(self) -> None:
        self.assertEqual(element_symbol(0), "Bq")
        self.assertEqual(element_symbol(1), "H")
        self.assertEqual(element_symbol(46), "Pd")
        self.assertEqual(element_symbol(79), "Au")
        self.assertEqual(element_symbol(118), "Og")

    def test_formula_and_bonds(self) -> None:
        self.assertEqual(formula_from_z([8, 1, 1]), "H2O")
        self.assertEqual(formula_from_z([6, 6, 1, 1, 1, 1, 8]), "C2H4O")
        bonds = detect_bonds([8, 1, 1], [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
        self.assertEqual(len(bonds), 2)


class TestReadersAndServer(unittest.TestCase):
    def test_results_json_rejects_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text('{"schema_version": 1, "total_energy": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_results_json(p)

    def test_http_header_values_sanitize_controls(self) -> None:
        self.assertEqual(_safe_header_value("water\r\nX-Injected: yes"), "water__X-Injected: yes")
        self.assertEqual(_safe_header_value("normal-name.xyz"), "normal-name.xyz")

    def test_static_path_containment_rejects_sibling_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            static_dir = root / "static"
            sibling = root / "static-secret"
            static_dir.mkdir()
            sibling.mkdir()
            self.assertTrue(_is_path_within(static_dir, static_dir / "index.html"))
            self.assertFalse(_is_path_within(static_dir, sibling / "secret.txt"))

    def test_static_route_rejects_decoded_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server, _ = create_server(workspace_root=td, port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with _urlopen(f"http://127.0.0.1:{port}/static/%2e%2e/server.py") as response:
                    self.fail(f"Traversal unexpectedly returned HTTP {response.status}")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 404)
            finally:
                server.shutdown()
                server.server_close()

    def test_server_workspace_upload_and_xyz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sample_json = Path(td) / "water.json"
            sample_json.write_text(
                json.dumps({
                    "schema_version": 1,
                    "program": "hartree-fock",
                    "status": "ok",
                    "calculation": "frequency",
                    "reference": "rhf",
                    "method": "none",
                    "basis": "sto-3g",
                    "basis_type": "cartesian",
                    "point_group": "C2v",
                    "scf_converged": True,
                    "natoms": 3,
                    "charge": 0,
                    "multiplicity": 1,
                    "atomic_numbers": [8, 1, 1],
                    "coordinates_bohr": [[0.0, 0.0, 0.0], [1.43, 1.11, 0.0], [-1.43, 1.11, 0.0]],
                    "total_energy": -74.9629,
                    "frequencies_cm1": [1600.0, 3800.0, 3900.0],
                    "ir_intensities_km_mol": [70.0, 5.0, 40.0],
                    "dipole_au": [0.0, 0.72, 0.0],
                }),
                encoding="utf-8",
            )

            server, _ = create_server(workspace_root=td, initial_paths=[sample_json], port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # Index & vendored Three.js served offline
                with _urlopen(f"{base}/") as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn(b"three.module.min.js", r.read())
                with _urlopen(f"{base}/static/vendor/three.module.min.js") as r:
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(r.read()), 100_000)

                # Runs list
                with _urlopen(f"{base}/api/runs") as r:
                    runs_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(runs_data["runs"]), 1)
                rid = runs_data["runs"][0]["run_id"]

                # Full run payload
                with _urlopen(f"{base}/api/runs/{rid}") as r:
                    full = json.loads(r.read().decode("utf-8"))
                self.assertEqual(full["identity"]["point_group"], "C2v")
                self.assertEqual(full["molecule"]["formula"], "H2O")
                self.assertEqual(len(full["vibrations"]["ir_intensities_km_mol"]), 3)
                self.assertGreater(full["properties"]["dipole_mag_debye"], 1.5)

                # XYZ export
                with _urlopen(f"{base}/api/runs/{rid}/export/xyz") as r:
                    xyz = r.read().decode("utf-8")
                self.assertTrue(xyz.startswith("3\n"))

                # Upload endpoint
                xyz_b64 = base64.b64encode(b"2\nH2\nH 0 0 0\nH 0 0 0.74\n").decode("ascii")
                req = urllib.request.Request(
                    f"{base}/api/runs/upload",
                    data=json.dumps({"files": [{"name": "h2.xyz", "encoding": "base64", "content": xyz_b64}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _urlopen(req) as r:
                    up = json.loads(r.read().decode("utf-8"))
                self.assertEqual(up["molecule"]["formula"], "H2")

                # Close / DELETE run endpoint
                del_req = urllib.request.Request(f"{base}/api/runs/{up['run_id']}", method="DELETE")
                with _urlopen(del_req) as r:
                    self.assertEqual(r.status, 200)
                with _urlopen(f"{base}/api/runs") as r:
                    remaining = json.loads(r.read().decode("utf-8"))["runs"]
                self.assertEqual(len(remaining), 1)
            finally:
                server.shutdown()
                server.server_close()

    @unittest.skipUnless(_HF_BIN.is_file() and _CHKDUMP_BIN.is_file(), "Requires built hartree-fock and chkdump")
    def test_live_hartree_fock_bundle_and_chkdump_surface(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inp = td_path / "water.hfinp"
            chk = td_path / "water.hfchk"
            jsn = td_path / "water.json"
            log = td_path / "water.log"
            inp.write_text(
                f"""%begin_control
    basis       sto-3g
    calculation energy
    verbosity   verbose
    basis_type  cartesian
%end_control
%begin_scf
    scf_type        rhf
    save_checkpoint .true.
%end_scf
%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom
%begin_coords
3
0 1
O   0.000000   0.000000   0.000000
H   0.757000   0.586000   0.000000
H  -0.757000   0.586000   0.000000
%end_coords
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(_HF_BIN), str(inp), "--json", str(jsn)],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            log.write_text(proc.stdout + proc.stderr, encoding="utf-8")

            # Verify binary .hfchk v9 reader directly
            ck = read_hfchk(chk)
            self.assertEqual(ck["natoms"], 3)
            self.assertEqual(ck["n_electrons"], 10)
            self.assertTrue(ck["has_basis_shells"])
            self.assertEqual(len(ck["mo_energies_alpha"]), 7)

            # Verify RunBundle auto-discovers .json + .hfchk + .log + charges + bond orders
            bundle = RunBundle.from_path(jsn)
            data = bundle.to_api_dict()
            self.assertEqual(data["molecule"]["formula"], "H2O")
            self.assertEqual(data["orbitals"]["n_alpha"], 5)
            self.assertTrue(data["orbitals"]["can_generate_cubes"])
            self.assertTrue(data["has_raw_log"])
            self.assertEqual(len(data["properties"]["mulliken_charges"]), 3)
            self.assertEqual(len(data["properties"]["lowdin_charges"]), 3)
            self.assertGreaterEqual(len(data["properties"]["mayer_bond_orders"]), 2)

            # Verify /api/runs/<id>/surface invokes chkdump and returns Float32 grid
            server, _ = create_server(workspace_root=td_path, initial_paths=[jsn], port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{port}/api/runs/{bundle.run_id}/surface?kind=mo&index=5&spacing=0.4"
                with _urlopen(url) as r:
                    self.assertEqual(r.status, 200)
                    meta = json.loads(r.headers["X-Grid-Meta"])
                    raw = r.read()
                nx, ny, nz = meta["dims"]
                self.assertEqual(len(raw), nx * ny * nz * 4)
                self.assertTrue(meta["signed"])
            finally:
                server.shutdown()
                server.server_close()

    @unittest.skipUnless(_HF_BIN.is_file(), "Requires built hartree-fock")
    def test_hfinp_generate_and_local_job_runner_sse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server, _ = create_server(workspace_root=td, port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                spec = {
                    "calculation": "energy",
                    "basis": "sto-3g",
                    "scf_type": "rhf",
                    "guess": "hcore",
                    "save_checkpoint": True,
                    "charge": 0,
                    "multiplicity": 1,
                    "atoms": [
                        {"symbol": "H", "x": 0.0, "y": 0.0, "z": 0.0},
                        {"symbol": "H", "x": 0.0, "y": 0.0, "z": 0.74},
                    ],
                }
                req = urllib.request.Request(
                    f"{base}/api/hfinp/generate",
                    data=json.dumps(spec).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _urlopen(req) as r:
                    gen = json.loads(r.read().decode("utf-8"))
                self.assertIn("%begin_control", gen["text"])
                self.assertIn("%begin_coords", gen["text"])

                req2 = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=json.dumps({"name": "h2_live", "hfinp_text": gen["text"], "workdir": td}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _urlopen(req2) as r:
                    self.assertEqual(r.status, 202)
                    job = json.loads(r.read().decode("utf-8"))

                # Consume SSE stream until final status event
                with _urlopen(f"{base}/api/jobs/{job['job_id']}/stream") as r:
                    stream_text = r.read().decode("utf-8")
                self.assertIn("event: log", stream_text)
                self.assertIn("event: status", stream_text)

                with _urlopen(f"{base}/api/jobs/{job['job_id']}") as r:
                    done = json.loads(r.read().decode("utf-8"))
                self.assertEqual(done["status"], "done")
                self.assertEqual(done["returncode"], 0)
                self.assertIsNotNone(done["run_id"])

                # Auto-loaded run is accessible via /api/runs/<run_id>
                with _urlopen(f"{base}/api/runs/{done['run_id']}") as r:
                    run_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(run_data["molecule"]["formula"], "H2")
                self.assertLess(run_data["energies"]["total_energy"], -1.0)
            finally:
                server.shutdown()
                server.server_close()

    def test_standalone_cube_bundle_and_multiframe_irc_xyz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cube_path = Path(td) / "tiny.cube"
            # Minimal valid 2x2x2 cube with 1 H atom
            cube_path.write_text(
                "Title\nComment\n"
                "    1    0.000000    0.000000    0.000000\n"
                "    2    0.500000    0.000000    0.000000\n"
                "    2    0.000000    0.500000    0.000000\n"
                "    2    0.000000    0.000000    0.500000\n"
                "    1    0.000000    0.000000    0.000000    0.000000\n"
                " -0.1  0.2  0.3 -0.4  0.5 -0.2  0.1  0.4\n",
                encoding="utf-8",
            )
            bundle = RunBundle.from_path(cube_path)
            data = bundle.to_api_dict()
            self.assertEqual(data["molecule"]["formula"], "H")
            self.assertEqual(len(data["artifacts"]["cubes"]), 1)

            # Multi-frame IRC XYZ export
            irc_json = Path(td) / "irc.json"
            irc_json.write_text(
                json.dumps({
                    "schema_version": 1,
                    "program": "hartree-fock",
                    "status": "ok",
                    "calculation": "irc",
                    "reference": "rhf",
                    "method": "none",
                    "basis": "sto-3g",
                    "basis_type": "cartesian",
                    "scf_converged": True,
                    "natoms": 2,
                    "charge": 0,
                    "multiplicity": 1,
                    "atomic_numbers": [1, 1],
                    "coordinates_bohr": [[0, 0, 0], [0, 0, 1.4]],
                    "total_energy": -1.1,
                    "irc": [
                        {"direction": -1, "point": 1, "arc": -0.2, "energy": -1.12, "grad_max": 0.01, "coordinates_bohr": [[0, 0, 0], [0, 0, 1.3]]},
                        {"direction": 0, "point": 0, "arc": 0.0, "energy": -1.10, "grad_max": 0.0, "coordinates_bohr": [[0, 0, 0], [0, 0, 1.4]]},
                        {"direction": 1, "point": 1, "arc": 0.2, "energy": -1.13, "grad_max": 0.01, "coordinates_bohr": [[0, 0, 0], [0, 0, 1.5]]},
                    ],
                    "irc_endpoints": [],
                }),
                encoding="utf-8",
            )
            server, _ = create_server(workspace_root=td, initial_paths=[irc_json], port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with _urlopen(f"{base}/api/runs") as r:
                    rid = json.loads(r.read().decode("utf-8"))["runs"][0]["run_id"]
                with _urlopen(f"{base}/api/runs/{rid}/export/xyz?frames=all") as r:
                    traj_xyz = r.read().decode("utf-8")
                self.assertEqual(traj_xyz.count("IRC arc="), 3)
            finally:
                server.shutdown()
                server.server_close()

    @unittest.skipUnless(_DFT_BIN.is_file(), "Requires built planck-dft")
    def test_planck_dft_log_parsing_with_hfinp_geometry_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inp = td_path / "water_dft.hfinp"
            log = td_path / "water_dft.log"
            inp.write_text(
                """%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control
%begin_scf
    scf_type        rhf
    save_checkpoint .false.
%end_scf
%begin_dft
    exchange    b3lyp
    correlation lyp
%end_dft
%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom
%begin_coords
3
0 1
O   0.000000   0.000000   0.000000
H   0.757000   0.586000   0.000000
H  -0.757000   0.586000   0.000000
%end_coords
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(_DFT_BIN), str(inp)],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            log.write_text(proc.stdout + proc.stderr, encoding="utf-8")

            bundle = RunBundle.from_path(log)
            data = bundle.to_api_dict()
            self.assertEqual(data["identity"]["program"], "planck-dft")
            self.assertEqual(data["identity"]["reference"], "rks")
            self.assertEqual(data["identity"]["point_group"], "C2v")
            self.assertEqual(data["molecule"]["formula"], "H2O")
            self.assertEqual(data["molecule"]["natoms"], 3)
            self.assertLess(data["energies"]["total_energy"], -75.0)
            self.assertGreater(len(data["scf"]["history"]), 3)
            self.assertEqual(len(data["orbitals"]["energies_alpha_ev"]), 7)
            self.assertGreater(data["properties"]["dipole_mag_debye"], 1.0)


if __name__ == "__main__":
    unittest.main()
