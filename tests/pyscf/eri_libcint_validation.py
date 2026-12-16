#!/usr/bin/env python3
"""Independent Gaussian integral validation against Libcint via PySCF (V03 / P1-07).

Runs `build/planck-eri-engine-validation --dump-dir <tmpdir>` to obtain 1e
(S, T, V) and full 2e AO ERI tensors from Obara-Saika, Head-Gordon-Pople,
Rys quadrature, and Auto across Cartesian and spherical bases (including
d-shells in 6-31G*, diffuse shells in aug-cc-pVDZ, and f-shells in cc-pVTZ),
and compares every element against Libcint (`mol.intor('int2e_*')`).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto

ROOT = Path(__file__).resolve().parents[2]
BASIS_DIR = ROOT / "basis-sets"
SYMBOLS = {1: "H", 2: "He", 3: "Li", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne"}


def _basis_file(name: str) -> str:
    for p in BASIS_DIR.iterdir():
        if p.name.lower() == name.lower():
            return str(p)
    raise FileNotFoundError(f"Basis file not found: {name}")


def _parse_gbs_planck_shells(gbs_path: str, elem: str) -> list[list]:
    """Parse Gaussian94 `.gbs` shells for `elem` in Planck's exact shell order:
    SP shells expand in-place into S then P, no general-contraction merging,
    and primitives inside contracted shells that duplicate an uncontracted
    1-primitive shell of the same L are dropped (`drop_redundant_primitives`)."""
    lines = Path(gbs_path).read_text().splitlines()
    raw_shells: list[tuple[str, list[tuple[float, float]]]] = []
    i = 0
    found = False
    while i < len(lines):
        tok = lines[i].strip().split()
        if tok and tok[0].upper() == elem.upper() and (len(tok) == 1 or tok[1] == "0"):
            found = True
            i += 1
            while i < len(lines):
                line = lines[i].strip()
                if line == "****":
                    break
                if not line or line.startswith("!"):
                    i += 1
                    continue
                parts = line.split()
                label = parts[0].upper()
                nprim = int(parts[1])
                scale = float(parts[2].replace("D", "E").replace("d", "e")) if len(parts) > 2 else 1.0
                if label == "SP":
                    s_prims, p_prims = [], []
                    for _ in range(nprim):
                        i += 1
                        vals = [float(x.replace("D", "E").replace("d", "e")) for x in lines[i].split()]
                        s_prims.append((vals[0], vals[1] * scale))
                        p_prims.append((vals[0], vals[2] * scale))
                    raw_shells.append(("S", s_prims))
                    raw_shells.append(("P", p_prims))
                else:
                    prims = []
                    for _ in range(nprim):
                        i += 1
                        vals = [float(x.replace("D", "E").replace("d", "e")) for x in lines[i].split()]
                        prims.append((vals[0], vals[1] * scale))
                    raw_shells.append((label, prims))
                i += 1
            break
        i += 1
    if not found:
        raise KeyError(f"Element {elem} not found in {gbs_path}")

    # Apply Planck's drop_redundant_primitives per (element, shell_label).
    free_exps = {
        (lbl, prims[0][0])
        for lbl, prims in raw_shells
        if len(prims) == 1
    }
    amap = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5}
    shells: list[list] = []
    for lbl, prims in raw_shells:
        if len(prims) >= 2:
            kept = [
                (e, c)
                for (e, c) in prims
                if not any(fl == lbl and abs(e - fe) <= 1e-12 * abs(e) for fl, fe in free_exps)
            ]
            if kept:
                prims = kept
        shells.append([amap[lbl]] + [[e, c] for (e, c) in prims])
    return shells


def _build_pyscf_mol(case: dict) -> tuple[gto.Mole, list[tuple[int, int, int]]]:
    gbs = _basis_file(case["basis"])
    atoms = []
    basis_map = {}
    planck_shells: list[tuple[int, int, int]] = []
    for idx, (z, xyz) in enumerate(zip(case["Z"], case["coords_bohr"])):
        sym = SYMBOLS[z]
        tag = f"{sym}{idx + 1}"
        atoms.append(f"{tag} {xyz[0]:.17g} {xyz[1]:.17g} {xyz[2]:.17g}")
        shs = _parse_gbs_planck_shells(gbs, sym)
        basis_map[tag] = shs
        per_l_count: dict[int, int] = {}
        for sh in shs:
            ang = sh[0]
            k = per_l_count.get(ang, 0)
            per_l_count[ang] = k + 1
            planck_shells.append((idx, ang, k))
    mol = gto.Mole()
    mol.atom = "\n".join(atoms)
    mol.basis = basis_map
    mol.unit = "Bohr"
    mol.cart = not case["spherical"]
    mol.symmetry = False
    mol.verbose = 0
    mol.build()
    return mol, planck_shells


def _dfact_odd(n: int) -> float:
    r = 1.0
    for m in range(n, 1, -2):
        r *= float(m)
    return r


def _planck_l3_sph_transform() -> tuple[np.ndarray, np.ndarray]:
    """Return (C_pl[7, 10], S_cart_unit[10, 10]) for Planck's L=3 spherical transform
    matching `src/basis/spherical.cpp::cart_to_sph_block(3)` + `normalize_cart_to_sph_rows`."""
    carts = [(lx, ly, 3 - lx - ly) for lx in range(3, -1, -1) for ly in range(3 - lx, -1, -1)]
    T = np.zeros((10, 7), dtype=np.float64)
    T[1, 0], T[6, 0] = 3.0, -1.0
    T[4, 1] = 1.0
    T[8, 2], T[1, 2], T[6, 2] = 4.0, -1.0, -1.0
    T[9, 3], T[2, 3], T[7, 3] = 2.0, -3.0, -3.0
    T[5, 4], T[0, 4], T[3, 4] = 4.0, -1.0, -1.0
    T[2, 5], T[7, 5] = 1.0, -1.0
    T[0, 6], T[3, 6] = 1.0, -3.0
    Tn = T.copy()
    for row, (lx, ly, lz) in enumerate(carts):
        Tn[row, :] *= math.sqrt(_dfact_odd(2 * lx - 1) * _dfact_odd(2 * ly - 1) * _dfact_odd(2 * lz - 1))
    C = np.linalg.pinv(Tn)

    def gmom(n: int, p: float = 2.0) -> float:
        return 0.0 if (n & 1) else _dfact_odd(n - 1) / ((2.0 * p) ** (n // 2)) * math.sqrt(math.pi / p)

    norms = [
        1.0 / math.sqrt(_dfact_odd(2 * lx - 1) * _dfact_odd(2 * ly - 1) * _dfact_odd(2 * lz - 1))
        for lx, ly, lz in carts
    ]
    S_c = np.zeros((10, 10), dtype=np.float64)
    for i, (lx1, ly1, lz1) in enumerate(carts):
        for j, (lx2, ly2, lz2) in enumerate(carts):
            S_c[i, j] = norms[i] * norms[j] * gmom(lx1 + lx2) * gmom(ly1 + ly2) * gmom(lz1 + lz2)
    S_c /= S_c[0, 0]
    for m in range(7):
        C[m] /= math.sqrt(float(C[m] @ S_c @ C[m]))
    return C, S_c


def _ao_alignment(
    mol: gto.Mole, planck_shells: list[tuple[int, int, int]], spherical: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (perm, scale, M_sph) mapping PySCF AO indices -> Planck AO indices."""
    ao_loc = mol.ao_loc_nr()
    nao = mol.nao_nr()
    # Map (atom_idx, L, k-th shell of L on atom) -> PySCF shell index.
    py_shells: dict[tuple[int, int, int], int] = {}
    per_atom_l: dict[tuple[int, int], int] = {}
    for ish in range(mol.nbas):
        atom_idx = mol.bas_atom(ish)
        ang = mol.bas_angular(ish)
        k = per_atom_l.get((atom_idx, ang), 0)
        per_atom_l[(atom_idx, ang)] = k + 1
        py_shells[(atom_idx, ang, k)] = ish

    perm_list: list[int] = []
    for key in planck_shells:
        ish = py_shells[key]
        ang = key[1]
        p0, p1 = int(ao_loc[ish]), int(ao_loc[ish + 1])
        if spherical and ang == 1:
            # Planck spherical order is m = -L..+L for all L (libmsym convention):
            # for L=1, that is (py, pz, px) vs PySCF's (px, py, pz).
            assert p1 - p0 == 3
            perm_list.extend([p0 + 1, p0 + 2, p0])
        else:
            perm_list.extend(range(p0, p1))

    perm = np.array(perm_list, dtype=int)
    S_raw = mol.intor("int1e_ovlp_sph" if spherical else "int1e_ovlp_cart")
    S_perm = S_raw[np.ix_(perm, perm)]
    M_sph = np.eye(nao, dtype=np.float64)
    if spherical:
        scale = np.ones(nao, dtype=float)
        # For L >= 3, Planck's normalized_pseudoinverse chooses a non-orthogonal
        # basis of the exact same 2L+1 real-spherical harmonic subspace.
        if any(ang == 3 for _, ang, _ in planck_shells):
            C_pl3, S_c3 = _planck_l3_sph_transform()
            carts3 = [(lx, ly, 3 - lx - ly) for lx in range(3, -1, -1) for ly in range(3 - lx, -1, -1)]
            # PySCF's single-shell cart->sph coefficient block for L=3 (orthonormal wrt S_cart):
            # build a dummy 1-atom L=3 Mole to get exact shell cart2sph & cart self-norms cleanly.
            m3 = gto.M(atom="F 0 0 0", basis={"F": [[3, [1.0, 1.0]]]}, spin=1, cart=False, verbose=0)
            s_c_raw = m3.intor("int1e_ovlp_cart")
            scale3 = 1.0 / np.sqrt(np.diag(s_c_raw))
            c_lib3 = m3.cart2sph_coeff(normalized="sp") / scale3[:, None]
            A3 = C_pl3 @ S_c3 @ c_lib3  # [7, 7]
            off = 0
            for key in planck_shells:
                ish = py_shells[key]
                nfn = int(ao_loc[ish + 1] - ao_loc[ish])
                if key[1] == 3:
                    M_sph[off : off + nfn, off : off + nfn] = A3
                off += nfn
    else:
        # Planck normalizes every Cartesian AO component so diag(S) == 1.
        scale = 1.0 / np.sqrt(np.diag(S_perm))
    return perm, scale, M_sph


def main() -> int:
    exe = ROOT / "build" / "planck-eri-engine-validation"
    if not exe.is_file():
        print(f"FAIL: missing executable {exe}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            [str(exe), "--dump-dir", str(tmp_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            return proc.returncode
        print(proc.stdout.strip())

        manifest = json.loads((tmp_path / "manifest.json").read_text())
        failures = 0
        for case in manifest["cases"]:
            name = case["name"]
            nb = case["nb"]
            sph = case["spherical"]
            cdir = tmp_path / name

            mol, planck_shells = _build_pyscf_mol(case)
            assert mol.nao_nr() == nb, f"{name}: nao mismatch {mol.nao_nr()} vs {nb}"
            perm, scale, M_sph = _ao_alignment(mol, planck_shells, sph)

            suf = "sph" if sph else "cart"
            S_ref = M_sph @ (mol.intor(f"int1e_ovlp_{suf}")[np.ix_(perm, perm)] * np.outer(scale, scale)) @ M_sph.T
            T_ref = M_sph @ (mol.intor(f"int1e_kin_{suf}")[np.ix_(perm, perm)] * np.outer(scale, scale)) @ M_sph.T
            V_ref = M_sph @ (mol.intor(f"int1e_nuc_{suf}")[np.ix_(perm, perm)] * np.outer(scale, scale)) @ M_sph.T

            S_pl = np.fromfile(cdir / "S.bin", dtype=np.float64).reshape(nb, nb)
            T_pl = np.fromfile(cdir / "T.bin", dtype=np.float64).reshape(nb, nb)
            V_pl = np.fromfile(cdir / "V.bin", dtype=np.float64).reshape(nb, nb)

            s_err = float(np.max(np.abs(S_pl - S_ref)))
            t_err = float(np.max(np.abs(T_pl - T_ref)))
            v_err = float(np.max(np.abs(V_pl - V_ref)))
            if max(s_err, t_err, v_err) > 1e-11:
                print(f"FAIL {name} 1e vs Libcint: S={s_err:.2e} T={t_err:.2e} V={v_err:.2e}")
                failures += 1

            eri_raw = mol.intor(f"int2e_{suf}", aosym="s1").reshape(nb, nb, nb, nb)
            eri_ref = eri_raw[np.ix_(perm, perm, perm, perm)]
            eri_ref *= scale[:, None, None, None] * scale[None, :, None, None] * scale[None, None, :, None] * scale[None, None, None, :]
            if sph and any(ang == 3 for _, ang, _ in planck_shells):
                for axis in range(4):
                    eri_ref = np.tensordot(M_sph, eri_ref, axes=([1], [axis]))
                    eri_ref = np.moveaxis(eri_ref, 0, axis)
            ref_norm = max(1.0, float(np.linalg.norm(eri_ref)))

            msg_parts = []
            for eng in ("os", "hgp", "rys", "auto"):
                eri_pl = np.fromfile(cdir / f"eri_{eng}.bin", dtype=np.float64).reshape(nb, nb, nb, nb)
                diff = eri_pl - eri_ref
                max_abs = float(np.max(np.abs(diff)))
                rel = float(np.linalg.norm(diff)) / ref_norm
                msg_parts.append(f"{eng}:max={max_abs:.2e},rel={rel:.2e}")
                if max_abs > 1e-10 or rel > 1e-11:
                    failures += 1
            print(f"[Libcint] {name:22s} 1e=({s_err:.1e},{t_err:.1e},{v_err:.1e}) | " + " ".join(msg_parts))

        if failures:
            print(f"FAILED: {failures} Libcint comparisons exceeded tolerance", file=sys.stderr)
            return 1
        print("eri_libcint_validation: ALL CHECKS PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
