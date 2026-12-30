"""Chemistry constants, full periodic table (Z=1..118), bond detection, and Kabsch RMSD."""

from __future__ import annotations

import math
from typing import Sequence

BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_KJ = 2625.4996394799
AU_TO_DEBYE = 2.541746473
HC_EV_NM = 1239.8419843320026

# (symbol, name, atomic_mass_amu, covalent_radius_ang, vdw_radius_ang, cpk_hex)
_PERIODIC_DATA: dict[int, tuple[str, str, float, float, float, str]] = {
    1:   ("H",  "Hydrogen",      1.00794,  0.31, 1.20, "#e8e8e8"),
    2:   ("He", "Helium",        4.00260,  0.28, 1.40, "#d9ffff"),
    3:   ("Li", "Lithium",       6.941,    1.28, 1.82, "#cc80ff"),
    4:   ("Be", "Beryllium",     9.01218,  0.96, 1.53, "#c2ff00"),
    5:   ("B",  "Boron",        10.811,    0.84, 1.92, "#ffb5b5"),
    6:   ("C",  "Carbon",       12.0107,   0.76, 1.70, "#686d76"),
    7:   ("N",  "Nitrogen",     14.0067,   0.71, 1.55, "#3b74f2"),
    8:   ("O",  "Oxygen",       15.9994,   0.66, 1.52, "#e83434"),
    9:   ("F",  "Fluorine",     18.9984,   0.57, 1.47, "#90e050"),
    10:  ("Ne", "Neon",         20.1797,   0.58, 1.54, "#b3e3f5"),
    11:  ("Na", "Sodium",       22.9898,   1.66, 2.27, "#ab5cf2"),
    12:  ("Mg", "Magnesium",    24.3050,   1.41, 1.73, "#8aff00"),
    13:  ("Al", "Aluminium",    26.9815,   1.21, 1.84, "#bfa6a6"),
    14:  ("Si", "Silicon",      28.0855,   1.11, 2.10, "#f0c8a0"),
    15:  ("P",  "Phosphorus",   30.9738,   1.07, 1.80, "#ff8000"),
    16:  ("S",  "Sulfur",       32.065,    1.05, 1.80, "#e8d830"),
    17:  ("Cl", "Chlorine",     35.453,    1.02, 1.75, "#1fd01f"),
    18:  ("Ar", "Argon",        39.948,    1.06, 1.88, "#80d1e3"),
    19:  ("K",  "Potassium",    39.0983,   2.03, 2.75, "#8f40d4"),
    20:  ("Ca", "Calcium",      40.078,    1.76, 2.31, "#3dff00"),
    21:  ("Sc", "Scandium",     44.9559,   1.70, 2.11, "#e6e6e6"),
    22:  ("Ti", "Titanium",     47.867,    1.60, 2.00, "#bfc2c7"),
    23:  ("V",  "Vanadium",     50.9415,   1.53, 2.00, "#a6a6ab"),
    24:  ("Cr", "Chromium",     51.9961,   1.39, 2.00, "#8a99c7"),
    25:  ("Mn", "Manganese",    54.9380,   1.39, 2.00, "#9c7ac7"),
    26:  ("Fe", "Iron",         55.845,    1.32, 2.00, "#e06633"),
    27:  ("Co", "Cobalt",       58.9332,   1.26, 2.00, "#f090a0"),
    28:  ("Ni", "Nickel",       58.6934,   1.24, 1.63, "#50d050"),
    29:  ("Cu", "Copper",       63.546,    1.32, 1.40, "#c88033"),
    30:  ("Zn", "Zinc",         65.38,     1.22, 1.39, "#7d80b0"),
    31:  ("Ga", "Gallium",      69.723,    1.22, 1.87, "#c28f8f"),
    32:  ("Ge", "Germanium",    72.64,     1.20, 2.11, "#668f8f"),
    33:  ("As", "Arsenic",      74.9216,   1.19, 1.85, "#bd80e3"),
    34:  ("Se", "Selenium",     78.96,     1.20, 1.90, "#ffa100"),
    35:  ("Br", "Bromine",      79.904,    1.20, 1.85, "#a62929"),
    36:  ("Kr", "Krypton",      83.798,    1.16, 2.02, "#5cb8d1"),
    37:  ("Rb", "Rubidium",     85.4678,   2.20, 3.03, "#702eb0"),
    38:  ("Sr", "Strontium",    87.62,     1.95, 2.49, "#00ff00"),
    39:  ("Y",  "Yttrium",      88.9059,   1.90, 2.10, "#94ffff"),
    40:  ("Zr", "Zirconium",    91.224,    1.75, 2.05, "#94e0e0"),
    41:  ("Nb", "Niobium",      92.9064,   1.64, 2.05, "#73c2c9"),
    42:  ("Mo", "Molybdenum",   95.96,     1.54, 2.05, "#54b5b5"),
    43:  ("Tc", "Technetium",   98.0,      1.47, 2.00, "#3b9e9e"),
    44:  ("Ru", "Ruthenium",   101.07,     1.46, 2.00, "#248f8f"),
    45:  ("Rh", "Rhodium",     102.9055,   1.42, 2.00, "#0a7d8c"),
    46:  ("Pd", "Palladium",   106.42,     1.39, 1.63, "#006985"),
    47:  ("Ag", "Silver",      107.8682,   1.45, 1.72, "#c0c0c0"),
    48:  ("Cd", "Cadmium",     112.411,    1.44, 1.58, "#ffd98f"),
    49:  ("In", "Indium",      114.818,    1.42, 1.93, "#a67573"),
    50:  ("Sn", "Tin",         118.710,    1.39, 2.17, "#668080"),
    51:  ("Sb", "Antimony",    121.760,    1.39, 2.06, "#9e63b5"),
    52:  ("Te", "Tellurium",   127.60,     1.38, 2.06, "#d47a00"),
    53:  ("I",  "Iodine",      126.9045,   1.39, 1.98, "#940094"),
    54:  ("Xe", "Xenon",       131.293,    1.40, 2.16, "#429eb0"),
    55:  ("Cs", "Cesium",      132.9055,   2.44, 3.43, "#57178f"),
    56:  ("Ba", "Barium",      137.327,    2.15, 2.68, "#00c900"),
    57:  ("La", "Lanthanum",   138.9055,   2.07, 2.40, "#70d4ff"),
    58:  ("Ce", "Cerium",      140.116,    2.04, 2.35, "#ffffc7"),
    59:  ("Pr", "Praseodymium",140.9077,   2.03, 2.39, "#d9ffc7"),
    60:  ("Nd", "Neodymium",   144.242,    2.01, 2.29, "#c7ffc7"),
    61:  ("Pm", "Promethium",  145.0,      1.99, 2.36, "#a3ffc7"),
    62:  ("Sm", "Samarium",    150.36,     1.98, 2.29, "#8fffc7"),
    63:  ("Eu", "Europium",    151.964,    1.98, 2.33, "#61ffc7"),
    64:  ("Gd", "Gadolinium",  157.25,     1.96, 2.37, "#45ffc7"),
    65:  ("Tb", "Terbium",     158.9254,   1.94, 2.21, "#30ffc7"),
    66:  ("Dy", "Dysprosium",  162.500,    1.92, 2.29, "#1fffc7"),
    67:  ("Ho", "Holmium",     164.9303,   1.92, 2.16, "#00ff9c"),
    68:  ("Er", "Erbium",      167.259,    1.89, 2.35, "#00e675"),
    69:  ("Tm", "Thulium",     168.9342,   1.90, 2.27, "#00d452"),
    70:  ("Yb", "Ytterbium",   173.054,    1.87, 2.42, "#00bf38"),
    71:  ("Lu", "Lutetium",    174.9668,   1.87, 2.21, "#00ab24"),
    72:  ("Hf", "Hafnium",     178.49,     1.75, 2.12, "#4dc2ff"),
    73:  ("Ta", "Tantalum",    180.9479,   1.70, 2.17, "#4da6ff"),
    74:  ("W",  "Tungsten",    183.84,     1.62, 2.10, "#2194d6"),
    75:  ("Re", "Rhenium",     186.207,    1.51, 2.05, "#267dab"),
    76:  ("Os", "Osmium",      190.23,     1.44, 2.00, "#266696"),
    77:  ("Ir", "Iridium",     192.217,    1.41, 2.00, "#175487"),
    78:  ("Pt", "Platinum",    195.084,    1.36, 1.75, "#d0d0e0"),
    79:  ("Au", "Gold",        196.9666,   1.36, 1.66, "#ffd123"),
    80:  ("Hg", "Mercury",     200.59,     1.32, 1.55, "#b8b8d0"),
    81:  ("Tl", "Thallium",    204.3833,   1.45, 1.96, "#a6544d"),
    82:  ("Pb", "Lead",        207.2,      1.46, 2.02, "#575961"),
    83:  ("Bi", "Bismuth",     208.9804,   1.48, 2.07, "#9e4fb5"),
    84:  ("Po", "Polonium",    209.0,      1.40, 1.97, "#ab5c00"),
    85:  ("At", "Astatine",    210.0,      1.50, 2.02, "#754f45"),
    86:  ("Rn", "Radon",       222.0,      1.50, 2.20, "#428296"),
    87:  ("Fr", "Francium",    223.0,      2.60, 3.48, "#420066"),
    88:  ("Ra", "Radium",      226.0,      2.21, 2.83, "#007d00"),
    89:  ("Ac", "Actinium",    227.0,      2.15, 2.47, "#70abfa"),
    90:  ("Th", "Thorium",     232.0381,   2.06, 2.45, "#00baff"),
    91:  ("Pa", "Protactinium",231.0359,   2.00, 2.43, "#00a1ff"),
    92:  ("U",  "Uranium",     238.0289,   1.96, 2.41, "#008fff"),
    93:  ("Np", "Neptunium",   237.0,      1.90, 2.39, "#0080ff"),
    94:  ("Pu", "Plutonium",   244.0,      1.87, 2.43, "#006bff"),
    95:  ("Am", "Americium",   243.0,      1.80, 2.44, "#545cf2"),
    96:  ("Cm", "Curium",      247.0,      1.69, 2.45, "#785ce3"),
    97:  ("Bk", "Berkelium",   247.0,      1.68, 2.44, "#8a4fe3"),
    98:  ("Cf", "Californium", 251.0,      1.68, 2.45, "#a136d4"),
    99:  ("Es", "Einsteinium", 252.0,      1.65, 2.45, "#b31fd4"),
    100: ("Fm", "Fermium",     257.0,      1.67, 2.45, "#b31fba"),
    101: ("Md", "Mendelevium", 258.0,      1.73, 2.46, "#b30da6"),
    102: ("No", "Nobelium",    259.0,      1.76, 2.46, "#bd0d87"),
    103: ("Lr", "Lawrencium",  262.0,      1.61, 2.46, "#c70066"),
    104: ("Rf", "Rutherfordium",267.0,     1.57, 2.40, "#cc0059"),
    105: ("Db", "Dubnium",     268.0,      1.49, 2.40, "#d1004f"),
    106: ("Sg", "Seaborgium",  271.0,      1.43, 2.40, "#d90045"),
    107: ("Bh", "Bohrium",     272.0,      1.41, 2.40, "#e00038"),
    108: ("Hs", "Hassium",     270.0,      1.34, 2.40, "#e6002e"),
    109: ("Mt", "Meitnerium",  276.0,      1.29, 2.40, "#eb0026"),
    110: ("Ds", "Darmstadtium",281.0,      1.28, 2.40, "#eb0026"),
    111: ("Rg", "Roentgenium", 280.0,      1.21, 2.40, "#eb0026"),
    112: ("Cn", "Copernicium", 285.0,      1.22, 2.40, "#eb0026"),
    113: ("Nh", "Nihonium",    284.0,      1.36, 2.40, "#eb0026"),
    114: ("Fl", "Flerovium",   289.0,      1.43, 2.40, "#eb0026"),
    115: ("Mc", "Moscovium",   288.0,      1.62, 2.40, "#eb0026"),
    116: ("Lv", "Livermorium", 293.0,      1.75, 2.40, "#eb0026"),
    117: ("Ts", "Tennessine",  294.0,      1.65, 2.40, "#eb0026"),
    118: ("Og", "Oganesson",   294.0,      1.57, 2.40, "#eb0026"),
}

ELEMENT_SYMBOLS: dict[int, str] = {z: d[0] for z, d in _PERIODIC_DATA.items()}
SYMBOL_TO_Z: dict[str, int] = {d[0].upper(): z for z, d in _PERIODIC_DATA.items()}
COVALENT_RADII: dict[int, float] = {z: d[3] for z, d in _PERIODIC_DATA.items()}
VDW_RADII: dict[int, float] = {z: d[4] for z, d in _PERIODIC_DATA.items()}
CPK_COLORS: dict[int, str] = {z: d[5] for z, d in _PERIODIC_DATA.items()}
ATOMIC_MASSES: dict[int, float] = {z: d[2] for z, d in _PERIODIC_DATA.items()}


def element_symbol(z: int) -> str:
    if z == 0:
        return "Bq"  # Ghost atom (BSSE/counterpoise)
    return ELEMENT_SYMBOLS.get(z, f"X{z}")


def symbol_to_z(sym: str) -> int:
    s = sym.strip().upper()
    if s in ("BQ", "GH", "X"):
        return 0
    return SYMBOL_TO_Z.get(s, 0)


def cpk_color(z: int) -> str:
    if z == 0:
        return "#66e0ff"
    return CPK_COLORS.get(z, "#ff69b4")


def covalent_radius(z: int) -> float:
    return COVALENT_RADII.get(z, 1.00)


def vdw_radius(z: int) -> float:
    return VDW_RADII.get(z, 1.80)


def sphere_radius(z: int) -> float:
    """Ball-and-stick visual radius in Angstrom."""
    if z == 0:
        return 0.22
    if z == 1:
        return 0.26
    r = covalent_radius(z)
    return max(0.32, min(0.72, 0.34 + 0.22 * r))


def formula_from_z(atomic_numbers: Sequence[int]) -> str:
    """Hill-system chemical formula string."""
    counts: dict[str, int] = {}
    for z in atomic_numbers:
        sym = element_symbol(z)
        counts[sym] = counts.get(sym, 0) + 1
    keys: list[str] = []
    if "C" in counts:
        keys.append("C")
        if "H" in counts:
            keys.append("H")
    for k in sorted(counts):
        if k not in keys:
            keys.append(k)
    return "".join(f"{k}{counts[k] if counts[k] > 1 else ''}" for k in keys)


def detect_bonds(
    atomic_numbers: Sequence[int],
    coords_ang: Sequence[Sequence[float]],
    tolerance: float = 0.42,
) -> list[dict]:
    """Detect covalent bonds using Alvarez covalent radii."""
    bonds: list[dict] = []
    n = len(atomic_numbers)
    for i in range(n):
        zi = atomic_numbers[i]
        if zi <= 0:
            continue
        ri = covalent_radius(zi)
        xi, yi, zi_c = coords_ang[i]
        for j in range(i + 1, n):
            zj = atomic_numbers[j]
            if zj <= 0:
                continue
            dx = xi - coords_ang[j][0]
            dy = yi - coords_ang[j][1]
            dz = zi_c - coords_ang[j][2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if 0.35 <= dist <= ri + covalent_radius(zj) + tolerance:
                bonds.append({"i": i, "j": j, "length": round(dist, 5), "order": 1.0})
    return bonds
