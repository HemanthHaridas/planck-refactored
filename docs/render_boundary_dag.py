"""Render the module DAG of POSTHF_DFT_BOUNDARY.md as an SVG, measured from a build.

usage: python3 docs/render_boundary_dag.py <build dir> [<output.svg>]

Library nodes and their edges come from CMake's File API (policy variants
collapsed into one node). Code that consumers still compile themselves is
grouped (opt, freq, CASSCF/CI, CC, DFT core, the DFT and HF workflows) and its
edges come from nm: each strong undefined symbol of a live object, resolved to
the library or group that defines it. The graph is transitively reduced, so an
arrow means a direct dependency, and laid out in layers with callers above
callees. Needs a configured, built tree (compile_commands.json, the File API
reply and the objects); no Graphviz."""
import collections, json, pathlib, re, subprocess, sys
from xml.sax.saxutils import escape

BUILD = pathlib.Path(sys.argv[1]).resolve()
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).with_name("posthf_dft_boundary_dag.svg")
SRC = str(BUILD.parent / "src") + "/"
FRONT_ENDS = {"hartree-fock": "hartree-fock", "planck-dft": "planck-dft", "planck-mpi": "planck-mpi"}
POLICY = re.compile(r"_(serial|openmp_runtime|openmp|mpi)$")


def library_node(name):
    """Planck's own libraries only; external builds (libxc, libecpint, libmsym,
    D3/D4) are left out of the figure."""
    if name.startswith("planck_") and name not in ("planck_lookup", "planck_eigen", "planck_xc",
                                                   "planck_msym", "planck_dispersion"):
        return POLICY.sub("", name).removeprefix("planck_")
    return None


def group(rel):
    """Node for a source its consumers still compile themselves."""
    if rel in ("driver.cpp", "dft/main.cpp", "mpi/main.cpp"):
        return None  # the executable's own main
    if rel == "hf_driver.cpp":
        return "HF workflow"
    if rel in ("dft/driver.cpp", "dft/udh_driver.cpp", "dft/dispersion.cpp"):
        return "DFT workflow"
    if rel.startswith("dft/"):
        return "DFT core"
    if rel.startswith(("post_hf/casscf/", "post_hf/ci/")) or rel in ("post_hf/fci.cpp", "post_hf/fciqmc_driver.cpp"):
        return "CASSCF/CI"
    if rel.startswith("post_hf/cc/"):
        return "CC"
    return rel.split("/")[0]  # opt, freq


def nm(path):
    out = subprocess.run(["nm", "-P", str(path)], capture_output=True, text=True).stdout
    defs, undefs = set(), set()
    for line in out.splitlines():
        f = line.split()
        if len(f) < 2 or f[0].endswith(":"):
            continue
        (undefs if f[1] == "U" else defs if f[1] in "TDBSR" else set()).add(f[0])
    return defs, undefs


# Library edges: the File API lists every target a target depends on.
reply = BUILD / ".cmake/api/v1/reply"
edges = collections.defaultdict(set)
for path in reply.glob("target-*.json"):
    target = json.loads(path.read_text())
    node = library_node(target["name"])
    if node is None or target["type"] != "STATIC_LIBRARY":
        continue
    edges[node]
    for dependency in target.get("dependencies", []):
        other = library_node(dependency["id"].split("::")[0])
        if other and other != node:
            edges[node].add(other)

# Consumer-compiled groups: symbols resolved through nm.
owner = {}
for archive in BUILD.glob("libplanck_*.a"):
    node = library_node(archive.stem.removeprefix("lib"))
    for symbol in nm(archive)[0]:
        owner.setdefault(symbol, node)
objects = collections.defaultdict(dict)  # executable -> rel -> object
for entry in json.load(open(BUILD / "compile_commands.json")):
    match = re.search(r"CMakeFiles/(.+?)\.dir/", entry["command"])
    if match and match.group(1) in FRONT_ENDS and entry["file"].startswith(SRC):
        objects[match.group(1)][entry["file"][len(SRC):]] = BUILD / entry["output"]
undefined = {}
for executable, sources in objects.items():
    for rel, obj in sources.items():
        if rel in undefined:
            continue
        defs, undefs = nm(obj)
        node = group(rel) or FRONT_ENDS[executable]
        for symbol in defs:
            owner.setdefault(symbol, node)
        undefined[rel] = (node, undefs)
for rel, (node, undefs) in undefined.items():
    edges[node]
    for symbol in undefs:
        if owner.get(symbol) not in (None, node):
            edges[node].add(owner[symbol])
for executable, sources in objects.items():  # an executable builds every group it compiles
    edges[executable] |= {group(rel) for rel in sources if group(rel)}
for node in list(edges):
    for other in edges[node]:
        edges[other]

# Transitive reduction: drop u -> v when v is reachable from u another way.
def reach(start, skip):
    seen, pending = set(), [c for c in edges[start] if c != skip]
    while pending:
        n = pending.pop()
        if n not in seen:
            seen.add(n)
            pending.extend(edges[n])
    return seen

if any(n in reach(n, None) for n in edges):
    sys.exit("the graph has a cycle")
reduced = {u: {v for v in vs if v not in reach(u, v)} for u, vs in edges.items()}

# Layers: sinks at the bottom, every node one above its highest callee.
layer = {}
def depth(n):
    if n not in layer:
        layer[n] = 1 + max((depth(c) for c in reduced[n]), default=-1)
    return layer[n]
for n in reduced:
    depth(n)
rows = collections.defaultdict(list)
for n in sorted(reduced):
    rows[layer[n]].append(n)
callers = collections.defaultdict(set)
for u, vs in reduced.items():
    for v in vs:
        callers[v].add(u)
position = {}
for sweep in range(12):  # barycentre ordering, alternating direction
    order = sorted(rows, reverse=sweep % 2 == 0)
    for r in order:
        for i, n in enumerate(rows[r]):
            position.setdefault(n, i)
        neighbours = callers if sweep % 2 == 0 else reduced
        rows[r].sort(key=lambda n: sum(position[m] for m in neighbours[n]) / len(neighbours[n])
                     if neighbours[n] else position[n])
        for i, n in enumerate(rows[r]):
            position[n] = i

# Categories and colours.
FORBIDDEN = {"CASSCF/CI", "CC", "cc_generated"}
def category(n):
    if n in FRONT_ENDS.values():
        return "front"
    if n in FORBIDDEN:
        return "forbidden"
    if n in ("DFT core", "DFT workflow"):
        return "dft"
    if n in ("HF workflow", "opt", "freq"):
        return "workflow"
    return "library"
STYLE = {"front": ("#e5e7eb", "#4b5563"), "forbidden": ("#fde2e1", "#b42318"), "dft": ("#dcfce7", "#15803d"),
         "workflow": ("#fef3c7", "#b45309"), "library": ("#dbeafe", "#1d4ed8")}

# Geometry.
CHAR, PAD, HEIGHT, GAP_X, GAP_Y, MARGIN = 7.0, 18, 28, 16, 70, 30
width = {n: len(n) * CHAR + PAD for n in reduced}
row_width = {r: sum(width[n] for n in ns) + GAP_X * (len(ns) - 1) for r, ns in rows.items()}
canvas = max(row_width.values()) + 2 * MARGIN
top = max(rows)
xy = {}
for r, ns in rows.items():
    x = MARGIN + (canvas - 2 * MARGIN - row_width[r]) / 2
    y = MARGIN + 40 + (top - r) * (HEIGHT + GAP_Y)
    for n in ns:
        xy[n] = (x, y)
        x += width[n] + GAP_X
LEGEND = (("library", "policy library"), ("workflow", "HF workflow, opt, freq (compiled by consumers)"),
          ("dft", "DFT (compiled by consumers)"), ("forbidden", "unreachable from the DFT targets (contract)"),
          ("front", "executable"))
legend_y = MARGIN + 40 + (top + 1) * (HEIGHT + GAP_Y)
legend, x, y = [], MARGIN, legend_y  # wrap onto further rows when an item does not fit
for key, label in LEGEND:
    item = 20 + len(label) * 6.6
    if x > MARGIN and x + item > canvas - MARGIN:
        x, y = MARGIN, y + 22
    legend.append((key, label, x, y))
    x += item + 24
total_height = y + 60

svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas:.0f}" height="{total_height:.0f}" '
       f'viewBox="0 0 {canvas:.0f} {total_height:.0f}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
       '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
       'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#6b7280"/></marker></defs>',
       '<rect width="100%" height="100%" fill="#ffffff"/>',
       f'<text x="{MARGIN}" y="{MARGIN + 6}" font-size="15" font-weight="bold">Planck module DAG '
       '(callers above callees; an arrow is a direct dependency)</text>']
for u, vs in sorted(reduced.items()):
    ux, uy = xy[u]
    for v in sorted(vs):
        vx, vy = xy[v]
        x1, y1 = ux + width[u] / 2, uy + HEIGHT
        x2, y2 = vx + width[v] / 2, vy
        bend = (y2 - y1) / 2
        colour = "#b42318" if v in FORBIDDEN else "#6b7280"
        # An edge that skips layers is drawn fainter, so adjacent layers read first.
        opacity = 0.75 if layer[u] - layer[v] == 1 else 0.35
        svg.append(f'<path d="M{x1:.1f},{y1:.1f} C{x1:.1f},{y1 + bend:.1f} {x2:.1f},{y2 - bend:.1f} {x2:.1f},{y2:.1f}" '
                   f'fill="none" stroke="{colour}" stroke-width="1.1" stroke-opacity="{opacity}" marker-end="url(#arrow)"/>')
for n, (x, y) in sorted(xy.items()):
    fill, stroke = STYLE[category(n)]
    svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width[n]:.1f}" height="{HEIGHT}" rx="5" '
               f'fill="{fill}" stroke="{stroke}"/>')
    svg.append(f'<text x="{x + width[n] / 2:.1f}" y="{y + HEIGHT / 2 + 4:.1f}" text-anchor="middle">{escape(n)}</text>')
for key, label, x, y in legend:
    fill, stroke = STYLE[key]
    svg.append(f'<rect x="{x:.1f}" y="{y}" width="14" height="14" rx="3" fill="{fill}" stroke="{stroke}"/>')
    svg.append(f'<text x="{x + 20:.1f}" y="{y + 11}">{escape(label)}</text>')
svg.append(f'<text x="{MARGIN}" y="{total_height - 22:.0f}" fill="#4b5563">Generated by docs/render_boundary_dag.py '
           'from the CMake File API and nm. Policy variants are one node; external builds are omitted.</text>')
svg.append('</svg>')
OUT.write_text("\n".join(svg) + "\n")
print(f"{OUT}: {len(reduced)} nodes, {sum(map(len, reduced.values()))} edges after reduction "
      f"({sum(map(len, edges.values()))} before), {top + 1} layers")
