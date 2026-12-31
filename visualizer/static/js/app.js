/**
 * app.js — Main Planck Workbench controller.
 */
import { api } from './api.js';
import { MoleculeViewport } from './viewport/scene.js';
import { kabschAlign } from './viewport/compare.js';
import { drawLinePlot, drawSpectrumPlot, drawMODiagram, drawIRCPlot, drawBarChart } from './plots/charts.js';
import { JobEditorModal } from './panels/editor.js';

const HARTREE_TO_KCAL = 627.5094740631;
const HARTREE_TO_KJ = 2625.4996394799;

const state = {
  runs: new Map(),      // run_id -> full API dict
  runOrder: [],
  activeId: null,
  compareId: null,
  compareMode: false,
  kabschOverlay: false,
  activeTab: null,
  currentDir: null,
  parentDir: null,
  hasChkdump: false,
  // Interactive state
  activeFrame: 0,
  activeModeIdx: 0,
  fwhmIR: 24,
  fwhmUV: 0.35,
  uvUnit: 'nm',
  specChannel: 'ir',
  moShowAll: false,
  // Surface cache for active run
  surfaceGrid: null,
  surfaceMeta: null,
  activeMO: null,
  // Playback timer
  playTimer: null,
  rawLogFull: '',
};

// ---------------------------------------------------------------------------
// Viewports
// ---------------------------------------------------------------------------
let vpCompare = null;
const vpMain = new MoleculeViewport(document.getElementById('vp-primary'), {
  onMeasure: (text) => showHud(text),
  onCameraChange: (cam) => {
    if (state.compareMode && !state.kabschOverlay && vpCompare) {
      vpCompare.applyCameraState(cam);
    }
  },
});

function ensureCompareViewport() {
  if (!vpCompare) {
    vpCompare = new MoleculeViewport(document.getElementById('vp-compare'), {
      onCameraChange: (cam) => {
        if (state.compareMode && !state.kabschOverlay) {
          vpMain.applyCameraState(cam);
        }
      },
    });
    vpCompare.setTheme(document.documentElement.dataset.theme);
  }
}

function showHud(text) {
  const el = document.getElementById('vp-hud');
  if (!text) { el.style.display = 'none'; return; }
  el.textContent = text;
  el.style.display = 'block';
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
}

function fmt(v, digits = 6) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return Number(v).toFixed(digits);
}

// ---------------------------------------------------------------------------
// Workspace Explorer
// ---------------------------------------------------------------------------
async function loadDirectory(path = null) {
  const data = await api.listWorkspace(path);
  state.currentDir = data.path;
  state.parentDir = data.parent;
  document.getElementById('dir-path').textContent = data.path;
  document.getElementById('dir-path').title = data.path;

  const list = document.getElementById('file-list');
  list.innerHTML = '';

  for (const d of data.dirs) {
    const row = document.createElement('div');
    row.className = 'file-item';
    row.innerHTML = `<span class="file-name">📁 ${esc(d.name)}</span>`;
    row.onclick = () => loadDirectory(d.path);
    list.appendChild(row);
  }
  for (const f of data.files) {
    const row = document.createElement('div');
    row.className = 'file-item';
    row.innerHTML = `<span class="file-name" title="${esc(f.name)}">${esc(f.name)}</span><span class="tag">${esc(f.ext)}</span>`;
    row.onclick = () => openFile(f.path);
    list.appendChild(row);
  }
  if (!data.dirs.length && !data.files.length) {
    list.innerHTML = '<div style="color:var(--text3);font-size:11px;padding:4px;">No Planck artifacts here.</div>';
  }
}

async function openFile(path) {
  try {
    showHud('Loading...');
    const run = await api.openPath(path);
    registerRun(run, true);
    showHud('');
  } catch (err) {
    showHud(`Error: ${err.message}`);
  }
}

function registerRun(run, activate = true) {
  state.runs.set(run.run_id, run);
  if (!state.runOrder.includes(run.run_id)) state.runOrder.push(run.run_id);
  if (activate) selectRun(run.run_id);
  renderRunList();
}

function renderRunList() {
  const list = document.getElementById('run-list');
  document.getElementById('run-count').textContent = String(state.runOrder.length);
  document.getElementById('btn-close-all').style.display = state.runOrder.length > 0 ? '' : 'none';
  list.innerHTML = '';
  for (const rid of state.runOrder) {
    const r = state.runs.get(rid);
    if (!r) continue;
    const row = document.createElement('div');
    row.className = 'run-item' + (rid === state.activeId ? ' active' : '');
    const pinLabel = rid === state.compareId ? 'B' : 'Pin B';
    row.innerHTML = `
      <div style="min-width:0;flex:1;">
        <div class="file-name">${esc(r.name)}</div>
        <div style="font-size:10px;color:var(--text3);">${esc(r.molecule.formula || '?')} · ${esc(r.identity.basis)}</div>
      </div>
      <div style="display:flex;gap:3px;flex-shrink:0;">
        <button class="btn btn-sm ${rid === state.compareId ? 'active' : ''}" data-pin="${rid}" title="Pin as Compare Run B">${pinLabel}</button>
        <button class="btn btn-sm" data-close="${rid}" title="Close run">✕</button>
      </div>
    `;
    row.onclick = (e) => {
      if (e.target.dataset.close) {
        e.stopPropagation();
        closeRun(rid);
        return;
      }
      if (e.target.dataset.pin) {
        e.stopPropagation();
        state.compareId = state.compareId === rid ? null : rid;
        renderRunList();
        if (state.compareMode) updateCompareView();
        return;
      }
      selectRun(rid);
    };
    list.appendChild(row);
  }
}

function resetWorkbenchEmpty() {
  stopTrajectoryPlay();
  state.activeId = null;
  state.compareId = null;
  state.compareMode = false;
  state.kabschOverlay = false;
  state.activeTab = null;
  state.surfaceGrid = null;
  state.surfaceMeta = null;
  state.activeMO = null;
  vpMain.clearSurface();
  vpMain.setChargeColoring(null);
  vpMain.setOverlayMolecule(null, null);
  vpMain.setMolecule(null, { fit: false });
  showHud('');
  document.getElementById('hdr-run-badge').textContent = 'No run loaded';
  document.getElementById('btn-view-log').style.display = 'none';
  document.getElementById('btn-compare').classList.remove('active');
  document.getElementById('btn-kabsch').classList.remove('active');
  document.getElementById('btn-kabsch').style.display = 'none';
  document.getElementById('vp-compare-slot').style.display = 'none';
  document.getElementById('sec-surfaces').style.display = 'none';
  document.getElementById('control-strip').style.display = 'none';
  document.getElementById('tab-bar').innerHTML = '';
  document.getElementById('plot-subbar').innerHTML = '';
  const canvas = document.getElementById('plot-canvas');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById('insp-content').style.display = 'none';
  document.getElementById('insp-empty').style.display = '';
  vpMain.resize();
}

async function closeRun(rid) {
  await api.deleteRun(rid).catch(() => {});
  state.runs.delete(rid);
  state.runOrder = state.runOrder.filter(id => id !== rid);
  if (state.compareId === rid) state.compareId = null;

  if (state.activeId === rid) {
    if (state.runOrder.length > 0) {
      selectRun(state.runOrder[0]);
    } else {
      resetWorkbenchEmpty();
      renderRunList();
    }
  } else {
    renderRunList();
    if (state.compareMode) updateCompareView();
  }
}

async function closeAllRuns() {
  const ids = state.runOrder.slice();
  for (const rid of ids) {
    await api.deleteRun(rid).catch(() => {});
  }
  state.runs.clear();
  state.runOrder = [];
  resetWorkbenchEmpty();
  renderRunList();
}

// ---------------------------------------------------------------------------
// Active Run Rendering
// ---------------------------------------------------------------------------
function selectRun(runId) {
  const run = state.runs.get(runId);
  if (!run) return;
  stopTrajectoryPlay();
  state.activeId = runId;
  state.surfaceGrid = null;
  state.surfaceMeta = null;
  state.activeMO = null;
  state.activeFrame = 0;
  state.activeModeIdx = 0;
  vpMain.clearSurface();
  vpMain.setChargeColoring(null);

  const id = run.identity;
  document.getElementById('hdr-run-badge').textContent =
    `${run.name} · ${id.reference.toUpperCase()} / ${id.basis} (${id.calculation})`;
  document.getElementById('btn-view-log').style.display = run.has_raw_log ? '' : 'none';

  vpMain.setMolecule(run.molecule, {
    fit: true,
    properties: run.properties,
    gradient: run.gradient,
  });
  if (!run.molecule?.natoms) {
    showHud('No 3D coordinates in this log — drop the matching .hfinp, .json, or .hfchk to display geometry');
  } else {
    showHud('');
  }

  // Volumetric section visibility + attached .cube files
  const cubes = run.artifacts?.cubes || [];
  const canSurf = Boolean(run.orbitals?.can_generate_cubes && state.hasChkdump) || Boolean(cubes.length);
  document.getElementById('sec-surfaces').style.display = canSurf ? '' : 'none';
  if (run.orbitals?.n_alpha) {
    document.getElementById('surf-idx').value = String(run.orbitals.n_alpha);
  }
  const cubeList = document.getElementById('cube-file-list');
  cubeList.innerHTML = '';
  for (const c of cubes) {
    const btn = document.createElement('button');
    btn.className = 'btn btn-sm';
    btn.textContent = `🧊 ${c.name}`;
    btn.title = c.path;
    btn.onclick = () => loadCubeSurface(c.path, c.name);
    cubeList.appendChild(btn);
  }
  if (cubes.length && !run.artifacts?.json && !run.artifacts?.hfchk && !run.artifacts?.log) {
    loadCubeSurface(cubes[0].path, cubes[0].name);
  }

  renderRunList();
  renderInspector(run);
  buildTabs(run);
  if (state.compareMode) updateCompareView();
}

function renderInspector(run) {
  document.getElementById('insp-empty').style.display = 'none';
  const box = document.getElementById('insp-content');
  box.style.display = 'block';

  const id = run.identity;
  const mol = run.molecule;
  const en = run.energies || {};
  const prop = run.properties || {};

  const kv = (k, v, cls = '') =>
    `<div class="kv-row"><span class="kv-k">${esc(k)}</span><span class="kv-v ${cls}">${esc(v)}</span></div>`;

  let html = `<div class="sec"><div class="sec-hdr"><span>Identity</span></div>`;
  html += kv('Program', id.program);
  html += kv('Calculation', id.calculation);
  html += kv('Reference', id.reference.toUpperCase());
  if (id.functional) html += kv('Functional', `${id.functional.exchange}/${id.functional.correlation}`);
  else if (id.method && id.method !== 'none') html += kv('Method', id.method.toUpperCase());
  html += kv('Basis', `${id.basis} (${id.basis_type})`);
  if (id.point_group) html += kv('Point Group', id.point_group, 'teal');
  html += kv('Formula', `${mol.formula} (${mol.natoms} atoms)`);
  html += kv('Charge / Mult', `${mol.charge} / ${mol.multiplicity} (${mol.n_electrons} e⁻)`);
  html += `</div>`;

  // Energies
  if (Object.keys(en).length) {
    html += `<div class="sec"><div class="sec-hdr"><span>Energies (Eh)</span></div>`;
    if (en.total_energy !== undefined) html += kv('Total Energy', fmt(en.total_energy, 8), 'teal');
    if (en.scf_total_energy !== undefined && en.scf_total_energy !== en.total_energy) {
      html += kv('SCF Energy', fmt(en.scf_total_energy, 8));
    }
    if (en.correlation_energy !== undefined) html += kv('Correlation', fmt(en.correlation_energy, 8));
    if (en.electronic_energy !== undefined) html += kv('Electronic', fmt(en.electronic_energy, 8));
    if (en.nuclear_repulsion !== undefined) html += kv('Nuclear Rep.', fmt(en.nuclear_repulsion, 8));
    if (en.dispersion_energy) html += kv('Dispersion', fmt(en.dispersion_energy, 8));
    if (en.solvation_energy) html += kv('PCM Solvation', fmt(en.solvation_energy, 8));
    html += `</div>`;
  }

  // Counterpoise / BSSE
  if (run.counterpoise) {
    const cp = run.counterpoise;
    html += `<div class="sec"><div class="sec-hdr"><span>BSSE / Counterpoise</span></div>`;
    if (cp.interaction_energy_raw !== undefined) html += kv('ΔE (raw)', `${fmt(cp.interaction_energy_raw * HARTREE_TO_KCAL, 3)} kcal/mol`);
    if (cp.interaction_energy_cp !== undefined) html += kv('ΔE (CP)', `${fmt(cp.interaction_energy_cp * HARTREE_TO_KCAL, 3)} kcal/mol`, 'teal');
    if (cp.bsse_energy !== undefined) html += kv('BSSE', `${fmt(cp.bsse_energy * HARTREE_TO_KCAL, 3)} kcal/mol`, 'orange');
    html += `</div>`;
  }

  // Gradient
  if (run.gradient) {
    html += `<div class="sec"><div class="sec-hdr"><span>Gradient (Ha/Bohr)</span></div>`;
    if (run.gradient.max !== null) html += kv('max |g|', run.gradient.max.toExponential(3));
    if (run.gradient.rms !== null) html += kv('rms |g|', run.gradient.rms.toExponential(3));
    html += `</div>`;
  }

  // Multipoles & Polarizability
  if (prop.dipole_mag_debye !== undefined || prop.polarizability_isotropic_au !== undefined) {
    html += `<div class="sec"><div class="sec-hdr"><span>Multipoles &amp; Response</span></div>`;
    if (prop.dipole_mag_debye !== undefined) html += kv('Dipole |μ|', `${fmt(prop.dipole_mag_debye, 4)} D`, 'teal');
    if (prop.cc_dipole_mag_debye !== undefined) html += kv('CC Dipole |μ|', `${fmt(prop.cc_dipole_mag_debye, 4)} D`, 'orange');
    if (prop.polarizability_isotropic_au !== undefined) html += kv('Iso α', `${fmt(prop.polarizability_isotropic_au, 4)} a.u.`);
    if (prop.polarizability_anisotropy_au !== undefined) html += kv('Aniso Δα', `${fmt(prop.polarizability_anisotropy_au, 4)} a.u.`);
    html += `</div>`;
  }

  // Multireference / FCIQMC
  if (run.multiref) {
    const mr = run.multiref;
    html += `<div class="sec"><div class="sec-hdr"><span>Multireference / Exact</span></div>`;
    if (mr.active_space) html += kv('Active Space', mr.active_space);
    if (mr.casscf_spin_s2 !== null && mr.casscf_spin_s2 !== undefined) html += kv('CAS ⟨S²⟩', fmt(mr.casscf_spin_s2, 5));
    if (mr.fciqmc_shift) {
      const s = mr.fciqmc_shift;
      html += kv('FCIQMC Shift', `${fmt(s.energy, 6)} ± ${fmt(s.error, 6)}`, s.plateau ? 'green' : 'orange');
    }
    if (mr.fciqmc_projected) {
      const p = mr.fciqmc_projected;
      html += kv('FCIQMC Proj.', `${fmt(p.energy, 6)} ± ${fmt(p.error, 6)}`, p.plateau ? 'green' : 'orange');
    }
    html += `</div>`;
  }

  // Atomic Charges (Mulliken / Löwdin / ESP / RESP)
  const chargeKey = prop.resp_charges ? 'resp_charges'
    : prop.esp_charges ? 'esp_charges'
    : prop.mulliken_charges ? 'mulliken_charges'
    : prop.lowdin_charges ? 'lowdin_charges' : null;
  if (chargeKey) {
    const charges = prop[chargeKey];
    const lbl = chargeKey.replace('_charges', '').toUpperCase();
    html += `<div class="sec"><div class="sec-hdr"><span>Atomic Charges (${lbl})</span><button class="btn btn-sm" id="btn-color-q">Color 3D</button></div>`;
    charges.slice(0, 18).forEach((q, i) => {
      html += kv(`${mol.symbols[i] || '?'}${i + 1}`, fmt(q, 4), q > 0.1 ? 'red' : q < -0.1 ? 'blue' : '');
    });
    if (charges.length > 18) html += `<div style="font-size:10px;color:var(--text3)">…and ${charges.length - 18} more</div>`;
    html += `</div>`;
  }

  // Mayer Bond Orders
  if (prop.mayer_bond_orders?.length) {
    html += `<div class="sec"><div class="sec-hdr"><span>Mayer Bond Orders</span></div>`;
    const sorted = prop.mayer_bond_orders.slice().sort((a, b) => b[2] - a[2]).slice(0, 14);
    for (const [i, j, ord] of sorted) {
      html += kv(`${mol.symbols[i]}${i + 1}–${mol.symbols[j]}${j + 1}`, fmt(ord, 3), ord >= 1.5 ? 'teal' : '');
    }
    html += `</div>`;
  }

  // Vibrations summary
  if (run.vibrations) {
    const v = run.vibrations;
    html += `<div class="sec"><div class="sec-hdr"><span>Vibrations</span></div>`;
    html += kv('Modes', `${v.frequencies_cm1.length}`);
    html += kv('Imaginary', `${v.n_imaginary}`, v.n_imaginary > 0 ? 'red' : 'green');
    if (v.zpe_hartree !== null && v.zpe_hartree !== undefined) {
      html += kv('ZPE', `${fmt(v.zpe_hartree, 6)} Eh (${fmt(v.zpe_hartree * HARTREE_TO_KCAL, 2)} kcal/mol)`);
    }
    html += `</div>`;
  }

  box.innerHTML = html;
  const colorQBtn = document.getElementById('btn-color-q');
  if (colorQBtn && chargeKey) {
    colorQBtn.onclick = () => {
      const on = colorQBtn.classList.toggle('active');
      vpMain.setChargeColoring(on ? prop[chargeKey] : null);
    };
  }
}

// ---------------------------------------------------------------------------
// Tabs & Scientific Plots
// ---------------------------------------------------------------------------
function buildTabs(run) {
  const tabs = [];
  if (run.scf?.history?.length) tabs.push({ id: 'scf', label: 'SCF Convergence' });
  if (run.orbitals?.energies_alpha_ev?.length) tabs.push({ id: 'mo', label: 'MO Diagram' });
  if (run.vibrations?.frequencies_cm1?.length) tabs.push({ id: 'vib', label: 'IR / Raman & Modes' });
  if (run.excited_states?.roots?.length) tabs.push({ id: 'uvvis', label: 'UV-Vis / TDDFT' });
  if (run.geopt?.steps?.length) tabs.push({ id: 'geopt', label: 'GeomOpt Trajectory' });
  if (run.irc?.points?.length) tabs.push({ id: 'irc', label: 'IRC Reaction Path' });
  const hasNatOccs = Boolean(run.multiref?.natural_occupations?.length || run.orbitals?.natural_orbitals?.occupations?.length);
  if (hasNatOccs || run.multiref?.casscf_iters?.length) {
    tabs.push({ id: 'multiref', label: 'CASSCF / Nat. Occs' });
  }

  const bar = document.getElementById('tab-bar');
  bar.innerHTML = '';
  for (const t of tabs) {
    const btn = document.createElement('button');
    btn.className = 'tab-btn';
    btn.textContent = t.label;
    btn.dataset.tab = t.id;
    btn.onclick = () => activateTab(t.id);
    bar.appendChild(btn);
  }

  if (tabs.length) {
    const preferred = tabs.find(t => t.id === 'irc' || t.id === 'vib' || t.id === 'uvvis' || t.id === 'mo') || tabs[0];
    activateTab(preferred.id);
  } else {
    state.activeTab = null;
    document.getElementById('control-strip').style.display = 'none';
    const ctx = document.getElementById('plot-canvas').getContext('2d');
    ctx.clearRect(0, 0, 2000, 1000);
  }
}

function activateTab(tabId) {
  state.activeTab = tabId;
  for (const b of document.querySelectorAll('.tab-btn')) {
    b.classList.toggle('active', b.dataset.tab === tabId);
  }
  renderActiveTab();
}

function stopTrajectoryPlay() {
  if (state.playTimer) { clearInterval(state.playTimer); state.playTimer = null; }
}

function renderActiveTab() {
  const run = state.runs.get(state.activeId);
  const canvas = document.getElementById('plot-canvas');
  const strip = document.getElementById('control-strip');
  const subbar = document.getElementById('plot-subbar');
  strip.style.display = 'none';
  strip.innerHTML = '';
  subbar.innerHTML = '';
  canvas.onmousemove = null;
  canvas.onmouseleave = null;
  canvas.style.cursor = 'default';
  if (!run || !state.activeTab) return;

  if (state.activeTab === 'scf') {
    canvas.onmousemove = null;
    canvas.onmouseleave = null;
    const pts = run.scf.history.map(h => ({ x: h.iter, y: h.energy }));
    drawLinePlot(canvas, pts, { xLabel: 'SCF Iteration', yLabel: 'Energy (Eh)', colorKey: 'teal' });
  } else if (state.activeTab === 'mo') {
    drawMODiagram(canvas, run.orbitals, {
      activeMO: state.activeMO,
      showAll: state.moShowAll,
      onClickMO: (item) => {
        state.activeMO = { index: item.idx, spin: item.spin };
        document.getElementById('surf-kind').value = 'mo';
        document.getElementById('surf-idx').value = String(item.idx);
        document.getElementById('surf-spin').value = item.spin;
        renderActiveTab();
        if (run.orbitals?.can_generate_cubes && state.hasChkdump) {
          loadSurface('mo', item.idx, item.spin, document.getElementById('surf-casscf').checked);
        }
      },
    });
    const modeBtn = document.createElement('button');
    modeBtn.className = 'btn btn-sm' + (state.moShowAll ? ' active' : '');
    modeBtn.textContent = state.moShowAll ? 'Showing: All MOs' : 'Showing: Valence';
    modeBtn.title = 'Toggle between valence HOMO/LUMO window and all MOs (including core)';
    modeBtn.onclick = () => { state.moShowAll = !state.moShowAll; renderActiveTab(); };
    subbar.appendChild(modeBtn);
  } else if (state.activeTab === 'vib') {
    canvas.onmousemove = null;
    canvas.onmouseleave = null;
    const v = run.vibrations;
    const hasIR = Boolean(v.ir_intensities_km_mol?.length);
    const hasRaman = Boolean(v.raman_activities_A4_amu?.length);
    const ys = state.specChannel === 'raman' && hasRaman
      ? v.raman_activities_A4_amu
      : hasIR ? v.ir_intensities_km_mol : v.frequencies_cm1.map(() => 1.0);

    const sticks = v.frequencies_cm1.map((f, i) => ({ x: f, y: ys[i] ?? 0, index: i }));
    drawSpectrumPlot(canvas, sticks, {
      xLabel: 'Wavenumber (cm⁻¹)',
      yLabel: state.specChannel === 'raman' && hasRaman ? 'Raman Activity (Å⁴/amu)' : (hasIR ? 'IR Intensity (km/mol)' : 'Mode'),
      fwhm: state.fwhmIR,
      xInvert: true,
      colorKey: state.specChannel === 'raman' ? 'purple' : 'teal',
      activeIndex: state.activeModeIdx,
      onClickStick: (idx) => {
        state.activeModeIdx = idx;
        if (v.normal_modes?.[idx]) vpMain.setVibrationMode(v.normal_modes[idx], { play: true });
        renderActiveTab();
      },
    });

    // Subbar: IR/Raman toggle + FWHM
    if (hasIR && hasRaman) {
      subbar.innerHTML = `
        <button class="btn btn-sm ${state.specChannel === 'ir' ? 'active' : ''}" id="btn-ch-ir">IR</button>
        <button class="btn btn-sm ${state.specChannel === 'raman' ? 'active' : ''}" id="btn-ch-raman">Raman</button>
      `;
      document.getElementById('btn-ch-ir').onclick = () => { state.specChannel = 'ir'; renderActiveTab(); };
      document.getElementById('btn-ch-raman').onclick = () => { state.specChannel = 'raman'; renderActiveTab(); };
    }

    // Vibration playback strip
    strip.style.display = 'flex';
    const curFreq = v.frequencies_cm1[state.activeModeIdx] ?? 0;
    strip.innerHTML = `
      <button class="btn btn-sm" id="btn-vib-toggle">${vpMain.vibPlaying ? '⏸ Pause' : '▶ Animate'}</button>
      <button class="btn btn-sm ${vpMain.showModeArrows ? 'active' : ''}" id="btn-vib-arrows">Vectors</button>
      <span>Mode ${state.activeModeIdx + 1}: ${curFreq < 0 ? `${Math.abs(curFreq).toFixed(1)}i (imag)` : `${curFreq.toFixed(1)} cm⁻¹`}</span>
      <label>Amp <input id="vib-amp" type="range" min="0.05" max="1.0" step="0.05" value="${vpMain.vibAmp}"></label>
      <label>FWHM <input id="vib-fwhm" type="range" min="4" max="80" step="2" value="${state.fwhmIR}"></label>
    `;
    document.getElementById('btn-vib-toggle').onclick = () => {
      if (vpMain.vibPlaying) vpMain.stopVibration();
      else if (v.normal_modes?.[state.activeModeIdx]) vpMain.setVibrationMode(v.normal_modes[state.activeModeIdx], { play: true });
      renderActiveTab();
    };
    document.getElementById('btn-vib-arrows').onclick = () => {
      const next = !vpMain.showModeArrows;
      if (next && !vpMain.vibMode && v.normal_modes?.[state.activeModeIdx]) {
        vpMain.setVibrationMode(v.normal_modes[state.activeModeIdx], { play: false });
      }
      vpMain.setShowModeArrows(next);
      renderActiveTab();
    };
    document.getElementById('vib-amp').oninput = (e) => { vpMain.vibAmp = Number(e.target.value); };
    document.getElementById('vib-fwhm').oninput = (e) => { state.fwhmIR = Number(e.target.value); renderActiveTab(); };
  } else if (state.activeTab === 'uvvis') {
    const roots = run.excited_states.roots;
    const isEv = state.uvUnit === 'ev';
    const sticks = roots.map((r, i) => ({ x: isEv ? r.omega_ev : r.wavelength_nm, y: r.oscillator_strength, index: i }));
    drawSpectrumPlot(canvas, sticks, {
      xLabel: isEv ? 'Excitation Energy (eV)' : 'Wavelength (nm)',
      yLabel: 'Oscillator Strength (f)',
      fwhm: isEv ? state.fwhmUV : state.fwhmUV * 35,
      colorKey: 'blue',
    });
    subbar.innerHTML = `<button class="btn btn-sm" id="btn-uv-unit">Switch to ${isEv ? 'nm' : 'eV'}</button>`;
    document.getElementById('btn-uv-unit').onclick = () => { state.uvUnit = isEv ? 'nm' : 'ev'; renderActiveTab(); };
  } else if (state.activeTab === 'geopt') {
    const steps = run.geopt.steps;
    const pts = steps.map(s => ({ x: s.step, y: s.energy }));
    drawLinePlot(canvas, pts, {
      xLabel: 'Optimization Step',
      yLabel: 'Energy (Eh)',
      colorKey: 'green',
      activeIndex: state.activeFrame,
      onClickIndex: (i) => setTrajectoryFrame(i, steps.map(s => s.coords_ang)),
    });
    renderTrajectoryStrip(steps.map(s => s.coords_ang), `Step ${steps[state.activeFrame]?.step ?? 0}`);
  } else if (state.activeTab === 'irc') {
    const pts = run.irc.points;
    drawIRCPlot(canvas, run.irc, {
      activeIndex: state.activeFrame,
      onClickIndex: (i) => setTrajectoryFrame(i, pts.map(p => p.coords_ang)),
    });
    const pt = pts[state.activeFrame];
    renderTrajectoryStrip(pts.map(p => p.coords_ang), pt ? `Arc ${pt.arc.toFixed(3)} · E=${pt.energy.toFixed(6)} Eh` : '');
  } else if (state.activeTab === 'multiref') {
    const occs = run.multiref?.natural_occupations?.length
      ? run.multiref.natural_occupations
      : (run.orbitals?.natural_orbitals?.occupations || []);
    if (occs.length) {
      const labels = occs.map((_, i) => `NO ${i + 1}`);
      drawBarChart(canvas, labels, occs, { xLabel: 'Natural Orbital', yLabel: 'Occupation', colorKey: 'orange', yMax: 2.1 });
    } else if (run.multiref?.casscf_iters?.length) {
      const pts = run.multiref.casscf_iters.map(it => ({ x: it.iter, y: it.energy }));
      drawLinePlot(canvas, pts, { xLabel: 'CASSCF Macro Iteration', yLabel: 'Energy (Eh)', colorKey: 'orange' });
    }
  }

  // Always offer Plot PNG export on active plot
  const pngBtn = document.createElement('button');
  pngBtn.className = 'btn btn-sm';
  pngBtn.textContent = '📷 Plot PNG';
  pngBtn.onclick = () => {
    const a = document.createElement('a');
    a.href = canvas.toDataURL('image/png');
    a.download = `${run.name}_${state.activeTab}.png`;
    a.click();
  };
  subbar.appendChild(pngBtn);
}

function setTrajectoryFrame(idx, frames) {
  if (!frames?.length) return;
  state.activeFrame = Math.max(0, Math.min(idx, frames.length - 1));
  if (frames[state.activeFrame]) vpMain.setFrameCoords(frames[state.activeFrame]);
  renderActiveTab();
}

function renderTrajectoryStrip(frames, label) {
  const strip = document.getElementById('control-strip');
  const valid = frames.some(Boolean);
  if (!valid) return;
  strip.style.display = 'flex';
  strip.innerHTML = `
    <button class="btn btn-sm" id="btn-trj-play">${state.playTimer ? '⏸ Pause' : '▶ Play'}</button>
    <input id="trj-slider" type="range" min="0" max="${frames.length - 1}" value="${state.activeFrame}" style="flex:1;max-width:340px;" />
    <span>${esc(label)}</span>
    <button class="btn btn-sm" id="btn-trj-xyz" title="Download multi-frame trajectory XYZ">⬇ Traj XYZ</button>
  `;
  document.getElementById('trj-slider').oninput = (e) => setTrajectoryFrame(Number(e.target.value), frames);
  document.getElementById('btn-trj-xyz').onclick = () => {
    if (state.activeId) window.location.href = `/api/runs/${encodeURIComponent(state.activeId)}/export/xyz?frames=all`;
  };
  document.getElementById('btn-trj-play').onclick = () => {
    if (state.playTimer) {
      stopTrajectoryPlay();
      renderActiveTab();
    } else {
      state.playTimer = setInterval(() => {
        setTrajectoryFrame((state.activeFrame + 1) % frames.length, frames);
      }, 260);
      renderActiveTab();
    }
  };
}

// ---------------------------------------------------------------------------
// Volumetric Surfaces
// ---------------------------------------------------------------------------
async function loadSurface(kind, index = 1, spin = 'alpha', casscf = false) {
  const run = state.runs.get(state.activeId);
  if (!run) return;
  const spacing = document.getElementById('surf-spacing').value;
  try {
    showHud(`Computing ${kind} ${kind === 'density' || kind === 'spin_density' ? '' : `#${index}`} grid...`);
    const { meta, grid } = await api.fetchSurface(run.run_id, { kind, index, spin, spacing, casscf: String(casscf) });
    state.surfaceMeta = meta;
    state.surfaceGrid = grid;
    updateIsosurface();
    showHud(`Surface: ${kind} ${kind === 'density' || kind === 'spin_density' ? '' : `#${index}`} (${meta.dims.join('×')})`);
  } catch (err) {
    showHud(`Surface error: ${err.message}`);
  }
}

async function loadCubeSurface(cubePath, name) {
  const run = state.runs.get(state.activeId);
  if (!run) return;
  try {
    showHud(`Loading ${name}...`);
    const { meta, grid } = await api.fetchSurface(run.run_id, { kind: 'cube', path: cubePath });
    state.surfaceMeta = meta;
    state.surfaceGrid = grid;
    updateIsosurface();
    showHud(`Cube: ${name} (${meta.dims.join('×')})`);
  } catch (err) {
    showHud(`Cube error: ${err.message}`);
  }
}

function updateIsosurface() {
  if (!state.surfaceGrid || !state.surfaceMeta) return;
  const isoValue = Number(document.getElementById('surf-iso').value);
  const opacity = Number(document.getElementById('surf-op').value);
  const wireframe = document.getElementById('surf-wire').checked;
  document.getElementById('iso-val-lbl').textContent = isoValue.toFixed(3);
  document.getElementById('iso-op-lbl').textContent = opacity.toFixed(2);
  vpMain.setSurface(state.surfaceGrid, state.surfaceMeta, {
    isoValue,
    opacity,
    wireframe,
    signed: state.surfaceMeta.signed,
  });
}

// ---------------------------------------------------------------------------
// Side-by-Side Comparison & Kabsch Alignment
// ---------------------------------------------------------------------------
function updateCompareView() {
  const runA = state.runs.get(state.activeId);
  const runB = state.runs.get(state.compareId) || state.runs.get(state.runOrder.find(id => id !== state.activeId));
  const slotB = document.getElementById('vp-compare-slot');
  const kabschBtn = document.getElementById('btn-kabsch');

  if (!state.compareMode || !runA || !runB) {
    slotB.style.display = 'none';
    kabschBtn.style.display = 'none';
    vpMain.setOverlayMolecule(null, null);
    vpMain.resize();
    return;
  }

  kabschBtn.style.display = '';
  const eA = runA.energies?.total_energy;
  const eB = runB.energies?.total_energy;
  const dEStr = (eA !== undefined && eB !== undefined)
    ? ` · ΔE = ${((eB - eA) * HARTREE_TO_KCAL).toFixed(2)} kcal/mol (${((eB - eA) * HARTREE_TO_KJ).toFixed(2)} kJ/mol)`
    : '';

  if (state.kabschOverlay) {
    slotB.style.display = 'none';
    const res = kabschAlign(runA.molecule.coords_ang, runB.molecule.coords_ang);
    vpMain.setOverlayMolecule(runB.molecule, res.aligned, 0x39d0c8);
    showHud(`Kabsch Overlay (${runA.name} vs ${runB.name}): RMSD = ${res.rmsd.toFixed(4)} Å (max ${res.maxDisp.toFixed(4)} Å)${dEStr}`);
  } else {
    vpMain.setOverlayMolecule(null, null);
    slotB.style.display = 'block';
    ensureCompareViewport();
    vpCompare.setMolecule(runB.molecule, { fit: false, properties: runB.properties, gradient: runB.gradient });
    vpCompare.applyCameraState(vpMain.getCameraState());
    document.getElementById('vp-compare-badge').textContent = `B: ${runB.name}${dEStr}`;
    vpCompare.resize();
  }
  vpMain.resize();
}

// ---------------------------------------------------------------------------
// Wire UI Controls & Drag-and-Drop
// ---------------------------------------------------------------------------
document.getElementById('btn-dir-up').onclick = () => { if (state.parentDir) loadDirectory(state.parentDir); };
document.getElementById('btn-close-all').onclick = () => closeAllRuns();
document.getElementById('vp-style').onchange = (e) => {
  vpMain.setStyle(e.target.value);
  if (vpCompare) vpCompare.setStyle(e.target.value);
};
document.getElementById('btn-reset-cam').onclick = () => vpMain.fitCamera();
document.getElementById('btn-labels').onclick = (e) => {
  const on = e.currentTarget.classList.toggle('active');
  vpMain.setShowLabels(on);
  if (vpCompare) vpCompare.setShowLabels(on);
};
document.getElementById('btn-hbonds').onclick = (e) => {
  const on = e.currentTarget.classList.toggle('active');
  vpMain.setShowHBonds(on);
};
document.getElementById('btn-dipole').onclick = (e) => {
  const on = e.currentTarget.classList.toggle('active');
  vpMain.setShowDipole(on);
};
document.getElementById('btn-forces').onclick = (e) => {
  const on = e.currentTarget.classList.toggle('active');
  vpMain.setShowForces(on);
};
document.getElementById('btn-measure').onclick = (e) => {
  const on = e.currentTarget.classList.toggle('active');
  vpMain.setMeasureMode(on);
  showHud(on ? 'Measure mode: click 2 (distance), 3 (angle), or 4 (dihedral) atoms' : '');
};
document.getElementById('btn-snapshot').onclick = () => {
  const a = document.createElement('a');
  a.href = vpMain.capturePNG();
  a.download = `${state.runs.get(state.activeId)?.name || 'planck'}.png`;
  a.click();
};
document.getElementById('btn-export-xyz').onclick = () => {
  if (state.activeId) window.location.href = `/api/runs/${encodeURIComponent(state.activeId)}/export/xyz`;
};
document.getElementById('btn-theme').onclick = () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  vpMain.setTheme(next);
  if (vpCompare) vpCompare.setTheme(next);
  renderActiveTab();
};
document.getElementById('btn-compare').onclick = (e) => {
  state.compareMode = e.currentTarget.classList.toggle('active');
  updateCompareView();
};
document.getElementById('btn-kabsch').onclick = (e) => {
  state.kabschOverlay = e.currentTarget.classList.toggle('active');
  updateCompareView();
};

// Volumetric controls
document.getElementById('btn-render-surf').onclick = () => {
  loadSurface(
    document.getElementById('surf-kind').value,
    Number(document.getElementById('surf-idx').value),
    document.getElementById('surf-spin').value,
    document.getElementById('surf-casscf').checked
  );
};
document.getElementById('btn-clear-surf').onclick = () => {
  state.surfaceGrid = null;
  state.surfaceMeta = null;
  vpMain.clearSurface();
  vpMain.setChargeColoring(null);
  showHud('');
};
document.getElementById('surf-iso').oninput = updateIsosurface;
document.getElementById('surf-op').oninput = updateIsosurface;
document.getElementById('surf-wire').onchange = updateIsosurface;

// Raw Log Modal
document.getElementById('btn-view-log').onclick = async () => {
  if (!state.activeId) return;
  state.rawLogFull = await api.getLog(state.activeId);
  document.getElementById('log-text').textContent = state.rawLogFull;
  document.getElementById('log-modal').style.display = 'flex';
};
document.getElementById('btn-close-log').onclick = () => {
  document.getElementById('log-modal').style.display = 'none';
};
document.getElementById('log-search').oninput = (e) => {
  const q = e.target.value.toLowerCase();
  const text = q
    ? state.rawLogFull.split('\n').filter(l => l.toLowerCase().includes(q)).join('\n')
    : state.rawLogFull;
  document.getElementById('log-text').textContent = text;
};

// File picker & drag-and-drop
const editorModal = new JobEditorModal({
  onRunCreated: (run) => {
    registerRun(run, true);
  },
  onPreviewGeometry: async (atoms) => {
    const xyzLines = [String(atoms.length), 'Edited preview'];
    for (const a of atoms) xyzLines.push(`${a.symbol} ${a.x} ${a.y} ${a.z}`);
    const blob = new Blob([xyzLines.join('\n') + '\n'], { type: 'text/plain' });
    const file = new File([blob], 'edited_preview.xyz');
    try {
      const run = await api.uploadFileList([file]);
      registerRun(run, true);
      showHud('Previewing edited geometry (use Setup & Run to calculate)');
    } catch (err) {
      showHud(`Preview error: ${err.message}`);
    }
  },
});
document.getElementById('btn-open-editor').onclick = () => {
  editorModal.open(state.runs.get(state.activeId) || null);
};

const picker = document.getElementById('file-picker');
document.getElementById('btn-open-files').onclick = () => picker.click();
picker.onchange = async () => {
  if (!picker.files.length) return;
  try {
    const run = await api.uploadFileList(picker.files);
    registerRun(run, true);
  } catch (err) {
    showHud(`Upload error: ${err.message}`);
  }
  picker.value = '';
};

const dropOverlay = document.getElementById('drop-overlay');
window.addEventListener('dragover', (e) => { e.preventDefault(); dropOverlay.style.display = 'flex'; });
window.addEventListener('dragleave', (e) => { if (e.relatedTarget === null) dropOverlay.style.display = 'none'; });
window.addEventListener('drop', async (e) => {
  e.preventDefault();
  dropOverlay.style.display = 'none';
  if (!e.dataTransfer?.files?.length) return;
  try {
    const run = await api.uploadFileList(e.dataTransfer.files);
    registerRun(run, true);
  } catch (err) {
    showHud(`Drop error: ${err.message}`);
  }
});

window.addEventListener('resize', () => renderActiveTab());

// Bootstrap
(async function init() {
  vpMain.setTheme('dark');
  await loadDirectory();
  const info = await api.listRuns();
  state.hasChkdump = Boolean(info.has_chkdump);
  for (const summary of info.runs) {
    const full = await api.getRun(summary.run_id);
    registerRun(full, false);
  }
  if (state.runOrder.length) selectRun(state.runOrder[0]);
})();
