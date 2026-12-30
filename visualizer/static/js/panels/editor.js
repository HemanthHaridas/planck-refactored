/**
 * editor.js — Geometry Editor, .hfinp Input Generator, and Live Local Job Runner.
 */
import { api } from '../api.js';

const DEFAULT_WATER = [
  { symbol: 'O', x: 0.0, y: 0.0, z: 0.0 },
  { symbol: 'H', x: 0.757, y: 0.586, z: 0.0 },
  { symbol: 'H', x: -0.757, y: 0.586, z: 0.0 },
];

export class JobEditorModal {
  constructor({ onRunCreated, onPreviewGeometry = null }) {
    this.onRunCreated = onRunCreated;
    this.onPreviewGeometry = onPreviewGeometry;
    this.atoms = DEFAULT_WATER.map(a => ({ ...a }));
    this.undoStack = [];
    this.redoStack = [];
    this.activeJobId = null;
    this.eventSource = null;

    this.modal = document.getElementById('editor-modal');
    this.atomBody = document.getElementById('ed-atom-body');
    this.preview = document.getElementById('ed-hfinp-text');
    this.consoleEl = document.getElementById('ed-job-console');
    this.statusEl = document.getElementById('ed-job-status');

    this._bindEvents();
  }

  _bindEvents() {
    document.getElementById('btn-close-editor').onclick = () => this.close();
    document.getElementById('ed-add-atom').onclick = () => {
      this._pushUndo();
      this.atoms.push({ symbol: 'H', x: 0.0, y: 0.0, z: 1.5 });
      this._renderAtoms();
      this.refreshPreview();
    };
    document.getElementById('ed-undo').onclick = () => {
      if (!this.undoStack.length) return;
      this.redoStack.push(this.atoms.map(a => ({ ...a })));
      this.atoms = this.undoStack.pop();
      this._renderAtoms();
      this.refreshPreview();
    };
    document.getElementById('ed-redo').onclick = () => {
      if (!this.redoStack.length) return;
      this.undoStack.push(this.atoms.map(a => ({ ...a })));
      this.atoms = this.redoStack.pop();
      this._renderAtoms();
      this.refreshPreview();
    };
    document.getElementById('ed-set-bond').onclick = () => this._applyBondLength();
    document.getElementById('ed-set-angle').onclick = () => this._applyBondAngle();
    document.getElementById('ed-set-dihedral').onclick = () => this._applyDihedral();
    document.getElementById('ed-preview-3d').onclick = () => {
      if (this.onPreviewGeometry) {
        this.onPreviewGeometry(this.atoms.map(a => ({ ...a })));
        this.close();
      }
    };
    document.getElementById('ed-use-dft').onchange = () => {
      const isDft = document.getElementById('ed-use-dft').checked;
      document.getElementById('ed-dft-row').style.display = isDft ? 'flex' : 'none';
      document.getElementById('ed-corr-row').style.display = isDft ? 'none' : 'flex';
      this.refreshPreview();
    };

    const formIds = [
      'ed-calc', 'ed-basis', 'ed-basis-type', 'ed-scf-type', 'ed-guess',
      'ed-corr', 'ed-exchange', 'ed-dft-corr', 'ed-disp', 'ed-charge',
      'ed-mult', 'ed-symm', 'ed-chk', 'ed-pol', 'ed-raman',
    ];
    for (const id of formIds) {
      document.getElementById(id).onchange = () => this.refreshPreview();
    }

    document.getElementById('ed-download').onclick = () => {
      const name = (document.getElementById('ed-name').value || 'planck_job').trim();
      const blob = new Blob([this.preview.value], { type: 'text/plain' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${name}.hfinp`;
      a.click();
      URL.revokeObjectURL(a.href);
    };

    document.getElementById('ed-run').onclick = () => this._startRun();
    document.getElementById('ed-stop').onclick = () => this._stopRun();
  }

  _pushUndo() {
    this.undoStack.push(this.atoms.map(a => ({ ...a })));
    if (this.undoStack.length > 30) this.undoStack.shift();
    this.redoStack = [];
  }

  open(run = null) {
    this.undoStack = [];
    this.redoStack = [];
    if (run?.molecule?.natoms) {
      this.atoms = run.molecule.symbols.map((sym, i) => ({
        symbol: sym,
        x: run.molecule.coords_ang[i][0],
        y: run.molecule.coords_ang[i][1],
        z: run.molecule.coords_ang[i][2],
      }));
      document.getElementById('ed-name').value = `${run.name}_new`;
      document.getElementById('ed-charge').value = String(run.molecule.charge ?? 0);
      document.getElementById('ed-mult').value = String(run.molecule.multiplicity ?? 1);
      if (run.identity?.basis && run.identity.basis !== 'unknown') {
        document.getElementById('ed-basis').value = run.identity.basis;
      }
    } else {
      this.atoms = DEFAULT_WATER.map(a => ({ ...a }));
      document.getElementById('ed-name').value = 'water_run';
    }
    this._renderAtoms();
    this.modal.style.display = 'flex';
    this.refreshPreview();
  }

  close() {
    this.modal.style.display = 'none';
  }

  _renderAtoms() {
    this.atomBody.innerHTML = '';
    this.atoms.forEach((a, i) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td style="color:var(--text3)">${i + 1}</td>
        <td><input class="ed-in ed-sym" value="${a.symbol}" style="width:44px"></td>
        <td><input class="ed-in ed-x" type="number" step="0.01" value="${a.x.toFixed(6)}"></td>
        <td><input class="ed-in ed-y" type="number" step="0.01" value="${a.y.toFixed(6)}"></td>
        <td><input class="ed-in ed-z" type="number" step="0.01" value="${a.z.toFixed(6)}"></td>
        <td><button class="btn btn-sm" title="Remove">✕</button></td>
      `;
      tr.querySelector('.ed-sym').onchange = (e) => {
        this._pushUndo();
        this.atoms[i].symbol = e.target.value.trim() || 'H';
        this.refreshPreview();
      };
      for (const axis of ['x', 'y', 'z']) {
        tr.querySelector(`.ed-${axis}`).onchange = (e) => {
          this._pushUndo();
          this.atoms[i][axis] = Number(e.target.value) || 0;
          this.refreshPreview();
        };
      }
      tr.querySelector('button').onclick = () => {
        if (this.atoms.length <= 1) return;
        this._pushUndo();
        this.atoms.splice(i, 1);
        this._renderAtoms();
        this.refreshPreview();
      };
      this.atomBody.appendChild(tr);
    });
  }

  _applyBondLength() {
    const i = Number(document.getElementById('ed-bond-i').value) - 1;
    const j = Number(document.getElementById('ed-bond-j').value) - 1;
    const target = Number(document.getElementById('ed-bond-len').value);
    if (i < 0 || j < 0 || i >= this.atoms.length || j >= this.atoms.length || i === j || !(target > 0)) return;

    const a = this.atoms[i], b = this.atoms[j];
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const cur = Math.hypot(dx, dy, dz);
    if (cur < 1e-8) return;
    this._pushUndo();
    const scale = target / cur;
    this.atoms[j] = {
      ...b,
      x: a.x + dx * scale,
      y: a.y + dy * scale,
      z: a.z + dz * scale,
    };
    this._renderAtoms();
    this.refreshPreview();
  }

  _rotateAroundAxis(pt, origin, axis, angleRad) {
    // Rodrigues' rotation formula around unit `axis` passing through `origin`
    const px = pt.x - origin.x, py = pt.y - origin.y, pz = pt.z - origin.z;
    const ux = axis[0], uy = axis[1], uz = axis[2];
    const c = Math.cos(angleRad), s = Math.sin(angleRad), omc = 1 - c;
    const dot = ux * px + uy * py + uz * pz;
    const cx = uy * pz - uz * py;
    const cy = uz * px - ux * pz;
    const cz = ux * py - uy * px;
    return {
      ...pt,
      x: origin.x + px * c + cx * s + ux * dot * omc,
      y: origin.y + py * c + cy * s + uy * dot * omc,
      z: origin.z + pz * c + cz * s + uz * dot * omc,
    };
  }

  _applyBondAngle() {
    const i = Number(document.getElementById('ed-ang-i').value) - 1;
    const j = Number(document.getElementById('ed-ang-j').value) - 1;
    const k = Number(document.getElementById('ed-ang-k').value) - 1;
    const targetDeg = Number(document.getElementById('ed-ang-val').value);
    const n = this.atoms.length;
    if (i < 0 || j < 0 || k < 0 || i >= n || j >= n || k >= n || i === j || j === k || i === k) return;

    const a = this.atoms[i], b = this.atoms[j], c = this.atoms[k];
    const v1 = [a.x - b.x, a.y - b.y, a.z - b.z];
    const v2 = [c.x - b.x, c.y - b.y, c.z - b.z];
    const l1 = Math.hypot(...v1), l2 = Math.hypot(...v2);
    if (l1 < 1e-8 || l2 < 1e-8) return;
    const u1 = v1.map(v => v / l1), u2 = v2.map(v => v / l2);
    const dot = Math.max(-1, Math.min(1, u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]));
    const curRad = Math.acos(dot);
    const delta = (targetDeg * Math.PI) / 180 - curRad;

    let ax = [u1[1] * u2[2] - u1[2] * u2[1], u1[2] * u2[0] - u1[0] * u2[2], u1[0] * u2[1] - u1[1] * u2[0]];
    const al = Math.hypot(...ax);
    if (al < 1e-8) ax = [0, 0, 1];
    else ax = ax.map(v => v / al);

    this._pushUndo();
    this.atoms[k] = this._rotateAroundAxis(c, b, ax, delta);
    this._renderAtoms();
    this.refreshPreview();
  }

  _applyDihedral() {
    const i = Number(document.getElementById('ed-dih-i').value) - 1;
    const j = Number(document.getElementById('ed-dih-j').value) - 1;
    const k = Number(document.getElementById('ed-dih-k').value) - 1;
    const l = Number(document.getElementById('ed-dih-l').value) - 1;
    const targetDeg = Number(document.getElementById('ed-dih-val').value);
    const n = this.atoms.length;
    if (new Set([i, j, k, l]).size !== 4 || Math.min(i, j, k, l) < 0 || Math.max(i, j, k, l) >= n) return;

    const a = this.atoms[i], b = this.atoms[j], c = this.atoms[k], d = this.atoms[l];
    const b1 = [b.x - a.x, b.y - a.y, b.z - a.z];
    const b2r = [c.x - b.x, c.y - b.y, c.z - b.z];
    const l2 = Math.hypot(...b2r);
    if (l2 < 1e-8) return;
    const b2 = b2r.map(v => v / l2);
    const b3 = [d.x - c.x, d.y - c.y, d.z - c.z];

    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const n1 = cross(b1, b2), n2 = cross(b2, b3), m1 = cross(n1, b2);
    const curRad = Math.atan2(dot(m1, n2), dot(n1, n2));
    const delta = (targetDeg * Math.PI) / 180 - curRad;

    this._pushUndo();
    this.atoms[l] = this._rotateAroundAxis(d, c, b2, delta);
    this._renderAtoms();
    this.refreshPreview();
  }

  _collectSpec() {
    return {
      calculation: document.getElementById('ed-calc').value,
      basis: document.getElementById('ed-basis').value.trim(),
      basis_type: document.getElementById('ed-basis-type').value,
      scf_type: document.getElementById('ed-scf-type').value,
      guess: document.getElementById('ed-guess').value,
      use_dft: document.getElementById('ed-use-dft').checked,
      correlation: document.getElementById('ed-corr').value,
      exchange: document.getElementById('ed-exchange').value,
      dft_correlation: document.getElementById('ed-dft-corr').value,
      dispersion: document.getElementById('ed-disp').value,
      charge: Number(document.getElementById('ed-charge').value) || 0,
      multiplicity: Number(document.getElementById('ed-mult').value) || 1,
      use_symm: document.getElementById('ed-symm').checked,
      save_checkpoint: document.getElementById('ed-chk').checked,
      polarizability: document.getElementById('ed-pol').checked,
      raman: document.getElementById('ed-raman').checked,
      atoms: this.atoms,
    };
  }

  async refreshPreview() {
    try {
      const res = await api.generateHfinp(this._collectSpec());
      this.preview.value = res.text;
    } catch (err) {
      this.preview.value = `# Error: ${err.message}`;
    }
  }

  async _startRun() {
    if (this.eventSource) { this.eventSource.close(); this.eventSource = null; }
    const name = (document.getElementById('ed-name').value || 'planck_job').trim();
    const hfinp_text = this.preview.value;
    this.consoleEl.textContent = '';
    this.statusEl.textContent = 'Starting...';
    document.getElementById('ed-run').disabled = true;
    document.getElementById('ed-stop').style.display = '';

    try {
      const job = await api.startJob({ name, hfinp_text });
      this.activeJobId = job.job_id;
      this.statusEl.textContent = `Running ${job.program} (${job.job_id})...`;

      const es = new EventSource(`/api/jobs/${encodeURIComponent(job.job_id)}/stream`);
      this.eventSource = es;
      es.addEventListener('log', (ev) => {
        const data = JSON.parse(ev.data);
        this.consoleEl.textContent += data.lines.join('\n') + '\n';
        this.consoleEl.scrollTop = this.consoleEl.scrollHeight;
      });
      es.addEventListener('status', async (ev) => {
        const st = JSON.parse(ev.data);
        es.close();
        this.eventSource = null;
        document.getElementById('ed-run').disabled = false;
        document.getElementById('ed-stop').style.display = 'none';
        this.statusEl.textContent = `${st.status.toUpperCase()} (exit ${st.returncode}, ${st.elapsed_s}s)`;
        if (st.status === 'done' && st.run_id && this.onRunCreated) {
          const full = await api.getRun(st.run_id);
          this.onRunCreated(full);
        }
      });
      es.onerror = () => {
        es.close();
        this.eventSource = null;
        document.getElementById('ed-run').disabled = false;
        document.getElementById('ed-stop').style.display = 'none';
      };
    } catch (err) {
      this.statusEl.textContent = `Failed: ${err.message}`;
      document.getElementById('ed-run').disabled = false;
      document.getElementById('ed-stop').style.display = 'none';
    }
  }

  async _stopRun() {
    if (!this.activeJobId) return;
    await api.stopJob(this.activeJobId).catch(() => {});
  }
}
