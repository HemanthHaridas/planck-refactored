/**
 * scene.js — Custom Three.js WebGL2 molecular viewport for Planck Workbench.
 *
 * Features:
 *   - Styles: ball_stick, sticks, spacefill, wireframe
 *   - Full periodic table colors, ECP halo rings, ghost atoms, H-bonds
 *   - Atom picking + Distance / Angle / Dihedral measurement tool
 *   - 3D Dipole & Gradient force vector overlays
 *   - Harmonic normal-mode animation + Trajectory / IRC frame updates
 *   - Volumetric isosurfaces (via isosurface.js)
 *   - Ghosted overlay molecule for Kabsch RMSD comparison
 *   - Camera sync hook for side-by-side comparison + High-DPI PNG snapshot
 */
import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { buildIsosurfaceGroup } from './isosurface.js';

const UP = new THREE.Vector3(0, 1, 0);

function calcAngleDeg(a, b, c) {
  const v1 = new THREE.Vector3().subVectors(a, b).normalize();
  const v2 = new THREE.Vector3().subVectors(c, b).normalize();
  return THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(v1.dot(v2), -1, 1)));
}

function calcDihedralDeg(a, b, c, d) {
  const b1 = new THREE.Vector3().subVectors(b, a);
  const b2 = new THREE.Vector3().subVectors(c, b).normalize();
  const b3 = new THREE.Vector3().subVectors(d, c);
  const n1 = new THREE.Vector3().crossVectors(b1, b2);
  const n2 = new THREE.Vector3().crossVectors(b2, b3);
  const m1 = new THREE.Vector3().crossVectors(n1, b2);
  return THREE.MathUtils.radToDeg(Math.atan2(m1.dot(n2), n1.dot(n2)));
}

function detectHBonds(mol) {
  const out = [];
  const syms = mol.symbols;
  const coords = mol.coords_ang;
  const n = syms.length;
  const elec = new Set(['N', 'O', 'F']);
  // Map H -> covalently bonded donor
  const donorOf = new Map();
  for (const b of mol.bonds || []) {
    if (syms[b.i] === 'H' && elec.has(syms[b.j])) donorOf.set(b.i, b.j);
    if (syms[b.j] === 'H' && elec.has(syms[b.i])) donorOf.set(b.j, b.i);
  }
  for (const [hIdx, dIdx] of donorOf.entries()) {
    const pH = new THREE.Vector3(...coords[hIdx]);
    const pD = new THREE.Vector3(...coords[dIdx]);
    for (let aIdx = 0; aIdx < n; aIdx++) {
      if (aIdx === dIdx || aIdx === hIdx || !elec.has(syms[aIdx])) continue;
      const pA = new THREE.Vector3(...coords[aIdx]);
      const dHA = pH.distanceTo(pA);
      const dDA = pD.distanceTo(pA);
      if (dHA >= 1.4 && dHA <= 2.55 && dDA <= 3.5 && calcAngleDeg(pD, pH, pA) >= 120) {
        out.push([hIdx, aIdx]);
      }
    }
  }
  return out;
}

export class MoleculeViewport {
  constructor(containerEl, { onAtomPick = null, onMeasure = null, onCameraChange = null } = {}) {
    this.container = containerEl;
    this.onAtomPick = onAtomPick;
    this.onMeasure = onMeasure;
    this.onCameraChange = onCameraChange;
    this._suppressCameraSync = false;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 500);
    this.camera.position.set(0, 0, 10);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.container.appendChild(this.renderer.domElement);

    // Label overlay container
    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'vp-labels';
    this.container.appendChild(this.labelLayer);

    // Lighting rig
    this.scene.add(new THREE.HemisphereLight(0xf0f6ff, 0x222938, 0.85));
    const key = new THREE.DirectionalLight(0xffffff, 1.05);
    key.position.set(8, 12, 10);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x88b4ff, 0.45);
    fill.position.set(-10, -5, 6);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0x66e0d8, 0.3);
    rim.position.set(0, 6, -12);
    this.scene.add(rim);

    // Groups
    this.molGroup = new THREE.Group();
    this.overlayGroup = new THREE.Group();
    this.vectorGroup = new THREE.Group();
    this.measureGroup = new THREE.Group();
    this.surfaceGroup = new THREE.Group();
    this.scene.add(this.molGroup, this.overlayGroup, this.vectorGroup, this.measureGroup, this.surfaceGroup);

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener('change', () => {
      if (!this._suppressCameraSync && this.onCameraChange) {
        this.onCameraChange(this.getCameraState());
      }
    });

    // State
    this.mol = null;
    this.baseCoords = [];
    this.currentCoords = [];
    this.atomMeshes = [];
    this.bondEntries = [];
    this.hbondEntries = [];
    this.style = 'ball_stick';
    this.showLabels = false;
    this.showHBonds = true;
    this.showDipole = false;
    this.showForces = false;
    this.showModeArrows = false;
    this.chargeValues = null;
    this.theme = 'dark';
    this.selectedAtoms = [];
    this.measureMode = false;

    // Vibration animation state
    this.vibMode = null; // [[dx,dy,dz], ...]
    this.vibPlaying = false;
    this.vibAmp = 0.35;
    this.vibSpeed = 2.4;
    this.vibPhase = 0;
    this._lastTime = performance.now();

    // Pointer picking
    this.raycaster = new THREE.Raycaster();
    this._pointerDown = null;
    this.renderer.domElement.addEventListener('pointerdown', (e) => {
      this._pointerDown = [e.clientX, e.clientY];
    });
    this.renderer.domElement.addEventListener('pointerup', (e) => this._handlePointerUp(e));

    // ResizeObserver
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.container);
    this.resize();

    // Animation loop
    this._disposed = false;
    const tick = (now) => {
      if (this._disposed) return;
      requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - this._lastTime) / 1000);
      this._lastTime = now;
      if (this.vibPlaying && this.vibMode && this.baseCoords.length) {
        this.vibPhase += dt * this.vibSpeed * Math.PI * 2 * 0.5;
        const s = Math.sin(this.vibPhase) * this.vibAmp;
        const displaced = this.baseCoords.map((p, i) => {
          const d = this.vibMode[i] || [0, 0, 0];
          return [p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]];
        });
        this._applyCoords(displaced);
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      if (this.showLabels) this._updateLabels();
    };
    requestAnimationFrame(tick);
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  setTheme(theme) {
    this.theme = theme;
    this.renderer.setClearColor(theme === 'light' ? 0xf6f8fa : 0x0d1117, 1);
  }

  getCameraState() {
    return {
      position: this.camera.position.toArray(),
      target: this.controls.target.toArray(),
      up: this.camera.up.toArray(),
    };
  }

  applyCameraState(st) {
    this._suppressCameraSync = true;
    this.camera.position.fromArray(st.position);
    this.controls.target.fromArray(st.target);
    if (st.up) this.camera.up.fromArray(st.up);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this._suppressCameraSync = false;
  }

  _clearGroup(grp) {
    while (grp.children.length) {
      const child = grp.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
        else child.material.dispose();
      }
    }
  }

  setMolecule(mol, { fit = true, properties = null, gradient = null } = {}) {
    this.mol = mol;
    this.properties = properties;
    this.gradient = gradient;
    this.baseCoords = (mol?.coords_ang || []).map(p => p.slice());
    this.currentCoords = this.baseCoords.map(p => p.slice());
    this.selectedAtoms = [];
    this.stopVibration();
    this._rebuildMolecule();
    this._rebuildVectors();
    this._rebuildMeasurements();
    if (fit) this.fitCamera();
  }

  setStyle(style) {
    this.style = style;
    this._rebuildMolecule();
  }

  setShowLabels(v) {
    this.showLabels = v;
    this.labelLayer.style.display = v ? 'block' : 'none';
    if (v) this._updateLabels();
  }

  setShowHBonds(v) {
    this.showHBonds = v;
    this._rebuildMolecule();
  }

  setShowDipole(v) {
    this.showDipole = v;
    this._rebuildVectors();
  }

  setShowForces(v) {
    this.showForces = v;
    this._rebuildVectors();
  }

  setChargeColoring(charges) {
    this.chargeValues = charges && charges.length ? charges : null;
    this._rebuildMolecule();
  }

  setMeasureMode(v) {
    this.measureMode = v;
    if (!v) {
      this.selectedAtoms = [];
      this._rebuildMeasurements();
    }
  }

  clearMeasurements() {
    this.selectedAtoms = [];
    this._rebuildMeasurements();
  }

  setFrameCoords(coordsAng) {
    if (!coordsAng || coordsAng.length !== this.baseCoords.length) return;
    this.stopVibration();
    this.baseCoords = coordsAng.map(p => p.slice());
    this._applyCoords(this.baseCoords);
  }

  setShowModeArrows(v) {
    this.showModeArrows = v;
    this._rebuildVectors();
  }

  setVibrationMode(modeVecs, { play = true, amp = null, speed = null } = {}) {
    this.vibMode = modeVecs;
    if (amp !== null) this.vibAmp = amp;
    if (speed !== null) this.vibSpeed = speed;
    this.vibPhase = 0;
    this.vibPlaying = Boolean(play && modeVecs);
    if (!this.vibPlaying) this._applyCoords(this.baseCoords);
    this._rebuildVectors();
  }

  stopVibration() {
    this.vibPlaying = false;
    this.vibMode = null;
    if (this.baseCoords.length) this._applyCoords(this.baseCoords);
    this._rebuildVectors();
  }

  setSurface(grid, meta, opts) {
    this._clearGroup(this.surfaceGroup);
    if (!grid || !meta) return;
    const grp = buildIsosurfaceGroup(grid, meta, opts);
    this.surfaceGroup.add(grp);
  }

  clearSurface() {
    this._clearGroup(this.surfaceGroup);
  }

  /** Render a second ghosted/translucent molecule (e.g. Kabsch-aligned comparison). */
  setOverlayMolecule(mol, coordsAng, colorHex = 0x39d0c8) {
    this._clearGroup(this.overlayGroup);
    if (!mol || !coordsAng || !coordsAng.length) return;

    const sphGeo = new THREE.SphereGeometry(1, 20, 16);
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 12);
    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.35,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    });

    for (let i = 0; i < coordsAng.length; i++) {
      const r = (mol.sphere_radii?.[i] || 0.45) * 0.72;
      const m = new THREE.Mesh(sphGeo, mat);
      m.position.set(coordsAng[i][0], coordsAng[i][1], coordsAng[i][2]);
      m.scale.setScalar(r);
      this.overlayGroup.add(m);
    }
    for (const b of mol.bonds || []) {
      const p1 = new THREE.Vector3(...coordsAng[b.i]);
      const p2 = new THREE.Vector3(...coordsAng[b.j]);
      const diff = new THREE.Vector3().subVectors(p2, p1);
      const len = diff.length();
      if (len < 1e-4) continue;
      const mesh = new THREE.Mesh(cylGeo, mat);
      mesh.position.addVectors(p1, p2).multiplyScalar(0.5);
      mesh.scale.set(0.08, len, 0.08);
      mesh.quaternion.setFromUnitVectors(UP, diff.normalize());
      this.overlayGroup.add(mesh);
    }
  }

  _rebuildMolecule() {
    this._clearGroup(this.molGroup);
    this.atomMeshes = [];
    this.bondEntries = [];
    this.hbondEntries = [];
    this.labelLayer.innerHTML = '';

    const mol = this.mol;
    if (!mol || !mol.natoms) return;

    const sphGeo = new THREE.SphereGeometry(1, 28, 22);
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 16);
    const isWire = this.style === 'wireframe';
    let maxQ = 0;
    if (this.chargeValues) {
      for (const q of this.chargeValues) maxQ = Math.max(maxQ, Math.abs(q || 0));
      if (maxQ < 1e-4) maxQ = 1.0;
    }

    const colorForAtom = (i) => {
      if (this.chargeValues && i < this.chargeValues.length) {
        const t = THREE.MathUtils.clamp((this.chargeValues[i] || 0) / maxQ, -1, 1);
        // Diverging blue (-q) -> white (0) -> red (+q)
        const c = new THREE.Color(1, 1, 1);
        if (t > 0) c.setRGB(1.0, 1.0 - 0.78 * t, 1.0 - 0.78 * t);
        else c.setRGB(1.0 + 0.78 * t, 1.0 + 0.62 * t, 1.0);
        return c;
      }
      return new THREE.Color(mol.cpk_colors[i] || '#ff69b4');
    };

    for (let i = 0; i < mol.natoms; i++) {
      const z = mol.atomic_numbers[i];
      const color = colorForAtom(i);
      let rad = mol.sphere_radii[i] || 0.45;
      if (this.style === 'sticks') rad = 0.13;
      else if (this.style === 'spacefill') rad = mol.vdw_radii?.[i] || 1.6;
      else if (this.style === 'wireframe') rad = 0.08;

      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.32,
        metalness: 0.08,
        wireframe: isWire || z === 0,
      });
      const mesh = new THREE.Mesh(sphGeo, mat);
      const p = this.currentCoords[i];
      mesh.position.set(p[0], p[1], p[2]);
      mesh.scale.setScalar(rad);
      mesh.userData = { atomIndex: i };
      this.molGroup.add(mesh);
      this.atomMeshes.push(mesh);

      // Subtle gold halo for atoms with ECP core electrons
      if ((mol.ecp_core_electrons?.[i] || 0) > 0 && this.style === 'ball_stick') {
        const ringGeo = new THREE.TorusGeometry(rad * 1.32, 0.03, 10, 28);
        const ringMat = new THREE.MeshBasicMaterial({ color: 0xf5b942 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        mesh.add(ring);
      }

      // DOM label element
      const lbl = document.createElement('div');
      lbl.className = 'atom-lbl';
      lbl.textContent = `${mol.symbols[i]}${i + 1}`;
      this.labelLayer.appendChild(lbl);
    }

    if (this.style !== 'spacefill') {
      const baseR = this.style === 'sticks' ? 0.12 : this.style === 'wireframe' ? 0.035 : 0.095;
      for (const b of mol.bonds || []) {
        const order = b.order || 1.0;
        const mult = order >= 2.5 ? 3 : order >= 1.5 ? 2 : 1;
        const bondR = mult === 1 ? baseR : baseR * 0.62;
        const offsets = mult === 1 ? [0] : mult === 2 ? [-0.09, 0.09] : [-0.12, 0, 0.12];
        for (const off of offsets) {
          const matA = new THREE.MeshStandardMaterial({
            color: colorForAtom(b.i),
            roughness: 0.4,
            metalness: 0.05,
          });
          const matB = new THREE.MeshStandardMaterial({
            color: colorForAtom(b.j),
            roughness: 0.4,
            metalness: 0.05,
          });
          const mA = new THREE.Mesh(cylGeo, matA);
          const mB = new THREE.Mesh(cylGeo, matB);
          this.molGroup.add(mA, mB);
          this.bondEntries.push({ i: b.i, j: b.j, mA, mB, r: bondR, off });
        }
      }

      if (this.showHBonds) {
        const hbMat = new THREE.LineDashedMaterial({ color: 0x39d0c8, dashSize: 0.14, gapSize: 0.1 });
        for (const [hi, ai] of detectHBonds(mol)) {
          const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
          const line = new THREE.Line(geo, hbMat);
          this.molGroup.add(line);
          this.hbondEntries.push({ i: hi, j: ai, line });
        }
      }
    }

    this._applyCoords(this.currentCoords);
  }

  _applyCoords(coords) {
    this.currentCoords = coords;
    for (let i = 0; i < this.atomMeshes.length; i++) {
      const p = coords[i];
      this.atomMeshes[i].position.set(p[0], p[1], p[2]);
    }
    const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), mid = new THREE.Vector3(), dir = new THREE.Vector3();
    const perp = new THREE.Vector3(), refAxis = new THREE.Vector3();
    for (const b of this.bondEntries) {
      v1.set(...coords[b.i]);
      v2.set(...coords[b.j]);
      mid.addVectors(v1, v2).multiplyScalar(0.5);
      dir.subVectors(mid, v1);
      const half = dir.length();
      if (half > 1e-4) {
        dir.normalize();
        if (b.off) {
          refAxis.set(Math.abs(dir.x) < 0.9 ? 1 : 0, Math.abs(dir.x) < 0.9 ? 0 : 1, 0);
          perp.crossVectors(dir, refAxis).normalize().multiplyScalar(b.off);
        } else {
          perp.set(0, 0, 0);
        }
        b.mA.position.addVectors(v1, mid).multiplyScalar(0.5).add(perp);
        b.mA.scale.set(b.r, half, b.r);
        b.mA.quaternion.setFromUnitVectors(UP, dir);
        b.mB.position.addVectors(mid, v2).multiplyScalar(0.5).add(perp);
        b.mB.scale.set(b.r, half, b.r);
        b.mB.quaternion.setFromUnitVectors(UP, dir);
      }
    }
    for (const hb of this.hbondEntries) {
      const pos = hb.line.geometry.getAttribute('position');
      pos.setXYZ(0, ...coords[hb.i]);
      pos.setXYZ(1, ...coords[hb.j]);
      pos.needsUpdate = true;
      hb.line.computeLineDistances();
    }
  }

  _rebuildVectors() {
    this._clearGroup(this.vectorGroup);
    if (!this.mol || !this.baseCoords.length) return;

    // Molecule center
    const center = new THREE.Vector3();
    for (const p of this.baseCoords) center.add(new THREE.Vector3(...p));
    center.divideScalar(this.baseCoords.length);

    if (this.showDipole && this.properties) {
      const dip = this.properties.cc_dipole_debye || this.properties.dipole_debye;
      if (dip) {
        const vec = new THREE.Vector3(...dip);
        const mag = vec.length();
        if (mag > 1e-4) {
          const arrowLen = Math.min(4.0, Math.max(1.0, mag * 0.8));
          const arrow = new THREE.ArrowHelper(vec.clone().normalize(), center, arrowLen, 0xf0883e, 0.35, 0.2);
          this.vectorGroup.add(arrow);
        }
      }
    }

    if (this.showForces && this.gradient?.vectors_au) {
      const vecs = this.gradient.vectors_au;
      let maxF = 0;
      for (const g of vecs) maxF = Math.max(maxF, Math.hypot(g[0], g[1], g[2]));
      const scale = maxF > 1e-6 ? 1.5 / maxF : 1.0;
      for (let i = 0; i < vecs.length && i < this.baseCoords.length; i++) {
        // Force = -gradient
        const f = new THREE.Vector3(-vecs[i][0], -vecs[i][1], -vecs[i][2]);
        const len = f.length();
        if (len < 1e-5) continue;
        const origin = new THREE.Vector3(...this.baseCoords[i]);
        const arrow = new THREE.ArrowHelper(f.normalize(), origin, Math.max(0.25, len * scale), 0x3fb950, 0.2, 0.12);
        this.vectorGroup.add(arrow);
      }
    }

    if (this.showModeArrows && this.vibMode) {
      let maxD = 0;
      for (const d of this.vibMode) maxD = Math.max(maxD, Math.hypot(d[0], d[1], d[2]));
      const scale = maxD > 1e-6 ? 1.4 / maxD : 1.0;
      for (let i = 0; i < this.vibMode.length && i < this.baseCoords.length; i++) {
        const d = new THREE.Vector3(...this.vibMode[i]);
        const len = d.length();
        if (len < 1e-4) continue;
        const origin = new THREE.Vector3(...this.baseCoords[i]);
        const arrow = new THREE.ArrowHelper(d.normalize(), origin, Math.max(0.2, len * scale), 0x39d0c8, 0.18, 0.11);
        this.vectorGroup.add(arrow);
      }
    }
  }

  _rebuildMeasurements() {
    this._clearGroup(this.measureGroup);
    if (!this.selectedAtoms.length || !this.currentCoords.length) return;

    const ringMat = new THREE.MeshBasicMaterial({ color: 0x39d0c8, wireframe: true });
    const pts = [];
    for (const idx of this.selectedAtoms) {
      const p = new THREE.Vector3(...this.currentCoords[idx]);
      pts.push(p);
      const r = (this.mol.sphere_radii[idx] || 0.45) * 1.38;
      const halo = new THREE.Mesh(new THREE.SphereGeometry(r, 14, 10), ringMat);
      halo.position.copy(p);
      this.measureGroup.add(halo);
    }

    if (pts.length >= 2) {
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const lineMat = new THREE.LineBasicMaterial({ color: 0x39d0c8 });
      this.measureGroup.add(new THREE.Line(lineGeo, lineMat));
    }

    if (this.onMeasure) {
      const syms = this.mol.symbols;
      const labels = this.selectedAtoms.map(i => `${syms[i]}${i + 1}`);
      let text = `Selected: ${labels.join(' – ')}`;
      if (pts.length === 2) {
        const dAng = pts[0].distanceTo(pts[1]);
        const dBohr = dAng / 0.529177210903;
        text = `Distance ${labels[0]}–${labels[1]}: ${dAng.toFixed(4)} Å (${dBohr.toFixed(4)} Bohr)`;
      } else if (pts.length === 3) {
        const ang = calcAngleDeg(pts[0], pts[1], pts[2]);
        text = `Angle ${labels[0]}–${labels[1]}–${labels[2]}: ${ang.toFixed(2)}°`;
      } else if (pts.length === 4) {
        const dih = calcDihedralDeg(pts[0], pts[1], pts[2], pts[3]);
        text = `Dihedral ${labels.join('–')}: ${dih.toFixed(2)}°`;
      }
      this.onMeasure(text, this.selectedAtoms.slice());
    }
  }

  _handlePointerUp(e) {
    if (!this._pointerDown || !this.atomMeshes.length) return;
    const dx = e.clientX - this._pointerDown[0];
    const dy = e.clientY - this._pointerDown[1];
    this._pointerDown = null;
    if (Math.hypot(dx, dy) > 5) return; // was a drag, not a click

    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObjects(this.atomMeshes, false);
    if (!hits.length) return;

    const atomIndex = hits[0].object.userData.atomIndex;
    if (this.measureMode) {
      if (this.selectedAtoms.includes(atomIndex)) {
        this.selectedAtoms = this.selectedAtoms.filter(i => i !== atomIndex);
      } else {
        if (this.selectedAtoms.length >= 4) this.selectedAtoms = [];
        this.selectedAtoms.push(atomIndex);
      }
      this._rebuildMeasurements();
    }
    if (this.onAtomPick) this.onAtomPick(atomIndex);
  }

  _updateLabels() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const v = new THREE.Vector3();
    const children = this.labelLayer.children;
    for (let i = 0; i < this.atomMeshes.length && i < children.length; i++) {
      v.copy(this.atomMeshes[i].position).project(this.camera);
      const el = children[i];
      if (v.z > 1) {
        el.style.display = 'none';
      } else {
        el.style.display = 'block';
        el.style.left = `${((v.x + 1) * 0.5) * w}px`;
        el.style.top = `${((-v.y + 1) * 0.5) * h}px`;
      }
    }
  }

  fitCamera() {
    if (!this.currentCoords.length) return;
    const box = new THREE.Box3();
    for (const p of this.currentCoords) box.expandByPoint(new THREE.Vector3(...p));
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z, 2.2);
    const dist = maxDim * 2.15;
    this.controls.target.copy(center);
    this.camera.position.set(center.x + dist * 0.45, center.y + dist * 0.3, center.z + dist);
    this.controls.update();
  }

  capturePNG() {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL('image/png');
  }

  dispose() {
    this._disposed = true;
    this._ro.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
