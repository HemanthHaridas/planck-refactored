/**
 * charts.js — Zero-dependency HiDPI Canvas scientific plotter for Planck.
 *
 * Supports:
 *   - Line/scatter profiles (SCF, GeomOpt, IRC with click-to-frame)
 *   - Broadened + stick spectra (IR, Raman, UV-Vis with click-to-mode)
 *   - Interactive MO energy level ladder (RHF/UHF/ROHF, click-to-isosurface)
 *   - Natural occupation bar chart (CASSCF / correlated)
 */

const HARTREE_TO_KCAL = 627.5094740631;

function themeColors() {
  const light = document.documentElement.dataset.theme === 'light';
  return {
    bg: light ? '#ffffff' : '#0d1117',
    grid: light ? '#e6ebf1' : '#1f2630',
    axis: light ? '#8b949e' : '#484f58',
    text: light ? '#24292f' : '#c9d1d9',
    muted: light ? '#57606a' : '#7d8590',
    teal: light ? '#0f9488' : '#39d0c8',
    orange: light ? '#d97706' : '#f0883e',
    blue: light ? '#2563eb' : '#58a6ff',
    red: light ? '#dc2626' : '#f85149',
    green: light ? '#16a34a' : '#3fb950',
    purple: light ? '#7c3aed' : '#bc8cff',
  };
}

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(10, canvas.clientWidth);
  const h = Math.max(10, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const c = themeColors();
  ctx.fillStyle = c.bg;
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h, c };
}

function niceTicks(minV, maxV, count = 5) {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || minV === maxV) {
    return [minV || 0];
  }
  const span = maxV - minV;
  const raw = span / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(Math.abs(raw))));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const start = Math.ceil(minV / step) * step;
  const ticks = [];
  for (let v = start; v <= maxV + step * 1e-6; v += step) ticks.push(v);
  return ticks;
}

function drawAxes(ctx, pad, w, h, xMin, xMax, yMin, yMax, { xLabel = '', yLabel = '', xInvert = false, c }) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xMap = (v) => {
    const t = xMax === xMin ? 0.5 : (v - xMin) / (xMax - xMin);
    return pad.l + (xInvert ? (1 - t) : t) * pw;
  };
  const yMap = (v) => {
    const t = yMax === yMin ? 0.5 : (v - yMin) / (yMax - yMin);
    return pad.t + (1 - t) * ph;
  };

  ctx.strokeStyle = c.grid;
  ctx.lineWidth = 1;
  ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
  ctx.fillStyle = c.muted;

  for (const xt of niceTicks(xMin, xMax, 6)) {
    const px = xMap(xt);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(Math.abs(xt) >= 1000 ? xt.toFixed(0) : Number(xt.toPrecision(4)).toString(), px, h - pad.b + 14);
  }
  for (const yt of niceTicks(yMin, yMax, 4)) {
    const py = yMap(yt);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(Math.abs(yt) > 0 && Math.abs(yt) < 1e-2 ? yt.toExponential(1) : Number(yt.toPrecision(4)).toString(), pad.l - 6, py + 3);
  }

  ctx.strokeStyle = c.axis;
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  ctx.fillStyle = c.text;
  ctx.font = '10.5px system-ui, sans-serif';
  if (xLabel) {
    ctx.textAlign = 'center';
    ctx.fillText(xLabel, pad.l + pw / 2, h - 4);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(12, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
  return { xMap, yMap, pw, ph };
}

export function drawLinePlot(canvas, points, {
  xLabel = 'Step',
  yLabel = 'Energy (Eh)',
  colorKey = 'teal',
  activeIndex = -1,
  onClickIndex = null,
  verticalZero = false,
} = {}) {
  const { ctx, w, h, c } = setupCanvas(canvas);
  if (!points || !points.length) return;

  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  const yPad = (yMax - yMin) * 0.1 || 1e-4;
  yMin -= yPad; yMax += yPad;

  const pad = { l: 64, r: 18, t: 14, b: 34 };
  const { xMap, yMap } = drawAxes(ctx, pad, w, h, xMin, xMax, yMin, yMax, { xLabel, yLabel, c });

  if (verticalZero && xMin < 0 && xMax > 0) {
    const zx = xMap(0);
    ctx.save();
    ctx.strokeStyle = c.orange;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(zx, pad.t); ctx.lineTo(zx, h - pad.b); ctx.stroke();
    ctx.fillStyle = c.orange;
    ctx.font = '10px monospace';
    ctx.textAlign = 'left';
    ctx.fillText('TS', zx + 4, pad.t + 12);
    ctx.restore();
  }

  ctx.strokeStyle = c[colorKey] || c.teal;
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p, i) => {
    const px = xMap(p.x), py = yMap(p.y);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  const hitTargets = [];
  points.forEach((p, i) => {
    const px = xMap(p.x), py = yMap(p.y);
    hitTargets.push({ px, py, i });
    ctx.beginPath();
    ctx.arc(px, py, i === activeIndex ? 5.5 : 3, 0, Math.PI * 2);
    ctx.fillStyle = i === activeIndex ? c.orange : (c[colorKey] || c.teal);
    ctx.fill();
  });

  canvas.onclick = onClickIndex
    ? (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        let best = -1, bestD = 24;
        for (const t of hitTargets) {
          const d = Math.abs(t.px - mx);
          if (d < bestD) { bestD = d; best = t.i; }
        }
        if (best >= 0) onClickIndex(best);
      }
    : null;
}

export function drawSpectrumPlot(canvas, sticks, {
  xLabel = 'Wavenumber (cm⁻¹)',
  yLabel = 'Intensity',
  fwhm = 20,
  xMin = null,
  xMax = null,
  xInvert = false,
  colorKey = 'teal',
  activeIndex = -1,
  onClickStick = null,
} = {}) {
  const { ctx, w, h, c } = setupCanvas(canvas);
  if (!sticks || !sticks.length) return;

  const xs = sticks.map(s => s.x);
  const lo = xMin !== null ? xMin : Math.max(0, Math.min(...xs) - fwhm * 4);
  const hi = xMax !== null ? xMax : Math.max(...xs) + fwhm * 4;

  // Lorentzian broadening
  const nGrid = 360;
  const gamma = Math.max(0.5, fwhm / 2);
  const curve = [];
  let maxY = 1e-9;
  for (let k = 0; k < nGrid; k++) {
    const x = lo + (k / (nGrid - 1)) * (hi - lo);
    let y = 0;
    for (const s of sticks) {
      if (s.x <= 0 && lo >= 0) continue;
      const dx = x - s.x;
      y += s.y * (gamma * gamma) / (dx * dx + gamma * gamma);
    }
    if (y > maxY) maxY = y;
    curve.push({ x, y });
  }
  for (const s of sticks) if (s.y > maxY) maxY = s.y;

  const pad = { l: 58, r: 18, t: 14, b: 34 };
  const { xMap, yMap } = drawAxes(ctx, pad, w, h, lo, hi, 0, maxY * 1.12, { xLabel, yLabel, xInvert, c });

  // Broadened envelope
  ctx.fillStyle = (c[colorKey] || c.teal) + '22';
  ctx.strokeStyle = c[colorKey] || c.teal;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(xMap(curve[0].x), yMap(0));
  for (const pt of curve) ctx.lineTo(xMap(pt.x), yMap(pt.y));
  ctx.lineTo(xMap(curve[curve.length - 1].x), yMap(0));
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  curve.forEach((pt, i) => {
    const px = xMap(pt.x), py = yMap(pt.y);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // Sticks
  const hitTargets = [];
  sticks.forEach((s, i) => {
    if (s.x < lo || s.x > hi) return;
    const px = xMap(s.x), py = yMap(s.y), py0 = yMap(0);
    hitTargets.push({ px, i });
    ctx.strokeStyle = i === activeIndex ? c.orange : c.muted;
    ctx.lineWidth = i === activeIndex ? 2.5 : 1.2;
    ctx.beginPath(); ctx.moveTo(px, py0); ctx.lineTo(px, py); ctx.stroke();
  });

  canvas.onclick = onClickStick
    ? (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        let best = -1, bestD = 18;
        for (const t of hitTargets) {
          const d = Math.abs(t.px - mx);
          if (d < bestD) { bestD = d; best = t.i; }
        }
        if (best >= 0) onClickStick(sticks[best].index ?? best);
      }
    : null;
}

export function drawMODiagram(canvas, orbitals, { activeMO = null, onClickMO = null } = {}) {
  const { ctx, w, h, c } = setupCanvas(canvas);
  if (!orbitals || !orbitals.energies_alpha_ev?.length) return;

  const ea = orbitals.energies_alpha_ev;
  const eb = orbitals.energies_beta_ev;
  const nA = orbitals.n_alpha || 0;
  const nB = orbitals.n_beta || 0;
  const unres = Boolean(orbitals.unrestricted && eb);

  // Show a window around HOMO-LUMO (+/- 8 orbitals) so diagram stays readable
  const loIdx = Math.max(0, nA - 8);
  const hiIdx = Math.min(ea.length - 1, Math.max(nA + 7, loIdx + 10));

  const visA = [];
  for (let i = loIdx; i <= hiIdx; i++) visA.push({ idx: i + 1, e: ea[i], occ: i < nA, spin: 'alpha' });
  const visB = [];
  if (unres) {
    for (let i = loIdx; i <= Math.min(eb.length - 1, hiIdx); i++) {
      visB.push({ idx: i + 1, e: eb[i], occ: i < nB, spin: 'beta' });
    }
  }

  const allE = [...visA.map(v => v.e), ...visB.map(v => v.e)];
  let yMin = Math.min(...allE), yMax = Math.max(...allE);
  const padY = (yMax - yMin) * 0.14 || 2.0;
  yMin -= padY; yMax += padY;

  const pad = { l: 58, r: 24, t: 22, b: 24 };
  const { yMap, pw } = drawAxes(ctx, pad, w, h, 0, 1, yMin, yMax, { yLabel: 'Orbital Energy (eV)', c });

  const hitTargets = [];
  const drawCol = (items, xCenter, halfW, label) => {
    ctx.fillStyle = c.muted;
    ctx.font = '10px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(label, xCenter, pad.t - 6);

    for (const item of items) {
      const py = yMap(item.e);
      const isSelected = activeMO && activeMO.index === item.idx && activeMO.spin === item.spin;
      ctx.strokeStyle = isSelected ? c.orange : item.occ ? c.teal : c.blue;
      ctx.lineWidth = isSelected ? 3.5 : 2.2;
      ctx.beginPath();
      ctx.moveTo(xCenter - halfW, py);
      ctx.lineTo(xCenter + halfW, py);
      ctx.stroke();

      ctx.fillStyle = isSelected ? c.orange : c.muted;
      ctx.font = '9.5px monospace';
      ctx.textAlign = 'left';
      const tag = item.idx === (item.spin === 'alpha' ? nA : nB)
        ? `MO ${item.idx} (HOMO)`
        : item.idx === (item.spin === 'alpha' ? nA + 1 : nB + 1)
        ? `MO ${item.idx} (LUMO)`
        : `MO ${item.idx}`;
      ctx.fillText(`${tag}  ${item.e.toFixed(2)} eV`, xCenter + halfW + 6, py + 3);
      hitTargets.push({ x1: xCenter - halfW - 6, x2: xCenter + halfW + 90, y: py, item });
    }
  };

  if (unres) {
    drawCol(visA, pad.l + pw * 0.28, 36, 'Alpha (α)');
    drawCol(visB, pad.l + pw * 0.72, 36, 'Beta (β)');
  } else {
    drawCol(visA, pad.l + pw * 0.42, 54, 'Spatial MOs (click level to render 3D)');
  }

  // HOMO-LUMO gap annotation
  if (nA > 0 && nA < ea.length) {
    const gapEv = ea[nA] - ea[nA - 1];
    ctx.fillStyle = c.text;
    ctx.font = '10.5px monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`HOMO–LUMO gap: ${gapEv.toFixed(3)} eV`, w - pad.r - 4, pad.t + 14);
  }

  canvas.onclick = onClickMO
    ? (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        let best = null, bestD = 12;
        for (const t of hitTargets) {
          if (mx >= t.x1 && mx <= t.x2) {
            const d = Math.abs(t.y - my);
            if (d < bestD) { bestD = d; best = t.item; }
          }
        }
        if (best) onClickMO(best);
      }
    : null;
}

export function drawIRCPlot(canvas, irc, { activeIndex = 0, onClickIndex = null } = {}) {
  if (!irc?.points?.length) return;
  const e0 = irc.points.reduce((m, p) => Math.min(m, p.energy), Infinity);
  const pts = irc.points.map(p => ({ x: p.arc, y: (p.energy - e0) * HARTREE_TO_KCAL }));
  drawLinePlot(canvas, pts, {
    xLabel: 'Mass-Weighted Arc Length (amu^½·Bohr)',
    yLabel: 'ΔE (kcal/mol)',
    colorKey: 'purple',
    activeIndex,
    onClickIndex,
    verticalZero: true,
  });
}

export function drawBarChart(canvas, labels, values, {
  xLabel = 'Orbital',
  yLabel = 'Occupation',
  colorKey = 'teal',
  yMax = null,
} = {}) {
  const { ctx, w, h, c } = setupCanvas(canvas);
  if (!values || !values.length) return;

  const hi = yMax !== null ? yMax : Math.max(2.0, ...values) * 1.1;
  const pad = { l: 54, r: 18, t: 18, b: 36 };
  const { yMap, pw, ph } = drawAxes(ctx, pad, w, h, 0, values.length, 0, hi, { xLabel, yLabel, c });

  const slotW = pw / values.length;
  const barW = Math.max(6, Math.min(34, slotW * 0.62));
  const y0 = yMap(0);

  values.forEach((v, i) => {
    const cx = pad.l + (i + 0.5) * slotW;
    const yt = yMap(v);
    ctx.fillStyle = c[colorKey] || c.teal;
    ctx.fillRect(cx - barW / 2, yt, barW, Math.max(1, y0 - yt));

    ctx.fillStyle = c.text;
    ctx.font = '9.5px monospace';
    ctx.textAlign = 'center';
    if (values.length <= 20) {
      ctx.fillText(v.toFixed(3), cx, yt - 4);
      ctx.fillStyle = c.muted;
      ctx.fillText(labels[i] || `${i + 1}`, cx, pad.t + ph + 14);
    }
  });
}
