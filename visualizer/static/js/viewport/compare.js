/**
 * compare.js — Pure-JS Kabsch RMSD structural alignment (zero dependencies).
 *
 * Aligns mobile coordinates Q onto reference coordinates P (both N x 3 in Å)
 * by minimizing sum_i || R (q_i - c_Q) - (p_i - c_P) ||^2 with det(R) = +1.
 */

function centroid(coords) {
  const n = coords.length;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    cx += coords[i][0];
    cy += coords[i][1];
    cz += coords[i][2];
  }
  return [cx / n, cy / n, cz / n];
}

function matMul3(A, B) {
  const C = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}

function transpose3(A) {
  return [
    [A[0][0], A[1][0], A[2][0]],
    [A[0][1], A[1][1], A[2][1]],
    [A[0][2], A[1][2], A[2][2]],
  ];
}

function det3(M) {
  return (
    M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
    M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
    M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
  );
}

/** Symmetric 3x3 Jacobi eigendecomposition: returns { values, vectors (columns) }. */
function jacobiSym3(A_in) {
  const A = A_in.map(r => r.slice());
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let iter = 0; iter < 50; iter++) {
    // Largest off-diagonal element
    let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
    if (maxOff < 1e-14) break;

    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    for (let i = 0; i < 3; i++) {
      if (i !== p && i !== q) {
        const aip = A[i][p], aiq = A[i][q];
        A[i][p] = A[p][i] = c * aip - s * aiq;
        A[i][q] = A[q][i] = s * aip + c * aiq;
      }
    }
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;

    for (let i = 0; i < 3; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }
  // Sort descending by eigenvalue
  const order = [0, 1, 2].sort((a, b) => A[b][b] - A[a][a]);
  const values = order.map(i => A[i][i]);
  const vectors = [
    [V[0][order[0]], V[0][order[1]], V[0][order[2]]],
    [V[1][order[0]], V[1][order[1]], V[1][order[2]]],
    [V[2][order[0]], V[2][order[1]], V[2][order[2]]],
  ];
  return { values, vectors };
}

/**
 * Align mobile coords `Q` onto reference coords `P`.
 * Returns { aligned: [[x,y,z]...], rmsd: number, maxDisp: number, perAtomDisp: number[] }.
 */
export function kabschAlign(P, Q) {
  const n = Math.min(P.length, Q.length);
  if (n === 0) return { aligned: [], rmsd: 0, maxDisp: 0, perAtomDisp: [] };

  const cP = centroid(P.slice(0, n));
  const cQ = centroid(Q.slice(0, n));

  // Cross-covariance H = Q_c^T * P_c
  const H = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < n; i++) {
    const qx = Q[i][0] - cQ[0], qy = Q[i][1] - cQ[1], qz = Q[i][2] - cQ[2];
    const px = P[i][0] - cP[0], py = P[i][1] - cP[1], pz = P[i][2] - cP[2];
    H[0][0] += qx * px; H[0][1] += qx * py; H[0][2] += qx * pz;
    H[1][0] += qy * px; H[1][1] += qy * py; H[1][2] += qy * pz;
    H[2][0] += qz * px; H[2][1] += qz * py; H[2][2] += qz * pz;
  }

  // SVD of H via eigendecomposition of H^T H = V Sigma^2 V^T
  const HtH = matMul3(transpose3(H), H);
  const { values, vectors: V } = jacobiSym3(HtH);

  // U = H * V * Sigma^{-1}
  const HV = matMul3(H, V);
  const U = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let k = 0; k < 2; k++) {
    const sigma = Math.sqrt(Math.max(0, values[k]));
    if (sigma > 1e-10) {
      for (let i = 0; i < 3; i++) U[i][k] = HV[i][k] / sigma;
    } else {
      U[k][k] = 1;
    }
  }
  // Third column of U as cross product of first two to guarantee orthonormal right-handed basis
  U[0][2] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
  U[1][2] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
  U[2][2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];

  // R = V * U^T, fix improper rotation if det(R) < 0
  let R = matMul3(V, transpose3(U));
  if (det3(R) < 0) {
    for (let i = 0; i < 3; i++) U[i][2] = -U[i][2];
    R = matMul3(V, transpose3(U));
  }

  const aligned = [];
  const perAtomDisp = [];
  let sumSq = 0;
  let maxDisp = 0;
  for (let i = 0; i < Q.length; i++) {
    const qx = Q[i][0] - cQ[0], qy = Q[i][1] - cQ[1], qz = Q[i][2] - cQ[2];
    const ax = R[0][0] * qx + R[0][1] * qy + R[0][2] * qz + cP[0];
    const ay = R[1][0] * qx + R[1][1] * qy + R[1][2] * qz + cP[1];
    const az = R[2][0] * qx + R[2][1] * qy + R[2][2] * qz + cP[2];
    aligned.push([ax, ay, az]);
    if (i < n) {
      const d = Math.hypot(ax - P[i][0], ay - P[i][1], az - P[i][2]);
      perAtomDisp.push(d);
      sumSq += d * d;
      if (d > maxDisp) maxDisp = d;
    }
  }

  return {
    aligned,
    rmsd: Math.sqrt(sumSq / n),
    maxDisp,
    perAtomDisp,
  };
}
