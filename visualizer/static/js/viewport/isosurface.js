/**
 * isosurface.js — Watertight Marching Tetrahedra isosurface extractor for Three.js.
 *
 * Splits each voxel cell into 6 Kuhn tetrahedra (100% crack-free, no ambiguous
 * faces) and computes smooth central-difference gradient normals directly on the
 * Float32 volumetric grid.
 */
import * as THREE from 'three';

// 8 corners of a unit cube
const CUBE_CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

// Kuhn decomposition of a cube into 6 tetrahedra sharing diagonal 0-6
const TETRAHEDRA = [
  [0, 5, 1, 6],
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
];

// Edge pairs for a tetrahedron with vertices (0,1,2,3)
const TET_EDGES = [
  [0, 1], [1, 2], [2, 0],
  [0, 3], [1, 3], [2, 3],
];

// 16-case lookup table of triangles (indices into TET_EDGES) for a tetrahedron
const TET_TRIS = [
  [],
  [0, 3, 2],
  [0, 1, 4],
  [1, 4, 2, 2, 4, 3],
  [1, 2, 5],
  [0, 3, 5, 0, 5, 1],
  [0, 2, 5, 0, 5, 4],
  [5, 4, 3],
  [3, 4, 5],
  [4, 5, 0, 5, 2, 0],
  [1, 5, 0, 5, 3, 0],
  [5, 2, 1],
  [3, 4, 2, 2, 4, 1],
  [4, 1, 0],
  [2, 3, 0],
  [],
];

/**
 * Extract an indexed-free BufferGeometry at `isoValue` from a 3D Float32Array.
 * Grid layout: index = (ix * ny + iy) * nz + iz (Gaussian .cube convention).
 */
export function extractIsosurfaceGeometry(grid, meta, isoValue) {
  const [nx, ny, nz] = meta.dims;
  const [ox, oy, oz] = meta.origin_ang;
  const [ax, ay, az] = meta.axes_ang;

  const idx = (x, y, z) => (x * ny + y) * nz + z;

  // Gradient at grid point (for smooth vertex normals)
  function gradAt(x, y, z) {
    const xm = Math.max(0, x - 1), xp = Math.min(nx - 1, x + 1);
    const ym = Math.max(0, y - 1), yp = Math.min(ny - 1, y + 1);
    const zm = Math.max(0, z - 1), zp = Math.min(nz - 1, z + 1);
    const gx = (grid[idx(xp, y, z)] - grid[idx(xm, y, z)]) / Math.max(1, xp - xm);
    const gy = (grid[idx(x, yp, z)] - grid[idx(x, ym, z)]) / Math.max(1, yp - ym);
    const gz = (grid[idx(x, y, zp)] - grid[idx(x, y, zm)]) / Math.max(1, zp - zm);
    return [gx, gy, gz];
  }

  const positions = [];
  const normals = [];
  const cornerVals = new Float32Array(8);
  const cornerPos = new Array(8);
  const cornerGrad = new Array(8);
  const edgePts = new Array(6);
  const edgeNrms = new Array(6);
  const signFlip = isoValue < 0 ? 1 : -1;

  for (let ix = 0; ix < nx - 1; ix++) {
    for (let iy = 0; iy < ny - 1; iy++) {
      for (let iz = 0; iz < nz - 1; iz++) {
        let minV = Infinity, maxV = -Infinity;
        for (let c = 0; c < 8; c++) {
          const cx = ix + CUBE_CORNERS[c][0];
          const cy = iy + CUBE_CORNERS[c][1];
          const cz = iz + CUBE_CORNERS[c][2];
          const v = grid[idx(cx, cy, cz)];
          cornerVals[c] = v;
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
        if (isoValue < minV || isoValue > maxV) continue;

        for (let c = 0; c < 8; c++) {
          const cx = ix + CUBE_CORNERS[c][0];
          const cy = iy + CUBE_CORNERS[c][1];
          const cz = iz + CUBE_CORNERS[c][2];
          cornerPos[c] = [
            ox + cx * ax[0] + cy * ay[0] + cz * az[0],
            oy + cx * ax[1] + cy * ay[1] + cz * az[1],
            oz + cx * ax[2] + cy * ay[2] + cz * az[2],
          ];
          cornerGrad[c] = gradAt(cx, cy, cz);
        }

        for (let t = 0; t < 6; t++) {
          const tet = TETRAHEDRA[t];
          let mask = 0;
          if (cornerVals[tet[0]] < isoValue) mask |= 1;
          if (cornerVals[tet[1]] < isoValue) mask |= 2;
          if (cornerVals[tet[2]] < isoValue) mask |= 4;
          if (cornerVals[tet[3]] < isoValue) mask |= 8;
          const tris = TET_TRIS[mask];
          if (tris.length === 0) continue;

          for (let e = 0; e < 6; e++) {
            const a = tet[TET_EDGES[e][0]];
            const b = tet[TET_EDGES[e][1]];
            const va = cornerVals[a], vb = cornerVals[b];
            const denom = vb - va;
            const mu = Math.abs(denom) > 1e-12 ? (isoValue - va) / denom : 0.5;
            const pa = cornerPos[a], pb = cornerPos[b];
            edgePts[e] = [
              pa[0] + mu * (pb[0] - pa[0]),
              pa[1] + mu * (pb[1] - pa[1]),
              pa[2] + mu * (pb[2] - pa[2]),
            ];
            const ga = cornerGrad[a], gb = cornerGrad[b];
            let nxv = (ga[0] + mu * (gb[0] - ga[0])) * signFlip;
            let nyv = (ga[1] + mu * (gb[1] - ga[1])) * signFlip;
            let nzv = (ga[2] + mu * (gb[2] - ga[2])) * signFlip;
            const len = Math.hypot(nxv, nyv, nzv) || 1.0;
            edgeNrms[e] = [nxv / len, nyv / len, nzv / len];
          }

          for (let k = 0; k < tris.length; k += 3) {
            const i0 = tris[k], i1 = tris[k + 1], i2 = tris[k + 2];
            const p0 = edgePts[i0], p1 = edgePts[i1], p2 = edgePts[i2];
            const n0 = edgeNrms[i0], n1 = edgeNrms[i1], n2 = edgeNrms[i2];
            positions.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
            normals.push(n0[0], n0[1], n0[2], n1[0], n1[1], n1[2], n2[0], n2[1], n2[2]);
          }
        }
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  return geom;
}

/**
 * Build a Three.js Group containing positive (and optional negative) isosurface lobes.
 */
export function buildIsosurfaceGroup(grid, meta, {
  isoValue = 0.04,
  opacity = 0.72,
  wireframe = false,
  posColor = 0x3b82f6,
  negColor = 0xef4444,
  signed = true,
} = {}) {
  const group = new THREE.Group();
  const absIso = Math.max(1e-5, Math.abs(isoValue));

  const posGeom = extractIsosurfaceGeometry(grid, meta, absIso);
  if (posGeom.getAttribute('position').count > 0) {
    const posMat = new THREE.MeshPhysicalMaterial({
      color: posColor,
      roughness: 0.28,
      metalness: 0.05,
      transparent: opacity < 0.99,
      opacity,
      side: THREE.DoubleSide,
      wireframe,
      depthWrite: opacity >= 0.95,
    });
    group.add(new THREE.Mesh(posGeom, posMat));
  } else {
    posGeom.dispose();
  }

  if (signed) {
    const negGeom = extractIsosurfaceGeometry(grid, meta, -absIso);
    if (negGeom.getAttribute('position').count > 0) {
      const negMat = new THREE.MeshPhysicalMaterial({
        color: negColor,
        roughness: 0.28,
        metalness: 0.05,
        transparent: opacity < 0.99,
        opacity,
        side: THREE.DoubleSide,
        wireframe,
        depthWrite: opacity >= 0.95,
      });
      group.add(new THREE.Mesh(negGeom, negMat));
    } else {
      negGeom.dispose();
    }
  }

  return group;
}
