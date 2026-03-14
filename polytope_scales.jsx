import { useState, useMemo, useCallback, useRef, useEffect } from "react";

// ═══════════════════════════════════════════════════════════════════════
// POLYTOPE PROJECTION SCALES
// ═══════════════════════════════════════════════════════════════════════
//
// A scale is the shadow of a crystal.
//
// Take a symmetric polytope — a Platonic solid, a 4D tesseract, an
// icosahedron with its golden-ratio bones. Project its vertices onto
// a single axis. The resulting set of points IS a scale.
//
// Rotate the polytope and the scale transforms continuously:
// vertices cluster, spread, merge, separate. The symmetry of the
// geometry imposes structure on the pitches. Different polytopes
// produce different NUMBER TYPES in their intervals:
//
//   Cube/Octahedron → rational intervals (JI-adjacent)
//   Icosahedron/Dodecahedron → golden-ratio intervals (φ-infused)
//   Tesseract/24-cell → algebraic irrationals
//   Arbitrary projections → transcendental-adjacent reals
//
// What you see IS what you hear: the vertical axis = pitch.

const PHI = (1 + Math.sqrt(5)) / 2;
const TAU = Math.PI * 2;

// ─── POLYTOPE DEFINITIONS ────────────────────────────────────

function makeEdges(verts) {
  // Connect each vertex to its nearest neighbors.
  // Uses adaptive K: start with the min-distance class, then add more if avg degree < 3.
  const n = verts.length;
  if (n < 2) return [];

  // Compute all pairwise distances
  const distMatrix = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let j = 0; j < n; j++) {
      row.push(i === j ? Infinity : Math.hypot(...verts[i].map((v, k) => v - verts[j][k])));
    }
    distMatrix.push(row);
  }

  // Find min-distance edges first
  let minD = Infinity;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      if (distMatrix[i][j] < minD) minD = distMatrix[i][j];

  const edges = new Set();
  const threshold = minD * 1.05;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      if (distMatrix[i][j] <= threshold)
        edges.add((Math.min(i, j) << 16) | Math.max(i, j));

  // If connectivity is too sparse (avg degree < 3), add nearest-neighbor edges
  const avgDeg = (edges.size * 2) / n;
  if (avgDeg < 3) {
    for (let i = 0; i < n; i++) {
      const sorted = distMatrix[i].map((d, j) => ({ j, d })).sort((a, b) => a.d - b.d);
      for (let k = 0; k < Math.min(3, sorted.length); k++) {
        const a = Math.min(i, sorted[k].j), b = Math.max(i, sorted[k].j);
        edges.add((a << 16) | b);
      }
    }
  }

  return [...edges].map(e => [e >> 16, e & 0xffff]);
}

function makeEdgesKNN(verts, k) {
  // Connect each vertex to its K nearest neighbors (symmetric).
  // Useful for compound polytopes with multiple natural edge lengths.
  const edges = new Set();
  for (let i = 0; i < verts.length; i++) {
    const dists = [];
    for (let j = 0; j < verts.length; j++) {
      if (i === j) continue;
      dists.push({ j, d: Math.hypot(...verts[i].map((v, idx) => v - verts[j][idx])) });
    }
    dists.sort((a, b) => a.d - b.d);
    for (let n = 0; n < Math.min(k, dists.length); n++) {
      const a = Math.min(i, dists[n].j), b = Math.max(i, dists[n].j);
      edges.add((a << 16) | b);
    }
  }
  return [...edges].map(e => [e >> 16, e & 0xffff]);
}

// ─── SCALABLE FAMILY GENERATORS ─────────────────────────────

function makeSimplexVertices(dim) {
  let verts = [[-1], [1]];
  for (let d = 2; d <= dim; d++) {
    const n = verts.length;
    const extended = verts.map(v => [...v, 0]);
    const r2 = extended[0].reduce((s, x) => s + x * x, 0);
    const d2 = extended[0].reduce((s, x, i) => s + (x - extended[1][i]) ** 2, 0);
    const h = Math.sqrt(Math.max(0, d2 - r2));
    const shift = h / (n + 1);
    for (const v of extended) v[d - 1] = -shift;
    const newVert = new Array(d).fill(0);
    newVert[d - 1] = h - shift;
    verts = [...extended, newVert];
  }
  const maxC = Math.max(...verts.flat().map(Math.abs));
  if (maxC > 0) verts = verts.map(v => v.map(x => x / maxC));
  return verts;
}

function makeHypercubeVertices(dim) {
  const verts = [];
  const n = 1 << dim;
  for (let i = 0; i < n; i++) {
    const v = [];
    for (let d = 0; d < dim; d++) v.push((i >> d) & 1 ? 1 : -1);
    verts.push(v);
  }
  return verts;
}

function makeOrthoplexVertices(dim) {
  const verts = [];
  for (let i = 0; i < dim; i++) for (let s of [-1, 1]) {
    const v = new Array(dim).fill(0);
    v[i] = s;
    verts.push(v);
  }
  return verts;
}

function makeIcosahedralVertices(dim) {
  // Cyclic golden polytope with multiple strides for richer higher-dim geometry.
  // Stride 1 gives the standard icosahedron in 3D; additional strides add vertices
  // that fill non-adjacent dimension pairs in higher dimensions.
  const verts = [];
  const seen = new Set();
  const maxStride = Math.max(1, Math.floor(dim / 2));
  for (let s = 1; s <= maxStride; s++) {
    for (let i = 0; i < dim; i++) {
      const j = (i + s) % dim, k = (i + 2 * s) % dim;
      if (j === k) continue;
      for (let s1 of [-1, 1]) for (let s2 of [-1, 1]) {
        const v = new Array(dim).fill(0);
        v[j] = s1; v[k] = s2 * PHI;
        const key = v.map(x => x.toFixed(8)).join(',');
        if (!seen.has(key)) { seen.add(key); verts.push(v); }
      }
    }
  }
  const maxC = Math.max(...verts.flat().map(Math.abs));
  return maxC > 0 ? verts.map(v => v.map(x => x / maxC)) : verts;
}

function makeDodecahedralVertices(dim) {
  // Hypercube vertices + cyclic golden vertices (0, ±1/φ, ±φ), normalized to same sphere
  const cubeVerts = [];
  const n = 1 << dim;
  for (let i = 0; i < n; i++) {
    const v = [];
    for (let d = 0; d < dim; d++) v.push((i >> d) & 1 ? 1 : -1);
    cubeVerts.push(v);
  }
  const goldenVerts = [];
  for (let i = 0; i < dim; i++) {
    const j = (i + 1) % dim, k = (i + 2) % dim;
    for (let s1 of [-1, 1]) for (let s2 of [-1, 1]) {
      const v = new Array(dim).fill(0);
      v[j] = s1 / PHI; v[k] = s2 * PHI;
      goldenVerts.push(v);
    }
  }
  // Normalize both subsets to the same radius
  const cubeR = Math.hypot(...cubeVerts[0]);
  const goldenR = Math.hypot(...goldenVerts[0]);
  const target = Math.max(cubeR, goldenR);
  const verts = [
    ...cubeVerts.map(v => v.map(x => x * target / cubeR)),
    ...goldenVerts.map(v => v.map(x => x * target / goldenR))
  ];
  const maxC = Math.max(...verts.flat().map(Math.abs));
  return maxC > 0 ? verts.map(v => v.map(x => x / maxC)) : verts;
}

function makeCuboctahedralVertices(dim) {
  // Rectified hypercube: all vectors with exactly 2 non-zero coords, each ±1
  const verts = [];
  for (let i = 0; i < dim; i++)
    for (let j = i + 1; j < dim; j++)
      for (let si of [-1, 1]) for (let sj of [-1, 1]) {
        const v = new Array(dim).fill(0);
        v[i] = si; v[j] = sj;
        verts.push(v);
      }
  return verts;
}

function makeIcosianVertices(dim) {
  // Generalized 600-cell construction:
  // Layer 1: orthoplex vertices (±2 along each axis)
  // Layer 2: hypercube vertices (±1, ±1, ..., ±1)
  // Layer 3: golden-ratio permutation vertices from even permutations of (φ, 1, 1/φ, 0, ..., 0)
  const raw = [];
  const seen = new Set();
  const addVertex = (v) => {
    const key = v.map(x => x.toFixed(6)).join(",");
    if (!seen.has(key)) { seen.add(key); raw.push(v); }
  };

  // Layer 1: orthoplex (±2 on each axis)
  for (let i = 0; i < dim; i++) for (let s of [-1, 1]) {
    const v = new Array(dim).fill(0);
    v[i] = s * 2;
    addVertex(v);
  }

  // Layer 2: hypercube (±1 in all coords)
  const n = 1 << dim;
  for (let i = 0; i < n; i++) {
    const v = [];
    for (let d = 0; d < dim; d++) v.push((i >> d) & 1 ? 1 : -1);
    addVertex(v);
  }

  // Layer 3: golden permutation vertices
  // Template: (φ, 1, 1/φ, 0, ..., 0) — 3 nonzero + (dim-3) zeros
  // Use even permutations of dim indices, with sign flips on nonzero coords
  const template = [PHI, 1, 1 / PHI];
  // Generate even permutations of [0..dim-1] by composing transpositions
  const evenPerms = [];
  const permute = (arr, depth, swapCount) => {
    if (depth === arr.length) {
      if (swapCount % 2 === 0) evenPerms.push([...arr]);
      return;
    }
    for (let i = depth; i < arr.length; i++) {
      [arr[depth], arr[i]] = [arr[i], arr[depth]];
      permute(arr, depth + 1, swapCount + (i !== depth ? 1 : 0));
      [arr[depth], arr[i]] = [arr[i], arr[depth]];
    }
  };
  permute(Array.from({ length: dim }, (_, i) => i), 0, 0);

  for (const perm of evenPerms) {
    // Place template values at the first 3 positions of the permutation
    const positions = perm.slice(0, 3);
    const zeroPositions = perm.slice(3);
    // Enumerate sign flips on nonzero coords
    for (let signs = 0; signs < 8; signs++) {
      const v = new Array(dim).fill(0);
      for (let t = 0; t < 3; t++) {
        v[positions[t]] = template[t] * ((signs >> t) & 1 ? -1 : 1);
      }
      addVertex(v);
    }
  }

  // Normalize to unit sphere
  const maxC = Math.max(...raw.flat().map(Math.abs));
  return maxC > 0 ? raw.map(v => v.map(x => x / maxC)) : raw;
}

function make120CellVertices() {
  // 120-cell (hecatonicosachoron): 600 vertices in 4D
  // Coordinates from the H4 root system construction
  const verts = [];
  const seen = new Set();
  const phi2 = PHI * PHI;
  const phiInv = 1 / PHI;
  const phiInv2 = 1 / phi2;
  const sqrt5 = Math.sqrt(5);

  const add = (v) => {
    const key = v.map(x => x.toFixed(6)).join(",");
    if (!seen.has(key)) { seen.add(key); verts.push([...v]); }
  };

  // All 24 permutations of a 4-element array
  function perms4(arr) {
    const r = [];
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
      if (b === a) continue;
      for (let c = 0; c < 4; c++) {
        if (c === a || c === b) continue;
        const d = 6 - a - b - c;
        r.push([arr[a], arr[b], arr[c], arr[d]]);
      }
    }
    return r;
  }

  // 12 even permutations of a 4-element array
  const EVEN_IDX = [
    [0,1,2,3],[0,2,3,1],[0,3,1,2],
    [1,0,3,2],[1,2,0,3],[1,3,2,0],
    [2,0,1,3],[2,3,0,1],[2,1,3,0],
    [3,0,2,1],[3,1,0,2],[3,2,1,0]
  ];
  function evenPerms4(arr) { return EVEN_IDX.map(p => p.map(i => arr[i])); }

  // All sign combinations (flip signs of non-zero elements)
  function signs(arr) {
    const nz = [];
    for (let i = 0; i < 4; i++) if (Math.abs(arr[i]) > 1e-10) nz.push(i);
    const r = [];
    for (let m = 0; m < (1 << nz.length); m++) {
      const v = [...arr];
      for (let j = 0; j < nz.length; j++) if (m & (1 << j)) v[nz[j]] = -v[nz[j]];
      r.push(v);
    }
    return r;
  }

  // All permutations groups (24 perms each, deduped by seen set)
  for (const base of [[0,0,2,2], [1,1,1,sqrt5], [phiInv2,PHI,PHI,PHI], [phiInv,phiInv,phiInv,phi2]]) {
    for (const p of perms4(base)) for (const s of signs(p)) add(s);
  }

  // Even permutations groups (12 perms each)
  for (const base of [[0,phiInv2,1,phi2], [0,phiInv,PHI,sqrt5], [phiInv,1,PHI,2]]) {
    for (const p of evenPerms4(base)) for (const s of signs(p)) add(s);
  }

  const maxC = Math.max(...verts.flat().map(Math.abs));
  return maxC > 0 ? verts.map(v => v.map(x => x / maxC)) : verts;
}

// ─── POLYTOPE FAMILIES ──────────────────────────────────────

const SIMPLEX_NAMES = { 3: "Tetrahedron", 4: "5-Cell", 5: "Hexateron", 6: "Heptapeton", 7: "Octaexon" };
const HYPERCUBE_NAMES = { 3: "Cube", 4: "Tesseract", 5: "Penteract", 6: "Hexeract", 7: "Hepteract" };
const ORTHOPLEX_NAMES = { 3: "Octahedron", 4: "16-Cell", 5: "Pentacross", 6: "Hexacross", 7: "Heptacross" };
const ICOSAHEDRAL_NAMES = { 3: "Icosahedron" };
const DODECAHEDRAL_NAMES = { 3: "Dodecahedron" };
const CUBOCTAHEDRAL_NAMES = { 3: "Cuboctahedron", 4: "24-Cell" };
const ICOSIAN_NAMES = { 4: "600-Cell" };

const POLYTOPE_FAMILIES = [
  // ── Scalable families (any dimension) ──
  { id: "simplex", category: "regular", tuning: "cps", names: SIMPLEX_NAMES, fallback: "Simplex",
    generator: makeSimplexVertices, color: "#f0c050", numClass: "rational",
    minDim: 3, maxDim: 7, defaultDim: 3, visualScale: 1.8,
    desc: d => `${d}D simplex. ${d+1} vertices — CPS: each vertex = one harmonic factor.` },
  { id: "hypercube", category: "regular", tuning: "lattice", names: HYPERCUBE_NAMES, fallback: "Hypercube",
    generator: makeHypercubeVertices, color: "#8080f0", numClass: "algebraic",
    minDim: 3, maxDim: 7, defaultDim: 3,
    desc: d => `${d}D hypercube. ${1 << d} vertices — binary lattice generalized to ${d}-space.` },
  { id: "orthoplex", category: "regular", tuning: "lattice", names: ORTHOPLEX_NAMES, fallback: "Orthoplex",
    generator: makeOrthoplexVertices, color: "#d09030", numClass: "rational",
    minDim: 3, maxDim: 7, defaultDim: 3, visualScale: 1.8,
    desc: d => `${d}D cross-polytope. ${2*d} vertices — dual of the hypercube.` },
  { id: "icosahedral", category: "regular", tuning: "golden", names: ICOSAHEDRAL_NAMES, fallback: "Icosahedral",
    generator: makeIcosahedralVertices, color: "#40c8b0", numClass: "golden",
    minDim: 3, maxDim: 7, defaultDim: 3, visualScale: 1.5, edgeK: d => 3 * d - 4,
    desc: d => `${d}D golden polytope — φ-weighted pitch space.` },
  { id: "dodecahedral", category: "regular", tuning: "golden", names: DODECAHEDRAL_NAMES, fallback: "Dodecahedral",
    generator: makeDodecahedralVertices, color: "#30b8a0", numClass: "golden",
    minDim: 3, maxDim: 7, defaultDim: 3, edgeK: d => d === 3 ? 3 : d + 2, visualScale: 1.8,
    desc: d => `${d}D dodecahedral polytope. ${(1 << d) + 4*d} vertices — φ-weighted pitch space.` },
  { id: "cuboctahedral", category: "regular", tuning: "lattice", names: CUBOCTAHEDRAL_NAMES, fallback: "Rectified Cube",
    generator: makeCuboctahedralVertices, color: "#e0b060", numClass: "rational",
    minDim: 3, maxDim: 7, defaultDim: 3, visualScale: 1.5,
    desc: d => `${d}D rectified hypercube. ${2*d*(d-1)} vertices — all pairs of axis-aligned unit vectors.` },
  { id: "icosian", category: "regular", tuning: "golden", names: ICOSIAN_NAMES, fallback: "600-Cell",
    generator: makeIcosianVertices, color: "#d050c0", numClass: "golden",
    minDim: 4, maxDim: 4, defaultDim: 4, edgeK: () => 12, visualScale: 1.8,
    desc: () => `Regular convex 4-polytope: 600-Cell (Hexacosichoron). 120 vertices — φ-weighted pitch space.` },
];

function buildPolytope(family, dim) {
  const edgeKVal = family.edgeK && family.edgeK(dim);
  const findEdges = (verts) =>
    edgeKVal ? makeEdgesKNN(verts, edgeKVal) : makeEdges(verts);
  const vs = family.visualScale || 1;
  const verts = family.generator(dim);
  const edges = findEdges(verts);
  const name = family.names[dim] || `${dim}D ${family.fallback}`;
  return {
    id: `${family.id}_${dim}`, name, dim,
    sub: `${verts.length} vertices · ${family.displayDim || dim}D`,
    vertices: verts, edges,
    color: family.color, numClass: family.numClass,
    desc: family.desc(dim), visualScale: vs,
    tuning: family.tuning || "lattice",
  };
}

// ─── ROTATION MATH ──────────────────────────────────────────

function rotateVertex(v, rx, ry, rz, rw = 0) {
  const coords = [...v];
  const dim = coords.length;

  // Higher-dimensional rotations using rw (rotate in (0,d), (1,d), and (2,d) planes for d >= 3)
  if (dim >= 4 && rw !== 0) {
    for (let d = 3; d < dim; d++) {
      // (0,d) plane
      const a0 = rw * (1 + (d - 3) * 0.7);
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const x0 = coords[0], xd0 = coords[d];
      coords[0] = x0 * c0 - xd0 * s0;
      coords[d] = x0 * s0 + xd0 * c0;
      // (1,d) plane — offset phase so rotations aren't in lockstep
      const a1 = rw * (0.8 + (d - 3) * 0.5);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const x1 = coords[1], xd1 = coords[d];
      coords[1] = x1 * c1 - xd1 * s1;
      coords[d] = x1 * s1 + xd1 * c1;
      // (2,d) plane — another offset phase
      const a2 = rw * (0.6 + (d - 3) * 0.9);
      const c2 = Math.cos(a2), s2 = Math.sin(a2);
      const x2 = coords[2], xd2 = coords[d];
      coords[2] = x2 * c2 - xd2 * s2;
      coords[d] = x2 * s2 + xd2 * c2;
    }
  }

  let [x, y, z] = coords;

  // Rz
  const cz = Math.cos(rz), sz = Math.sin(rz);
  [x, y] = [x*cz - y*sz, x*sz + y*cz];
  // Rx
  const cx = Math.cos(rx), sx = Math.sin(rx);
  [y, z] = [y*cx - z*sx, y*sx + z*cx];
  // Ry
  const cy = Math.cos(ry), sy = Math.sin(ry);
  [x, z] = [x*cy + z*sy, -x*sy + z*cy];

  coords[0] = x; coords[1] = y; coords[2] = z;
  return coords;
}

function projectHighDimTo3D(v, dist = 3) {
  let coords = [...v];
  for (let d = coords.length - 1; d >= 3; d--) {
    const f = dist / (dist - coords[d] * 0.4);
    for (let i = 0; i < d; i++) coords[i] *= f;
    coords = coords.slice(0, d);
  }
  return coords;
}

function project3Dto2D(v3, fov = 4, cx, cy) {
  const f = fov / (fov - v3[2] * 0.3);
  return [cx + v3[0] * f * 80, cy - v3[1] * f * 80, f]; // y inverted, f for depth
}

// ─── SCALE EXTRACTION (PRIME-AXIS LATTICE) ───────────────────
//
// Each spatial dimension maps to a prime harmonic:
//   dim0 → 3, dim1 → 5, dim2 → 7, dim3 → 11, dim4 → 13, dim5 → 17, dim6 → 19
//
// A vertex at coordinates (a, b, c, ...) produces the frequency ratio:
//   3^a × 5^b × 7^c × 11^d × ...
//
// The ratio is octave-reduced to [1, 2) and converted to cents.
// Rotation affects only the visual display, NOT the tuning.

const PRIME_AXES = [3, 5, 7, 11, 13, 17, 19];
const CPS_FACTORS = [1, 3, 5, 7, 11, 13, 17, 19];
const LOG2PHI = Math.log2(PHI);

function gcd(a, b) { a = Math.abs(Math.round(a)); b = Math.abs(Math.round(b)); while(b){[a,b]=[b,a%b]} return a; }

// ─── Octave-reduce a ratio to [1, 2) and format as "p/q" ────
function octaveReducedLabel(num, den) {
  while (num >= 2 * den) den *= 2;
  while (num < den) num *= 2;
  const g = gcd(num, den);
  return `${num / g}/${den / g}`;
}

// ─── LATTICE MODE: prime-axis for hypercubes/orthoplexes/cuboctahedra ───
function formatLatticeRatio(exponents) {
  const allInteger = exponents.every(e => Math.abs(e - Math.round(e)) < 0.01);
  if (allInteger) {
    const intExps = exponents.map(e => Math.round(e));
    if (intExps.every(e => e === 0)) return "1/1";
    let num = 1, den = 1;
    for (let d = 0; d < intExps.length && d < PRIME_AXES.length; d++) {
      if (intExps[d] > 0) num *= Math.pow(PRIME_AXES[d], intExps[d]);
      else if (intExps[d] < 0) den *= Math.pow(PRIME_AXES[d], -intExps[d]);
    }
    return octaveReducedLabel(num, den);
  }
  // Non-integer: prime factorization with φ symbols
  const top = [], bot = [];
  for (let d = 0; d < exponents.length && d < PRIME_AXES.length; d++) {
    if (Math.abs(exponents[d]) < 0.001) continue;
    const p = PRIME_AXES[d];
    const ae = Math.abs(exponents[d]);
    const target = exponents[d] > 0 ? top : bot;
    let expStr;
    if (Math.abs(ae - 1) < 0.01) expStr = null;
    else if (Math.abs(ae - PHI) < 0.01) expStr = "\u03C6";
    else if (Math.abs(ae - 1 / PHI) < 0.01) expStr = "1/\u03C6";
    else if (Math.abs(ae - Math.round(ae)) < 0.01) expStr = String(Math.round(ae));
    else expStr = ae.toFixed(2);
    target.push(expStr === null ? `${p}` : `${p}^${expStr}`);
  }
  if (top.length === 0 && bot.length === 0) return "1/1";
  const numStr = top.length > 0 ? top.join("\u00B7") : "1";
  if (bot.length === 0) return numStr;
  return numStr + "/" + bot.join("\u00B7");
}

// ─── GOLDEN MODE: φ-weighted pitch for icosahedral/dodecahedral ─────
function formatGoldenLabel(relExp) {
  if (Math.abs(relExp) < 0.001) return "1/1";
  // Check integer exponent
  const ri = Math.round(relExp);
  if (Math.abs(relExp - ri) < 0.01) {
    if (ri === 1) return "\u03C6";
    if (ri === -1) return "1/\u03C6";
    if (ri === 2) return "\u03C6\u00B2";
    if (ri === -2) return "1/\u03C6\u00B2";
    if (ri > 0) return `\u03C6^${ri}`;
    return `1/\u03C6^${-ri}`;
  }
  // Decompose into a + b·φ
  for (let b = -12; b <= 12; b++) {
    if (b === 0) continue;
    const a = relExp - b * PHI;
    const ai = Math.round(a);
    if (Math.abs(a - ai) < 0.02) {
      const bAbs = Math.abs(b);
      const bStr = bAbs === 1 ? "\u03C6" : `${bAbs}\u03C6`;
      let inner;
      if (ai === 0) {
        inner = b > 0 ? bStr : `-${bStr}`;
      } else {
        inner = b > 0 ? `${ai}+${bStr}` : `${ai}-${bStr}`;
      }
      return `\u03C6^(${inner})`;
    }
  }
  // Fallback: decimal
  return relExp > 0 ? `\u03C6^${relExp.toFixed(1)}` : `1/\u03C6^${(-relExp).toFixed(1)}`;
}

// ─── Merge and filter tones (shared by all modes) ───────────
function mergeAndFilter(tones, mergeCents) {
  tones.sort((a, b) => a.cents - b.cents);
  if (tones.length === 0) return [];
  const merged = [tones[0]];
  for (let i = 1; i < tones.length; i++) {
    if (tones[i].cents - merged[merged.length - 1].cents > mergeCents) {
      merged.push(tones[i]);
    } else {
      const last = merged[merged.length - 1];
      last.cents = (last.cents + tones[i].cents) / 2;
      last.multiplicity = (last.multiplicity || 1) + 1;
    }
  }
  return merged.filter(t => t.cents > 12 && t.cents < 1188);
}

// ═══ SCALE EXTRACTION (dispatches by tuning mode) ═══════════

function extractScale(polytope, rx, ry, rz, rw, mergeCents = 20) {
  const mode = polytope.tuning || "lattice";
  if (mode === "cps") return extractScaleCPS(polytope, mergeCents);
  if (mode === "golden") return extractScaleGolden(polytope, mergeCents);
  return extractScaleLattice(polytope, mergeCents);
}

// ─── CPS MODE (simplices) ───────────────────────────────────
// Each vertex = one harmonic factor from [1, 3, 5, 7, 11, ...]
// The simplex is a 1-out-of-n CPS: every vertex IS a prime.
// Edges connect all pairs → consonant intervals between every pair of factors.

function extractScaleCPS(polytope, mergeCents) {
  const nVerts = polytope.vertices.length;
  const factors = CPS_FACTORS.slice(0, nVerts);
  const vertexLabels = new Array(nVerts);

  let tones = factors.map((f, i) => {
    // Octave-reduce factor to [1, 2)
    let r = f;
    while (r >= 2) r /= 2;
    const cents = f === 1 ? 0 : 1200 * Math.log2(r);
    // Label as octave-reduced fraction
    let num = f, den = 1;
    while (num >= 2 * den) den *= 2;
    while (num < den) num *= 2;
    const g = gcd(num, den);
    const label = `${num / g}/${den / g}`;
    vertexLabels[i] = label;
    return { cents, index: i, ratioLabel: label };
  });

  const scale = mergeAndFilter(tones, mergeCents);
  scale._vertexLabels = vertexLabels;
  scale._rootIndex = 0; // factor=1 vertex
  return scale;
}

// ─── GOLDEN MODE (icosahedral/dodecahedral/icosian) ─────────
// Pitch = φ^(weighted sum), where weights are φ^d per dimension.
// This maps the golden-ratio geometry directly into a φ-based pitch space.
// The resulting scales have maximally irrational intervals — anti-JI.
// Octave-reduced using period 2 (standard octave).

function extractScaleGolden(polytope, mergeCents) {
  const verts = polytope.vertices;
  const dim = verts[0].length;

  // Compute φ-weighted exponent per vertex: e = Σ v[d] · φ^d
  const phiWeights = [];
  let pw = 1;
  for (let d = 0; d < dim; d++) { phiWeights.push(pw); pw *= PHI; }

  const exponents = verts.map(v => {
    let e = 0;
    for (let d = 0; d < dim; d++) e += v[d] * phiWeights[d];
    return e;
  });

  // Pick root: closest to unison after octave reduction
  let bestRoot = 0, bestDist = Infinity;
  for (let i = 0; i < verts.length; i++) {
    const c = ((exponents[i] * LOG2PHI * 1200) % 1200 + 1200) % 1200;
    const dist = Math.min(c, 1200 - c);
    if (dist < bestDist) { bestDist = dist; bestRoot = i; }
  }
  const rootExp = exponents[bestRoot];
  const vertexLabels = new Array(verts.length);

  let tones = verts.map((v, i) => {
    const relExp = exponents[i] - rootExp;
    const cents = ((relExp * LOG2PHI * 1200) % 1200 + 1200) % 1200;
    const label = formatGoldenLabel(relExp);
    vertexLabels[i] = label;
    return { cents, index: i, ratioLabel: label };
  });

  const scale = mergeAndFilter(tones, mergeCents);
  scale._vertexLabels = vertexLabels;
  scale._rootIndex = bestRoot;
  return scale;
}

// ─── LATTICE MODE (hypercubes/orthoplexes/cuboctahedra) ─────
// Each dimension = one prime harmonic (3, 5, 7, 11, ...).
// Edge-step normalization ensures adjacent vertices differ by ±1 prime step.

function extractScaleLattice(polytope, mergeCents) {
  const verts = polytope.vertices;
  const dim = polytope.dim || verts[0].length;
  const numPrimes = Math.min(dim, PRIME_AXES.length);

  // Normalize per dimension by minimum edge step → adjacent = ±1
  const stepSizes = new Array(numPrimes).fill(Infinity);
  if (polytope.edges && polytope.edges.length > 0) {
    for (const [i, j] of polytope.edges) {
      for (let d = 0; d < numPrimes; d++) {
        const diff = Math.abs(verts[i][d] - verts[j][d]);
        if (diff > 0.001) stepSizes[d] = Math.min(stepSizes[d], diff);
      }
    }
  }
  for (let d = 0; d < numPrimes; d++) {
    if (!isFinite(stepSizes[d])) stepSizes[d] = 1;
  }

  const normExps = verts.map(v => {
    const ne = [];
    for (let d = 0; d < numPrimes; d++) ne.push(v[d] / stepSizes[d]);
    return ne;
  });

  const rawLogRatios = normExps.map(ne => {
    let lr = 0;
    for (let d = 0; d < numPrimes; d++) lr += ne[d] * Math.log2(PRIME_AXES[d]);
    return lr;
  });

  // Pick root: closest to unison
  let bestRoot = 0, bestDist = Infinity;
  for (let i = 0; i < verts.length; i++) {
    const c = ((rawLogRatios[i] * 1200) % 1200 + 1200) % 1200;
    const dist = Math.min(c, 1200 - c);
    if (dist < bestDist) { bestDist = dist; bestRoot = i; }
  }
  const rootLog = rawLogRatios[bestRoot];
  const rootExps = normExps[bestRoot];

  const vertexLabels = new Array(verts.length);
  let tones = verts.map((v, i) => {
    const relExp = [];
    for (let d = 0; d < numPrimes; d++) relExp.push(normExps[i][d] - rootExps[d]);
    const relLog = rawLogRatios[i] - rootLog;
    let cents = ((relLog * 1200) % 1200 + 1200) % 1200;
    const label = formatLatticeRatio(relExp);
    vertexLabels[i] = label;
    return { cents, index: i, ratioLabel: label };
  });

  const scale = mergeAndFilter(tones, mergeCents);
  scale._vertexLabels = vertexLabels;
  scale._rootIndex = bestRoot;
  scale._numPrimes = numPrimes;
  return scale;
}

// ─── NUMBER TYPE CLASSIFICATION ──────────────────────────────

function classifyInterval(cents) {
  const ratio = Math.pow(2, cents / 1200);
  // Try simple rationals
  for (let q = 1; q <= 16; q++) {
    for (let p = q; p <= 32; p++) {
      if (gcd(p, q) !== 1) continue;
      let r = p / q;
      while (r >= 2) r /= 2;
      while (r < 1) r *= 2;
      if (Math.abs(1200 * Math.log2(r) - cents) < 12) {
        // Octave-reduce the fraction: find rp/rq in [1, 2)
        let rp = p, rq = q;
        while (rp >= 2 * rq) rq *= 2;
        while (rp < rq) rp *= 2;
        const g = gcd(rp, rq);
        rp /= g; rq /= g;
        return { type: "rational", label: `${rp}/${rq}`, sym: "ℚ", color: "#f0c050" };
      }
    }
  }

  // Golden ratio intervals
  const phiIntervals = [PHI, 1/PHI, PHI*PHI, PHI/2, 2/PHI, (PHI+1)/2];
  for (const pi of phiIntervals) {
    let r = pi; while (r >= 2) r /= 2; while (r < 1) r *= 2;
    if (Math.abs(1200 * Math.log2(r) - cents) < 12)
      return { type: "golden", label: "φ", sym: "φ", color: "#40d0b8" };
  }

  // Algebraic irrationals (roots of 2)
  for (let n = 2; n <= 7; n++) {
    const r = Math.pow(2, 1/n);
    for (let k = 1; k < n; k++) {
      const intv = Math.pow(r, k);
      if (Math.abs(1200 * Math.log2(intv) - cents) < 12)
        return { type: "algebraic", label: `${n}√2^${k}`, sym: "√", color: "#7090f0" };
    }
  }

  // Algebraic irrationals (roots of 3, 5)
  for (const base of [3, 5]) {
    for (let n = 2; n <= 4; n++) {
      let r = Math.pow(base, 1/n);
      while (r >= 2) r /= 2; while (r < 1) r *= 2;
      if (Math.abs(1200 * Math.log2(r) - cents) < 12)
        return { type: "algebraic", label: `${n}√${base}`, sym: "√", color: "#7090f0" };
    }
  }

  return { type: "real", label: "ℝ", sym: "ℝ", color: "#c060d0" };
}

// ─── AUDIO ──────────────────────────────────────────────────

// Timbre definitions for melody
const TIMBRES = [
  { id: "sine", label: "Sine", build: (ctx, freq) => {
    const o = ctx.createOscillator(); o.type = "sine"; o.frequency.value = freq; return [o];
  }},
  { id: "triangle", label: "Triangle", build: (ctx, freq) => {
    const o = ctx.createOscillator(); o.type = "triangle"; o.frequency.value = freq; return [o];
  }},
  { id: "square", label: "Square", build: (ctx, freq) => {
    const o = ctx.createOscillator(); o.type = "square"; o.frequency.value = freq; return [o];
  }},
  { id: "flute", label: "Flute", build: (ctx, freq) => {
    const real = new Float32Array([0, 1, 0.25, 0.08]);
    const imag = new Float32Array(real.length);
    const wave = ctx.createPeriodicWave(real, imag);
    const o = ctx.createOscillator(); o.setPeriodicWave(wave); o.frequency.value = freq;
    return [o];
  }},
  { id: "bell", label: "Bell", build: (ctx, freq) => {
    const o1 = ctx.createOscillator(); o1.type = "sine"; o1.frequency.value = freq;
    const o2 = ctx.createOscillator(); o2.type = "sine"; o2.frequency.value = freq * 2.756;
    const o3 = ctx.createOscillator(); o3.type = "sine"; o3.frequency.value = freq * 4.07;
    return [o1, o2, o3];
  }},
];

function playNote(ctx, freq, dur, t, vol = 1, dest, timbreIdx = 0, adsr = null) {
  const a = adsr || { attack: 0.012, decay: 0.1, sustain: 0.7, release: 0.15 };
  const timbre = TIMBRES[timbreIdx] || TIMBRES[0];
  const oscs = timbre.build(ctx, freq);
  const g = ctx.createGain();
  g.gain.value = 0;
  const peak = (0.15 / Math.sqrt(oscs.length)) * vol;
  const susLvl = peak * a.sustain;
  const totalDur = dur + a.release + 0.05;
  const safeT = Math.max(t, ctx.currentTime) + 0.003;

  // ADSR envelope — gracefully truncate when note is shorter than attack+decay
  g.gain.setValueAtTime(0, safeT);
  if (dur <= a.attack) {
    // Note shorter than attack: partial ramp up, then release
    const partialPeak = peak * (dur / Math.max(a.attack, 0.001));
    g.gain.linearRampToValueAtTime(Math.max(partialPeak, 0.001), safeT + dur);
    g.gain.exponentialRampToValueAtTime(0.001, safeT + dur + a.release);
  } else if (dur <= a.attack + a.decay) {
    // Note shorter than attack+decay: full attack, partial decay, then release
    g.gain.linearRampToValueAtTime(peak, safeT + a.attack);
    const decayElapsed = (dur - a.attack) / Math.max(a.decay, 0.001);
    const levelAtEnd = peak + (susLvl - peak) * decayElapsed;
    g.gain.linearRampToValueAtTime(Math.max(levelAtEnd, 0.001), safeT + dur);
    g.gain.exponentialRampToValueAtTime(0.001, safeT + dur + a.release);
  } else {
    // Normal ADSR: note long enough for full attack+decay+sustain
    g.gain.linearRampToValueAtTime(peak, safeT + a.attack);
    g.gain.linearRampToValueAtTime(Math.max(susLvl, 0.001), safeT + a.attack + a.decay);
    g.gain.setValueAtTime(Math.max(susLvl, 0.001), safeT + dur);
    g.gain.exponentialRampToValueAtTime(0.001, safeT + dur + a.release);
  }

  const target = dest || ctx.destination;
  for (const o of oscs) {
    o.connect(g);
    o.start(safeT);
    o.stop(safeT + totalDur);
  }
  g.connect(target);
}

// ─── FX CHAIN ──────────────────────────────────────────────
// Signal flow: synth engines → FX bus input → Distortion → Delay → Reverb → destination

function createFXChain(ctx) {
  const input = ctx.createGain();
  input.gain.value = 1;

  // ── DISTORTION ──
  const distortion = ctx.createWaveShaper();
  distortion.oversample = "4x";

  function buildDistCurve(amount) {
    const samples = 4096;
    const curve = new Float32Array(samples);
    const k = amount * 50;
    for (let i = 0; i < samples; i++) {
      const x = (i / (samples - 1)) * 2 - 1;
      curve[i] = k === 0 ? x : ((Math.PI + k) * x / (Math.PI + k * Math.abs(x)));
    }
    return curve;
  }
  distortion.curve = buildDistCurve(0);

  // ── ANALOG DELAY ──
  const delayNode = ctx.createDelay(2.0);
  delayNode.delayTime.value = 0.3;
  const delayFeedback = ctx.createGain();
  delayFeedback.gain.value = 0.3;
  const delayTone = ctx.createBiquadFilter();
  delayTone.type = "lowpass";
  delayTone.frequency.value = 4000;
  delayTone.Q.value = 0.5;
  const delayDry = ctx.createGain();
  delayDry.gain.value = 1;
  const delayWet = ctx.createGain();
  delayWet.gain.value = 0;

  // ── REVERB ──
  const reverbDry = ctx.createGain();
  reverbDry.gain.value = 1;
  const reverbWet = ctx.createGain();
  reverbWet.gain.value = 0;

  function buildImpulse(duration, decay) {
    const len = ctx.sampleRate * duration;
    const impulse = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
      }
    }
    return impulse;
  }

  const convolver = ctx.createConvolver();
  convolver.buffer = buildImpulse(2.5, 2.5);
  const reverbDamp = ctx.createBiquadFilter();
  reverbDamp.type = "lowpass";
  reverbDamp.frequency.value = 6000;
  reverbDamp.Q.value = 0.3;

  // ── WIRE IT UP ──
  // Input → Distortion
  input.connect(distortion);

  // Distortion → Delay
  distortion.connect(delayDry);
  distortion.connect(delayNode);
  delayNode.connect(delayTone);
  delayTone.connect(delayFeedback);
  delayFeedback.connect(delayNode);
  delayTone.connect(delayWet);

  // Delay → Reverb
  const preReverb = ctx.createGain();
  preReverb.gain.value = 1;
  delayDry.connect(preReverb);
  delayWet.connect(preReverb);

  preReverb.connect(reverbDry);
  preReverb.connect(reverbDamp);
  reverbDamp.connect(convolver);
  convolver.connect(reverbWet);

  // Final output
  const output = ctx.createGain();
  output.gain.value = 1;
  reverbDry.connect(output);
  reverbWet.connect(output);
  output.connect(ctx.destination);

  return {
    input, output, distortion, buildDistCurve,
    delayNode, delayFeedback, delayTone, delayDry, delayWet,
    reverbDry, reverbWet, convolver, reverbDamp, buildImpulse,

    updateDistortion(amount, enabled) {
      distortion.curve = buildDistCurve(enabled ? amount : 0);
    },

    updateDelay(time, feedback, tone, mix, enabled) {
      const t = ctx.currentTime;
      if (!enabled) {
        delayWet.gain.setTargetAtTime(0, t, 0.02);
        delayDry.gain.setTargetAtTime(1, t, 0.02);
        return;
      }
      delayNode.delayTime.setTargetAtTime(time, t, 0.02);
      delayFeedback.gain.setTargetAtTime(Math.min(feedback, 0.95), t, 0.02);
      delayTone.frequency.setTargetAtTime(tone, t, 0.02);
      delayWet.gain.setTargetAtTime(mix, t, 0.02);
      delayDry.gain.setTargetAtTime(1 - mix * 0.5, t, 0.02);
    },

    updateReverb(size, damping, mix, enabled) {
      const t = ctx.currentTime;
      if (!enabled) {
        reverbWet.gain.setTargetAtTime(0, t, 0.02);
        reverbDry.gain.setTargetAtTime(1, t, 0.02);
        return;
      }
      reverbDamp.frequency.setTargetAtTime(damping, t, 0.02);
      reverbWet.gain.setTargetAtTime(mix, t, 0.02);
      reverbDry.gain.setTargetAtTime(1 - mix * 0.4, t, 0.02);
    },

    rebuildReverb(size, decay) {
      try { convolver.buffer = buildImpulse(size, decay); } catch (_) {}
    },

    destroy() {
      input.disconnect(); distortion.disconnect();
      delayNode.disconnect(); delayTone.disconnect();
      delayFeedback.disconnect(); delayDry.disconnect(); delayWet.disconnect();
      preReverb.disconnect(); reverbDry.disconnect(); reverbWet.disconnect();
      reverbDamp.disconnect(); convolver.disconnect(); output.disconnect();
    }
  };
}

// ─── POLYTOPE SYNTH ENGINE ────────────────────────────────
// #1 Vertex Harmonic Stack + #7 Coordinate-Axis Modular Routing
//
// Each vertex = one additive partial. Rotation morphs everything:
//   Y-projection → pitch (frequency)
//   X-projection → stereo pan position
//   Z-projection → amplitude (depth = loudness)
//   X-spread    → filter cutoff (wide = bright, narrow = dark)
//   Z-spread    → chorus/detune amount
//   Vertex clustering → natural beating patterns

const MAX_SYNTH_PARTIALS = 40;

function createPolytopeSynth(ctx, numPartials, dest) {
  const n = Math.min(numPartials, MAX_SYNTH_PARTIALS);

  // Master chain: filter → compressor → gain → destination
  const masterGain = ctx.createGain();
  masterGain.gain.value = 0;

  const masterFilter = ctx.createBiquadFilter();
  masterFilter.type = "lowpass";
  masterFilter.frequency.value = 3000;
  masterFilter.Q.value = 1.2;

  const compressor = ctx.createDynamicsCompressor();
  compressor.threshold.value = -18;
  compressor.ratio.value = 4;
  compressor.attack.value = 0.01;
  compressor.release.value = 0.15;

  masterFilter.connect(compressor);
  compressor.connect(masterGain);
  masterGain.connect(dest || ctx.destination);

  // Per-partial: oscillator → gain → panner → masterFilter
  const partials = [];
  for (let i = 0; i < n; i++) {
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.value = 261.63;

    const gain = ctx.createGain();
    gain.gain.value = 0;

    const panner = ctx.createStereoPanner();
    panner.pan.value = 0;

    osc.connect(gain);
    gain.connect(panner);
    panner.connect(masterFilter);
    osc.start();

    partials.push({ osc, gain, panner });
  }

  return {
    partials,
    masterGain,
    masterFilter,
    numActive: n,
    volume: 0.35,

    fadeIn(t) {
      this.masterGain.gain.setTargetAtTime(this.volume, t, 0.3);
    },

    fadeOut(t) {
      this.masterGain.gain.setTargetAtTime(0, t, 0.15);
    },

    setVolume(v, t) {
      this.volume = v;
      this.masterGain.gain.setTargetAtTime(v, t, 0.05);
    },

    update(verts3D, baseFreq, time, scaleTones) {
      const count = Math.min(verts3D.length, this.numActive);
      if (count === 0) return;

      // Gather projections (for spatial effects only — NOT pitch)
      const xs = [], zs = [];
      for (let i = 0; i < count; i++) {
        xs.push(verts3D[i][0]);
        zs.push(verts3D[i][2] || 0);
      }

      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const xSpread = maxX - minX || 1;
      const minZ = Math.min(...zs), maxZ = Math.max(...zs);
      const zSpread = maxZ - minZ || 0.01;

      // X-spread → filter cutoff (narrow = dark, wide = bright)
      const cutoffNorm = Math.min(xSpread / 3, 1);
      const cutoff = 200 + cutoffNorm * cutoffNorm * 6000;
      this.masterFilter.frequency.setTargetAtTime(
        Math.max(200, Math.min(8000, cutoff)), time, 0.06
      );

      // Z-spread → filter resonance (tight Z = more resonant)
      const q = 0.5 + (1 - Math.min(zSpread / 2, 1)) * 6;
      this.masterFilter.Q.setTargetAtTime(q, time, 0.06);

      // Build fixed pitch array from scale (not from rotated Y)
      const pitchCents = [];
      if (scaleTones && scaleTones.length > 0) {
        // Assign each vertex a pitch from the scale, cycling through
        for (let i = 0; i < count; i++) {
          pitchCents.push(scaleTones[i % scaleTones.length].cents);
        }
      } else {
        for (let i = 0; i < count; i++) pitchCents.push((i / count) * 1200);
      }

      const volPer = 0.18 / Math.sqrt(count);

      for (let i = 0; i < this.numActive; i++) {
        const p = this.partials[i];
        if (i >= count) {
          p.gain.gain.setTargetAtTime(0, time, 0.05);
          continue;
        }

        const x = xs[i], z = zs[i];

        // Pitch from fixed scale (rotation-independent)
        const freq = baseFreq * Math.pow(2, pitchCents[i] / 1200);
        p.osc.frequency.setTargetAtTime(freq, time, 0.03);

        // Z → amplitude (front = loud, back = quiet)
        const zNorm = zSpread > 0.01 ? (z - minZ) / zSpread : 0.5;
        const amp = (0.15 + zNorm * 0.85) * volPer;
        p.gain.gain.setTargetAtTime(amp, time, 0.06);

        // X → stereo pan
        const pan = xSpread > 0.01 ? ((x - minX) / xSpread) * 2 - 1 : 0;
        p.panner.pan.setTargetAtTime(
          Math.max(-1, Math.min(1, pan)), time, 0.06
        );

        // Z-spread → subtle detune
        const zCenter = (minZ + maxZ) / 2;
        const zOff = (z - zCenter) / (zSpread || 1);
        const detune = zOff * zSpread * 8;
        p.osc.detune.setTargetAtTime(detune, time, 0.06);
      }
    },

    destroy() {
      for (const p of this.partials) {
        try { p.osc.stop(); } catch (_) {}
        p.osc.disconnect();
        p.gain.disconnect();
        p.panner.disconnect();
      }
      this.masterFilter.disconnect();
      compressor.disconnect();
      this.masterGain.disconnect();
    }
  };
}

// ─── ORBITAL FM SYNTH ENGINE ─────────────────────────────
// #3 Orbital FM Synthesis
//
// Each edge defines an FM carrier-modulator pair.
//   Carrier freq  = average Y-projection of edge endpoints → pitch
//   Mod frequency = Y-difference × ratio → harmonic relationship
//   Mod index     = projected edge length → timbral brightness
//   Pan           = average X-projection → stereo field
//   Short edges (vertices close together) = high mod index = metallic
//   Long edges = low mod index = clean sine

const MAX_FM_PAIRS = 18;

function createFMSynth(ctx, numPairs, dest) {
  const n = Math.min(numPairs, MAX_FM_PAIRS);

  const masterGain = ctx.createGain();
  masterGain.gain.value = 0;

  const compressor = ctx.createDynamicsCompressor();
  compressor.threshold.value = -15;
  compressor.ratio.value = 5;
  compressor.attack.value = 0.008;
  compressor.release.value = 0.12;

  compressor.connect(masterGain);
  masterGain.connect(dest || ctx.destination);

  const pairs = [];
  for (let i = 0; i < n; i++) {
    const carrier = ctx.createOscillator();
    carrier.type = "sine";
    carrier.frequency.value = 440;

    const modulator = ctx.createOscillator();
    modulator.type = "sine";
    modulator.frequency.value = 440;

    const modGain = ctx.createGain();
    modGain.gain.value = 0;

    const carrierGain = ctx.createGain();
    carrierGain.gain.value = 0;

    const panner = ctx.createStereoPanner();
    panner.pan.value = 0;

    // FM: modulator → modGain → carrier.frequency
    modulator.connect(modGain);
    modGain.connect(carrier.frequency);

    carrier.connect(carrierGain);
    carrierGain.connect(panner);
    panner.connect(compressor);

    carrier.start();
    modulator.start();

    pairs.push({ carrier, modulator, modGain, carrierGain, panner });
  }

  return {
    pairs, masterGain, numActive: n, volume: 0.2,

    fadeIn(t) { this.masterGain.gain.setTargetAtTime(this.volume, t, 0.4); },
    fadeOut(t) { this.masterGain.gain.setTargetAtTime(0, t, 0.15); },
    setVolume(v, t) { this.volume = v; this.masterGain.gain.setTargetAtTime(v, t, 0.05); },

    update(edges, verts3D, baseFreq, time, scaleTones) {
      const count = Math.min(edges.length, this.numActive);
      const volPer = 0.1 / Math.sqrt(Math.max(count, 1));

      const allX = verts3D.map(v => v[0]);
      const minX = Math.min(...allX), maxX = Math.max(...allX);
      const xRange = maxX - minX || 1;

      // Build per-vertex pitch from fixed scale
      const vertPitchCents = new Array(verts3D.length).fill(0);
      if (scaleTones && scaleTones.length > 0) {
        for (let i = 0; i < verts3D.length; i++) {
          vertPitchCents[i] = scaleTones[i % scaleTones.length].cents;
        }
      }

      for (let i = 0; i < this.numActive; i++) {
        const p = this.pairs[i];
        if (i >= count) {
          p.carrierGain.gain.setTargetAtTime(0, time, 0.05);
          continue;
        }

        const [a, b] = edges[i];
        if (a >= verts3D.length || b >= verts3D.length) continue;

        const va = verts3D[a], vb = verts3D[b];

        // Carrier freq from fixed scale (average of edge endpoint pitches)
        const avgCents = (vertPitchCents[a] + vertPitchCents[b]) / 2;
        const carrierFreq = baseFreq * Math.pow(2, avgCents / 1200);
        p.carrier.frequency.setTargetAtTime(carrierFreq, time, 0.04);

        // Mod ratio from pitch difference between edge endpoints
        const centsDiff = Math.abs(vertPitchCents[a] - vertPitchCents[b]);
        const modRatio = 1 + (centsDiff / 1200) * 3;
        p.modulator.frequency.setTargetAtTime(
          carrierFreq * modRatio, time, 0.04
        );

        // Mod index from edge length (short = bright/metallic, long = clean)
        const dx = va[0] - vb[0], dy = va[1] - vb[1];
        const dz = (va[2] || 0) - (vb[2] || 0);
        const edgeLen = Math.sqrt(dx * dx + dy * dy + dz * dz);
        const modIndex = Math.max(0, (2.5 - edgeLen) / 2.5) * carrierFreq * 1.5;
        p.modGain.gain.setTargetAtTime(modIndex, time, 0.06);

        // Amplitude
        p.carrierGain.gain.setTargetAtTime(volPer, time, 0.06);

        // Pan from average X (spatial effect — can still vary with rotation)
        const avgX = (va[0] + vb[0]) / 2;
        const pan = xRange > 0.01 ? ((avgX - minX) / xRange) * 2 - 1 : 0;
        p.panner.pan.setTargetAtTime(
          Math.max(-1, Math.min(1, pan)), time, 0.06
        );
      }
    },

    destroy() {
      for (const p of this.pairs) {
        try { p.carrier.stop(); } catch (_) {}
        try { p.modulator.stop(); } catch (_) {}
        p.carrier.disconnect();
        p.modulator.disconnect();
        p.modGain.disconnect();
        p.carrierGain.disconnect();
        p.panner.disconnect();
      }
      compressor.disconnect();
      this.masterGain.disconnect();
    }
  };
}

// ─── DUAL-POLYTOPE FILTER ENGINE ─────────────────────────
// #6 Dual-Polytope Crossfade Filter
//
// Every polytope has a dual. Run oscillators at the current
// polytope's pitches through a resonant filter bank tuned to
// the dual polytope's pitches. Crossfade blends the two.
//   Self-dual polytopes (tetrahedron, 24-cell) → symmetric resonance
//   Cube↔Octahedron → rational-rational interplay
//   Icosahedron↔Dodecahedron → golden cross-modulation

const DUAL_MAP = {
  simplex: "simplex",           // self-dual
  hypercube: "orthoplex",       // cube ↔ octahedron
  orthoplex: "hypercube",
  icosahedral: "dodecahedral",  // icosahedron ↔ dodecahedron
  dodecahedral: "icosahedral",
  cuboctahedral: "cuboctahedral", // 24-cell is self-dual
  icosian: "icosian",           // 600-cell (approx self-dual here)
};

const MAX_DUAL_OSCS = 16;
const MAX_DUAL_FILTERS = 12;

function createDualFilterSynth(ctx, dest) {
  const masterGain = ctx.createGain();
  masterGain.gain.value = 0;
  masterGain.connect(dest || ctx.destination);

  // Layer A: oscillators for primary polytope pitches
  const oscs = [];
  for (let i = 0; i < MAX_DUAL_OSCS; i++) {
    const osc = ctx.createOscillator();
    osc.type = "sawtooth";
    osc.frequency.value = 261.63;
    const g = ctx.createGain();
    g.gain.value = 0;
    osc.connect(g);
    osc.start();
    oscs.push({ osc, gain: g });
  }

  // Layer B: resonant filter bank tuned to dual polytope pitches
  const filters = [];
  for (let i = 0; i < MAX_DUAL_FILTERS; i++) {
    const filt = ctx.createBiquadFilter();
    filt.type = "bandpass";
    filt.frequency.value = 440;
    filt.Q.value = 12;
    filt.connect(masterGain);
    filters.push(filt);
  }

  // Connect all oscs to all filters
  for (const o of oscs) {
    for (const f of filters) {
      o.gain.connect(f);
    }
  }

  return {
    oscs, filters, masterGain, volume: 0.2,

    fadeIn(t) { this.masterGain.gain.setTargetAtTime(this.volume, t, 0.4); },
    fadeOut(t) { this.masterGain.gain.setTargetAtTime(0, t, 0.15); },
    setVolume(v, t) { this.volume = v; this.masterGain.gain.setTargetAtTime(v, t, 0.05); },

    update(primaryScale, dualScale, baseFreq, crossfade, time) {
      // crossfade: 0 = all primary, 1 = all dual resonance
      const pCount = Math.min(primaryScale.length, MAX_DUAL_OSCS);
      const dCount = Math.min(dualScale.length, MAX_DUAL_FILTERS);
      const volPer = 0.04 / Math.sqrt(Math.max(pCount, 1));

      // Update primary oscillators
      for (let i = 0; i < MAX_DUAL_OSCS; i++) {
        const o = this.oscs[i];
        if (i >= pCount) {
          o.gain.gain.setTargetAtTime(0, time, 0.05);
          continue;
        }
        const freq = baseFreq * Math.pow(2, primaryScale[i].cents / 1200);
        o.osc.frequency.setTargetAtTime(freq, time, 0.03);
        o.gain.gain.setTargetAtTime(volPer, time, 0.06);
      }

      // Update dual filter bank
      // Higher Q when crossfade is high (more resonant = more dual character)
      const q = 2 + crossfade * 20;
      for (let i = 0; i < MAX_DUAL_FILTERS; i++) {
        const f = this.filters[i];
        if (i >= dCount) {
          f.Q.setTargetAtTime(0.1, time, 0.05);
          continue;
        }
        const freq = baseFreq * Math.pow(2, dualScale[i].cents / 1200);
        f.frequency.setTargetAtTime(freq, time, 0.04);
        f.Q.setTargetAtTime(q, time, 0.06);
      }
    },

    destroy() {
      for (const o of this.oscs) {
        try { o.osc.stop(); } catch (_) {}
        o.osc.disconnect();
        o.gain.disconnect();
      }
      for (const f of this.filters) f.disconnect();
      this.masterGain.disconnect();
    }
  };
}

// ─── VOICE COLORS ──────────────────────────────────────────

const VOICE_COLORS = [
  "#e07050", "#50b8e0", "#b0d050", "#d070c0",
  "#e0a040", "#50e0a0", "#8080f0", "#e0c060",
];

function makeDefaultVoice(index) {
  return {
    active: true,
    modeIdx: index % SEQ_MODES.length,
    divisor: index === 0 ? 1 : [1, 2, 3, 0.5, 4, 1.5, 0.333, 2][index] || 1,
    octaveRange: 1,
    harmonic: false,
    harmonicIdx: 0,
    volume: 0.8,
  };
}

// ─── SEQUENCER PATTERNS ─────────────────────────────────────

const SEQ_MODES = [
  { id: "up", label: "↑ UP", fn: (len, step) => step % len },
  { id: "down", label: "↓ DOWN", fn: (len, step) => (len - 1) - (step % len) },
  { id: "pendulum", label: "↕ PENDULUM", fn: (len, step) => {
    if (len <= 1) return 0;
    const cycle = (len - 1) * 2;
    const pos = step % cycle;
    return pos < len ? pos : cycle - pos;
  }},
  { id: "random", label: "⁂ SCATTER", fn: (len) => Math.floor(Math.random() * len) },
];

const HARMONIC_MODES = [
  { id: "triad", label: "Triad", picks: (len) => {
    if (len < 3) return [0, Math.min(1, len - 1)];
    const third = Math.round(len * 0.33);
    const fifth = Math.round(len * 0.58);
    return [0, third, fifth];
  }},
  { id: "open", label: "Open 5th", picks: (len) => {
    if (len < 2) return [0];
    const fifth = Math.round(len * 0.58);
    return [0, fifth];
  }},
  { id: "cluster", label: "Cluster", picks: (len) => {
    if (len < 3) return [0, Math.min(1, len - 1)];
    return [0, 1, Math.min(2, len - 1)];
  }},
  { id: "full", label: "Full", picks: (len) => Array.from({ length: Math.min(len, 6) }, (_, i) => i) },
];

// ─── MAIN COMPONENT ─────────────────────────────────────────

export default function PolytopeScales() {
  const [familyIdx, setFamilyIdx] = useState(1); // Hypercube family
  const [familyDims, setFamilyDims] = useState(() => {
    const dims = {};
    for (const f of POLYTOPE_FAMILIES) dims[f.id] = f.defaultDim;
    dims.hypercube = 4; // Start with Tesseract
    return dims;
  });
  const [rotation, setRotation] = useState({ rx: 0.4, ry: 0.3, rz: 0.1, rw: 0 });
  const [autoRotate, setAutoRotate] = useState(true);
  const [showRatios, setShowRatios] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [mergeTolerance, setMergeTolerance] = useState(25);
  const [showTheory, setShowTheory] = useState(false);
  const [playing, setPlaying] = useState(false);

  // ─── TRIANGLE MIXER STATE ─────────────────────────────────
  // Barycentric coords: wA = Polytope Synth, wB = Orbital FM, wC = Dual Filter
  // Sum to 1.0. Position in triangle determines blend.
  const [mixWeights, setMixWeights] = useState({ wA: 0.34, wB: 0.33, wC: 0.33 });
  const [mixerActive, setMixerActive] = useState(false);
  const [mixerVolume, setMixerVolume] = useState(70);
  const [dualCrossfade, setDualCrossfade] = useState(50);
  const mixDragRef = useRef(null);

  // Derived synth states from mixer
  const MIX_THRESHOLD = 0.05;
  const mixVol = mixerVolume / 100;
  const synthActive = mixerActive && mixWeights.wA > MIX_THRESHOLD;
  const synthVolume = mixerActive ? Math.round(mixWeights.wA * mixVol * 100) : 0;
  const fmActive = mixerActive && mixWeights.wB > MIX_THRESHOLD;
  const fmVolume = mixerActive ? Math.round(mixWeights.wB * mixVol * 100) : 0;
  const dualActive = mixerActive && mixWeights.wC > MIX_THRESHOLD;
  const dualVolume = mixerActive ? Math.round(mixWeights.wC * mixVol * 100) : 0;

  const synthRef = useRef(null);
  const synthVerts3DRef = useRef(null);
  const fmRef = useRef(null);
  const dualRef = useRef(null);
  const fxRef = useRef(null);

  // ─── SOUND MASTER ──────────────────────────────────────────
  const [soundMasterOn, setSoundMasterOn] = useState(true);

  // ─── MELODY TIMBRE + ADSR ─────────────────────────────────
  const [melodyTimbre, setMelodyTimbre] = useState(0);
  const [melodyAttack, setMelodyAttack] = useState(12);   // ms, displayed as ms, stored 0-2000
  const [melodyDecay, setMelodyDecay] = useState(100);     // ms
  const [melodySustain, setMelodySustain] = useState(70);  // 0-100%
  const [melodyRelease, setMelodyRelease] = useState(1500); // ms

  // ─── FX STATE ──────────────────────────────────────────────
  const [fxMasterOn, setFxMasterOn] = useState(true);

  const [distortionOn, setDistortionOn] = useState(false);
  const [distortionAmt, setDistortionAmt] = useState(30);

  const [delayOn, setDelayOn] = useState(false);
  const [delayTime, setDelayTime] = useState(300);
  const [delayFb, setDelayFb] = useState(30);
  const [delayToneVal, setDelayToneVal] = useState(70);
  const [delayMix, setDelayMix] = useState(30);

  const [reverbOn, setReverbOn] = useState(false);
  const [reverbSize, setReverbSize] = useState(50);
  const [reverbDamp, setReverbDamp] = useState(60);
  const [reverbMix, setReverbMix] = useState(25);

  // Sequencer state — multi-voice
  const [seqActive, setSeqActive] = useState(false);
  const [seqBpm, setSeqBpm] = useState(140);
  const [voices, setVoices] = useState([makeDefaultVoice(0)]);
  const [selectedVoice, setSelectedVoice] = useState(0);
  const [voiceSteps, setVoiceSteps] = useState({}); // { voiceIdx: activeStepIdx }

  // ─── CHORALE STATE ──────────────────────────────────────────
  const [choraleActive, setChoraleActive] = useState(false);
  const [choraleBpm, setChoraleBpm] = useState(80);
  const [choraleVolume, setChoraleVolume] = useState(75);
  const choraleRef = useRef({ active: false, timer: null, step: 0, prevChord: null });

  const canvasRef = useRef(null);
  const animRef = useRef(null);
  const dragRef = useRef(null);
  const audioRef = useRef(null);
  const rotRef = useRef(rotation);
  rotRef.current = rotation;
  const showRatiosRef = useRef(showRatios);
  showRatiosRef.current = showRatios;
  const zoomRef = useRef(zoomLevel);
  zoomRef.current = zoomLevel;

  // Sequencer refs (avoid stale closures)
  const seqRef = useRef({ active: false, timers: [], voiceCounters: {} });
  const scaleRef = useRef([]);
  const melodyTimbreRef = useRef(melodyTimbre);
  melodyTimbreRef.current = melodyTimbre;
  const melodyAdsrRef = useRef(null);

  const melodyAdsr = useMemo(() => ({
    attack: melodyAttack / 1000,
    decay: melodyDecay / 1000,
    sustain: melodySustain / 100,
    release: melodyRelease / 1000,
  }), [melodyAttack, melodyDecay, melodySustain, melodyRelease]);
  melodyAdsrRef.current = melodyAdsr;

  const family = POLYTOPE_FAMILIES[familyIdx];
  const currentDim = familyDims[family.id] || family.defaultDim;
  const poly = useMemo(
    () => buildPolytope(family, currentDim),
    [familyIdx, currentDim]
  );
  const baseFreq = 261.63;

  const scaleCache = useRef({ key: "", scale: [], classified: [] });
  // Scale is fixed by polytope geometry (prime-axis lattice) — rotation only affects visuals
  const scale = useMemo(
    () => extractScale(poly, 0, 0, 0, 0, mergeTolerance),
    [poly, mergeTolerance]
  );

  const classified = useMemo(() => {
    const cached = scaleCache.current;
    if (cached.scale === scale) return cached.classified;
    const c = scale.map(t => {
      // Use the lattice-derived ratio label if available, fall back to classifyInterval
      if (t.ratioLabel) {
        return { ...t, label: t.ratioLabel, sym: "L", color: poly.color || "#f0c050" };
      }
      return { ...t, ...classifyInterval(t.cents) };
    });
    scaleCache.current = { key: `${poly.id}_${mergeTolerance}`, scale, classified: c,
      rx: rotation.rx, ry: rotation.ry, rz: rotation.rz, rw: rotation.rw };
    return c;
  }, [scale]);

  // Keep scaleRef in sync
  scaleRef.current = classified;

  // ─── SEQUENCER ENGINE (MULTI-VOICE) ──────────────────────

  // Build tone list for a given octave range
  function buildToneList(tones, octaveRange) {
    const full = [{ cents: 0 }];
    tones.forEach(t => full.push(t));
    full.push({ cents: 1200 });
    if (octaveRange >= 2) {
      tones.forEach(t => full.push({ ...t, cents: t.cents + 1200 }));
      full.push({ cents: 2400 });
    }
    return full;
  }

  // For the step visualizer of the selected voice
  const selectedVoiceTones = useMemo(() => {
    const v = voices[selectedVoice];
    if (!v) return [];
    const tones = [{ cents: 0, label: "1/1", color: "#888", type: "root" }];
    classified.forEach(t => tones.push(t));
    tones.push({ cents: 1200, label: "8ve", color: "#888", type: "octave" });
    if (v.octaveRange >= 2) {
      classified.forEach(t => tones.push({ ...t, cents: t.cents + 1200 }));
      tones.push({ cents: 2400, label: "8ve²", color: "#888", type: "octave" });
    }
    return tones;
  }, [classified, voices, selectedVoice]);

  // Keep a stable ref to voices for the tick closures
  const voicesRef = useRef(voices);
  voicesRef.current = voices;

  useEffect(() => {
    // Cleanup all timers
    seqRef.current.timers.forEach(t => clearInterval(t));
    seqRef.current.timers = [];
    seqRef.current.voiceCounters = {};

    if (!seqActive) {
      seqRef.current.active = false;
      setVoiceSteps({});
      return;
    }

    if (!audioRef.current) audioRef.current = new (window.AudioContext || window.webkitAudioContext)();
    if (!fxRef.current) fxRef.current = createFXChain(audioRef.current);
    const ctx = audioRef.current;
    seqRef.current.active = true;

    const masterMs = (60 / seqBpm) * 1000;

    // Start a timer for each voice
    voicesRef.current.forEach((voice, vi) => {
      seqRef.current.voiceCounters[vi] = 0;

      function tick() {
        if (!seqRef.current.active) return;
        const v = voicesRef.current[vi];
        if (!v || !v.active) return;

        const tones = scaleRef.current;
        const fullTones = buildToneList(tones, v.octaveRange);
        const len = fullTones.length;
        if (len === 0) { seqRef.current.voiceCounters[vi]++; return; }

        const mode = SEQ_MODES[v.modeIdx];
        const step = seqRef.current.voiceCounters[vi];
        const idx = mode.fn(len, step);
        const tone = fullTones[idx];
        const now = ctx.currentTime;
        const voiceMs = masterMs / (v.divisor || 1);
        const noteDur = Math.min((voiceMs / 1000) * 0.85, 0.8);

        if (v.harmonic) {
          const hMode = HARMONIC_MODES[v.harmonicIdx];
          const offsets = hMode.picks(len);
          offsets.forEach(off => {
            const chordIdx = (idx + off) % len;
            const chordTone = fullTones[chordIdx];
            const freq = baseFreq * Math.pow(2, chordTone.cents / 1200);
            playNote(ctx, freq, noteDur * 1.3, now, v.volume, fxRef.current ? fxRef.current.input : undefined, melodyTimbreRef.current, melodyAdsrRef.current);
          });
        } else {
          const freq = baseFreq * Math.pow(2, tone.cents / 1200);
          playNote(ctx, freq, noteDur, now, v.volume, fxRef.current ? fxRef.current.input : undefined, melodyTimbreRef.current, melodyAdsrRef.current);
        }

        setVoiceSteps(prev => ({ ...prev, [vi]: idx }));
        seqRef.current.voiceCounters[vi]++;
      }

      const voiceMs = masterMs / (voice.divisor || 1);
      tick();
      const timer = setInterval(tick, voiceMs);
      seqRef.current.timers.push(timer);
    });

    return () => {
      seqRef.current.timers.forEach(t => clearInterval(t));
      seqRef.current.timers = [];
      seqRef.current.active = false;
    };
  }, [seqActive, seqBpm, voices]);

  // ─── CHORALE ENGINE (BACH-STYLE 4-VOICE PROGRESSIONS) ───

  // Build a full pitch pool spanning multiple octaves from scale tones (in cents)
  function buildChoralePool(tones) {
    const pool = [];
    for (let oct = -1; oct <= 2; oct++) {
      pool.push({ cents: oct * 1200, octave: oct });
      for (const t of tones) {
        pool.push({ cents: t.cents + oct * 1200, octave: oct, label: t.label });
      }
    }
    pool.sort((a, b) => a.cents - b.cents);
    return pool;
  }

  function snapToPool(pool, cents) {
    let best = pool[0].cents, bestD = Infinity;
    for (const p of pool) {
      const d = Math.abs(p.cents - cents);
      if (d < bestD) { bestD = d; best = p.cents; }
    }
    return best;
  }

  // Build chords from the ACTUAL intervals in this scale, not 12-TET targets.
  // For each root, stack the 2nd and 4th scale degrees above it (wrapping).
  // This produces triads native to whatever tuning the polytope gives us.
  function buildScaleChords(tones) {
    const full = [0, ...tones.map(t => t.cents)]; // full scale with root
    const n = full.length;
    if (n < 3) return full.map(r => ({ root: r, tones: [0] }));

    const chords = [];
    for (let i = 0; i < n; i++) {
      const root = full[i];
      // Stack in thirds: skip one scale degree each time (like diatonic triads)
      // degree+2, degree+4 (mod scale size) — classic tertian stacking
      const thirdIdx = (i + 2) % n;
      const fifthIdx = (i + 4) % n;
      let third = full[thirdIdx] - root;
      let fifth = full[fifthIdx] - root;
      if (third <= 0) third += 1200;
      if (fifth <= 0) fifth += 1200;
      // Also try stacking by 3 for larger scales (quartal-ish voicings)
      if (n > 8) {
        const altIdx = (i + 3) % n;
        const alt5Idx = (i + 5) % n;
        let altThird = full[altIdx] - root;
        let altFifth = full[alt5Idx] - root;
        if (altThird <= 0) altThird += 1200;
        if (altFifth <= 0) altFifth += 1200;
        // Pick whichever stacking gives a wider spread (more open sound)
        if (altFifth - altThird > fifth - third) {
          third = altThird;
          fifth = altFifth;
        }
      }
      chords.push({ root, tones: [0, third, fifth] });
    }
    return chords;
  }

  // Voice-lead 4 voices from previous chord to new chord
  function voiceLeadChord(prevVoices, chordTones, rootCents, pool) {
    const ranges = [
      { min: -1200, max: 200 },   // Bass
      { min: -200, max: 900 },    // Tenor
      { min: 200, max: 1400 },    // Alto
      { min: 500, max: 1900 },    // Soprano
    ];

    // All available pitches for this chord across octaves
    const options = [];
    for (const ct of chordTones) {
      for (let oct = -2; oct <= 2; oct++) {
        options.push(snapToPool(pool, rootCents + ct + oct * 1200));
      }
    }
    // Deduplicate
    const unique = [...new Set(options)].sort((a, b) => a - b);

    const result = [0, 0, 0, 0];

    if (!prevVoices) {
      // First chord: pick an open voicing
      // Bass: root in low octave
      const bassOptions = unique.filter(c => c >= ranges[0].min && c <= ranges[0].max);
      result[0] = bassOptions.length ? bassOptions[Math.floor(bassOptions.length / 2)] : snapToPool(pool, rootCents - 1200);

      // Upper voices: spread chord tones across ranges
      for (let v = 1; v < 4; v++) {
        const inRange = unique.filter(c => c >= ranges[v].min && c <= ranges[v].max && c > result[v - 1] + 100);
        if (inRange.length) {
          // Pick from different parts of range per voice
          const pick = v === 1 ? 0 : v === 2 ? Math.floor(inRange.length * 0.4) : Math.floor(inRange.length * 0.7);
          result[v] = inRange[Math.min(pick, inRange.length - 1)];
        } else {
          result[v] = result[v - 1] + 300; // fallback spacing
        }
      }
      result.sort((a, b) => a - b);
      return result;
    }

    // Bass: ALWAYS moves to the chord root (in bass octave range).
    // This is the key Bach rule: bass defines the harmony.
    const bassRootOptions = [];
    for (let oct = -2; oct <= 1; oct++) {
      const c = snapToPool(pool, rootCents + oct * 1200);
      if (c >= ranges[0].min && c <= ranges[0].max) bassRootOptions.push(c);
    }
    if (bassRootOptions.length > 0) {
      // Pick the bass root closest to previous bass, but NOT the same pitch
      // unless there's truly no alternative
      const prevBass = prevVoices[0];
      const sorted = bassRootOptions.sort((a, b) => Math.abs(a - prevBass) - Math.abs(b - prevBass));
      // Prefer some motion: if closest is same pitch and there are others, take next
      if (sorted.length > 1 && Math.abs(sorted[0] - prevBass) < 20) {
        result[0] = sorted[1];
      } else {
        result[0] = sorted[0];
      }
    } else {
      result[0] = snapToPool(pool, rootCents - 1200);
    }

    // Upper voices: voice-lead by proximity, with some randomness for variety
    for (let v = 1; v < 4; v++) {
      const prev = prevVoices[v];
      const range = ranges[v];
      const candidates = unique.filter(c => c >= range.min && c <= range.max);

      if (candidates.length === 0) { result[v] = prev; continue; }

      // Score each candidate — prefer small motion but add randomness
      const scored = candidates.map(c => {
        const motion = Math.abs(c - prev);
        // Base score: motion cost (smaller = better)
        let score = motion;
        // Gentle penalty for large leaps (>500¢), but don't crush them
        if (motion > 500) score += motion * 0.5;
        // Small random jitter so we don't always pick the same resolution
        score += Math.random() * 80;
        // Bonus for contrary motion to bass (good voice leading)
        const bassMotion = result[0] - prevVoices[0];
        const voiceMotion = c - prev;
        if (bassMotion !== 0 && Math.sign(voiceMotion) !== Math.sign(bassMotion)) {
          score -= 30; // reward contrary motion
        }
        return { c, score };
      });
      scored.sort((a, b) => a.score - b.score);
      result[v] = scored[0].c;
    }

    // Enforce ordering
    result.sort((a, b) => a - b);

    // Anti-cluster: push voices apart if too close
    for (let i = 0; i < 3; i++) {
      const minGap = i === 0 ? 200 : 80;
      if (result[i + 1] - result[i] < minGap) {
        const needed = result[i] + minGap;
        const above = pool.filter(p => p.cents >= needed && p.cents <= ranges[Math.min(i + 1, 3)].max);
        if (above.length) result[i + 1] = above[0].cents;
      }
    }

    return result;
  }

  // Generate a chorale progression of N chords
  function generateChoraleProgression(tones, length = 8) {
    if (tones.length < 2) return [];

    const pool = buildChoralePool(tones);
    const chords = buildScaleChords(tones);
    if (chords.length === 0) return [];

    const progression = [];
    let prevVoices = null;

    // Build root sequence: I - (wander) - V - I cadence
    // Use chord indices, not just root cents
    const n = chords.length;
    const domIdx = chords.reduce((bi, ch, i) =>
      Math.abs(ch.root - 700) < Math.abs(chords[bi].root - 700) ? i : bi, 0);
    const subIdx = chords.reduce((bi, ch, i) =>
      Math.abs(ch.root - 500) < Math.abs(chords[bi].root - 500) ? i : bi, 0);

    const seq = [];
    for (let i = 0; i < length; i++) {
      if (i === 0 || i === length - 1) {
        seq.push(0); // tonic
      } else if (i === length - 2) {
        seq.push(domIdx); // dominant cadence
      } else if (i === 1) {
        seq.push(subIdx);
      } else {
        // Random walk: pick from neighbors of previous chord index
        const prev = seq[i - 1];
        const radius = Math.max(1, Math.floor(n * 0.3));
        const candidates = [];
        for (let j = -radius; j <= radius; j++) {
          const idx = ((prev + j) % n + n) % n;
          candidates.push(idx);
        }
        // Weighted random — favor closer indices
        const pick = candidates[Math.floor(Math.random() * candidates.length)];
        seq.push(pick);
      }
    }

    for (let i = 0; i < length; i++) {
      const chord = chords[seq[i]];
      const voiced = voiceLeadChord(prevVoices, chord.tones, chord.root, pool);
      progression.push({ root: chord.root, tones: chord.tones, voices: voiced });
      prevVoices = voiced;
    }

    return progression;
  }

  // Chorale sequencer effect
  const choraleVolumeRef = useRef(choraleVolume);
  choraleVolumeRef.current = choraleVolume;

  // Key derived from scale content so effect restarts when scale changes
  const choraleScaleKey = useMemo(() => classified.map(t => t.cents.toFixed(1)).join(","), [classified]);

  useEffect(() => {
    if (choraleRef.current.timer) {
      clearInterval(choraleRef.current.timer);
      choraleRef.current.timer = null;
    }

    if (!choraleActive) {
      choraleRef.current.active = false;
      choraleRef.current.prevChord = null;
      choraleRef.current.step = 0;
      return;
    }

    if (!audioRef.current) audioRef.current = new (window.AudioContext || window.webkitAudioContext)();
    if (!fxRef.current) fxRef.current = createFXChain(audioRef.current);
    const ctx = audioRef.current;
    choraleRef.current.active = true;

    // Generate a progression from current scale
    const tones = scaleRef.current;
    const progression = generateChoraleProgression(tones, 8);
    if (progression.length === 0) return;

    let step = 0;

    function tick() {
      if (!choraleRef.current.active) return;

      const chord = progression[step % progression.length];
      const now = ctx.currentTime;
      const beatDur = 60 / choraleBpm;
      const noteDur = beatDur * 0.9;
      const vol = (choraleVolumeRef.current / 100) * 0.7;

      // Play each voice with slight timing humanization
      chord.voices.forEach((cents, vi) => {
        const freq = baseFreq * Math.pow(2, cents / 1200);
        const offset = vi * 0.008; // subtle stagger for realism
        const voiceVol = vi === 0 ? vol * 1.1 : vi === 3 ? vol * 0.9 : vol;
        playNote(ctx, freq, noteDur, now + offset, voiceVol,
          fxRef.current ? fxRef.current.input : undefined,
          melodyTimbreRef.current, melodyAdsrRef.current);
      });

      step++;

      // When we finish the progression, generate a new one for variety
      if (step % progression.length === 0) {
        const newTones = scaleRef.current;
        const newProg = generateChoraleProgression(newTones, 8);
        if (newProg.length > 0) {
          progression.length = 0;
          progression.push(...newProg);
        }
        step = 0;
      }
    }

    const beatMs = (60 / choraleBpm) * 1000;
    tick();
    choraleRef.current.timer = setInterval(tick, beatMs);

    return () => {
      if (choraleRef.current.timer) {
        clearInterval(choraleRef.current.timer);
        choraleRef.current.timer = null;
      }
      choraleRef.current.active = false;
    };
  }, [choraleActive, choraleBpm, choraleScaleKey]);

  // ─── FX CHAIN LIFECYCLE ─────────────────────────────────

  const ensureFX = useCallback(() => {
    if (!audioRef.current) audioRef.current = new (window.AudioContext || window.webkitAudioContext)();
    if (!fxRef.current) {
      fxRef.current = createFXChain(audioRef.current);
    }
    return fxRef.current;
  }, []);

  // Master mute
  useEffect(() => {
    if (fxRef.current) {
      fxRef.current.output.gain.setTargetAtTime(soundMasterOn ? 1 : 0, fxRef.current.output.context.currentTime, 0.02);
    }
  }, [soundMasterOn]);

  // Update FX parameters
  useEffect(() => {
    if (!fxRef.current) return;
    fxRef.current.updateDistortion(distortionAmt / 100, distortionOn && fxMasterOn);
  }, [distortionOn, distortionAmt, fxMasterOn]);

  useEffect(() => {
    if (!fxRef.current) return;
    const timeMs = delayTime / 1000;
    const fb = delayFb / 100;
    const tone = 200 + (delayToneVal / 100) * 9800;
    const mix = delayMix / 100;
    fxRef.current.updateDelay(timeMs, fb, tone, mix, delayOn && fxMasterOn);
  }, [delayOn, delayTime, delayFb, delayToneVal, delayMix, fxMasterOn]);

  useEffect(() => {
    if (!fxRef.current) return;
    const damp = 500 + (reverbDamp / 100) * 9500;
    const mix = reverbMix / 100;
    fxRef.current.updateReverb(reverbSize, damp, mix, reverbOn && fxMasterOn);
  }, [reverbOn, reverbSize, reverbDamp, reverbMix, fxMasterOn]);

  // Rebuild reverb impulse when size changes
  const prevReverbSize = useRef(reverbSize);
  useEffect(() => {
    if (!fxRef.current) return;
    if (Math.abs(reverbSize - prevReverbSize.current) > 5) {
      const duration = 0.5 + (reverbSize / 100) * 4;
      const decay = 1 + (1 - reverbSize / 100) * 4;
      fxRef.current.rebuildReverb(duration, decay);
      prevReverbSize.current = reverbSize;
    }
  }, [reverbSize]);

  // ─── POLYTOPE SYNTH LIFECYCLE ────────────────────────────

  useEffect(() => {
    if (!synthActive) {
      if (synthRef.current) {
        synthRef.current.fadeOut(synthRef.current._ctx.currentTime);
        const s = synthRef.current;
        setTimeout(() => { s.destroy(); }, 500);
        synthRef.current = null;
      }
      return;
    }

    const fx = ensureFX();
    const ctx = audioRef.current;
    const numPartials = Math.min(poly.vertices.length, MAX_SYNTH_PARTIALS);
    const synth = createPolytopeSynth(ctx, numPartials, fx.input);
    synth._ctx = ctx;
    synth.fadeIn(ctx.currentTime);
    synthRef.current = synth;

    return () => {
      if (synthRef.current === synth) {
        synth.fadeOut(ctx.currentTime);
        setTimeout(() => { synth.destroy(); }, 500);
        synthRef.current = null;
      }
    };
  }, [synthActive, poly]);

  // Update synth volume
  useEffect(() => {
    if (synthRef.current && synthRef.current._ctx) {
      synthRef.current.setVolume(synthVolume / 100, synthRef.current._ctx.currentTime);
    }
  }, [synthVolume]);

  // ─── ORBITAL FM LIFECYCLE (#3) ─────────────────────────

  useEffect(() => {
    if (!fmActive) {
      if (fmRef.current) {
        fmRef.current.fadeOut(fmRef.current._ctx.currentTime);
        const s = fmRef.current;
        setTimeout(() => { s.destroy(); }, 500);
        fmRef.current = null;
      }
      return;
    }

    const fx = ensureFX();
    const ctx = audioRef.current;
    const numPairs = Math.min(poly.edges.length, MAX_FM_PAIRS);
    const fm = createFMSynth(ctx, numPairs, fx.input);
    fm._ctx = ctx;
    fm.fadeIn(ctx.currentTime);
    fmRef.current = fm;

    return () => {
      if (fmRef.current === fm) {
        fm.fadeOut(ctx.currentTime);
        setTimeout(() => { fm.destroy(); }, 500);
        fmRef.current = null;
      }
    };
  }, [fmActive, poly]);

  useEffect(() => {
    if (fmRef.current && fmRef.current._ctx) {
      fmRef.current.setVolume(fmVolume / 100, fmRef.current._ctx.currentTime);
    }
  }, [fmVolume]);

  // ─── DUAL-POLYTOPE FILTER LIFECYCLE (#6) ───────────────

  // Build dual polytope scale
  const dualFamily = useMemo(() => {
    const dualId = DUAL_MAP[family.id] || family.id;
    return POLYTOPE_FAMILIES.find(f => f.id === dualId) || family;
  }, [family]);

  const dualPoly = useMemo(
    () => buildPolytope(dualFamily, familyDims[dualFamily.id] || dualFamily.defaultDim),
    [dualFamily, familyDims]
  );

  const dualScale = useMemo(
    () => extractScale(dualPoly, 0, 0, 0, 0, mergeTolerance),
    [dualPoly, mergeTolerance]
  );

  useEffect(() => {
    if (!dualActive) {
      if (dualRef.current) {
        dualRef.current.fadeOut(dualRef.current._ctx.currentTime);
        const s = dualRef.current;
        setTimeout(() => { s.destroy(); }, 500);
        dualRef.current = null;
      }
      return;
    }

    const fx = ensureFX();
    const ctx = audioRef.current;
    const dual = createDualFilterSynth(ctx, fx.input);
    dual._ctx = ctx;
    dual.fadeIn(ctx.currentTime);
    dualRef.current = dual;

    return () => {
      if (dualRef.current === dual) {
        dual.fadeOut(ctx.currentTime);
        setTimeout(() => { dual.destroy(); }, 500);
        dualRef.current = null;
      }
    };
  }, [dualActive, poly, dualPoly]);

  useEffect(() => {
    if (dualRef.current && dualRef.current._ctx) {
      dualRef.current.setVolume(dualVolume / 100, dualRef.current._ctx.currentTime);
    }
  }, [dualVolume]);

  // ─── CANVAS RENDERER ─────────────────────────────────────

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width = 680;
    const H = canvas.height = 520;

    let stars = Array.from({ length: 80 }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      r: Math.random() * 1.2, a: Math.random() * 0.4 + 0.1
    }));

    let time = 0;
    function render() {
      time += 0.003;

      // Auto-rotate
      if (autoRotate) {
        setRotation(prev => ({
          rx: prev.rx + 0.004,
          ry: prev.ry + 0.006,
          rz: prev.rz + 0.002,
          rw: prev.rw + (poly.dim >= 4 ? 0.003 : 0)
        }));
      }

      const rot = rotRef.current;

      // Background
      const grad = ctx.createRadialGradient(W/2, H/2, 0, W/2, H/2, Math.max(W, H) * 0.7);
      grad.addColorStop(0, "#0a0a18");
      grad.addColorStop(1, "#030308");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      // Stars
      for (const s of stars) {
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, TAU);
        ctx.fillStyle = `rgba(180,190,220,${s.a * (0.5 + 0.5 * Math.sin(time * 2 + s.x))})`;
        ctx.fill();
      }

      // Pitch guide lines (horizontal)
      ctx.strokeStyle = "rgba(60,60,100,0.15)";
      ctx.lineWidth = 0.5;
      for (let c = 0; c <= 1200; c += 200) {
        const screenY = H * 0.1 + (1 - c / 1200) * H * 0.8;
        ctx.beginPath();
        ctx.moveTo(30, screenY);
        ctx.lineTo(W - 30, screenY);
        ctx.stroke();
        ctx.fillStyle = "rgba(80,80,130,0.3)";
        ctx.font = "9px monospace";
        ctx.fillText(`${c}¢`, 4, screenY + 3);
      }

      // Transform vertices
      const vs = poly.visualScale || 1;
      const verts3D = poly.vertices.map(v => {
        const r = rotateVertex(v, rot.rx, rot.ry, rot.rz, rot.rw);
        const p = poly.dim >= 4 ? projectHighDimTo3D(r) : r;
        return vs !== 1 ? p.map(c => c * vs) : p;
      });

      const zm = zoomRef.current;
      const verts2D = verts3D.map(v => {
        const [x, y, f] = project3Dto2D(v, 4.5, W / 2, H / 2);
        return [W / 2 + (x - W / 2) * zm, H / 2 + (y - H / 2) * zm, f];
      });

      // Update synth engines (pitch from fixed scale, spatial from rotated 3D)
      if (synthRef.current && synthRef.current._ctx) {
        synthRef.current.update(verts3D, 261.63, synthRef.current._ctx.currentTime, scaleRef.current);
      }
      if (fmRef.current && fmRef.current._ctx) {
        fmRef.current.update(poly.edges, verts3D, 261.63, fmRef.current._ctx.currentTime, scaleRef.current);
      }
      if (dualRef.current && dualRef.current._ctx) {
        dualRef.current.update(
          scaleRef.current, dualScale, 261.63,
          dualCrossfade / 100, dualRef.current._ctx.currentTime
        );
      }
      // Edges
      if (poly.edges.length <= 400) {
        for (const [i, j] of poly.edges) {
          const [x1, y1, f1] = verts2D[i];
          const [x2, y2, f2] = verts2D[j];
          const avgF = (f1 + f2) / 2;
          const alpha = Math.max(0.04, Math.min(0.5, avgF * 0.25));
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.strokeStyle = poly.color + Math.round(alpha * 255).toString(16).padStart(2, "0");
          ctx.lineWidth = Math.max(0.3, avgF * 0.6);
          ctx.stroke();
        }
      } else {
        // Batch edges into a single path for very large edge counts
        ctx.strokeStyle = poly.color + "50";
        ctx.lineWidth = 0.5;
        ctx.beginPath();
        for (const [i, j] of poly.edges) {
          ctx.moveTo(verts2D[i][0], verts2D[i][1]);
          ctx.lineTo(verts2D[j][0], verts2D[j][1]);
        }
        ctx.stroke();
      }

      // Vertices
      // Pre-compute pitch Y for all vertices (avoid O(n²) in the loop)
      const allPitchY = verts3D.map(v => v[1]);
      const minPitchY = Math.min(...allPitchY), maxPitchY = Math.max(...allPitchY);
      const pitchRange = maxPitchY - minPitchY;

      // Sort by depth for painter's algorithm
      const sorted = verts2D.map((v, i) => ({ x: v[0], y: v[1], f: v[2], idx: i }))
                            .sort((a, b) => a.f - b.f);

      for (const { x, y, f, idx } of sorted) {
        const pitchNorm = pitchRange > 0 ? (allPitchY[idx] - minPitchY) / pitchRange : 0.5;

        // Color by pitch position: low=warm, high=cool
        const r = Math.round(255 * (1 - pitchNorm) * 0.8 + 80);
        const g = Math.round(120 + pitchNorm * 100);
        const b = Math.round(80 + pitchNorm * 175);
        const col = `rgb(${r},${g},${b})`;

        const size = Math.max(2, f * 2.5);

        // Glow (skip for large polytopes to maintain framerate)
        if (poly.vertices.length <= 60) {
          const glow = ctx.createRadialGradient(x, y, 0, x, y, size * 4);
          glow.addColorStop(0, col.replace("rgb", "rgba").replace(")", ",0.25)"));
          glow.addColorStop(1, "transparent");
          ctx.fillStyle = glow;
          ctx.fillRect(x - size * 4, y - size * 4, size * 8, size * 8);
        }

        // Core
        ctx.beginPath();
        ctx.arc(x, y, size, 0, TAU);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = `rgba(255,255,255,${Math.min(0.6, f * 0.2)})`;
        ctx.lineWidth = 0.5;
        ctx.stroke();
      }

      // Vertex ratio labels (prime-axis lattice, relative to root)
      if (showRatiosRef.current && scale._vertexLabels) {
        ctx.font = "9px monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        for (const { x, y, f, idx } of sorted) {
          const label = scale._vertexLabels[idx] || "";
          const isRoot = idx === scale._rootIndex;
          const alpha = Math.max(0.4, Math.min(0.9, f * 0.3));
          ctx.fillStyle = isRoot
            ? `rgba(255,220,100,${alpha})`
            : `rgba(220,220,240,${alpha})`;
          ctx.fillText(label, x + 6, y - 6);
        }
      }

      // Scale tone indicators on left margin
      for (const tone of scale) {
        const screenY = H * 0.1 + (1 - tone.cents / 1200) * H * 0.8;
        ctx.beginPath();
        ctx.moveTo(28, screenY);
        ctx.lineTo(38, screenY);
        ctx.strokeStyle = poly.color;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      animRef.current = requestAnimationFrame(render);
    }

    render();
    return () => cancelAnimationFrame(animRef.current);
  }, [poly, autoRotate, scale]);

  // Mouse drag
  const handleMouseDown = (e) => {
    dragRef.current = { x: e.clientX, y: e.clientY, rot: { ...rotation } };
    setAutoRotate(false);
  };
  const handleMouseMove = (e) => {
    if (!dragRef.current) return;
    const dx = (e.clientX - dragRef.current.x) * 0.008;
    const dy = (e.clientY - dragRef.current.y) * 0.008;
    setRotation({
      ...dragRef.current.rot,
      ry: dragRef.current.rot.ry + dx,
      rx: dragRef.current.rot.rx + dy
    });
  };
  const handleMouseUp = () => { dragRef.current = null; };
  const handleWheelRef = useRef(null);
  handleWheelRef.current = (e) => {
    e.preventDefault();
    setZoomLevel(z => Math.min(5, Math.max(0.3, z - e.deltaY * 0.001)));
  };
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const handler = (e) => handleWheelRef.current(e);
    canvas.addEventListener("wheel", handler, { passive: false });
    return () => canvas.removeEventListener("wheel", handler);
  }, []);

  // Touch support
  const handleTouchStart = (e) => {
    const t = e.touches[0];
    dragRef.current = { x: t.clientX, y: t.clientY, rot: { ...rotation } };
    setAutoRotate(false);
  };
  const handleTouchMove = (e) => {
    if (!dragRef.current) return;
    const t = e.touches[0];
    const dx = (t.clientX - dragRef.current.x) * 0.008;
    const dy = (t.clientY - dragRef.current.y) * 0.008;
    setRotation({
      ...dragRef.current.rot,
      ry: dragRef.current.rot.ry + dx,
      rx: dragRef.current.rot.rx + dy
    });
  };

  const playScale = useCallback(() => {
    if (playing) return;
    setPlaying(true);
    const fx = ensureFX();
    const ctx = audioRef.current;
    const dest = fx.input;
    const tones = [0, ...scale.map(t => t.cents), 1200];
    tones.forEach((c, i) => {
      const freq = baseFreq * Math.pow(2, c / 1200);
      playNote(ctx, freq, 0.5, ctx.currentTime + i * 0.28, 1, dest, melodyTimbre, melodyAdsr);
    });
    setTimeout(() => setPlaying(false), tones.length * 280 + 500);
  }, [scale, playing, melodyTimbre, melodyAdsr]);

  const playChord = useCallback(() => {
    const fx = ensureFX();
    const ctx = audioRef.current;
    const dest = fx.input;
    const t = ctx.currentTime;
    playNote(ctx, baseFreq, 2, t, 1, dest, melodyTimbre, melodyAdsr);
    scale.forEach(tone => {
      playNote(ctx, baseFreq * Math.pow(2, tone.cents / 1200), 2, t, 1, dest, melodyTimbre, melodyAdsr);
    });
    playNote(ctx, baseFreq * 2, 2, t, 1, dest, melodyTimbre, melodyAdsr);
  }, [scale, melodyTimbre, melodyAdsr]);

  const playTone = useCallback((cents) => {
    const fx = ensureFX();
    const ctx = audioRef.current;
    playNote(ctx, baseFreq * Math.pow(2, cents / 1200), 0.6, ctx.currentTime, 1, fx.input, melodyTimbre, melodyAdsr);
  }, [melodyTimbre, melodyAdsr]);

  // ─── TRIANGLE MIXER MATH ─────────────────────────────────

  const TRI_A = { x: 110, y: 12 };    // top = Polytope Synth
  const TRI_B = { x: 14,  y: 178 };   // bottom-left = Orbital FM
  const TRI_C = { x: 206, y: 178 };   // bottom-right = Dual Filter
  const TRI_DENOM = (TRI_B.y - TRI_C.y) * (TRI_A.x - TRI_C.x) + (TRI_C.x - TRI_B.x) * (TRI_A.y - TRI_C.y);

  const clampToTriangle = useCallback((px, py) => {
    let wA = ((TRI_B.y - TRI_C.y) * (px - TRI_C.x) + (TRI_C.x - TRI_B.x) * (py - TRI_C.y)) / TRI_DENOM;
    let wB = ((TRI_C.y - TRI_A.y) * (px - TRI_C.x) + (TRI_A.x - TRI_C.x) * (py - TRI_C.y)) / TRI_DENOM;
    let wC = 1 - wA - wB;
    wA = Math.max(0, wA); wB = Math.max(0, wB); wC = Math.max(0, wC);
    const sum = wA + wB + wC;
    return { wA: wA / sum, wB: wB / sum, wC: wC / sum };
  }, []);

  const weightsToXY = useCallback(({ wA, wB, wC }) => ({
    x: wA * TRI_A.x + wB * TRI_B.x + wC * TRI_C.x,
    y: wA * TRI_A.y + wB * TRI_B.y + wC * TRI_C.y,
  }), []);

  const handleMixerPointer = useCallback((e, svgEl) => {
    const rect = svgEl.getBoundingClientRect();
    const scaleX = 220 / rect.width;
    const scaleY = 200 / rect.height;
    const px = (e.clientX - rect.left) * scaleX;
    const py = (e.clientY - rect.top) * scaleY;
    const weights = clampToTriangle(px, py);
    setMixWeights(weights);
    if (!mixerActive) setMixerActive(true);
  }, [clampToTriangle, mixerActive]);

  // ─── PITCH CIRCLE ─────────────────────────────────────────

  const PitchCircle = () => {
    const size = 200, cx = size/2, cy = size/2, r = 72;
    return (
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ display: "block" }}>
        <defs>
          <filter id="glow"><feGaussianBlur stdDeviation="2" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
        </defs>
        <circle cx={cx} cy={cy} r={r+2} fill="none" stroke="rgba(60,60,100,0.2)" strokeWidth="0.5"/>
        {/* 12-EDO markers */}
        {Array.from({length:12},(_,i)=>{
          const a = (i/12)*TAU - Math.PI/2;
          return <line key={i} x1={cx+(r-3)*Math.cos(a)} y1={cy+(r-3)*Math.sin(a)}
                       x2={cx+(r+3)*Math.cos(a)} y2={cy+(r+3)*Math.sin(a)}
                       stroke="rgba(60,60,100,0.15)" strokeWidth="0.5"/>;
        })}
        {/* Unison marker */}
        <circle cx={cx} cy={cy-r} r={4} fill="rgba(120,120,160,0.4)" stroke="rgba(160,160,200,0.5)" strokeWidth="0.5"/>
        <text x={cx} y={cy-r-8} textAnchor="middle" fill="rgba(120,120,160,0.5)" fontSize="7" fontFamily="monospace">1/1</text>
        {/* Connecting lines between tones (limited to avoid O(n²) SVG for large scales) */}
        {classified.length <= 40 && classified.map((t1, i) => classified.slice(i+1).map((t2, j) => {
          const a1 = (t1.cents/1200)*TAU - Math.PI/2;
          const a2 = (t2.cents/1200)*TAU - Math.PI/2;
          const diff = Math.abs(t1.cents - t2.cents);
          if (diff > 280 && diff < 920) return null;
          return <line key={`${i}-${j}`}
            x1={cx+r*Math.cos(a1)} y1={cy+r*Math.sin(a1)}
            x2={cx+r*Math.cos(a2)} y2={cy+r*Math.sin(a2)}
            stroke={t1.color} strokeWidth="0.4" opacity="0.2"/>;
        }))}
        {/* Scale tones */}
        {classified.map((t, i) => {
          const a = (t.cents/1200)*TAU - Math.PI/2;
          const tx = cx + r * Math.cos(a);
          const ty = cy + r * Math.sin(a);
          const lx = cx + (r+14) * Math.cos(a);
          const ly = cy + (r+14) * Math.sin(a);
          const isPlaying = seqActive && Object.values(voiceSteps).some(s => s === i + 1);
          return (
            <g key={i} onClick={() => playTone(t.cents)} style={{cursor:"pointer"}}>
              {isPlaying && <circle cx={tx} cy={ty} r={10} fill="none" stroke={t.color} strokeWidth="1.5" opacity={0.6}>
                <animate attributeName="r" from="6" to="14" dur="0.3s" fill="freeze"/>
                <animate attributeName="opacity" from="0.8" to="0" dur="0.3s" fill="freeze"/>
              </circle>}
              <circle cx={tx} cy={ty} r={isPlaying ? 7 : 5} fill={t.color} opacity={isPlaying ? 1 : 0.8} filter="url(#glow)"/>
              <text x={lx} y={ly+3} textAnchor="middle" fill={t.color} fontSize="7" fontFamily="monospace" opacity="0.8">
                {Math.round(t.cents)}
              </text>
            </g>
          );
        })}
      </svg>
    );
  };

  // ─── STYLES ───────────────────────────────────────────────

  const bg = "#060610";
  const panelBg = "#0c0c1a";
  const border = "#1a1a30";

  // Helper for compact slider rows in FX
  const FxSlider = ({ label, min, max, value, onChange, color, suffix }) => (
    <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: 3 }}>
      <span style={{ fontSize: 9, color: "#505070", width: 30 }}>{label}</span>
      <input type="range" min={min} max={max} value={value} onChange={onChange}
        style={{ flex: 1, accentColor: color, height: 14 }} />
      <span style={{ fontSize: 9, color: "#606080", width: 40, textAlign: "right" }}>{suffix}</span>
    </div>
  );

  const anyFxOn = distortionOn || delayOn || reverbOn;

  return (
    <div style={{ background: bg, color: "#b0b0d0", height: "100vh", fontFamily: "'JetBrains Mono', 'Fira Code', monospace", padding: "10px 16px", display: "flex", flexDirection: "column", overflow: "hidden", boxSizing: "border-box" }}>

      {/* Header row */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", borderBottom: `1px solid ${border}`, paddingBottom: 6, marginBottom: 8, flexShrink: 0 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 15, fontWeight: 400, letterSpacing: 3, color: "#d0d0f0", textTransform: "uppercase" }}>
            POLYTOPE
          </h1>
          <div style={{ fontSize: 8, color: "#505070", marginTop: 1, letterSpacing: 1 }}>
            The sound of symmetry
          </div>
        </div>
        <button onClick={() => setShowTheory(!showTheory)} style={{
          background: "transparent", border: `1px solid ${border}`, color: "#707090",
          padding: "3px 10px", borderRadius: 3, cursor: "pointer", fontSize: 9, letterSpacing: 1
        }}>{showTheory ? "CLOSE" : "THEORY"}</button>
      </div>

      {/* Theory panel */}
      {showTheory && (
        <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 10, marginBottom: 8, fontSize: 10, lineHeight: 1.6, flexShrink: 0 }}>
          <div style={{ margin: 0, color: "#9090b0" }}>
            <p style={{ margin: "0 0 6px" }}>
              A <strong style={{color:"#d0d0f0"}}>polytope</strong> is a geometric object with flat sides in any dimension. Each polytope's vertices are mapped to pitches using one of three tuning modes, matched to the polytope's geometry.
            </p>
            <p style={{ margin: "0 0 4px" }}>
              <strong style={{color:"#f0c050"}}>CPS</strong> <span style={{color:"#606080"}}>(Simplex family)</span> — Each vertex = one harmonic factor from [1, 3, 5, 7, 11, ...]. A 1-out-of-n Combination Product Set. The tetrahedron gives a pure harmonic tetrad: 1/1, 5/4, 3/2, 7/4.
            </p>
            <p style={{ margin: "0 0 4px" }}>
              <strong style={{color:"#8080f0"}}>Lattice</strong> <span style={{color:"#606080"}}>(Cube, Octahedron, Cuboctahedron)</span> — Each spatial dimension = one prime harmonic (3, 5, 7, ...). Vertex coordinates become prime exponents, normalized so one edge step = one prime. Produces JI ratios: 4/3, 5/4, 8/7, etc.
            </p>
            <p style={{ margin: 0 }}>
              <strong style={{color:"#40c8b0"}}>Golden</strong> <span style={{color:"#606080"}}>(Icosahedron, Dodecahedron, 600-Cell)</span> — Pitch = {"\u03C6"}^(weighted sum), where each dimension contributes {"\u03C6"}^d. Maps golden-ratio geometry into a {"\u03C6"}-based pitch space. Produces maximally irrational intervals — the anti-JI aesthetic.
            </p>
          </div>
        </div>
      )}

      {/* ═══ HORIZONTAL POLYTOPE BAR ═══ */}
      <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: "6px 10px", marginBottom: 8, flexShrink: 0 }}>
        <div style={{ display: "flex", alignItems: "flex-start", gap: 6, flexWrap: "nowrap" }}>
          {/* Shape buttons with dimension stepper below */}
          {POLYTOPE_FAMILIES.map((f, idx) => {
            const dim = familyDims[f.id] || f.defaultDim;
            const sel = idx === familyIdx;
            const fullName = f.names[dim] || `${dim}D ${f.fallback}`;
            const hasDims = f.minDim < f.maxDim;
            const canDec = hasDims && dim > f.minDim;
            const canInc = hasDims && dim < f.maxDim;
            // Compute widest name across all dims so button width stays stable
            let maxLen = fullName.length;
            for (let d = f.minDim; d <= f.maxDim; d++) {
              const n = f.names[d] || `${d}D ${f.fallback}`;
              if (n.length > maxLen) maxLen = n.length;
            }
            const nameWidth = Math.ceil(maxLen * 7.5) + 16;
            return (
              <div key={f.id} style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 0, flexShrink: 0, alignSelf: "flex-start" }}>
                <button onClick={() => { setFamilyIdx(idx); setAutoRotate(true); }} style={{
                  background: sel ? `${f.color}18` : "transparent",
                  border: `1px solid ${sel ? f.color + "60" : border}`,
                  color: sel ? f.color : "#606080",
                  padding: "4px 8px",
                  borderRadius: hasDims ? "3px 3px 0 0" : 3,
                  cursor: "pointer",
                  fontSize: 11, letterSpacing: 0.3, transition: "all 0.2s",
                  whiteSpace: "nowrap", fontWeight: 600,
                  width: `${nameWidth}px`, textAlign: "center", boxSizing: "border-box"
                }}>
                  {fullName}
                </button>
                {hasDims && (
                  <div style={{
                    display: "flex", alignItems: "center", justifyContent: "space-between", gap: 0,
                    width: `${nameWidth}px`, boxSizing: "border-box",
                    background: sel ? `${f.color}08` : "transparent",
                    border: `1px solid ${sel ? f.color + "40" : border}`,
                    borderTop: "none", borderRadius: "0 0 3px 3px",
                    padding: "0", transition: "all 0.2s"
                  }}>
                    <button onClick={(e) => { e.stopPropagation(); setFamilyDims(d => ({ ...d, [f.id]: Math.max(f.minDim, dim - 1) })); setFamilyIdx(idx); setAutoRotate(true); }}
                      disabled={!canDec}
                      style={{
                        background: "none", border: "none", padding: "2px 8px",
                        color: canDec ? (sel ? f.color : "#606080") : "#303050",
                        cursor: canDec ? "pointer" : "default",
                        fontSize: 12, fontWeight: 700, lineHeight: 1, transition: "color 0.2s"
                      }}>−</button>
                    <span style={{
                      fontSize: 9, fontWeight: 600, letterSpacing: 0.3,
                      color: sel ? f.color : "#505070",
                      textAlign: "center", transition: "color 0.2s"
                    }}>{dim}D</span>
                    <button onClick={(e) => { e.stopPropagation(); setFamilyDims(d => ({ ...d, [f.id]: Math.min(f.maxDim, dim + 1) })); setFamilyIdx(idx); setAutoRotate(true); }}
                      disabled={!canInc}
                      style={{
                        background: "none", border: "none", padding: "2px 8px",
                        color: canInc ? (sel ? f.color : "#606080") : "#303050",
                        cursor: canInc ? "pointer" : "default",
                        fontSize: 12, fontWeight: 700, lineHeight: 1, transition: "color 0.2s"
                      }}>+</button>
                  </div>
                )}
              </div>
            );
          })}

          <div style={{ width: 1, height: 22, background: border, flexShrink: 0, alignSelf: "center" }} />

          {/* Merge tolerance */}
          <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0, alignSelf: "center" }}>
            <span style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 0.5 }}>Note merge</span>
            <input type="range" min={5} max={80} value={mergeTolerance}
              onChange={e => setMergeTolerance(+e.target.value)}
              style={{ width: 70, accentColor: poly.color }} />
            <span style={{ fontSize: 9, color: poly.color, fontVariantNumeric: "tabular-nums", width: 24 }}>{mergeTolerance}¢</span>
          </div>
        </div>
      </div>

      {/* ═══ MAIN 3-COLUMN AREA: Sound | Canvas | Scale ═══ */}
      <div style={{ display: "grid", gridTemplateColumns: "260px 1fr 230px", gap: 10, flex: 1, minHeight: 0 }}>

        {/* ═══ LEFT: Unified Sound Column ═══ */}
        <div style={{ display: "flex", flexDirection: "column", gap: 5, minHeight: 0, overflowY: "auto", overflowX: "hidden" }}>

          {/* ══════════ CHORALE SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${choraleActive ? poly.color + "40" : border}`, borderRadius: 4, padding: 8, transition: "border-color 0.3s", flexShrink: 0 }}>
            <div style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 5 }}>Chorale</div>

            {/* Transport */}
            <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6 }}>
              <button onClick={() => soundMasterOn && setChoraleActive(!choraleActive)} style={{
                background: choraleActive ? `${poly.color}25` : "transparent",
                border: `1px solid ${choraleActive ? poly.color + "60" : border}`,
                color: choraleActive ? poly.color : "#505070",
                width: 26, height: 26, borderRadius: 4, cursor: "pointer",
                display: "flex", alignItems: "center", justifyContent: "center",
                transition: "all 0.2s", padding: 0, flexShrink: 0, opacity: soundMasterOn ? 1 : 0.3
              }}>
                {choraleActive ? (
                  <svg width="10" height="10" viewBox="0 0 12 12"><rect x="1.5" y="1.5" width="9" height="9" rx="0.5" fill="currentColor"/></svg>
                ) : (
                  <svg width="10" height="10" viewBox="0 0 12 12"><polygon points="2.5,1 11,6 2.5,11" fill="currentColor"/></svg>
                )}
              </button>
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9 }}>
                  <span style={{ color: "#505070" }}>BPM</span>
                  <span style={{ color: poly.color }}>{choraleBpm}</span>
                </div>
                <input type="range" min={20} max={400} value={choraleBpm}
                  onChange={e => setChoraleBpm(+e.target.value)}
                  style={{ width: "100%", accentColor: poly.color }} />
              </div>
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9 }}>
                  <span style={{ color: "#505070" }}>Vol</span>
                  <span style={{ color: poly.color }}>{choraleVolume}%</span>
                </div>
                <input type="range" min={0} max={100} value={choraleVolume}
                  onChange={e => setChoraleVolume(+e.target.value)}
                  style={{ width: "100%", accentColor: poly.color }} />
              </div>
            </div>
            <div style={{ fontSize: 8, color: "#404060", marginTop: 4, lineHeight: 1.4 }}>
              4-voice SATB · {classified.length}-tone scale
            </div>
          </div>

          {/* ══════════ TIMBRE SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 8, flexShrink: 0 }}>
            <div style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1, marginBottom: 3 }}>Timbre</div>
            <div style={{ display: "flex", gap: 2 }}>
              {TIMBRES.map((t, i) => (
                <button key={t.id} onClick={() => setMelodyTimbre(i)} style={{
                  flex: 1, background: melodyTimbre === i ? `${poly.color}18` : "transparent",
                  border: `1px solid ${melodyTimbre === i ? poly.color + "50" : border}`,
                  color: melodyTimbre === i ? poly.color : "#505070",
                  padding: "3px 0", borderRadius: 2, cursor: "pointer", fontSize: 9, transition: "all 0.15s"
                }}>{t.label}</button>
              ))}
            </div>
          </div>

          {/* ══════════ MELODY SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${seqActive ? poly.color + "40" : border}`, borderRadius: 4, padding: 8, transition: "border-color 0.3s", flexShrink: 0 }}>
            <div style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 5 }}>Melody</div>

            {/* Transport */}
            <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6 }}>
              <button onClick={() => soundMasterOn && setSeqActive(!seqActive)} style={{
                background: seqActive ? `${poly.color}25` : "transparent",
                border: `1px solid ${seqActive ? poly.color + "60" : border}`,
                color: seqActive ? poly.color : "#505070",
                width: 26, height: 26, borderRadius: 4, cursor: "pointer",
                display: "flex", alignItems: "center", justifyContent: "center",
                transition: "all 0.2s", padding: 0, flexShrink: 0, opacity: soundMasterOn ? 1 : 0.3
              }}>
                {seqActive ? (
                  <svg width="10" height="10" viewBox="0 0 12 12"><rect x="1.5" y="1.5" width="9" height="9" rx="0.5" fill="currentColor"/></svg>
                ) : (
                  <svg width="10" height="10" viewBox="0 0 12 12"><polygon points="2.5,1 11,6 2.5,11" fill="currentColor"/></svg>
                )}
              </button>
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9 }}>
                  <span style={{ color: "#505070" }}>BPM</span>
                  <span style={{ color: poly.color }}>{seqBpm}</span>
                </div>
                <input type="range" min={40} max={1000} value={seqBpm}
                  onChange={e => setSeqBpm(+e.target.value)}
                  style={{ width: "100%", accentColor: poly.color }} />
              </div>
            </div>

            {/* Voices */}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1 }}>Voices ({voices.length})</span>
              {voices.length < 8 && (
                <button onClick={() => { setVoices([...voices, makeDefaultVoice(voices.length)]); setSelectedVoice(voices.length); }} style={{
                  background: "transparent", border: `1px solid ${border}`, color: "#505070",
                  padding: "1px 5px", borderRadius: 3, cursor: "pointer", fontSize: 9
                }}>+</button>
              )}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 2, marginBottom: 6 }}>
              {voices.map((v, vi) => {
                const vColor = VOICE_COLORS[vi % VOICE_COLORS.length];
                const isSel = vi === selectedVoice;
                const stepIdx = voiceSteps[vi] ?? -1;
                return (
                  <div key={vi} onClick={() => setSelectedVoice(vi)} style={{
                    display: "flex", alignItems: "center", gap: 3, padding: "2px 4px",
                    background: isSel ? `${vColor}15` : "transparent",
                    border: `1px solid ${isSel ? vColor + "50" : border}`,
                    borderRadius: 3, cursor: "pointer", transition: "all 0.15s"
                  }}>
                    <div onClick={e => { e.stopPropagation(); setVoices(voices.map((vv, i) => i === vi ? { ...vv, active: !vv.active } : vv)); }} style={{
                      width: 8, height: 8, borderRadius: "50%",
                      background: v.active ? vColor : "transparent",
                      border: `1.5px solid ${v.active ? vColor : "#404060"}`,
                      cursor: "pointer", flexShrink: 0
                    }} />
                    <span style={{ fontSize: 9, color: vColor, fontWeight: 600, width: 10 }}>{vi + 1}</span>
                    <span style={{ fontSize: 8, color: "#808090", flex: 1 }}>{SEQ_MODES[v.modeIdx].label.split(" ")[0]} {v.divisor >= 1 ? `×${v.divisor}` : `÷${Math.round(1/v.divisor)}`}</span>
                    <input type="range" min={0} max={100} value={Math.round(v.volume * 100)}
                      onClick={e => e.stopPropagation()}
                      onChange={e => { e.stopPropagation(); setVoices(voices.map((vv, i) => i === vi ? { ...vv, volume: +e.target.value / 100 } : vv)); }}
                      style={{ width: 36, accentColor: vColor, flexShrink: 0 }} />
                    {voices.length > 1 && (
                      <div onClick={e => { e.stopPropagation(); const nv = voices.filter((_, i) => i !== vi); setVoices(nv); if (selectedVoice >= nv.length) setSelectedVoice(nv.length - 1); }} style={{
                        fontSize: 10, color: "#404060", cursor: "pointer", flexShrink: 0, padding: "0 1px"
                      }}>×</div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Selected voice detail */}
            {(() => {
              const v = voices[selectedVoice];
              if (!v) return null;
              const vColor = VOICE_COLORS[selectedVoice % VOICE_COLORS.length];
              const updateVoice = (patch) => setVoices(voices.map((vv, i) => i === selectedVoice ? { ...vv, ...patch } : vv));
              return (
                <>
                  <div style={{ borderTop: `1px solid ${border}`, margin: "0 -8px 6px" }} />
                  <div style={{ display: "flex", gap: 2, marginBottom: 4 }}>
                    {SEQ_MODES.map((m, i) => (
                      <button key={m.id} onClick={() => updateVoice({ modeIdx: i })} style={{
                        flex: 1, background: i === v.modeIdx ? `${vColor}18` : "transparent",
                        border: `1px solid ${i === v.modeIdx ? vColor + "50" : border}`,
                        color: i === v.modeIdx ? vColor : "#505070",
                        padding: "3px 0", borderRadius: 2, cursor: "pointer", fontSize: 9, transition: "all 0.15s"
                      }}>{m.label}</button>
                    ))}
                  </div>
                  <div style={{ display: "flex", gap: 2, marginBottom: 4 }}>
                    {[{l:"÷3",v:1/3},{l:"÷2",v:0.5},{l:"×1",v:1},{l:"×2",v:2},{l:"×3",v:3},{l:"×4",v:4}].map(d => (
                      <button key={d.l} onClick={() => updateVoice({ divisor: d.v })} style={{
                        flex: 1, background: v.divisor === d.v ? `${vColor}18` : "transparent",
                        border: `1px solid ${v.divisor === d.v ? vColor + "50" : border}`,
                        color: v.divisor === d.v ? vColor : "#505070",
                        padding: "3px 0", borderRadius: 2, cursor: "pointer", fontSize: 9, transition: "all 0.15s"
                      }}>{d.l}</button>
                    ))}
                  </div>
                  <div style={{ display: "flex", gap: 2, alignItems: "center" }}>
                    {[1, 2].map(n => (
                      <button key={n} onClick={() => updateVoice({ octaveRange: n })} style={{
                        background: v.octaveRange === n ? `${vColor}18` : "transparent",
                        border: `1px solid ${v.octaveRange === n ? vColor + "50" : border}`,
                        color: v.octaveRange === n ? vColor : "#505070",
                        padding: "2px 6px", borderRadius: 2, cursor: "pointer", fontSize: 9
                      }}>{n}oct</button>
                    ))}
                    <button onClick={() => updateVoice({ harmonic: !v.harmonic })} style={{
                      background: v.harmonic ? `${vColor}18` : "transparent",
                      border: `1px solid ${v.harmonic ? vColor + "50" : border}`,
                      color: v.harmonic ? vColor : "#505070",
                      padding: "2px 6px", borderRadius: 2, cursor: "pointer", fontSize: 9
                    }}>{v.harmonic ? "HARM" : "MEL"}</button>
                    {v.harmonic && HARMONIC_MODES.map((m, i) => (
                      <button key={m.id} onClick={() => updateVoice({ harmonicIdx: i })} style={{
                        flex: 1, background: i === v.harmonicIdx ? `${vColor}18` : "transparent",
                        border: `1px solid ${i === v.harmonicIdx ? vColor + "50" : border}`,
                        color: i === v.harmonicIdx ? vColor : "#404060",
                        padding: "2px 0", borderRadius: 2, cursor: "pointer", fontSize: 8, transition: "all 0.15s"
                      }}>{m.label}</button>
                    ))}
                  </div>
                </>
              );
            })()}

          </div>

          {/* ══════════ ADSR SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 8, flexShrink: 0 }}>
            <div style={{ display: "flex", alignItems: "flex-start", gap: 4, marginBottom: 2 }}>
              <span style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1, marginTop: 2 }}>ADSR</span>
              <div style={{ flex: 1, display: "flex", justifyContent: "space-around" }}>
                {[
                  { label: "A", value: melodyAttack, min: 1, max: 2000, set: setMelodyAttack, fmt: v => v >= 1000 ? (v/1000).toFixed(1)+"s" : v+"ms" },
                  { label: "D", value: melodyDecay, min: 1, max: 2000, set: setMelodyDecay, fmt: v => v >= 1000 ? (v/1000).toFixed(1)+"s" : v+"ms" },
                  { label: "S", value: melodySustain, min: 0, max: 100, set: setMelodySustain, fmt: v => v+"%" },
                  { label: "R", value: melodyRelease, min: 10, max: 3000, set: setMelodyRelease, fmt: v => v >= 1000 ? (v/1000).toFixed(1)+"s" : v+"ms" },
                ].map(p => (
                  <div key={p.label} style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 1 }}>
                    <span style={{ fontSize: 9, color: "#505070" }}>{p.label}</span>
                    <input type="range" min={p.min} max={p.max} value={p.value}
                      onChange={e => p.set(+e.target.value)}
                      style={{ writingMode: "vertical-lr", direction: "rtl", height: 50, width: 16, accentColor: poly.color }} />
                    <span style={{ fontSize: 8, color: "#404060" }}>{p.fmt(p.value)}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ══════════ FX SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${anyFxOn && fxMasterOn ? "#50b8e040" : border}`, borderRadius: 4, padding: 8, transition: "border-color 0.3s", flexShrink: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: 5 }}>
              <div style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, flex: 1 }}>FX</div>
              <button onClick={() => setFxMasterOn(!fxMasterOn)} style={{
                background: fxMasterOn ? "#50b8e018" : "transparent",
                border: `1px solid ${fxMasterOn ? "#50b8e050" : border}`,
                color: fxMasterOn ? "#50b8e0" : "#505070",
                padding: "1px 6px", borderRadius: 2, cursor: "pointer", fontSize: 9, transition: "all 0.2s"
              }}>{fxMasterOn ? "ON" : "OFF"}</button>
            </div>

            {/* Distortion */}
            <div style={{ marginBottom: 5, opacity: fxMasterOn ? 1 : 0.3 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: distortionOn ? 3 : 0 }}>
                <span style={{ fontSize: 9, color: distortionOn ? "#e08050" : "#404060", flex: 1 }}>Distortion</span>
                <button onClick={() => setDistortionOn(!distortionOn)} style={{
                  background: distortionOn ? "#e0805018" : "transparent",
                  border: `1px solid ${distortionOn ? "#e08050" + "50" : border}`,
                  color: distortionOn ? "#e08050" : "#505070",
                  padding: "1px 6px", borderRadius: 2, cursor: "pointer", fontSize: 8, transition: "all 0.2s"
                }}>{distortionOn ? "ON" : "OFF"}</button>
              </div>
              {distortionOn && <FxSlider label="Amt" min={0} max={100} value={distortionAmt}
                onChange={e => setDistortionAmt(+e.target.value)} color="#e08050" suffix={`${distortionAmt}%`} />}
            </div>

            {/* Delay */}
            <div style={{ marginBottom: 5, opacity: fxMasterOn ? 1 : 0.3 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: delayOn ? 3 : 0 }}>
                <span style={{ fontSize: 9, color: delayOn ? "#50b8e0" : "#404060", flex: 1 }}>Delay</span>
                <button onClick={() => setDelayOn(!delayOn)} style={{
                  background: delayOn ? "#50b8e018" : "transparent",
                  border: `1px solid ${delayOn ? "#50b8e0" + "50" : border}`,
                  color: delayOn ? "#50b8e0" : "#505070",
                  padding: "1px 6px", borderRadius: 2, cursor: "pointer", fontSize: 8, transition: "all 0.2s"
                }}>{delayOn ? "ON" : "OFF"}</button>
              </div>
              {delayOn && <>
                <FxSlider label="Time" min={10} max={1000} value={delayTime} onChange={e => setDelayTime(+e.target.value)} color="#50b8e0" suffix={`${delayTime}ms`} />
                <FxSlider label="Fdbk" min={0} max={95} value={delayFb} onChange={e => setDelayFb(+e.target.value)} color="#50b8e0" suffix={`${delayFb}%`} />
                <FxSlider label="Tone" min={0} max={100} value={delayToneVal} onChange={e => setDelayToneVal(+e.target.value)} color="#50b8e0" suffix={delayToneVal < 50 ? "Dark" : delayToneVal > 70 ? "Bright" : "Mid"} />
                <FxSlider label="Mix" min={0} max={100} value={delayMix} onChange={e => setDelayMix(+e.target.value)} color="#50b8e0" suffix={`${delayMix}%`} />
              </>}
            </div>

            {/* Reverb */}
            <div style={{ opacity: fxMasterOn ? 1 : 0.3 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: reverbOn ? 3 : 0 }}>
                <span style={{ fontSize: 9, color: reverbOn ? "#b0d050" : "#404060", flex: 1 }}>Reverb</span>
                <button onClick={() => setReverbOn(!reverbOn)} style={{
                  background: reverbOn ? "#b0d05018" : "transparent",
                  border: `1px solid ${reverbOn ? "#b0d050" + "50" : border}`,
                  color: reverbOn ? "#b0d050" : "#505070",
                  padding: "1px 6px", borderRadius: 2, cursor: "pointer", fontSize: 8, transition: "all 0.2s"
                }}>{reverbOn ? "ON" : "OFF"}</button>
              </div>
              {reverbOn && <>
                <FxSlider label="Size" min={5} max={100} value={reverbSize} onChange={e => setReverbSize(+e.target.value)} color="#b0d050" suffix={reverbSize < 30 ? "Room" : reverbSize < 60 ? "Hall" : "Cave"} />
                <FxSlider label="Damp" min={0} max={100} value={reverbDamp} onChange={e => setReverbDamp(+e.target.value)} color="#b0d050" suffix={reverbDamp < 40 ? "Bright" : reverbDamp > 70 ? "Dark" : "Warm"} />
                <FxSlider label="Mix" min={0} max={100} value={reverbMix} onChange={e => setReverbMix(+e.target.value)} color="#b0d050" suffix={`${reverbMix}%`} />
              </>}
            </div>

            {/* Signal flow */}
            <div style={{ fontSize: 8, color: "#303050", textAlign: "center", letterSpacing: 0.5, marginTop: 4 }}>
              {[
                { name: "DST", on: distortionOn, color: "#e08050" },
                { name: "DLY", on: delayOn, color: "#50b8e0" },
                { name: "RVB", on: reverbOn, color: "#b0d050" },
              ].map((fx, i) => (
                <span key={fx.name}>
                  <span style={{ color: fx.on && fxMasterOn ? fx.color : "#303050" }}>{fx.name}</span>
                  {i < 2 && <span style={{ color: "#202040", margin: "0 3px" }}>→</span>}
                </span>
              ))}
            </div>
          </div>

          {/* ══════════ DRONES SECTION ══════════ */}
          <div style={{ background: panelBg, border: `1px solid ${mixerActive ? poly.color + "40" : border}`, borderRadius: 4, padding: 8, transition: "border-color 0.3s", flexShrink: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 4, marginBottom: 5 }}>
              <div style={{ fontSize: 9, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, flex: 1 }}>Drones</div>
              <button onClick={() => { if (soundMasterOn) setMixerActive(!mixerActive); }} style={{
                background: mixerActive ? `${poly.color}20` : "transparent",
                border: `1px solid ${mixerActive ? poly.color + "50" : border}`,
                color: mixerActive ? poly.color : "#505070",
                padding: "1px 6px", borderRadius: 2, cursor: "pointer", fontSize: 9, transition: "all 0.2s",
                opacity: soundMasterOn ? 1 : 0.3
              }}>{mixerActive ? "ON" : "OFF"}</button>
              <input type="range" min={0} max={100} value={mixerVolume}
                onChange={e => setMixerVolume(+e.target.value)}
                style={{ width: 50, accentColor: poly.color }} />
            </div>

            {/* Triangle mixer */}
            {(() => {
              const handlePos = weightsToXY(mixWeights);
              const synthColor = poly.color;
              const fmColor = "#d08050";
              const dualColor = "#50b0e0";
              return (
                <svg
                  width="100%" viewBox="0 0 220 200" style={{ display: "block", maxHeight: 130, cursor: mixerActive ? "crosshair" : "default", userSelect: "none", touchAction: "none" }}
                  onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); mixDragRef.current = true; handleMixerPointer(e, e.currentTarget); }}
                  onPointerMove={e => { if (!mixDragRef.current) return; handleMixerPointer(e, e.currentTarget); }}
                  onPointerUp={() => { mixDragRef.current = false; }}
                  onPointerCancel={() => { mixDragRef.current = false; }}
                >
                  <defs>
                    <linearGradient id="triGrad" x1="110" y1="12" x2="110" y2="178" gradientUnits="userSpaceOnUse">
                      <stop offset="0%" stopColor={synthColor} stopOpacity="0.06"/>
                      <stop offset="100%" stopColor="#0c0c1a" stopOpacity="0.01"/>
                    </linearGradient>
                    <filter id="mixGlow"><feGaussianBlur stdDeviation="3" result="blur"/>
                      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                    </filter>
                  </defs>
                  <polygon points="110,12 14,178 206,178" fill="url(#triGrad)" stroke={mixerActive ? `${poly.color}30` : `${border}`} strokeWidth="0.8"/>
                  {[0.33, 0.66].map(t => {
                    const lx1 = TRI_A.x + (TRI_B.x - TRI_A.x) * t, ly1 = TRI_A.y + (TRI_B.y - TRI_A.y) * t;
                    const lx2 = TRI_A.x + (TRI_C.x - TRI_A.x) * t, ly2 = TRI_A.y + (TRI_C.y - TRI_A.y) * t;
                    return <line key={t} x1={lx1} y1={ly1} x2={lx2} y2={ly2} stroke={border} strokeWidth="0.4" opacity="0.4"/>;
                  })}
                  <text x={110} y={8} textAnchor="middle" fill={synthActive ? synthColor : "#404060"} fontSize="7" fontFamily="monospace">ADD</text>
                  <text x={10} y={192} textAnchor="start" fill={fmActive ? fmColor : "#404060"} fontSize="7" fontFamily="monospace">FM</text>
                  <text x={210} y={192} textAnchor="end" fill={dualActive ? dualColor : "#404060"} fontSize="7" fontFamily="monospace">DUAL</text>
                  <circle cx={TRI_A.x} cy={TRI_A.y} r={synthActive ? 4 : 2.5} fill={synthActive ? synthColor : "#303050"} opacity={synthActive ? 0.8 : 0.3}/>
                  <circle cx={TRI_B.x} cy={TRI_B.y} r={fmActive ? 4 : 2.5} fill={fmActive ? fmColor : "#303050"} opacity={fmActive ? 0.8 : 0.3}/>
                  <circle cx={TRI_C.x} cy={TRI_C.y} r={dualActive ? 4 : 2.5} fill={dualActive ? dualColor : "#303050"} opacity={dualActive ? 0.8 : 0.3}/>
                  {mixerActive && <>
                    <line x1={handlePos.x} y1={handlePos.y} x2={TRI_A.x} y2={TRI_A.y} stroke={synthColor} strokeWidth="0.4" opacity={mixWeights.wA * 0.5}/>
                    <line x1={handlePos.x} y1={handlePos.y} x2={TRI_B.x} y2={TRI_B.y} stroke={fmColor} strokeWidth="0.4" opacity={mixWeights.wB * 0.5}/>
                    <line x1={handlePos.x} y1={handlePos.y} x2={TRI_C.x} y2={TRI_C.y} stroke={dualColor} strokeWidth="0.4" opacity={mixWeights.wC * 0.5}/>
                    <circle cx={handlePos.x} cy={handlePos.y} r={10} fill={poly.color} opacity="0.08" filter="url(#mixGlow)"/>
                    <circle cx={handlePos.x} cy={handlePos.y} r={5} fill={bg} stroke={poly.color} strokeWidth="1.2"/>
                    <circle cx={handlePos.x} cy={handlePos.y} r={2} fill={poly.color}/>
                  </>}
                </svg>
              );
            })()}
          </div>
        </div>

        {/* ═══ CENTER: Canvas ═══ */}
        <div style={{ position: "relative", display: "flex", justifyContent: "center", alignItems: "center", minHeight: 0 }}>
          <canvas ref={canvasRef}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            onTouchStart={handleTouchStart}
            onTouchMove={handleTouchMove}
            onTouchEnd={() => { dragRef.current = null; }}
            style={{ height: "100%", aspectRatio: "680/520", borderRadius: 6, cursor: autoRotate ? "grab" : "grabbing", border: `1px solid ${border}`, display: "block", maxWidth: "100%" }}
          />
          <button onClick={() => setAutoRotate(!autoRotate)} title={autoRotate ? "Pause rotation" : "Resume rotation"} style={{
            position: "absolute", top: 8, left: 8,
            background: autoRotate ? `${poly.color}15` : "rgba(10,10,25,0.8)",
            border: `1px solid ${autoRotate ? poly.color + "40" : border}`,
            color: autoRotate ? poly.color : "#505070",
            width: 28, height: 28, borderRadius: 4, cursor: "pointer",
            display: "flex", alignItems: "center", justifyContent: "center",
            backdropFilter: "blur(4px)", padding: 0, transition: "all 0.2s"
          }}>
            {autoRotate ? (
              <svg width="12" height="12" viewBox="0 0 14 14"><rect x="2" y="1" width="3.5" height="12" rx="0.5" fill="currentColor"/><rect x="8.5" y="1" width="3.5" height="12" rx="0.5" fill="currentColor"/></svg>
            ) : (
              <svg width="12" height="12" viewBox="0 0 14 14"><polygon points="3,1 13,7 3,13" fill="currentColor"/></svg>
            )}
          </button>
          <button onClick={() => setShowRatios(!showRatios)} title={showRatios ? "Hide vertex ratios" : "Show vertex ratios"} style={{
            position: "absolute", top: 40, left: 8,
            background: showRatios ? `${poly.color}15` : "rgba(10,10,25,0.8)",
            border: `1px solid ${showRatios ? poly.color + "40" : border}`,
            color: showRatios ? poly.color : "#505070",
            height: 28, borderRadius: 4, cursor: "pointer",
            display: "flex", alignItems: "center", justifyContent: "center",
            backdropFilter: "blur(4px)", padding: "0 8px", transition: "all 0.2s",
            fontSize: 10, fontWeight: "bold", fontFamily: "monospace", whiteSpace: "nowrap"
          }}>
            Display Ratios
          </button>
          <div style={{ position: "absolute", top: 8, right: 8, background: "rgba(10,10,25,0.7)", padding: "4px 8px", borderRadius: 3, fontSize: 8, color: "#606080", maxWidth: 180, backdropFilter: "blur(4px)" }}>
            {poly.desc}
          </div>
          {/* Play scale/chord — inside canvas */}
          <div style={{ position: "absolute", bottom: 10, left: "50%", transform: "translateX(-50%)", display: "flex", gap: 6 }}>
            <button onClick={playScale} disabled={playing} style={{
              background: playing ? `${poly.color}20` : "rgba(10,10,25,0.7)",
              border: `1px solid ${playing ? poly.color + "50" : border}`,
              color: playing ? poly.color : "#808090",
              padding: "4px 14px", borderRadius: 4, cursor: playing ? "default" : "pointer",
              fontSize: 10, letterSpacing: 0.5, backdropFilter: "blur(4px)", transition: "all 0.2s"
            }}>Scale</button>
            <button onClick={playChord} style={{
              background: "rgba(10,10,25,0.7)",
              border: `1px solid ${border}`,
              color: "#808090",
              padding: "4px 14px", borderRadius: 4, cursor: "pointer",
              fontSize: 10, letterSpacing: 0.5, backdropFilter: "blur(4px)", transition: "all 0.2s"
            }}>Chord</button>
          </div>
        </div>

        {/* ═══ RIGHT COLUMN: Scale info ═══ */}
        <div style={{ display: "flex", flexDirection: "column", gap: 8, minHeight: 0 }}>

          {/* Pitch Circle */}
          <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 6, display: "flex", flexDirection: "column", alignItems: "center", flexShrink: 0 }}>
            <div style={{ fontSize: 7, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 2 }}>
              Pitch Circle · Click to play
            </div>
            <PitchCircle />
          </div>

          {/* Step sizes */}
          <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 8, flexShrink: 0 }}>
            <div style={{ fontSize: 8, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 4 }}>
              Step Sizes
            </div>
            {(() => {
              const allC = [0, ...scale.map(t => t.cents), 1200].sort((a, b) => a - b);
              const steps = [];
              for (let i = 0; i < allC.length - 1; i++) steps.push(allC[i + 1] - allC[i]);
              const maxS = Math.max(...steps, 1);
              return (
                <div style={{ display: "flex", gap: 2, alignItems: "flex-end", height: 48 }}>
                  {steps.map((s, i) => (
                    <div key={i} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center" }}>
                      <div style={{
                        width: "100%", maxWidth: 36,
                        height: `${(s / maxS) * 38}px`,
                        background: `linear-gradient(to top, ${poly.color}40, ${poly.color}15)`,
                        borderRadius: "2px 2px 0 0",
                        border: `1px solid ${poly.color}30`,
                        borderBottom: "none"
                      }}/>
                      <span style={{ fontSize: 7, color: "#505070", marginTop: 1 }}>
                        {Math.round(s)}
                      </span>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>

          {/* Scale tones */}
          <div style={{ background: panelBg, border: `1px solid ${border}`, borderRadius: 4, padding: 8, flex: 1, overflowY: "scroll", minHeight: 0 }}>
            <div style={{ fontSize: 8, color: "#505070", textTransform: "uppercase", letterSpacing: 1.5, marginBottom: 4 }}>
              {scale.length} tones · {poly.vertices.length} vertices
            </div>

            {classified.length === 0 ? (
              <div style={{ color: "#404060", fontSize: 10, textAlign: "center", padding: 16 }}>
                All vertices overlap.<br/>Try rotating.
              </div>
            ) : classified.map((t, i) => {
              const isSeqActive = seqActive && Object.values(voiceSteps).some(s => s === i + 1);
              return (
              <div key={i} onClick={() => playTone(t.cents)} style={{
                display: "flex", alignItems: "center", gap: 5, padding: "3px 4px",
                cursor: "pointer", borderRadius: 3, transition: "background 0.1s",
                background: isSeqActive ? `${t.color}20` : "transparent",
                boxShadow: isSeqActive ? `inset 2px 0 0 ${t.color}` : "none",
              }}
              onMouseEnter={e => { if (!isSeqActive) e.currentTarget.style.background = "#ffffff08"; }}
              onMouseLeave={e => { if (!isSeqActive) e.currentTarget.style.background = "transparent"; }}
              >
                <div style={{
                  width: 5, height: 5, borderRadius: "50%",
                  background: t.color, flexShrink: 0, boxShadow: `0 0 4px ${t.color}60`
                }}/>
                <span style={{ fontSize: 10, color: "#c0c0e0", width: 34 }}>
                  {Math.round(t.cents)}¢
                </span>
                <span style={{ fontSize: 8, color: t.color, opacity: 0.8 }}>
                  {t.label}
                </span>
                <span style={{ fontSize: 7, color: "#404060", marginLeft: "auto" }}>
                  {t.sym}
                </span>
              </div>
              );
            })}
          </div>

          {/* Scala export */}
          <details style={{ flexShrink: 0 }}>
            <summary style={{ fontSize: 8, color: "#404060", cursor: "pointer", letterSpacing: 1 }}>
              SCALA EXPORT
            </summary>
            <pre style={{
              background: panelBg, border: `1px solid ${border}`, borderRadius: 4,
              padding: 8, fontSize: 8, color: "#606080", margin: "4px 0 0", overflow: "auto", maxHeight: 100
            }}>
{`! ${poly.name} · ${scale.length} tones · merge=${mergeTolerance}c
${poly.name} Prime-Axis Lattice
 ${scale.length + 1}
!
${classified.map(t => ` ${t.cents.toFixed(3)}  ! ${t.label}`).join('\n')}
 2/1`}
            </pre>
          </details>
        </div>
      </div>

      {/* Footer */}
      <div style={{ paddingTop: 6, borderTop: `1px solid ${border}`, textAlign: "center", fontSize: 7, color: "#202030", letterSpacing: 2, flexShrink: 0, marginTop: 8 }}>
        POLYTOPE PROJECTION SCALES — A SCALE IS THE SHADOW OF A CRYSTAL
      </div>
    </div>
  );
}
