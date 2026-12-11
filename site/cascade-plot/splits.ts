// How a ray of length L splits into halves at its junction, with direction spacing s. Either the halves end in one
// row (lines between the windows of neighbouring rises fall in no ray when s > 1), or in a window s rows wide, so
// neighbouring windows tile the end column and every line is in exactly one ray.

export type Windows = 'wide' | 'one row';
export type Split = readonly [a: number, j: number, b: number, w: number];

export const risesOf = (L: number, s: number) => {
  const out: number[] = [];
  for (let d = -Math.floor(L / s) * s; d <= L; d += s) out.push(d);
  return out;
};

const cache = new Map<string, Split[]>();

/** a ray of length L2 and rise D, spacing sP, as its halves (spacing sC): first half rise a from the same row, second
 * half from row + j with rise b, weighted by the share of its lines going that way */
export function splits(L2: number, D: number, sP: number, sC: number, windows: Windows): Split[] {
  const key = `${L2} ${D} ${sP} ${sC} ${windows}`;
  let out = cache.get(key);
  if (out) return out;
  if (windows === 'one row') {
    // today's rule: equal halves when they exist, else 1/2 each order of the two nearest rises
    const half = risesOf(L2 / 2, sC);
    if (D % 2 === 0 && half.includes(D / 2)) out = [[D / 2, D / 2, D / 2, 1]];
    else {
      const lo = (D - sC) / 2, hi = (D + sC) / 2;
      out = [[Math.floor(lo), Math.floor(lo), Math.ceil(hi), 0.5], [Math.ceil(hi), Math.ceil(hi), Math.floor(lo), 0.5]];
    }
  } else {
    const counts = new Map<string, number>();
    const n0 = 48, n2 = 48 * sP;
    let total = 0;
    for (const shift of [0.25, 0.75])
      for (let i = 0; i < n0; i++) {
        const y0 = (i + shift) / n0;
        for (let k = 0; k < n2; k++) {
          const y2 = D + 0.5 - sP / 2 + ((k + shift) / n2) * sP;
          if (Math.abs(y2 - y0) > L2) continue; // steeper than 45 degrees: the next frustum's line
          const y1 = 0.5 * (y0 + y2), j = Math.floor(y1);
          const a = sC * Math.floor((y1 - 0.5) / sC + 0.5), b = sC * Math.floor((y2 - j - 0.5) / sC + 0.5);
          const id = `${a} ${j} ${b}`;
          counts.set(id, (counts.get(id) ?? 0) + 1);
          total++;
        }
      }
    out = [...counts].map(([id, c]) => {
      const [a, j, b] = id.split(' ').map(Number);
      return [a, j, b, c / total] as const;
    });
  }
  cache.set(key, out);
  return out;
}
