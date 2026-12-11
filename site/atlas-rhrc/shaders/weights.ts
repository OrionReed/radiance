import { CHORD, offsets } from './header';

export function coneWeights(N: number, samples = 1 << 20) {
  const weights = new Float64Array(2 * N + 1);
  for (let i = 0; i < samples; i++) {
    const slope = Math.tan(((i + 0.5) * Math.PI) / (2 * samples) - Math.PI / 4),
      position = N * (slope + 1),
      node = Math.floor(position);
    const weight = Math.PI / (2 * samples) / (CHORD[0] + (CHORD[1] - CHORD[0]) * Math.abs(slope));
    weights[node] += weight * (node + 1 - position);
    weights[node + 1] += weight * (position - node);
  }
  return Float32Array.from(weights, (value) => 2 * value);
}

export const seedCode = /* wgsl */ `
fn takeSeed(seedIndex: i32) -> DownState {
  if (((seedMask[seedIndex >> 5u] >> (u32(seedIndex) & 31u)) & 1u) == 0u) {
    return DownState(vec3f(0.0), vec3f(0.0), 0.0);
  }
  let base = 8 * seedIndex;
  let first = vec4f(f32(seeds[base]), f32(seeds[base + 1]), f32(seeds[base + 2]), f32(seeds[base + 3])) / SEED_SCALE;
  let second = vec4f(f32(seeds[base + 4]), f32(seeds[base + 5]), f32(seeds[base + 6]), 0.0) / SEED_SCALE;
  seeds[base] = 0;
  seeds[base + 1] = 0;
  seeds[base + 2] = 0;
  seeds[base + 3] = 0;
  seeds[base + 4] = 0;
  seeds[base + 5] = 0;
  seeds[base + 6] = 0;
  return DownState(first.xyz, vec3f(first.w, second.xy), second.z);
}`;

const weightOffsets = (N: number) => {
  const offsets: number[] = [];
  let next = 2 * N + 1;
  for (let width = 1; width <= N; width *= 2) {
    offsets.push(next);
    next += 2 * width + 1;
  }
  return offsets;
};

export function weightTable(N: number) {
  const cone = coneWeights(N),
    offsets = weightOffsets(N),
    table = new Float32Array(offsets[offsets.length - 1] + 2 * N + 1);
  table.set(cone, 0);
  let level = Array.from(cone, (value) => value);
  table.set(level, offsets[Math.log2(N)]);
  for (let width = N / 2; width >= 1; width /= 2) {
    const parentWidth = 2 * width,
      next: number[] = [];
    for (let rise = -width; rise <= width; rise++) {
      let sum = 0;
      for (let shift = -1; shift <= 1; shift++) {
        const parentRise = 2 * rise + shift;
        if (Math.abs(parentRise) > parentWidth) continue;
        sum += (shift === 0 ? 1 : 0.5) * level[parentRise + parentWidth];
      }
      next.push(Math.fround(sum));
    }
    level = next;
    table.set(level, offsets[Math.log2(width)]);
  }
  return table;
}

export const weightOffsetsCode = (N: number) =>
  `\nconst WEIGHT_OFFSETS = array<i32, ${Math.log2(N) + 1}>(${weightOffsets(N).join(', ')});`;

export const downStateCode = (name: string, writable: boolean, baseWeights?: Float32Array) => {
  const baseWeightList = baseWeights ? Array.from(baseWeights, (value) => value.toPrecision(9)).join(', ') : '';
  const baseWeightsCode = baseWeights ? `\nconst BASE_WEIGHTS = array<f32, 3>(${baseWeightList});` : '';
  const weight = baseWeights ? 'BASE_WEIGHTS[rise + 1]' : 'weights[WEIGHT_OFFSETS[level] + rise + (1 << u32(level))]';
  const storeCode = writable
    ? /* wgsl */ `
fn store_${name}(index: i32, state: DownState) {
  ${name}[3 * index] = pack2x16float(state.leftward.rg);
  ${name}[3 * index + 1] = pack2x16float(vec2f(state.leftward.b, state.rightward.r));
  ${name}[3 * index + 2] = pack2x16float(state.rightward.gb);
}`
    : '';
  return /* wgsl */ `${baseWeightsCode}
fn load_${name}(index: i32, level: i32, rise: i32) -> DownState {
  let packed0 = ${name}[3 * index];
  let packed1 = unpack2x16float(${name}[3 * index + 1]);
  let packed2 = unpack2x16float(${name}[3 * index + 2]);
  return DownState(vec3f(unpack2x16float(packed0), packed1.x), vec3f(packed1.y, packed2), ${weight});
}
${storeCode}`;
};
