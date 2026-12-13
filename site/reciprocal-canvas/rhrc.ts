// Reciprocal HRC in energy form, inside a larger world. Per orientation a hierarchy of rays (F, B, T): the merge up joins
// halves, the merge down is its transpose and carries (g, h) = (∂E/∂F, ∂E/∂B); fluence = ½ ∂E/∂η.
// Outside the N² domain is free space. Rays of length L start up to L rows beyond the domain's edges, so every line
// that crosses the domain starts at its back edge as a ray of length N, and the light entering the domain along it
// arrives there as that ray's (g, h): the cone times the light from `boundary`.

export interface Options {
  tent?: boolean;
}

export const CHORD = [0.96043387, 1.3582586] as const;
const WORKGROUP = 256;
const MAX_GROUPS_X = 32768;
const PARAM_STRIDE = 256;
const RAY_BYTES = 8;
const ADJOINT_BYTES = 12;

const riseCount = (length: number) => 2 * length + 1;
const rowCount = (N: number, length: number) => N + length;
const rayCount = (N: number, length: number) => (N / length) * riseCount(length) * rowCount(N, length);

/** where the light entering along the lines of a length-N ray lives in `boundary`: per frustum (0 / 1: travelling +x /
 * -x, 2 / 3: +y / -y), by the rise and the row it starts at in the frustum's frame (rows -N ... 2N - 1), or -1 */
export const boundarySlot = (N: number) => /* wgsl */ `
fn storedRow(length: i32, rise: i32, row: i32) -> i32 {
  if (row >= 0 && row < ${N}) { return row; }
  if (rise > 0 && row < 0 && row >= -length) { return ${N} + length + row; }
  if (rise < 0 && row >= ${N} && row < ${N} + length) { return row; }
  return -1;
}
fn boundarySlot(frustum: i32, rise: i32, row: i32) -> i32 {
  let s = storedRow(${N}, rise, row);
  if (s < 0) { return -1; }
  return (frustum * ${2 * N + 1} + rise + ${N}) * ${2 * N} + s;
}`;

export function joinWeight(length: number, rise: number, bend: number, tent: boolean) {
  if (Math.abs(rise) > length || (rise - bend) % 2 !== 0) return 0;
  const tented = tent && Math.abs(rise) >= 2 && Math.abs(rise) <= length - 2;
  const k = Math.abs(bend);
  return k === 0 ? (tented ? 0.75 : 1) : k === 1 ? 0.5 : k === 2 && tented ? 0.125 : 0;
}

export function coneTable(N: number, tent: boolean, samples = 1 << 20) {
  const crofton = new Float64Array(2 * N + 1);
  for (let i = 0; i < samples; i++) {
    const slope = Math.tan(((i + 0.5) * Math.PI) / (2 * samples) - Math.PI / 4), u = N * (slope + 1), k = Math.floor(u);
    const weight = Math.PI / (2 * samples) / (CHORD[0] + (CHORD[1] - CHORD[0]) * Math.abs(slope));
    crofton[k] += weight * (k + 1 - u);
    crofton[k + 1] += weight * (u - k);
  }
  const levels = new Map<number, Float64Array>([[N, crofton]]);
  for (let length = N; length > 1; length /= 2) {
    const parent = levels.get(length)!, child = new Float64Array(riseCount(length / 2));
    for (let a = -length / 2; a <= length / 2; a++)
      for (let bend = -2; bend <= 2; bend++) child[a + length / 2] += joinWeight(length, 2 * a + bend, bend, tent) * (parent[2 * a + bend + length] ?? 0);
    levels.set(length / 2, child);
  }
  const table: number[] = [];
  for (let length = 1; length <= N; length *= 2) table.push(...[...levels.get(length)!].map((k) => 2 * k));
  return new Float32Array(table);
}

const RAY_FORMAT = /* wgsl */ `
alias Word = vec2u;
fn unpackWord(w: Word) -> vec4f { return vec4f(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn packWord(v: vec4f) -> Word { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }`;

const adjointFormat = (write: boolean) => /* wgsl */ `
@group(0) @binding(3) var<storage, read> adjointsIn: array<u32>;
${write ? '@group(0) @binding(4) var<storage, read_write> adjointsOut: array<u32>;' : ''}
fn getAdjoint(i: i32) -> Adjoint {
  let j = 3 * i;
  let a = unpack2x16float(adjointsIn[j]); let b = unpack2x16float(adjointsIn[j + 1]); let c = unpack2x16float(adjointsIn[j + 2]);
  return Adjoint(vec3f(a, b.x), vec3f(b.y, c));
}
${write ? 'fn setAdjoint(i: i32, v: Adjoint) { let j = 3 * i; adjointsOut[j] = pack2x16float(v.g.xy); adjointsOut[j + 1] = pack2x16float(vec2f(v.g.z, v.h.x)); adjointsOut[j + 2] = pack2x16float(v.h.yz); }' : ''}`;

const common = (N: number, tent: boolean) => /* wgsl */ `
const N: i32 = ${N};
const TENT: bool = ${tent};
const CHORD = vec2f(${CHORD[0]}, ${CHORD[1]});
struct Params { count: u32, orientation: i32, top: i32 };
struct Ray { F: vec3f, B: vec3f, T: f32 };
struct Adjoint { g: vec3f, h: vec3f };
struct Half { radiance: vec3f, T: f32, slope: f32 };
${RAY_FORMAT}
@group(0) @binding(0) var<storage, read> scene: array<vec4f>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(11) var<storage, read> leaves: array<Word>;

fn threadIndex(id: vec3u, groups: vec3u) -> u32 { return id.x + id.y * groups.x * ${WORKGROUP}u; }
${boundarySlot(N)}
fn rows(length: i32) -> i32 { return N + length; }
fn trueRow(length: i32, rise: i32, stored: i32) -> i32 { return select(stored, stored - N - length, stored >= N && rise > 0); }
fn slot(length: i32, block: i32, rise: i32, stored: i32) -> i32 { return (block * (2 * length + 1) + rise + length) * rows(length) + stored; }

fn weight(length: i32, rise: i32, bend: i32) -> f32 {
  if (abs(rise) > length || (rise - bend) % 2 != 0) { return 0.0; }
  let tented = TENT && abs(rise) >= 2 && abs(rise) <= length - 2;
  let k = abs(bend);
  if (k == 0) { return select(1.0, 0.75, tented); }
  if (k == 1) { return 0.5; }
  return select(0.0, 0.125, k == 2 && tented);
}

fn material(column: i32, row: i32) -> vec4f {
  return scene[select(row * N + column, column * N + row, params.orientation == 0)];
}
fn extinction(opacity: f32) -> f32 {
  if (opacity < 0.05) { let o = opacity; return o * (1.0 + o * (1.0 / 2.0 + o * (1.0 / 3.0 + o * (1.0 / 4.0 + o * (1.0 / 5.0 + o / 6.0))))); }
  return -log(1.0 - opacity);
}
fn pixelHalf(column: i32, chord: i32, row: i32) -> Half {
  let p = material(column, row);
  if (p.w >= 1.0) { return Half(p.xyz, 0.0, 0.0); }
  let l = 0.5 * CHORD[chord];
  let x = extinction(p.w) * l;
  let T = exp(-x);
  var g = (1.0 - T) / x;
  if (x < 0.1) { g = 1.0 - x / 2.0 * (1.0 - x / 3.0 * (1.0 - x / 4.0 * (1.0 - x / 5.0 * (1.0 - x / 6.0)))); }
  return Half(p.xyz * (x * g), T, l * g);
}
fn half(column: i32, chord: i32, row: i32) -> Half {
  if (row < 0 || row >= N) { return Half(vec3f(0.0), 1.0, 0.0); }
  let v = unpackWord(leaves[(chord * N + column) * N + row]);
  return Half(v.xyz, v.w, 0.0);
}
fn over(p: Ray, q: Ray) -> Ray { return Ray(q.F + q.T * p.F, p.B + p.T * q.B, p.T * q.T); }
fn leafRay(column: i32, rise: i32, row: i32) -> Ray {
  let p = half(column, abs(rise), row); let q = half(column, abs(rise), row + rise);
  return over(Ray(p.radiance, p.radiance, p.T), Ray(q.radiance, q.radiance, q.T));
}
`;

const leavesShader = (N: number, tent: boolean) => /* wgsl */ `
${common(N, tent)}
@group(0) @binding(12) var<storage, read_write> leavesOut: array<Word>;

@compute @workgroup_size(${WORKGROUP})
fn leaf(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = threadIndex(id, groups);
  if (i >= params.count) { return; }
  let row = i32(i) % N; let column = (i32(i) / N) % N; let chord = i32(i) / (N * N);
  let h = pixelHalf(column, chord, row);
  leavesOut[i] = packWord(vec4f(h.radiance, h.T));
}
`;

const upShader = (N: number, tent: boolean) => /* wgsl */ `
${common(N, tent)}
override LENGTH: i32;
@group(0) @binding(2) var<storage, read> keptIn: array<Word>;
@group(0) @binding(3) var<storage, read> otherIn: array<Word>;
@group(0) @binding(4) var<storage, read_write> keptOut: array<Word>;
@group(0) @binding(5) var<storage, read_write> otherOut: array<Word>;

fn child(length: i32, block: i32, rise: i32, row: i32) -> Ray {
  if (length == 1) { return leafRay(block, rise, row); }
  let stored = storedRow(length, rise, row);
  if (stored < 0) { return Ray(vec3f(0.0), vec3f(0.0), 1.0); }
  let i = slot(length, block, rise, stored);
  let k = unpackWord(keptIn[i]); let other = unpackWord(otherIn[i]).xyz;
  if ((block & 1) == 0) { return Ray(k.xyz, other, k.w); }
  return Ray(other, k.xyz, k.w);
}

@compute @workgroup_size(${WORKGROUP})
fn up(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = threadIndex(id, groups);
  if (i >= params.count) { return; }
  let length = LENGTH; let h = length / 2;
  let rest = i32(i) / rows(length); let rise = rest % (2 * length + 1) - length; let block = rest / (2 * length + 1);
  let row = trueRow(length, rise, i32(i) % rows(length));
  var sum = Ray(vec3f(0.0), vec3f(0.0), 0.0);
  for (var bend = -2; bend <= 2; bend++) {
    let w = weight(length, rise, bend);
    if (w == 0.0) { continue; }
    let a = (rise - bend) / 2;
    let r = over(child(h, 2 * block, a, row), child(h, 2 * block + 1, rise - a, row + a));
    sum = Ray(sum.F + w * r.F, sum.B + w * r.B, sum.T + w * r.T);
  }
  let first = (block & 1) == 0;
  keptOut[i] = packWord(vec4f(select(sum.B, sum.F, first), sum.T));
  if (params.top == 0) { otherOut[i] = packWord(vec4f(select(sum.F, sum.B, first), 0.0)); }
}
`;

const downShader = (N: number, tent: boolean) => /* wgsl */ `
${common(N, tent)}
override LENGTH: i32;
@group(0) @binding(2) var<storage, read> kept: array<Word>;
${adjointFormat(true)}
@group(0) @binding(6) var<storage, read> cones: array<f32>;
@group(0) @binding(7) var<storage, read> boundary: array<vec2u>;

fn cone(length: i32, rise: i32) -> f32 { return cones[2 * length - 2 + i32(firstTrailingBit(u32(length))) + rise + length]; }
fn sibling(length: i32, block: i32, rise: i32, row: i32) -> vec4f {
  if (length == 1) {
    let r = leafRay(block, rise, row);
    return vec4f(select(r.B, r.F, (block & 1) == 0), r.T);
  }
  let stored = storedRow(length, rise, row);
  if (stored < 0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return unpackWord(kept[slot(length, block, rise, stored)]);
}
fn entering(frustum: i32, rise: i32, row: i32) -> vec3f {
  let i = boundarySlot(frustum, rise, row);
  if (i < 0) { return vec3f(0.0); }
  let w = boundary[i];
  return vec3f(unpack2x16float(w.x), unpack2x16float(w.y).x);
}
fn parent(length: i32, block: i32, rise: i32, row: i32) -> Adjoint {
  if (params.top == 1) {
    let k = cone(length, rise); let f = 2 * params.orientation;
    return Adjoint(k * entering(f + 1, -rise, row + rise), k * entering(f, rise, row));
  }
  let stored = storedRow(length, rise, row);
  if (stored < 0) { return Adjoint(vec3f(0.0), vec3f(0.0)); }
  return getAdjoint(slot(length, block, rise, stored));
}

@compute @workgroup_size(${WORKGROUP})
fn down(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = threadIndex(id, groups);
  if (i >= params.count) { return; }
  let length = LENGTH; let P = 2 * length;
  let rest = i32(i) / rows(length); let a = rest % (2 * length + 1) - length; let block = rest / (2 * length + 1);
  let row = trueRow(length, a, i32(i) % rows(length));
  var out = Adjoint(vec3f(0.0), vec3f(0.0));
  if ((block & 1) == 0) {
    for (var bend = -2; bend <= 2; bend++) {
      let rise = 2 * a + bend; let w = weight(P, rise, bend);
      if (w == 0.0) { continue; }
      let q = sibling(length, block + 1, rise - a, row + a); let m = parent(P, block / 2, rise, row);
      out.g += w * (cone(P, rise) * q.xyz + q.w * m.g);
      out.h += w * m.h;
    }
  } else {
    for (var bend = -2; bend <= 2; bend++) {
      let rise = 2 * a + bend; let w = weight(P, rise, bend);
      if (w == 0.0) { continue; }
      let start = row - (rise - a);
      let p = sibling(length, block - 1, rise - a, start); let m = parent(P, block / 2, rise, start);
      out.g += w * m.g;
      out.h += w * (cone(P, rise) * p.xyz + p.w * m.h);
    }
  }
  setAdjoint(i32(i), out);
}
`;

const pixelsShader = (N: number, tent: boolean) => /* wgsl */ `
${common(N, tent)}
${adjointFormat(false)}
@group(0) @binding(6) var<storage, read> cones: array<f32>;
@group(0) @binding(10) var<storage, read_write> fluence: array<vec4f>;

@compute @workgroup_size(${WORKGROUP})
fn pixels(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = threadIndex(id, groups);
  if (i >= params.count) { return; }
  let column = i32(i) / N; let row = i32(i) % N;
  var sum = vec3f(0.0);
  var mine = array<Half, 2>(pixelHalf(column, 0, row), pixelHalf(column, 1, row));
  for (var a = -1; a <= 1; a++) {
    let k = cones[a + 1];
    let m = getAdjoint(slot(1, column, a, row));
    let next = half(column, abs(a), row + a);
    let left = k * next.radiance + next.T * m.g + m.h;
    let start = row - a;
    let n = getAdjoint(slot(1, column, a, storedRow(1, a, start)));
    let before = half(column, abs(a), start);
    let right = n.g + k * before.radiance + before.T * n.h;
    sum += (left + right) * mine[abs(a)].slope;
  }
  var own = 0.0;
  for (var chord = 0; chord < 2; chord++) {
    let k = select(cones[0] + cones[2], cones[1], chord == 0);
    own += k * 4.0 * (0.5 * CHORD[chord] - mine[chord].slope);
  }
  let world = select(row * N + column, column * N + row, params.orientation == 0);
  var value = 0.5 * (sum + own * material(column, row).xyz);
  if (params.orientation == 1) { value += fluence[world].xyz; }
  fluence[world] = vec4f(value, dot(value, vec3f(0.2126, 0.7152, 0.0722)));
}
`;

interface Dispatch {
  label: string;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  count: number;
}

export class ReciprocalHRC {
  readonly device: GPUDevice;
  readonly N: number;
  readonly tent: boolean;
  /** world [x N + y], y up: (rgb, luminance) */
  readonly fluence: GPUBuffer;
  /** world [x N + y], y up: (source radiance rgb, opacity per pixel) */
  readonly scene: GPUBuffer;
  /** the mean radiance entering the domain along the lines of each length-N ray, f16 rgb in two words, at boundarySlot */
  readonly boundary: GPUBuffer;
  readonly bytes: number;
  #buffers: GPUBuffer[] = [];
  #program: Dispatch[] = [];

  constructor(device: GPUDevice, N: number, { tent = false }: Options = {}) {
    if (N < 4 || (N & (N - 1)) !== 0) throw new Error('ReciprocalHRC: N must be a power of 2, at least 4');
    this.device = device;
    this.N = N;
    this.tent = tent;
    const word = RAY_BYTES, adjoint = ADJOINT_BYTES;
    const buffer = (label: string, size: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
      const b = device.createBuffer({ label: `reciprocal HRC ${label}`, size: Math.max(16, size), usage });
      this.#buffers.push(b);
      return b;
    };
    this.fluence = buffer('fluence', N * N * 16);
    this.scene = buffer('scene', N * N * 16);
    this.boundary = buffer('boundary', 4 * riseCount(N) * 2 * N * 8);
    const none = buffer('unread', 32);
    const kept = new Map<number, GPUBuffer>();
    for (let length = 2; length < N; length *= 2) kept.set(length, buffer(`kept ${length}`, rayCount(N, length) * word));
    const sharedSize = [0, 0];
    for (let length = 1; length < N; length *= 2) {
      const k = Math.log2(length) % 2;
      sharedSize[k] = Math.max(sharedSize[k], rayCount(N, length) * adjoint);
      if (length > 1 && 4 * length <= N) sharedSize[1 - k] = Math.max(sharedSize[1 - k], rayCount(N, length) * word);
    }
    const shared = [0, 1].map((k) => buffer(`other and adjoints ${k}`, sharedSize[k]));
    const other = (length: number) => shared[1 - (Math.log2(length) % 2)];
    const adjoints = (length: number) => shared[Math.log2(length) % 2];
    const cones = coneTable(N, tent);
    const conesBuffer = buffer('cones', cones.byteLength);
    device.queue.writeBuffer(conesBuffer, 0, cones);
    const leaves = buffer('leaves', 2 * N * N * word);
    const dispatches = 2 * (2 * Math.log2(N) + 1);
    const paramsBuffer = buffer('params', dispatches * PARAM_STRIDE, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

    const modules = {
      leaf: leavesShader(N, tent),
      up: upShader(N, tent),
      down: downShader(N, tent),
      pixels: pixelsShader(N, tent),
    };
    const compiled = Object.fromEntries(Object.entries(modules).map(([entryPoint, code]) => [entryPoint, device.createShaderModule({ label: `reciprocal HRC ${entryPoint}`, code })]));
    const pipelines = new Map<string, GPUComputePipeline>();
    const pipeline = (entryPoint: keyof typeof modules, length: number) => {
      const key = `${entryPoint} ${length}`;
      if (!pipelines.has(key)) {
        const constants: Record<string, number> = entryPoint === 'up' || entryPoint === 'down' ? { LENGTH: length } : {};
        pipelines.set(key, device.createComputePipeline({ label: `reciprocal HRC ${key}`, layout: 'auto', compute: { module: compiled[entryPoint], entryPoint, constants } }));
      }
      return pipelines.get(key)!;
    };
    const params = new Int32Array((dispatches * PARAM_STRIDE) / 4);
    const add = (label: string, kind: keyof typeof modules, length: number, orientation: number, top: number, count: number, buffers: Record<number, GPUBuffer>) => {
      const offset = this.#program.length * PARAM_STRIDE;
      params.set([count, orientation, top], offset / 4);
      const p = pipeline(kind, length);
      const entries: GPUBindGroupEntry[] = [{ binding: 1, resource: { buffer: paramsBuffer, offset, size: 16 } }];
      for (const [binding, b] of Object.entries(buffers)) entries.push({ binding: Number(binding), resource: { buffer: b } });
      this.#program.push({ label, pipeline: p, bindGroup: device.createBindGroup({ layout: p.getBindGroupLayout(0), entries }), count });
    };
    for (let orientation = 0; orientation < 2; orientation++) {
      add('leaves', 'leaf', 1, orientation, 0, 2 * N * N, { 0: this.scene, 12: leaves });
      for (let length = 2; length < N; length *= 2) {
        const top = 2 * length === N ? 1 : 0;
        add(`up ${length}`, 'up', length, orientation, top, rayCount(N, length), { 2: length === 2 ? none : kept.get(length / 2)!, 3: length === 2 ? none : other(length / 2), 4: kept.get(length)!, 5: top ? none : other(length), 11: leaves });
      }
      for (let length = N / 2; length >= 1; length /= 2) {
        const top = 2 * length === N ? 1 : 0;
        add(`down ${length}`, 'down', length, orientation, top, rayCount(N, length), { 2: length === 1 ? none : kept.get(length)!, 3: top ? none : adjoints(2 * length), 4: adjoints(length), 6: conesBuffer, 7: this.boundary, 11: leaves });
      }
      add('pixels', 'pixels', 1, orientation, 0, N * N, { 0: this.scene, 3: adjoints(1), 6: conesBuffer, 10: this.fluence, 11: leaves });
    }
    device.queue.writeBuffer(paramsBuffer, 0, params);
    this.bytes = this.#buffers.reduce((s, b) => s + b.size, 0);
  }

  get dispatches() {
    return this.#program.length;
  }

  upload(scene: Float32Array) {
    this.device.queue.writeBuffer(this.scene, 0, scene);
  }

  encode(encoder: GPUCommandEncoder, pass = encoder.beginComputePass(), name = (label: string) => {}) {
    for (const d of this.#program) {
      name(d.label);
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      const groups = Math.ceil(d.count / WORKGROUP);
      pass.dispatchWorkgroups(Math.min(groups, MAX_GROUPS_X), Math.ceil(groups / MAX_GROUPS_X));
    }
    pass.end();
  }

  async read(buffer = this.fluence) {
    const staging = this.device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return out;
  }

  destroy() {
    for (const b of this.#buffers) b.destroy();
  }
}
