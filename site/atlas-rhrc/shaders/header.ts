export const CHORD = [0.96043387, 1.3582586] as const;

export const WORKGROUP = 128;

export const FACE_BYTES = 256;

export const CLOSE_THRESHOLD = 1e-3;

export const MAX_GROUPS = 32768;

export const SEED_SCALE = 4194304;

export const MAX_CROSSINGS = 3;

export const JOIN_REACH = 0.01;

export const SLOT_SIZE = 14;

export const rayCount = (N: number, width: number) => (N / width) * (2 * width + 1) * (N + 1);

export const TOUCH = 'if (params.count == 4294967295u) { touch_(); }';

export function offsets(N: number) {
  let rayTotal = 0,
    seedTotal = 0;
  for (let width = 1; width <= N; width *= 2) {
    seedTotal += rayCount(N, width);
    if (width > 1) rayTotal += rayCount(N, width);
  }
  return { rayTotal, seedTotal };
}

export function touched(code: string) {
  const decl = [...code.matchAll(/@binding\((\d+)\)\s*var(<[^>]*>)?\s+(\w+)\s*:\s*([^;]+);/g)];
  const body = decl.map((match) => {
    const name = match[3],
      type = match[4];
    if ((match[2] ?? '').includes('uniform')) return `_ = ${name}.length;`;
    if (type.includes('atomic')) return `_ = atomicLoad(&${name}[0]);`;
    return `_ = ${name}[0];`;
  });
  return { code: code + `\nfn touch_() { ${body.join(' ')} }\n`, bindings: decl.map((match) => Number(match[1])) };
}

export const common = (N: number) => {
  const { rayTotal } = offsets(N);
  return /* wgsl */ `
const N: i32 = ${N};
const ROWS: i32 = ${N + 1};
const LOG_N: i32 = ${Math.log2(N)};
const LEVELS: i32 = ${Math.log2(N) + 1};
const CHORD_FLAT: f32 = ${CHORD[0]};
const CHORD_DIAGONAL: f32 = ${CHORD[1]};
const SEED_SCALE: f32 = ${SEED_SCALE};
const RAY_TOTAL: i32 = ${rayTotal};
const SLOT_SIZE: i32 = ${SLOT_SIZE};
const MAX_CROSSINGS: i32 = ${MAX_CROSSINGS};
const UNOWNED: f32 = 0x1.fffffep+127f;
const UNOWNED_BITS: u32 = 0x7f7fffffu;
fn rayOffset(level: i32) -> i32 {
  return ROWS * (2 * N * (level - 1) + N - ((2 * N) >> u32(level)));
}
fn seedOffset(level: i32) -> i32 {
  return ROWS * (2 * N * level + 2 * N - ((2 * N) >> u32(level)));
}
struct Params {
  length: i32,
  count: u32,
  orientation: i32,
  top: i32,
  faceCount: i32,
  vNodes: i32,
  vRange: f32,
  entryCount: i32,
  maxCopies: i32,
  tableSize: i32,
  level: i32,
  segmentCount: i32,
  cellCount: i32,
  candidateCapacity: i32,
  slotCapacity: i32,
  pad: i32
};
struct Ray {
  forward: vec3f,
  backward: vec3f,
  transmittance: f32
};
struct DownState {
  leftward: vec3f,
  rightward: vec3f,
  weight: f32
};
@group(0) @binding(0) var<uniform> params: Params;
fn threadIndex(globalId: vec3u, groups: vec3u) -> u32 {
  return globalId.x + globalId.y * groups.x * ${WORKGROUP}u;
}
fn wrapRow(row: i32) -> i32 {
  var wrapped = row;
  if (wrapped < 0) {
    wrapped += ROWS;
  }
  if (wrapped >= ROWS) {
    wrapped -= ROWS;
  }
  return wrapped;
}
fn raySlot(width: i32, block: i32, rise: i32, row: i32) -> i32 {
  return (block * (2 * width + 1) + rise + width) * ROWS + row;
}
fn mergeWeight(width: i32, rise: i32, shift: i32) -> f32 {
  if (abs(rise) > width || ((rise - shift) & 1) != 0) {
    return 0.0;
  }
  return select(select(0.0, 0.5, abs(shift) == 1), 1.0, shift == 0);
}
fn over(near: Ray, far: Ray) -> Ray {
  return Ray(
    far.forward + far.transmittance * near.forward,
    near.backward + near.transmittance * far.backward,
    near.transmittance * far.transmittance
  );
}
fn mediumRay(medium: vec4f, pathLength: f32) -> Ray {
  let transmittance = exp(-medium.w * pathLength);
  let emitted = medium.rgb * (1.0 - transmittance);
  return Ray(emitted, emitted, transmittance);
}
fn packRay(ray: Ray) -> vec4u {
  return vec4u(
    pack2x16float(ray.forward.rg),
    pack2x16float(vec2f(ray.forward.b, ray.backward.r)),
    pack2x16float(ray.backward.gb),
    bitcast<u32>(ray.transmittance)
  );
}
fn unpackRay(packed: vec4u) -> Ray {
  let middle = unpack2x16float(packed.y);
  return Ray(
    vec3f(unpack2x16float(packed.x), middle.x),
    vec3f(middle.y, unpack2x16float(packed.z)),
    bitcast<f32>(packed.w)
  );
}
fn toWorld(orientation: i32, axial: f32, lateral: f32) -> vec2f {
  return select(vec2f(axial, lateral), vec2f(lateral, axial), orientation == 1);
}
fn alongAxes(orientation: i32, point: vec2f) -> vec2f {
  return select(point, point.yx, orientation == 1);
}
`;
};
