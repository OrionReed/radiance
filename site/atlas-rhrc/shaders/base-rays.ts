export const baseRayCode = /* wgsl */ `
@group(0) @binding(1) var<storage, read> baseRays: array<vec4f>;
fn halfPixel(orientation: i32, column: i32, half: i32, row: i32) -> vec4f {
  if (row >= N) {
    return vec4f(0.0);
  }
  return baseRays[((orientation * 2 + half) * N + column) * N + row];
}
fn baseRay(orientation: i32, column: i32, rise: i32, row: i32) -> Ray {
  let first = halfPixel(orientation, column, abs(rise), row);
  let second = halfPixel(orientation, column, abs(rise), wrapRow(row + rise));
  return over(Ray(first.rgb, first.rgb, first.w), Ray(second.rgb, second.rgb, second.w));
}`;

export const baseRayMapCode = /* wgsl */ `
@group(0) @binding(16) var<storage, read> baseRayMap: array<u32>;
@group(0) @binding(17) var<storage, read> slots: array<vec4f>;
fn baseRayKey(orientation: i32, column: i32, rise: i32, row: i32) -> i32 {
  return ((orientation * 3 + rise + 1) * N + column) * ROWS + row;
}
fn slotOf(orientation: i32, column: i32, rise: i32, row: i32) -> i32 {
  return i32(baseRayMap[baseRayKey(orientation, column, rise, row)] >> 5u) - 1;
}
fn baseRayWithCuts(orientation: i32, column: i32, rise: i32, row: i32) -> Ray {
  let slot = slotOf(orientation, column, rise, row);
  if (slot < 0) {
    return baseRay(orientation, column, rise, row);
  }
  return Ray(slots[SLOT_SIZE * slot + 1].xyz, slots[SLOT_SIZE * slot + 2].xyz, slots[SLOT_SIZE * slot].z);
}`;

export const baseRayGeometry = /* wgsl */ `
@group(0) @binding(24) var<storage, read> scene: array<vec4f>;
fn pixelSource(orientation: i32, column: i32, row: i32) -> vec4f {
  if (row >= N || row < 0) {
    return vec4f(0.0, 0.0, 0.0, 1e9);
  }
  return scene[select(column * N + row, row * N + column, orientation == 1)];
}
struct Intervals {
  count: i32,
  bounds: array<f32, 6>,
  half: array<i32, 5>,
  cut: array<i32, 5>
};
fn intervalsOf(cutAt: array<f32, 3>, cutCount: i32) -> Intervals {
  var result: Intervals;
  var points: array<f32, 6>;
  var cutIndex: array<i32, 6>;
  var count = 0;
  points[0] = 0.0;
  cutIndex[0] = -1;
  count = 1;
  var k = 0;
  var halfDone = false;
  loop {
    let nextCut = select(2.0, cutAt[min(k, 2)], k < cutCount);
    if (!halfDone && 0.5 <= nextCut) {
      points[count] = 0.5;
      cutIndex[count] = -1;
      count++;
      halfDone = true;
      continue;
    }
    if (k >= cutCount) {
      break;
    }
    points[count] = nextCut;
    cutIndex[count] = k;
    count++;
    k++;
  }
  if (!halfDone) {
    points[count] = 0.5;
    cutIndex[count] = -1;
    count++;
  }
  points[count] = 1.0;
  cutIndex[count] = -1;
  result.count = count;
  for (var j = 0; j < count; j++) {
    result.bounds[j] = points[j];
    result.half[j] = select(0, 1, points[j] + points[j + 1] > 1.0);
    result.cut[j] = cutIndex[j + 1];
  }
  result.bounds[count] = 1.0;
  return result;
}`;
