import { MAX_GROUPS, TOUCH, WORKGROUP, common } from './header';
import { faceCode, segmentCode } from './faces';

export const cellsShader = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${segmentCode}
@group(0) @binding(18) var<storage, read> candidateRanges: array<i32>;
@group(0) @binding(19) var<storage, read_write> cells: array<vec4i>;
const HEADER_BASE: i32 = 8 * LEVELS;
fn headerCellBase(header: i32) -> i32 {
  return candidateRanges[HEADER_BASE + 4 * header];
}
@compute @workgroup_size(${WORKGROUP})
fn buildCells(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let cell = i32(threadIndex(globalId, groups));
  if (cell >= params.cellCount) {
    return;
  }
  var low = 0;
  var high = 2 * LEVELS * params.segmentCount - 1;
  loop {
    if (low >= high) {
      break;
    }
    let mid = (low + high + 1) / 2;
    if (headerCellBase(mid) <= cell) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  let header = low;
  let segment = header % params.segmentCount;
  let orientationLevel = header / params.segmentCount;
  let level = orientationLevel % LEVELS;
  let orientation = orientationLevel / LEVELS;
  let width = 1 << u32(level);
  let widthF = f32(width);
  let local = cell - headerCellBase(header);
  let block = candidateRanges[HEADER_BASE + 4 * header + 1] + local / (2 * width + 1);
  let rise = local % (2 * width + 1) - width;
  let blockStart = f32(block * width);
  let blockEnd = blockStart + widthF;
  let segmentData = segments[segment];
  let face = segmentData.face;
  var rowMin = 1e9;
  var rowMax = -1e9;
  var hits = false;
  if (faces[face].isArc == 0) {
    let endA = alongAxes(orientation, pointAt(face, segmentData.tStart - segmentData.startReach));
    let endB = alongAxes(orientation, pointAt(face, segmentData.tEnd + segmentData.endReach));
    var clipStart = 0.0;
    var clipEnd = 1.0;
    let deltaX = endB.x - endA.x;
    if (abs(deltaX) < 1e-9) {
      hits = endA.x >= blockStart && endA.x <= blockEnd;
    }
    else {
      let enterParam = (blockStart - endA.x) / deltaX;
      let exitParam = (blockEnd - endA.x) / deltaX;
      clipStart = max(0.0, min(enterParam, exitParam));
      clipEnd = min(1.0, max(enterParam, exitParam));
      hits = clipEnd >= clipStart;
    }
    if (hits) {
      for (var k = 0; k < 2; k++) {
        let corner = mix(endA, endB, select(clipStart, clipEnd, k == 1));
        let rowAt = corner.y - 0.5 - f32(rise) * (corner.x - blockStart) / widthF;
        rowMin = min(rowMin, rowAt);
        rowMax = max(rowMax, rowAt);
      }
    }
  } else {
    var boxMinX = 1e9;
    var boxMaxX = -1e9;
    var boxMinY = 1e9;
    var boxMaxY = -1e9;
    let tStart = segmentData.tStart - segmentData.startReach;
    let tEnd = segmentData.tEnd + segmentData.endReach;
    for (var k = 0; k <= 8; k++) {
      let corner = alongAxes(orientation, pointAt(face, tStart + (tEnd - tStart) * f32(k) / 8.0));
      boxMinX = min(boxMinX, corner.x);
      boxMaxX = max(boxMaxX, corner.x);
      boxMinY = min(boxMinY, corner.y);
      boxMaxY = max(boxMaxY, corner.y);
    }
    let bulge = 0.05 * (tEnd - tStart) * (tEnd - tStart) / faces[face].radius + 0.01;
    boxMinX -= bulge;
    boxMaxX += bulge;
    boxMinY -= bulge;
    boxMaxY += bulge;
    let clipMinX = max(boxMinX, blockStart);
    let clipMaxX = min(boxMaxX, blockEnd);
    hits = clipMaxX >= clipMinX;
    if (hits) {
      let driftA = f32(rise) * (clipMinX - blockStart) / widthF;
      let driftB = f32(rise) * (clipMaxX - blockStart) / widthF;
      rowMin = boxMinY - 0.5 - max(driftA, driftB);
      rowMax = boxMaxY - 0.5 - min(driftA, driftB);
    }
  }
  var rowLow = 0;
  var rowCount = 0;
  if (hits) {
    let margin = 0.5 * f32(level) + 0.5;
    rowLow = i32(floor(rowMin - margin));
    let rowHigh = i32(ceil(rowMax + margin));
    rowCount = clamp(rowHigh - rowLow + 1, 0, ROWS);
  }
  cells[2 * cell] = vec4i(0, rowLow, rowCount, segment);
  cells[2 * cell + 1] = vec4i(orientation, level, block, rise);
}`;

export const scanShader = (N: number) => /* wgsl */ `
${common(N)}
@group(0) @binding(19) var<storage, read_write> cells: array<vec4i>;
@group(0) @binding(29) var<storage, read_write> partial: array<u32>;
var<workgroup> scanShared: array<u32, 256>;
fn workgroupScan(lane: u32, value: u32) -> u32 {
  scanShared[lane] = value;
  workgroupBarrier();
  for (var offset = 1u; offset < 256u; offset *= 2u) {
    var carry = 0u;
    if (lane >= offset) {
      carry = scanShared[lane - offset];
    }
    workgroupBarrier();
    scanShared[lane] += carry;
    workgroupBarrier();
  }
  return scanShared[lane];
}
@compute @workgroup_size(256)
fn scan1(
  @builtin(workgroup_id) groupId: vec3u,
  @builtin(local_invocation_index) lane: u32,
  @builtin(num_workgroups) groupCount: vec3u
) {
  ${TOUCH}
  let block = groupId.x + groupId.y * groupCount.x;
  let base = block * 1024u + lane * 4u;
  var values: array<u32, 4>;
  var total = 0u;
  for (var k = 0u; k < 4u; k++) {
    let cell = base + k;
    if (cell < u32(params.cellCount)) {
      values[k] = u32(cells[2u * cell].z);
    } else {
      values[k] = 0u;
    }
    total += values[k];
  }
  let inclusive = workgroupScan(lane, total);
  var running = inclusive - total;
  for (var k = 0u; k < 4u; k++) {
    let cell = base + k;
    if (cell < u32(params.cellCount)) {
      cells[2u * cell].x = i32(running);
    }
    running += values[k];
  }
  if (lane == 255u) {
    partial[block] = inclusive;
  }
}
@compute @workgroup_size(256)
fn scan2(@builtin(local_invocation_index) lane: u32) {
  ${TOUCH}
  let blockCount = (u32(params.cellCount) + 1023u) / 1024u;
  let perLane = (blockCount + 255u) / 256u;
  var total = 0u;
  for (var k = 0u; k < perLane; k++) {
    let i = lane * perLane + k;
    if (i < blockCount) {
      total += partial[i];
    }
  }
  let inclusive = workgroupScan(lane, total);
  var running = inclusive - total;
  for (var k = 0u; k < perLane; k++) {
    let i = lane * perLane + k;
    if (i < blockCount) {
      let value = partial[i];
      partial[i] = running;
      running += value;
    }
  }
}
@compute @workgroup_size(256)
fn scan3(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let cell = globalId.x + globalId.y * groups.x * 256u;
  if (cell >= u32(params.cellCount)) {
    return;
  }
  cells[2u * cell].x += i32(partial[cell / 1024u]);
}`;

export const rangeShader = (N: number) => /* wgsl */ `
${common(N)}
@group(0) @binding(18) var<storage, read_write> candidateRanges: array<i32>;
@group(0) @binding(19) var<storage, read> cells: array<vec4i>;
@group(0) @binding(30) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(31) var<storage, read_write> counters: array<u32>;
@compute @workgroup_size(64)
fn ranges(@builtin(global_invocation_id) globalId: vec3u) {
  ${TOUCH}
  let levelIndex = i32(globalId.x);
  if (levelIndex >= 2 * LEVELS) {
    return;
  }
  let cellStart = candidateRanges[4 * levelIndex + 2];
  let cellCount = candidateRanges[4 * levelIndex + 3];
  var start = 0;
  var end = 0;
  if (cellCount > 0) {
    start = cells[2 * cellStart].x;
    let lastCell = cells[2 * (cellStart + cellCount - 1)];
    end = lastCell.x + lastCell.z;
  }
  start = min(start, params.candidateCapacity);
  end = min(end, params.candidateCapacity);
  let count = max(end - start, 0);
  candidateRanges[4 * levelIndex] = start;
  candidateRanges[4 * levelIndex + 1] = count;
  let groups = (u32(count) + ${WORKGROUP - 1}u) / ${WORKGROUP}u;
  indirect[3 * levelIndex] = min(groups, ${MAX_GROUPS}u);
  indirect[3 * levelIndex + 1] = max((groups + ${MAX_GROUPS - 1}u) / ${MAX_GROUPS}u, 1u);
  indirect[3 * levelIndex + 2] = 1u;
  if (levelIndex == 2 * LEVELS - 1 && params.cellCount > 0) {
    let lastCell = cells[2 * (params.cellCount - 1)];
    counters[1] = u32(lastCell.x + lastCell.z);
  }
}
@compute @workgroup_size(${WORKGROUP})
fn writeCandidates(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let cell = i32(threadIndex(globalId, groups));
  if (cell >= params.cellCount) {
    return;
  }
  let cellHead = cells[2 * cell];
  for (var j = 0; j < cellHead.z; j++) {
    let i = cellHead.x + j;
    if (i < params.candidateCapacity) {
      candidates[i] = u32(cell);
    }
  }
}
@group(0) @binding(20) var<storage, read_write> candidates: array<u32>;`;
