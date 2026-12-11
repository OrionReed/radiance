import { TOUCH, WORKGROUP, common } from './header';
import { candidateCode, faceCode, segmentCode } from './faces';
import { baseRayGeometry } from './base-rays';

export const baseRayShaders = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${segmentCode}
${candidateCode(true)}
${baseRayGeometry}
@group(0) @binding(16) var<storage, read_write> baseRayMap: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read_write> slots: array<vec4f>;
@group(0) @binding(31) var<storage, read_write> counters: array<atomic<u32>>;
fn baseRayKey(orientation: i32, column: i32, rise: i32, row: i32) -> i32 {
  return ((orientation * 3 + rise + 1) * N + column) * ROWS + row;
}
@compute @workgroup_size(${WORKGROUP})
fn baseRaysA(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  for (var q = 0; q < 4; q++) {
    candidateLight[4 * candidateId + q] = vec4f(0.0);
  }
  let candidate = candidateAt(candidateId);
  if (candidate.row < -1 || candidate.row > N) {
    return;
  }
  let rayStart = toWorld(candidate.orientation, f32(candidate.block), f32(candidate.row) + 0.5);
  let rayEnd = toWorld(candidate.orientation, f32(candidate.block + 1), f32(candidate.row + candidate.rise) + 0.5);
  let hit = hitSegment(candidate.segment, rayStart, rayEnd);
  if (hit.x < 0.0 || hit.z <= 0.0) {
    return;
  }
  let crossing = atomicAdd(
    &baseRayMap[baseRayKey(candidate.orientation, candidate.block, candidate.rise, wrapRow(candidate.row))],
    1u
  ) & 15u;
  candidateLight[4 * candidateId] = vec4f(hit.x, hit.z, bitcast<f32>(crossing), 1.0);
  let enteredSide = sideOf(segments[candidate.segment].face, rayStart + hit.x * (rayEnd - rayStart), rayEnd - rayStart);
  candidateLight[4 * candidateId + 1] = vec4f(f32(enteredSide), 0.0, 0.0, 0.0);
}
@compute @workgroup_size(${WORKGROUP})
fn baseRaysB(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let head = candidateLight[4 * candidateId];
  if (head.w != 1.0 || bitcast<u32>(head.z) != 0u) {
    return;
  }
  let candidate = candidateAt(candidateId);
  let slot = atomicAdd(&counters[0], 1u);
  if (i32(slot) >= params.slotCapacity) {
    return;
  }
  let key = baseRayKey(candidate.orientation, candidate.block, candidate.rise, wrapRow(candidate.row));
  atomicOr(&baseRayMap[key], (slot + 1u) << 5u);
  slots[SLOT_SIZE * i32(slot)] = vec4f(bitcast<f32>(u32(key)), 0.0, 1.0, 0.0);
  slots[SLOT_SIZE * i32(slot) + 10] = vec4f(0.0, 0.0, 0.0, UNOWNED);
  slots[SLOT_SIZE * i32(slot) + 12] = vec4f(0.0, 0.0, 0.0, UNOWNED);
}
@compute @workgroup_size(${WORKGROUP})
fn baseRaysC(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let head = candidateLight[4 * candidateId];
  let crossing = i32(bitcast<u32>(head.z));
  if (head.w != 1.0) {
    return;
  }
  let enteredSide = candidateLight[4 * candidateId + 1].x;
  let candidate = candidateAt(candidateId);
  let slot = i32(
    atomicLoad(
      &baseRayMap[baseRayKey(candidate.orientation, candidate.block, candidate.rise, wrapRow(candidate.row))]
    ) >> 5u
  )
    - 1;
  candidateLight[4 * candidateId] = vec4f(0.0);
  candidateLight[4 * candidateId + 1] = vec4f(0.0);
  if (slot < 0 || crossing >= MAX_CROSSINGS) {
    return;
  }
  slots[SLOT_SIZE * slot + 3 + 2 * crossing] = vec4f(
    bitcast<f32>(candidate.segment),
    head.x,
    head.y,
    segments[candidate.segment].transmittance
  );
  slots[SLOT_SIZE * slot + 4 + 2 * crossing] = vec4f(bitcast<f32>(candidateId), enteredSide, 0.0, 0.0);
}
@compute @workgroup_size(${WORKGROUP})
fn cutBaseRays(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let slot = i32(threadIndex(globalId, groups));
  if (slot >= params.slotCapacity || u32(slot) >= atomicLoad(&counters[0])) {
    return;
  }
  let key = i32(bitcast<u32>(slots[SLOT_SIZE * slot].x));
  let row = key % ROWS;
  let rest = key / ROWS;
  let column = rest % N;
  let restHigh = rest / N;
  let rise = restHigh % 3 - 1;
  let orientation = restHigh / 3;
  let cutCount = min(i32(atomicLoad(&baseRayMap[key]) & 15u), MAX_CROSSINGS);
  var cutAt: array<f32, 3>;
  var cutWeight: array<f32, 3>;
  var cutTransmittance: array<f32, 3>;
  var cutCandidate: array<i32, 3>;
  var cutSegment: array<i32, 3>;
  var cutSide: array<f32, 3>;
  for (var k = 0; k < cutCount; k++) {
    let cutWord = slots[SLOT_SIZE * slot + 3 + 2 * k];
    cutAt[k] = cutWord.y;
    cutWeight[k] = cutWord.z;
    cutTransmittance[k] = cutWord.w;
    cutSegment[k] = bitcast<i32>(cutWord.x);
    let cutInfo = slots[SLOT_SIZE * slot + 4 + 2 * k];
    cutCandidate[k] = bitcast<i32>(cutInfo.x);
    cutSide[k] = cutInfo.y;
  }
  for (var k = 1; k < cutCount; k++) {
    var j = k;
    loop {
      if (j == 0 || cutAt[j - 1] <= cutAt[j]) {
        break;
      }
      let swapAt = cutAt[j];
      cutAt[j] = cutAt[j - 1];
      cutAt[j - 1] = swapAt;
      let swapWeight = cutWeight[j];
      cutWeight[j] = cutWeight[j - 1];
      cutWeight[j - 1] = swapWeight;
      let swapTransmittance = cutTransmittance[j];
      cutTransmittance[j] = cutTransmittance[j - 1];
      cutTransmittance[j - 1] = swapTransmittance;
      let swapCandidate = cutCandidate[j];
      cutCandidate[j] = cutCandidate[j - 1];
      cutCandidate[j - 1] = swapCandidate;
      let swapSegment = cutSegment[j];
      cutSegment[j] = cutSegment[j - 1];
      cutSegment[j - 1] = swapSegment;
      let swapSide = cutSide[j];
      cutSide[j] = cutSide[j - 1];
      cutSide[j - 1] = swapSide;
      j--;
    }
  }
  var packedIndexOut = vec4f(0.0);
  for (var k = 0; k < cutCount; k++) {
    let face = segments[cutSegment[k]].face;
    let side = i32(cutSide[k]);
    var indexIn = vec3f(0.0);
    var indexOut = vec3f(0.0);
    if (((faces[face].sides[0].mode | faces[face].sides[1].mode) & 4) != 0) {
      indexIn = faces[face].sides[side].index.xyz;
      indexOut = faces[face].sides[1 - side].index.xyz;
    }
    slots[SLOT_SIZE * slot + 3 + 2 * k] = vec4f(
      bitcast<f32>(cutSegment[k]),
      cutAt[k],
      cutWeight[k],
      cutTransmittance[k]
    );
    slots[SLOT_SIZE * slot + 4 + 2 * k] = vec4f(
      bitcast<f32>(cutCandidate[k]),
      cutSide[k],
      bitcast<f32>(pack2x16float(indexIn.xy)),
      bitcast<f32>(pack2x16float(vec2f(indexIn.z, indexOut.x)))
    );
    packedIndexOut[k] = bitcast<f32>(pack2x16float(indexOut.yz));
  }
  slots[SLOT_SIZE * slot + 9] = packedIndexOut;
  let intervals = intervalsOf(cutAt, cutCount);
  let rayStart = toWorld(orientation, f32(column), f32(row) + 0.5);
  let rayEnd = toWorld(orientation, f32(column + 1), f32(row + rise) + 0.5);
  var overlapCandidate = vec2i(-1);
  var overlapArea = vec2f(0.0);
  var overlapSideBits = vec2u(0u);
  for (var half = 0; half < 2; half++) {
    let links = slots[SLOT_SIZE * slot + 10 + 2 * half];
    if (bitcast<u32>(links.w) == UNOWNED_BITS) {
      continue;
    }
    let face = bitcast<i32>(links.z);
    var bits = 0u;
    for (var j = 0; j < intervals.count; j++) {
      if (intervals.half[j] != half) {
        continue;
      }
      let midpoint = mix(rayStart, rayEnd, 0.5 * (intervals.bounds[j] + intervals.bounds[j + 1]));
      let point = pointAt(face, alongFace(face, midpoint));
      if (sideOf(face, point, midpoint - point) == 1) {
        bits |= 1u << u32(j);
      }
    }
    var index0 = vec3f(0.0);
    var index1 = vec3f(0.0);
    if (((faces[face].sides[0].mode | faces[face].sides[1].mode) & 4) != 0) {
      index0 = faces[face].sides[0].index.xyz;
      index1 = faces[face].sides[1].index.xyz;
    }
    overlapCandidate[half] = bitcast<i32>(links.x);
    overlapArea[half] = links.y;
    overlapSideBits[half] = bits;
    slots[SLOT_SIZE * slot + 11 + 2 * half] = vec4f(
      bitcast<f32>(bits),
      bitcast<f32>(pack2x16float(index0.xy)),
      bitcast<f32>(pack2x16float(vec2f(index0.z, index1.x))),
      bitcast<f32>(pack2x16float(index1.yz))
    );
  }
  let chord = select(CHORD_FLAT, CHORD_DIAGONAL, rise != 0);
  var cutRay = Ray(vec3f(0.0), vec3f(0.0), 1.0);
  var intervalTransmittance: array<f32, 5>;
  var throughCuts: array<f32, 5>;
  var intervalLight: array<vec3f, 5>;
  for (var j = 0; j < intervals.count; j++) {
    let sourceRow = select(row, wrapRow(row + rise), intervals.half[j] == 1);
    let intervalRay = mediumRay(
      pixelSource(orientation, column, sourceRow),
      (intervals.bounds[j + 1] - intervals.bounds[j]) * chord
    );
    let rayTransmittance = intervalRay.transmittance;
    var overlapWeight = 0.0;
    if (ADJOINT_GATHER == 1 && overlapCandidate[intervals.half[j]] >= 0) {
      let side = (overlapSideBits[intervals.half[j]] >> u32(j)) & 1u;
      overlapWeight = select(overlapArea[intervals.half[j]], 1.0 - overlapArea[intervals.half[j]], side == 1u);
    }
    cutRay = over(
      cutRay,
      Ray((1.0 - overlapWeight) * intervalRay.forward, (1.0 - overlapWeight) * intervalRay.backward, rayTransmittance)
    );
    intervalTransmittance[j] = rayTransmittance;
    throughCuts[j] = 1.0;
    intervalLight[j] = (1.0 - overlapWeight) * intervalRay.forward;
    if (intervals.cut[j] >= 0) {
      let k = intervals.cut[j];
      let throughCut = 1.0 - cutWeight[k] * (1.0 - cutTransmittance[k]);
      cutRay = over(cutRay, Ray(vec3f(0.0), vec3f(0.0), throughCut));
      throughCuts[j] = throughCut;
    }
  }
  slots[SLOT_SIZE * slot] = vec4f(bitcast<f32>(u32(key)), bitcast<f32>(u32(cutCount)), cutRay.transmittance, 0.0);
  slots[SLOT_SIZE * slot + 1] = vec4f(cutRay.forward, 0.0);
  slots[SLOT_SIZE * slot + 2] = vec4f(cutRay.backward, 0.0);
  for (var j = 0; j < intervals.count; j++) {
    let k = intervals.cut[j];
    if (k < 0) {
      continue;
    }
    var transmittanceBefore = 1.0;
    for (var q = 0; q <= j; q++) {
      transmittanceBefore *= intervalTransmittance[q];
      if (q < j) {
        transmittanceBefore *= throughCuts[q];
      }
    }
    var transmittanceAfter = 1.0;
    for (var q = j + 1; q < intervals.count; q++) {
      transmittanceAfter *= intervalTransmittance[q];
      if (q > j) {
        transmittanceAfter *= throughCuts[q];
      }
    }
    let lane = 2 * i32(cutSide[k]);
    var lightAfter = vec3f(0.0);
    var lightBefore = vec3f(0.0);
    if (ADJOINT_GATHER == 1) {
      var before = Ray(vec3f(0.0), vec3f(0.0), 1.0);
      for (var q = 0; q <= j; q++) {
        before = over(before, Ray(intervalLight[q], intervalLight[q], intervalTransmittance[q]));
        if (q < j) {
          before = over(before, Ray(vec3f(0.0), vec3f(0.0), throughCuts[q]));
        }
      }
      var after = Ray(vec3f(0.0), vec3f(0.0), 1.0);
      for (var q = j + 1; q < intervals.count; q++) {
        after = over(after, Ray(intervalLight[q], intervalLight[q], intervalTransmittance[q]));
        after = over(after, Ray(vec3f(0.0), vec3f(0.0), throughCuts[q]));
      }
      lightAfter = cutWeight[k] * after.backward;
      lightBefore = cutWeight[k] * before.forward;
    }
    candidateLight[4 * cutCandidate[k] + lane] = vec4f(lightAfter, cutWeight[k] * transmittanceAfter);
    candidateLight[4 * cutCandidate[k] + lane + 1] = vec4f(lightBefore, cutWeight[k] * transmittanceBefore);
  }
  if (ADJOINT_GATHER == 1) {
    for (var j = 0; j < intervals.count; j++) {
      let half = intervals.half[j];
      let overlapId = overlapCandidate[half];
      if (overlapId < 0) {
        continue;
      }
      let side = (overlapSideBits[half] >> u32(j)) & 1u;
      let share = select(overlapArea[half], 1.0 - overlapArea[half], side == 1u);
      let sourceRow = select(row, wrapRow(row + rise), half == 1);
      let medium = pixelSource(orientation, column, sourceRow);
      let pathLength = (intervals.bounds[j + 1] - intervals.bounds[j]) * chord;
      let emitted = share * medium.rgb * medium.w * pathLength;
      if (side == 1u) {
        candidateLight[4 * overlapId] += vec4f(emitted, 0.0);
        candidateLight[4 * overlapId + 3] += vec4f(emitted, 0.0);
      }
      else {
        candidateLight[4 * overlapId + 2] += vec4f(emitted, 0.0);
        candidateLight[4 * overlapId + 1] += vec4f(emitted, 0.0);
      }
    }
  }
}`;

export const overlapShaders = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${segmentCode}
${candidateCode(false)}
@group(0) @binding(16) var<storage, read_write> baseRayMap: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read_write> slotsWrite: array<atomic<u32>>;
@group(0) @binding(31) var<storage, read_write> counters: array<atomic<u32>>;
fn baseRayKey(orientation: i32, column: i32, rise: i32, row: i32) -> i32 {
  return ((orientation * 3 + rise + 1) * N + column) * ROWS + row;
}
fn overlapShare(segment: i32, orientation: i32, block: i32, row: i32, half: i32) -> f32 {
  let segmentData = segments[segment];
  let face = segmentData.face;
  if (row < 0 || row >= N || segmentData.transmittance != 0.0) {
    return -1.0;
  }
  let cellX = f32(block) + 0.5 * f32(half);
  let cellY = f32(row);
  let cellCenter = toWorld(orientation, cellX + 0.25, cellY + 0.5);
  let along = alongFace(face, cellCenter);
  if (along < segmentData.tStart - segmentData.startReach || along >= segmentData.tEnd + segmentData.endReach) {
    return -1.0;
  }
  let point = pointAt(face, along);
  var corners: array<vec2f, 4>;
  corners[0] = toWorld(orientation, cellX, cellY);
  corners[1] = toWorld(orientation, cellX + 0.5, cellY);
  corners[2] = toWorld(orientation, cellX + 0.5, cellY + 1.0);
  corners[3] = toWorld(orientation, cellX, cellY + 1.0);
  var signedDistance: array<f32, 4>;
  var positiveCount = 0;
  var negativeCount = 0;
  for (var k = 0; k < 4; k++) {
    signedDistance[k] = sideDistance(face, point, corners[k] - point);
    if (signedDistance[k] > 0.0) {
      positiveCount++;
    } else {
      negativeCount++;
    }
  }
  if (positiveCount == 0 || negativeCount == 0) {
    return -1.0;
  }
  var polygon: array<vec2f, 6>;
  var vertexCount = 0;
  for (var k = 0; k < 4; k++) {
    let next = (k + 1) % 4;
    if (signedDistance[k] > 0.0) {
      polygon[vertexCount] = corners[k];
      vertexCount++;
    }
    if ((signedDistance[k] > 0.0) != (signedDistance[next] > 0.0)) {
      polygon[vertexCount] = mix(
        corners[k],
        corners[next],
        signedDistance[k] / (signedDistance[k] - signedDistance[next])
      );
      vertexCount++;
    }
  }
  var area = 0.0;
  for (var k = 0; k < vertexCount; k++) {
    area += cross2(polygon[k], polygon[(k + 1) % vertexCount]);
  }
  return clamp(abs(area), 0.0, 1.0);
}
fn overlapLane(slot: i32, half: i32) -> i32 {
  return 4 * (SLOT_SIZE * slot + 10 + 2 * half);
}
@compute @workgroup_size(${WORKGROUP})
fn overlapA(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  if (candidate.row < 0 || candidate.row >= N) {
    return;
  }
  if (
    overlapShare(candidate.segment, candidate.orientation, candidate.block, candidate.row, 0) < 0.0
      && overlapShare(
        candidate.segment,
        candidate.orientation,
        candidate.block,
        candidate.row + candidate.rise,
        1
      ) < 0.0
  ) {
    return;
  }
  let key = baseRayKey(candidate.orientation, candidate.block, candidate.rise, candidate.row);
  let previous = atomicOr(&baseRayMap[key], 16u);
  if ((previous & 31u) != 0u) {
    return;
  }
  let slot = atomicAdd(&counters[0], 1u);
  if (i32(slot) >= params.slotCapacity) {
    return;
  }
  atomicOr(&baseRayMap[key], (slot + 1u) << 5u);
  let base = 4 * SLOT_SIZE * i32(slot);
  atomicStore(&slotsWrite[base], u32(key));
  atomicStore(&slotsWrite[base + 1], 0u);
  atomicStore(&slotsWrite[base + 2], bitcast<u32>(1.0));
  atomicStore(&slotsWrite[base + 3], 0u);
  atomicStore(&slotsWrite[overlapLane(i32(slot), 0) + 3], UNOWNED_BITS);
  atomicStore(&slotsWrite[overlapLane(i32(slot), 1) + 3], UNOWNED_BITS);
}
@compute @workgroup_size(${WORKGROUP})
fn overlapB(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  if (candidate.row < 0 || candidate.row >= N) {
    return;
  }
  let slot = i32(
    atomicLoad(&baseRayMap[baseRayKey(candidate.orientation, candidate.block, candidate.rise, candidate.row)]) >> 5u
  )
    - 1;
  if (slot < 0) {
    return;
  }
  for (var half = 0; half < 2; half++) {
    if (
      overlapShare(
        candidate.segment,
        candidate.orientation,
        candidate.block,
        select(candidate.row, candidate.row + candidate.rise, half == 1),
        half
      ) >= 0.0
    ) {
      atomicMin(&slotsWrite[overlapLane(slot, half) + 3], u32(candidate.segment));
    }
  }
}
@compute @workgroup_size(${WORKGROUP})
fn overlapC(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  if (candidate.row < 0 || candidate.row >= N) {
    return;
  }
  let slot = i32(
    atomicLoad(&baseRayMap[baseRayKey(candidate.orientation, candidate.block, candidate.rise, candidate.row)]) >> 5u
  )
    - 1;
  if (slot < 0) {
    return;
  }
  for (var half = 0; half < 2; half++) {
    let area = overlapShare(
      candidate.segment,
      candidate.orientation,
      candidate.block,
      select(candidate.row, candidate.row + candidate.rise, half == 1),
      half
    );
    if (area < 0.0 || atomicLoad(&slotsWrite[overlapLane(slot, half) + 3]) != u32(candidate.segment)) {
      continue;
    }
    atomicStore(&slotsWrite[overlapLane(slot, half)], u32(candidateId));
    atomicStore(&slotsWrite[overlapLane(slot, half) + 1], bitcast<u32>(area));
    atomicStore(&slotsWrite[overlapLane(slot, half) + 2], u32(segments[candidate.segment].face));
  }
}`;
