import { TOUCH, WORKGROUP, common } from './header';
import { candidateCode, crossingCode, faceCode, segmentCode } from './faces';
import { adjointCode, linkCode, sourceCode, tableCode } from './table';

export const outgoingShader = (N: number, adjointGather: boolean) => /* wgsl */ `
${common(N)}
${faceCode()}
${tableCode}
${linkCode}
${sourceCode}
${adjointGather ? adjointCode : 'fn adjointSource(entry: i32) -> vec3f { return vec3f(0.0); }'}
@group(0) @binding(8) var<storage, read> links: array<vec4f>;
@group(0) @binding(10) var<storage, read> incoming: array<vec2u>;
@group(0) @binding(15) var<storage, read_write> outgoing: array<vec4f>;
fn incomingRgb(entry: i32) -> vec3f {
  let packed = incoming[entry];
  return vec3f(unpack2x16float(packed.x), unpack2x16float(packed.y).x);
}
@compute @workgroup_size(${WORKGROUP})
fn computeOutgoing(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groups));
  if (entry >= params.entryCount) {
    return;
  }
  let link = links[entry];
  let address = entryAddress(entry);
  let face = address[1];
  let side = address[2];
  let sideData = faces[face].sides[side];
  let emitted = sourceOf(entry, face, side);
  if (link.z == -2.0) {
    let straightTransmit = select(0.0, sideData.transmit, sideData.mode == 0 && sideData.linkedFace == face);
    var reflected = vec3f(0.0);
    if (copyCount(face, side) == 3) {
      let channelLink = linkOfEntry(entry, address[0]);
      reflected = channelLink.reflect
        * incomingRgb(channelLink.mirrorEntry)
        + ((channelLink.transmit - straightTransmit) * incomingRgb(channelLink.otherEntry))
        * channelMask(address[0]);
    }
    else {
      for (var c = 0; c < 3; c++) {
        let channelLink = linkOfEntry(entry, c);
        reflected += channelMask(c)
          * (
            channelLink.reflect
              * incomingRgb(channelLink.mirrorEntry)
              + (channelLink.transmit - straightTransmit)
              * incomingRgb(channelLink.otherEntry)
          );
      }
    }
    outgoing[entry] = vec4f(reflected + emitted + adjointSource(entry), 0.0);
    return;
  }
  outgoing[entry] = vec4f(
    link.z
      * incomingRgb(bitcast<i32>(link.x))
      + link.w
      * incomingRgb(bitcast<i32>(link.y))
      + emitted
      + adjointSource(entry),
    0.0
  );
}`;

export const depositShader = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${segmentCode}
${candidateCode(true)}
${tableCode}
@group(0) @binding(15) var<storage, read> outgoing: array<vec4f>;
@group(0) @binding(10) var<storage, read> incoming: array<vec2u>;
@group(0) @binding(12) var<storage, read> weights: array<f32>;
fn incomingRgb(entry: i32) -> vec3f {
  let packed = incoming[entry];
  return vec3f(unpack2x16float(packed.x), unpack2x16float(packed.y).x);
}
fn incomingAt(face: i32, point: vec2f, direction: vec2f) -> vec3f {
  let outward = -direction;
  let side = sideOf(face, point, outward);
  let along = alongFace(face, point);
  let tangentCos = dot(outward, tangentAt(face, point));
  var light = vec3f(0.0);
  for (var copy = 0; copy < copyCount(face, side); copy++) {
    let taps = tableLookup(
      copy,
      face,
      side,
      along,
      faces[face].sides[side].index[select(1, copy, copyCount(face, side) == 3)] * tangentCos
    );
    light += copyMask(face, side, copy)
      * (
        taps[0].y
          * incomingRgb(i32(taps[0].x))
          + taps[1].y
          * incomingRgb(i32(taps[1].x))
          + taps[2].y
          * incomingRgb(i32(taps[2].x))
          + taps[3].y
          * incomingRgb(i32(taps[3].x))
      );
  }
  return light;
}
fn outgoingAt(face: i32, point: vec2f, outward: vec2f) -> vec3f {
  let side = sideOf(face, point, outward);
  let along = alongFace(face, point);
  let tangentCos = dot(outward, tangentAt(face, point));
  var light = vec3f(0.0);
  for (var copy = 0; copy < copyCount(face, side); copy++) {
    let taps = tableLookup(
      copy,
      face,
      side,
      along,
      faces[face].sides[side].index[select(1, copy, copyCount(face, side) == 3)] * tangentCos
    );
    light += copyMask(face, side, copy)
      * (
        taps[0].y
          * outgoing[i32(taps[0].x)].xyz
          + taps[1].y
          * outgoing[i32(taps[1].x)].xyz
          + taps[2].y
          * outgoing[i32(taps[2].x)].xyz
          + taps[3].y
          * outgoing[i32(taps[3].x)].xyz
      );
  }
  return light;
}
@compute @workgroup_size(${WORKGROUP})
fn deposit(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  let topStart = toWorld(candidate.orientation, 0.0, f32(candidate.row) + 0.5);
  let topEnd = toWorld(candidate.orientation, f32(N), f32(candidate.row + candidate.rise) + 0.5);
  let rayDirection = normalize(topEnd - topStart);
  let segmentData = segments[candidate.segment];
  let face = segmentData.face;
  var point: vec2f;
  let hit = hitSegment(candidate.segment, topStart, topEnd);
  let hitParam = hit.x;
  if (hitParam >= 0.0) {
    point = topStart + hitParam * (topEnd - topStart);
  }
  else {
    let tStart = segmentData.tStart - segmentData.startReach;
    let tEnd = segmentData.tEnd + segmentData.endReach;
    let distanceStart = abs(cross2(rayDirection, pointAt(face, tStart) - topStart));
    let distanceEnd = abs(cross2(rayDirection, pointAt(face, tEnd) - topStart));
    point = pointAt(face, tStart + (tEnd - tStart) * distanceStart / max(distanceStart + distanceEnd, 1e-12));
  }
  let coneWeight = weights[candidate.rise + N];
  let outgoingForward = outgoingAt(face, point, rayDirection);
  let outgoingBackward = outgoingAt(face, point, -rayDirection);
  let segmentTransmittance = segmentData.transmittance;
  let incomingForward = incomingAt(face, point, rayDirection);
  let incomingBackward = incomingAt(face, point, -rayDirection);
  let passedForward = incomingForward
    - segmentTransmittance
    * (segmentTransmittance * incomingForward + outgoingForward);
  let passedBackward = incomingBackward
    - segmentTransmittance
    * (segmentTransmittance * incomingBackward + outgoingBackward);
  let frontSide = sideOf(face, point, rayDirection);
  let frontLane = 4 * candidateId + 2 * frontSide;
  let backLane = 4 * candidateId + 2 * (1 - frontSide);
  candidateLight[frontLane] = vec4f(coneWeight * outgoingForward, candidateLight[frontLane].w);
  candidateLight[frontLane + 1] = vec4f(coneWeight * outgoingBackward, candidateLight[frontLane + 1].w);
  candidateLight[backLane] = vec4f(coneWeight * passedForward, candidateLight[backLane].w);
  candidateLight[backLane + 1] = vec4f(coneWeight * passedBackward, candidateLight[backLane + 1].w);
}`;

export const gatherAdjointShader = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${segmentCode}
${candidateCode(false)}
${tableCode}
${crossingCode}
@group(0) @binding(12) var<storage, read> weights: array<f32>;
@group(0) @binding(9) var<storage, read_write> adjointAccumulator: array<atomic<i32>>;
fn toFixed(value: f32) -> i32 {
  return i32(round(value * SEED_SCALE));
}
fn depositAdjoint(
  face: i32,
  side: i32,
  along: f32,
  tangentCos: f32,
  light: vec3f,
  coneWeight: f32,
  base: i32,
  crossingTransmittance: f32
) {
  for (var copy = 0; copy < copyCount(face, side); copy++) {
    let taps = tableLookup(
      copy,
      face,
      side,
      along,
      faces[face].sides[side].index[select(1, copy, copyCount(face, side) == 3)] * tangentCos
    );
    let mask = copyMask(face, side, copy);
    for (var q = 0; q < 4; q++) {
      let weight = taps[q].y;
      if (weight == 0.0) {
        continue;
      }
      let entry = i32(taps[q].x);
      let amount = (coneWeight * weight) * mask * light;
      if (amount.x != 0.0) {
        atomicAdd(&adjointAccumulator[8 * entry + base], toFixed(amount.x));
      }
      if (amount.y != 0.0) {
        atomicAdd(&adjointAccumulator[8 * entry + base + 1], toFixed(amount.y));
      }
      if (amount.z != 0.0) {
        atomicAdd(&adjointAccumulator[8 * entry + base + 2], toFixed(amount.z));
      }
    }
  }
}
@compute @workgroup_size(${WORKGROUP})
fn gatherAdjoint(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  let crossing = topRayCrossing(candidate);
  if (crossing.w < 0.0) {
    return;
  }
  let point = crossing.xy;
  let face = segments[candidate.segment].face;
  let segmentTransmittance = segments[candidate.segment].transmittance;
  let rayDirection = normalize(toWorld(candidate.orientation, f32(N), f32(candidate.rise)));
  let coneWeight = weights[candidate.rise + N];
  let along = alongFace(face, point);
  let tangentCos = dot(rayDirection, tangentAt(face, point));
  let frontSide = sideOf(face, point, rayDirection);
  let afterFront = candidateLight[4 * candidateId + 2 * frontSide].xyz;
  let beforeFront = candidateLight[4 * candidateId + 2 * frontSide + 1].xyz;
  let afterBack = candidateLight[4 * candidateId + 2 * (1 - frontSide)].xyz;
  let beforeBack = candidateLight[4 * candidateId + 2 * (1 - frontSide) + 1].xyz;
  depositAdjoint(
    face,
    frontSide,
    along,
    tangentCos,
    afterFront - segmentTransmittance * afterBack,
    coneWeight,
    0,
    candidateLight[4 * candidateId + 2 * frontSide].w
  );
  depositAdjoint(
    face,
    1 - frontSide,
    along,
    -tangentCos,
    beforeFront - segmentTransmittance * beforeBack,
    coneWeight,
    0,
    candidateLight[4 * candidateId + 2 * frontSide + 1].w
  );
  if (any(afterBack != vec3f(0.0))) {
    depositAdjoint(
      face,
      1 - frontSide,
      along,
      -tangentCos,
      (1.0 - segmentTransmittance * segmentTransmittance) * afterBack,
      coneWeight,
      4,
      0.0
    );
  }
  if (any(beforeBack != vec3f(0.0))) {
    depositAdjoint(
      face,
      frontSide,
      along,
      tangentCos,
      (1.0 - segmentTransmittance * segmentTransmittance) * beforeBack,
      coneWeight,
      4,
      0.0
    );
  }
}`;

export const faceDownShader = (N: number) => /* wgsl */ `
${common(N)}
${candidateCode(true)}
@group(0) @binding(14) var<storage, read_write> seeds: array<atomic<i32>>;
@group(0) @binding(13) var<storage, read_write> seedMask: array<atomic<u32>>;
fn addSeed(level: i32, block: i32, rise: i32, row: i32, base: i32, light: vec3f) {
  let width = 1 << u32(level);
  let seedIndex = seedOffset(level) + raySlot(width, block, rise, wrapRow(row));
  for (var c = 0; c < 3; c++) {
    let fixed = i32(round(light[c] * SEED_SCALE));
    if (fixed != 0) {
      atomicAdd(&seeds[8 * seedIndex + base + c], fixed);
    }
  }
  atomicOr(&seedMask[seedIndex >> 5u], 1u << (u32(seedIndex) & 31u));
}
@compute @workgroup_size(${WORKGROUP})
fn faceDown(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  let width = 1 << u32(candidate.level);
  let parentWidth = 2 * width;
  let rise = candidate.rise;
  let transmittanceAfter0 = candidateLight[4 * candidateId].w;
  let transmittanceBefore0 = candidateLight[4 * candidateId + 1].w;
  let transmittanceAfter1 = candidateLight[4 * candidateId + 2].w;
  let transmittanceBefore1 = candidateLight[4 * candidateId + 3].w;
  var lightAfter0 = vec3f(0.0);
  var lightBefore0 = vec3f(0.0);
  var lightAfter1 = vec3f(0.0);
  var lightBefore1 = vec3f(0.0);
  if ((candidate.block & 1) == 0) {
    for (var shift = -1; shift <= 1; shift++) {
      let parentRise = 2 * rise + shift;
      let weight = mergeWeight(parentWidth, parentRise, shift);
      if (weight == 0.0) {
        continue;
      }
      let parent = findCandidate(
        candidate.segment,
        candidate.orientation,
        candidate.level + 1,
        candidate.block / 2,
        parentRise,
        candidate.row
      );
      if (parent < 0) {
        continue;
      }
      let parentAfter0 = candidateLight[4 * parent].xyz;
      let parentAfter1 = candidateLight[4 * parent + 2].xyz;
      lightAfter0 += weight * parentAfter0;
      lightBefore0 += weight * candidateLight[4 * parent + 1].xyz;
      lightAfter1 += weight * parentAfter1;
      lightBefore1 += weight * candidateLight[4 * parent + 3].xyz;
      let seedLight = transmittanceAfter0 * parentAfter0 + transmittanceAfter1 * parentAfter1;
      if (any(seedLight != vec3f(0.0))) {
        addSeed(candidate.level, candidate.block + 1, parentRise - rise, candidate.row + rise, 3, weight * seedLight);
      }
    }
  } else {
    for (var shift = -1; shift <= 1; shift++) {
      let parentRise = 2 * rise + shift;
      let weight = mergeWeight(parentWidth, parentRise, shift);
      if (weight == 0.0) {
        continue;
      }
      let start = candidate.row - (parentRise - rise);
      let parent = findCandidate(
        candidate.segment,
        candidate.orientation,
        candidate.level + 1,
        candidate.block / 2,
        parentRise,
        start
      );
      if (parent < 0) {
        continue;
      }
      let parentBefore0 = candidateLight[4 * parent + 1].xyz;
      let parentBefore1 = candidateLight[4 * parent + 3].xyz;
      lightAfter0 += weight * candidateLight[4 * parent].xyz;
      lightBefore0 += weight * parentBefore0;
      lightAfter1 += weight * candidateLight[4 * parent + 2].xyz;
      lightBefore1 += weight * parentBefore1;
      let seedLight = transmittanceBefore0 * parentBefore0 + transmittanceBefore1 * parentBefore1;
      if (any(seedLight != vec3f(0.0))) {
        addSeed(candidate.level, candidate.block - 1, parentRise - rise, start, 0, weight * seedLight);
      }
    }
  }
  candidateLight[4 * candidateId] = vec4f(lightAfter0, transmittanceAfter0);
  candidateLight[4 * candidateId + 1] = vec4f(lightBefore0, transmittanceBefore0);
  candidateLight[4 * candidateId + 2] = vec4f(lightAfter1, transmittanceAfter1);
  candidateLight[4 * candidateId + 3] = vec4f(lightBefore1, transmittanceBefore1);
}`;
