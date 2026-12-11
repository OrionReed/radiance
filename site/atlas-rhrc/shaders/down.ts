import { TOUCH, WORKGROUP, common } from './header';
import { faceCode } from './faces';
import { baseRayCode, baseRayGeometry, baseRayMapCode } from './base-rays';
import { downStateCode, seedCode, weightOffsetsCode, weightTable } from './weights';

export const topShader = (N: number) => /* wgsl */ `
${common(N)}
@group(0) @binding(4) var<storage, read_write> downStateOut: array<u32>;
@group(0) @binding(14) var<storage, read_write> seeds: array<i32>;
@group(0) @binding(12) var<storage, read> weights: array<f32>;
@group(0) @binding(13) var<storage, read> seedMask: array<u32>;
${seedCode}
${weightOffsetsCode(N)}
${downStateCode('downStateOut', true)}
@compute @workgroup_size(${WORKGROUP})
fn top(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let thread = i32(threadIndex(globalId, groups));
  if (thread >= i32(params.count)) {
    return;
  }
  let rise = thread / ROWS - N;
  var seed = takeSeed(seedOffset(LOG_N) + thread);
  seed.weight += weights[rise + N];
  store_downStateOut(thread, seed);
}`;

export const downShader = (N: number) => /* wgsl */ `
${common(N)}
${baseRayCode}
${baseRayMapCode}
@group(0) @binding(2) var<storage, read> rays: array<vec4u>;
@group(0) @binding(3) var<storage, read> downStateIn: array<u32>;
@group(0) @binding(4) var<storage, read_write> downStateOut: array<u32>;
@group(0) @binding(14) var<storage, read_write> seeds: array<i32>;
@group(0) @binding(13) var<storage, read> seedMask: array<u32>;
@group(0) @binding(12) var<storage, read> weights: array<f32>;
${seedCode}
${weightOffsetsCode(N)}
${downStateCode('downStateIn', false)}
${downStateCode('downStateOut', true)}
fn rayAt(width: i32, level: i32, block: i32, rise: i32, row: i32) -> Ray {
  if (width == 1) {
    return baseRayWithCuts(params.orientation, block, rise, row);
  }
  return unpackRay(rays[params.orientation * RAY_TOTAL + rayOffset(level) + raySlot(width, block, rise, row)]);
}
@compute @workgroup_size(${WORKGROUP})
fn down(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let thread = threadIndex(globalId, groups);
  if (thread >= params.count) {
    return;
  }
  let width = params.length;
  let parentWidth = 2 * width;
  let level = i32(firstTrailingBit(u32(width)));
  let row = i32(thread) % ROWS;
  let rest = i32(thread) / ROWS;
  let childRise = rest % (2 * width + 1) - width;
  let block = rest / (2 * width + 1);
  var leftwardSum = vec3f(0.0);
  var rightwardSum = vec3f(0.0);
  var weightSum = 0.0;
  if ((block & 1) == 0) {
    for (var shift = -1; shift <= 1; shift++) {
      let parentRise = 2 * childRise + shift;
      let mergeShare = mergeWeight(parentWidth, parentRise, shift);
      if (mergeShare == 0.0) {
        continue;
      }
      let rightNeighbour = rayAt(width, level, block + 1, parentRise - childRise, wrapRow(row + childRise));
      let parent = load_downStateIn(raySlot(parentWidth, block / 2, parentRise, row), level + 1, parentRise);
      leftwardSum += mergeShare
        * (parent.weight * rightNeighbour.backward + rightNeighbour.transmittance * parent.leftward);
      rightwardSum += mergeShare * parent.rightward;
      weightSum += mergeShare * parent.weight;
    }
  } else {
    for (var shift = -1; shift <= 1; shift++) {
      let parentRise = 2 * childRise + shift;
      let mergeShare = mergeWeight(parentWidth, parentRise, shift);
      if (mergeShare == 0.0) {
        continue;
      }
      let start = wrapRow(row - (parentRise - childRise));
      let leftNeighbour = rayAt(width, level, block - 1, parentRise - childRise, start);
      let parent = load_downStateIn(raySlot(parentWidth, block / 2, parentRise, start), level + 1, parentRise);
      leftwardSum += mergeShare * parent.leftward;
      rightwardSum += mergeShare
        * (parent.weight * leftNeighbour.forward + leftNeighbour.transmittance * parent.rightward);
      weightSum += mergeShare * parent.weight;
    }
  }
  let seed = takeSeed(seedOffset(level) + i32(thread));
  store_downStateOut(
    i32(thread),
    DownState(leftwardSum + seed.leftward, rightwardSum + seed.rightward, weightSum + seed.weight)
  );
}`;

export const pixelShader = (N: number) => /* wgsl */ `
${common(N)}
${baseRayCode}
${baseRayMapCode}
${baseRayGeometry}
@group(0) @binding(3) var<storage, read> downState: array<u32>;
${downStateCode('downState', false, weightTable(N).slice(2 * N + 1, 2 * N + 4))}
@group(0) @binding(25) var<storage, read> slopes: array<vec4f>;
@group(0) @binding(26) var<storage, read_write> axis: array<vec4f>;
@group(0) @binding(27) var<storage, read_write> fluence: array<vec4f>;
@group(0) @binding(28) var<storage, read> indexMap: array<vec4f>;
@group(0) @binding(21) var<storage, read> candidateLight: array<vec4f>;
fn mediumEntered(slot: i32, cut: i32) -> vec3f {
  let cutInfo = slots[SLOT_SIZE * slot + 4 + 2 * cut];
  return vec3f(unpack2x16float(bitcast<u32>(cutInfo.z)), unpack2x16float(bitcast<u32>(cutInfo.w)).x);
}
fn mediumLeft(slot: i32, cut: i32) -> vec3f {
  let cutInfo = slots[SLOT_SIZE * slot + 4 + 2 * cut];
  return vec3f(
    unpack2x16float(bitcast<u32>(cutInfo.w)).y,
    unpack2x16float(bitcast<u32>(slots[SLOT_SIZE * slot + 9][cut]))
  );
}
fn indexAtMidpoint(orientation: i32, column: i32, rise: i32, row: i32) -> vec3f {
  let clampedRow = clamp(row, 0, N - 1);
  var refractiveIndex = indexMap[select(column * N + clampedRow, clampedRow * N + column, orientation == 1)].xyz;
  if (rise == 0) {
    return refractiveIndex;
  }
  let slot = slotOf(1 - orientation, clampedRow, 0, column);
  if (slot < 0) {
    return refractiveIndex;
  }
  let cutCount = i32(bitcast<u32>(slots[SLOT_SIZE * slot].y));
  if (rise > 0) {
    for (var k = 0; k < cutCount; k++) {
      let entered = mediumEntered(slot, k);
      if (slots[SLOT_SIZE * slot + 3 + 2 * k].y > 0.5 && entered.y > 0.0) {
        refractiveIndex = entered;
      }
    }
  }
  else {
    for (var k = cutCount - 1; k >= 0; k--) {
      let left = mediumLeft(slot, k);
      if (slots[SLOT_SIZE * slot + 3 + 2 * k].y < 0.5 && left.y > 0.0) {
        refractiveIndex = left;
      }
    }
  }
  return refractiveIndex;
}
fn cutRayFluence(orientation: i32, column: i32, rise: i32, row: i32, slot: i32, state: DownState, half: i32) -> vec3f {
  let cutCount = i32(bitcast<u32>(slots[SLOT_SIZE * slot].y));
  var cutAt: array<f32, 3>;
  var cutWeight: array<f32, 3>;
  var cutTransmittance: array<f32, 3>;
  var lightAfterCut: array<vec3f, 3>;
  var lightBeforeCut: array<vec3f, 3>;
  var indexIn: array<vec3f, 3>;
  var indexOut: array<vec3f, 3>;
  var refracts: array<bool, 3>;
  for (var k = 0; k < cutCount; k++) {
    let cutWord = slots[SLOT_SIZE * slot + 3 + 2 * k];
    cutAt[k] = cutWord.y;
    cutWeight[k] = cutWord.z;
    cutTransmittance[k] = cutWord.w;
    let cutInfo = slots[SLOT_SIZE * slot + 4 + 2 * k];
    let candidate = bitcast<i32>(cutInfo.x);
    let lane = 2 * i32(cutInfo.y);
    lightAfterCut[k] = candidateLight[4 * candidate + lane].xyz;
    lightBeforeCut[k] = candidateLight[4 * candidate + lane + 1].xyz;
    indexIn[k] = mediumEntered(slot, k);
    indexOut[k] = mediumLeft(slot, k);
    refracts[k] = indexIn[k].y > 0.0;
  }
  let intervals = intervalsOf(cutAt, cutCount);
  var intervalIndex: array<vec3f, 5>;
  let midIndex = indexAtMidpoint(orientation, column, rise, row);
  var middleInterval = 0;
  for (var j = 0; j < intervals.count; j++) {
    if (intervals.bounds[j] < 0.5) {
      middleInterval = j;
    }
  }
  var rightIndex = midIndex;
  for (var j = middleInterval + 1; j < intervals.count; j++) {
    let k = intervals.cut[j - 1];
    if (k >= 0 && refracts[k]) {
      rightIndex = indexIn[k];
    }
    intervalIndex[j] = rightIndex;
  }
  var leftIndex = midIndex;
  for (var j = middleInterval; j >= 0; j--) {
    intervalIndex[j] = leftIndex;
    let k = select(-1, intervals.cut[j - 1], j > 0);
    if (k >= 0 && refracts[k]) {
      leftIndex = indexOut[k];
    }
  }
  let chord = select(CHORD_FLAT, CHORD_DIAGONAL, rise != 0);
  var intervalTransmittance: array<f32, 5>;
  var intervalLight: array<vec3f, 5>;
  var effectiveLength: array<f32, 5>;
  var selfLight: array<vec3f, 5>;
  var inRightward: array<vec3f, 5>;
  var inLeftward: array<vec3f, 5>;
  for (var j = 0; j < intervals.count; j++) {
    let sourceRow = select(row, wrapRow(row + rise), intervals.half[j] == 1);
    let medium = pixelSource(orientation, column, sourceRow);
    let pathLength = (intervals.bounds[j + 1] - intervals.bounds[j]) * chord;
    let intervalRay = mediumRay(medium, pathLength);
    let opticalDepth = medium.w * pathLength;
    let meanLength = select(
      pathLength * (1.0 - 0.5 * opticalDepth),
      (1.0 - intervalRay.transmittance) / max(medium.w, 1e-30),
      opticalDepth > 1e-5
    );
    intervalTransmittance[j] = intervalRay.transmittance;
    intervalLight[j] = intervalRay.forward;
    effectiveLength[j] = meanLength;
    selfLight[j] = 2.0 * medium.rgb * (pathLength - meanLength);
  }
  var running = state.rightward;
  for (var j = 0; j < intervals.count; j++) {
    inRightward[j] = running;
    running = state.weight * intervalLight[j] + intervalTransmittance[j] * running;
    let k = intervals.cut[j];
    if (k >= 0) {
      running = (1.0 - cutWeight[k] * (1.0 - cutTransmittance[k])) * running + cutWeight[k] * lightAfterCut[k];
    }
  }
  running = state.leftward;
  for (var j = intervals.count - 1; j >= 0; j--) {
    inLeftward[j] = running;
    running = state.weight * intervalLight[j] + intervalTransmittance[j] * running;
    if (j > 0) {
      let k = intervals.cut[j - 1];
      if (k >= 0) {
        running = (1.0 - cutWeight[k] * (1.0 - cutTransmittance[k])) * running + cutWeight[k] * lightBeforeCut[k];
      }
    }
  }
  let links = slots[SLOT_SIZE * slot + 10 + 2 * half];
  let hasOverlap = bitcast<u32>(links.w) != UNOWNED_BITS;
  var overlapInfo = vec4f(0.0);
  var overlapIndex0 = vec3f(0.0);
  var overlapIndex1 = vec3f(0.0);
  var overlapLight0 = vec3f(0.0);
  var overlapLight1 = vec3f(0.0);
  if (hasOverlap) {
    overlapInfo = slots[SLOT_SIZE * slot + 11 + 2 * half];
    overlapIndex0 = vec3f(unpack2x16float(bitcast<u32>(overlapInfo.y)), unpack2x16float(bitcast<u32>(overlapInfo.z)).x);
    overlapIndex1 = vec3f(unpack2x16float(bitcast<u32>(overlapInfo.z)).y, unpack2x16float(bitcast<u32>(overlapInfo.w)));
    let overlapId = bitcast<i32>(links.x);
    overlapLight0 = candidateLight[4 * overlapId].xyz + candidateLight[4 * overlapId + 3].xyz;
    overlapLight1 = candidateLight[4 * overlapId + 2].xyz + candidateLight[4 * overlapId + 1].xyz;
  }
  var total = vec3f(0.0);
  for (var j = 0; j < intervals.count; j++) {
    if (intervals.half[j] != half) {
      continue;
    }
    var contribution = intervalIndex[j]
      * ((inRightward[j] + inLeftward[j]) * effectiveLength[j] + state.weight * selfLight[j]);
    if (hasOverlap) {
      let overlapSide = (bitcast<u32>(overlapInfo.x) >> u32(j)) & 1u;
      let overlapWeight = select(links.y, 1.0 - links.y, overlapSide == 1u);
      var index = select(overlapIndex1, overlapIndex0, overlapSide == 1u);
      if (index.y <= 0.0) {
        index = intervalIndex[j];
      }
      contribution = (1.0 - overlapWeight)
        * contribution
        + overlapWeight
        * index
        * (intervals.bounds[j + 1] - intervals.bounds[j])
        * chord
        * select(overlapLight1, overlapLight0, overlapSide == 1u);
    }
    total += contribution;
  }
  return total;
}
@compute @workgroup_size(${WORKGROUP})
fn pixels(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let thread = threadIndex(globalId, groups);
  if (thread >= params.count) {
    return;
  }
  let orientation = params.orientation;
  let column = i32(thread) / N;
  let row = i32(thread) % N;
  var total = vec3f(0.0);
  for (var rise = -1; rise <= 1; rise++) {
    let state = load_downState(raySlot(1, column, rise, row), 0, rise);
    let slopeTerms = slopes[((orientation * 2 + abs(rise)) * N + column) * N + row];
    let slot = slotOf(orientation, column, rise, row);
    if (slot < 0) {
      let next = halfPixel(orientation, column, abs(rise), wrapRow(row + rise));
      total += indexAtMidpoint(orientation, column, rise, row)
        * (
          (state.weight * next.rgb + next.w * state.leftward + state.rightward)
            * slopeTerms.x
            + 0.5
            * state.weight
            * slopeTerms.yzw
        );
    } else {
      total += cutRayFluence(orientation, column, rise, row, slot, state, 0);
    }
    let start = wrapRow(row - rise);
    let startState = load_downState(raySlot(1, column, rise, start), 0, rise);
    let startSlot = slotOf(orientation, column, rise, start);
    if (startSlot < 0) {
      let before = halfPixel(orientation, column, abs(rise), start);
      total += indexAtMidpoint(orientation, column, rise, start)
        * (
          (startState.leftward + startState.weight * before.rgb + before.w * startState.rightward)
            * slopeTerms.x
            + 0.5
            * startState.weight
            * slopeTerms.yzw
        );
    } else {
      total += cutRayFluence(orientation, column, rise, start, startSlot, startState, 1);
    }
  }
  if (orientation == 0) {
    axis[column * N + row] = vec4f(total, 0.0);
    return;
  }
  let pixel = row * N + column;
  let fluenceRgb = 0.5 * (axis[pixel].xyz + total);
  fluence[pixel] = vec4f(fluenceRgb, dot(fluenceRgb, vec3f(0.2126, 0.7152, 0.0722)));
}`;

export const indexMapShader = (N: number) => /* wgsl */ `
${common(N)}
${faceCode()}
@group(0) @binding(28) var<storage, read_write> indexMap: array<vec4f>;
@compute @workgroup_size(${WORKGROUP})
fn buildIndexMap(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let pixel = i32(threadIndex(globalId, groups));
  if (pixel >= N * N) {
    return;
  }
  let point = vec2f(f32(pixel / N) + 0.5, f32(pixel % N) + 0.5);
  let direction = normalize(vec2f(1.0, 0.0137));
  var best = vec2f(1e9, -1.0);
  for (var face = 0; face < params.faceCount; face++) {
    if (((faces[face].sides[0].mode | faces[face].sides[1].mode) & 4) != 0) {
      best = hitFace(face, point, direction, 0.0, best, -1);
    }
  }
  var refractiveIndex = vec3f(1.0);
  if (best.y >= 0.0) {
    let face = i32(best.y);
    let hitPoint = point + best.x * direction;
    refractiveIndex = faces[face].sides[sideOf(face, hitPoint, -direction)].index.xyz;
  }
  indexMap[pixel] = vec4f(refractiveIndex, 0.0);
}`;
