import { TOUCH, WORKGROUP, common } from './header';
import { candidateCode } from './faces';
import { baseRayCode, baseRayMapCode } from './base-rays';

export const upShader = (N: number) => /* wgsl */ `
${common(N)}
${baseRayCode}
${baseRayMapCode}
@group(0) @binding(2) var<storage, read_write> rays: array<vec4u>;
fn childRay(width: i32, level: i32, block: i32, rise: i32, row: i32) -> Ray {
  if (width == 1) {
    return baseRayWithCuts(params.orientation, block, rise, row);
  }
  return unpackRay(rays[params.orientation * RAY_TOTAL + rayOffset(level) + raySlot(width, block, rise, row)]);
}
@compute @workgroup_size(${WORKGROUP})
fn up(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let thread = threadIndex(globalId, groups);
  if (thread >= params.count) {
    return;
  }
  let width = params.length;
  let halfWidth = width / 2;
  let level = i32(firstTrailingBit(u32(width)));
  let row = i32(thread) % ROWS;
  let rest = i32(thread) / ROWS;
  let rise = rest % (2 * width + 1) - width;
  let block = rest / (2 * width + 1);
  var accumulated = Ray(vec3f(0.0), vec3f(0.0), 0.0);
  for (var k = -1; k <= 1; k++) {
    let weight = mergeWeight(width, rise, k);
    if (weight == 0.0) {
      continue;
    }
    let firstRise = (rise - k) / 2;
    let merged = over(
      childRay(halfWidth, level - 1, 2 * block, firstRise, row),
      childRay(halfWidth, level - 1, 2 * block + 1, rise - firstRise, wrapRow(row + firstRise))
    );
    accumulated = Ray(
      accumulated.forward + weight * merged.forward,
      accumulated.backward + weight * merged.backward,
      accumulated.transmittance + weight * merged.transmittance
    );
  }
  rays[params.orientation * RAY_TOTAL + rayOffset(level) + i32(thread)] = packRay(accumulated);
}`;

export const faceUpShader = (N: number) => /* wgsl */ `
${common(N)}
${baseRayCode}
${baseRayMapCode}
${candidateCode(true)}
@group(0) @binding(2) var<storage, read> rays: array<vec4u>;
fn childRayWithCuts(level: i32, block: i32, rise: i32, row: i32) -> Ray {
  if (level == 0) {
    return baseRayWithCuts(params.orientation, block, rise, row);
  }
  let width = 1 << u32(level);
  return unpackRay(rays[params.orientation * RAY_TOTAL + rayOffset(level) + raySlot(width, block, rise, row)]);
}
fn childTransmittance(level: i32, block: i32, rise: i32, row: i32) -> f32 {
  if (level == 0) {
    return baseRayWithCuts(params.orientation, block, rise, row).transmittance;
  }
  let width = 1 << u32(level);
  return bitcast<f32>(rays[params.orientation * RAY_TOTAL + rayOffset(level) + raySlot(width, block, rise, row)].w);
}
@compute @workgroup_size(${WORKGROUP})
fn faceUp(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let candidateId = candidateIndex(globalId, groups);
  if (candidateId < 0) {
    return;
  }
  let candidate = candidateAt(candidateId);
  let width = 1 << u32(candidate.level);
  let childLevel = candidate.level - 1;
  var transmittanceAfter = vec2f(0.0);
  var transmittanceBefore = vec2f(0.0);
  var lightAfter0 = vec3f(0.0);
  var lightBefore0 = vec3f(0.0);
  var lightAfter1 = vec3f(0.0);
  var lightBefore1 = vec3f(0.0);
  for (var shift = -1; shift <= 1; shift++) {
    let weight = mergeWeight(width, candidate.rise, shift);
    if (weight == 0.0) {
      continue;
    }
    let firstRise = (candidate.rise - shift) / 2;
    let leftCandidate = findCandidate(
      candidate.segment,
      candidate.orientation,
      childLevel,
      2 * candidate.block,
      firstRise,
      candidate.row
    );
    let rightCandidate = findCandidate(
      candidate.segment,
      candidate.orientation,
      childLevel,
      2 * candidate.block + 1,
      candidate.rise - firstRise,
      candidate.row + firstRise
    );
    if (leftCandidate < 0 && rightCandidate < 0) {
      continue;
    }
    var afterLeft = vec2f(0.0);
    var beforeLeft = vec2f(0.0);
    var afterRight = vec2f(0.0);
    var beforeRight = vec2f(0.0);
    if (leftCandidate >= 0) {
      afterLeft = vec2f(candidateLight[4 * leftCandidate].w, candidateLight[4 * leftCandidate + 2].w);
      beforeLeft = vec2f(candidateLight[4 * leftCandidate + 1].w, candidateLight[4 * leftCandidate + 3].w);
    }
    if (rightCandidate >= 0) {
      afterRight = vec2f(candidateLight[4 * rightCandidate].w, candidateLight[4 * rightCandidate + 2].w);
      beforeRight = vec2f(candidateLight[4 * rightCandidate + 1].w, candidateLight[4 * rightCandidate + 3].w);
    }
    var leftTransmittance = 1.0;
    var rightTransmittance = 1.0;
    if (ADJOINT_GATHER == 1) {
      var rightRay = Ray(vec3f(0.0), vec3f(0.0), 1.0);
      var leftRay = Ray(vec3f(0.0), vec3f(0.0), 1.0);
      if (any(afterLeft != vec2f(0.0))) {
        rightRay = childRayWithCuts(
          childLevel,
          2 * candidate.block + 1,
          candidate.rise - firstRise,
          wrapRow(candidate.row + firstRise)
        );
      }
      if (any(beforeRight != vec2f(0.0))) {
        leftRay = childRayWithCuts(childLevel, 2 * candidate.block, firstRise, wrapRow(candidate.row));
      }
      rightTransmittance = rightRay.transmittance;
      leftTransmittance = leftRay.transmittance;
      if (leftCandidate >= 0) {
        lightAfter0 += weight * (candidateLight[4 * leftCandidate].xyz + afterLeft.x * rightRay.backward);
        lightBefore0 += weight * candidateLight[4 * leftCandidate + 1].xyz;
        lightAfter1 += weight * (candidateLight[4 * leftCandidate + 2].xyz + afterLeft.y * rightRay.backward);
        lightBefore1 += weight * candidateLight[4 * leftCandidate + 3].xyz;
      }
      if (rightCandidate >= 0) {
        lightAfter0 += weight * candidateLight[4 * rightCandidate].xyz;
        lightBefore0 += weight * (candidateLight[4 * rightCandidate + 1].xyz + beforeRight.x * leftRay.forward);
        lightAfter1 += weight * candidateLight[4 * rightCandidate + 2].xyz;
        lightBefore1 += weight * (candidateLight[4 * rightCandidate + 3].xyz + beforeRight.y * leftRay.forward);
      }
    } else {
      if (any(afterLeft != vec2f(0.0))) {
        rightTransmittance = childTransmittance(
          childLevel,
          2 * candidate.block + 1,
          candidate.rise - firstRise,
          wrapRow(candidate.row + firstRise)
        );
      }
      if (any(beforeRight != vec2f(0.0))) {
        leftTransmittance = childTransmittance(childLevel, 2 * candidate.block, firstRise, wrapRow(candidate.row));
      }
    }
    transmittanceAfter += weight * (afterLeft * rightTransmittance + afterRight);
    transmittanceBefore += weight * (beforeLeft + leftTransmittance * beforeRight);
  }
  candidateLight[4 * candidateId] = vec4f(lightAfter0, transmittanceAfter.x);
  candidateLight[4 * candidateId + 1] = vec4f(lightBefore0, transmittanceBefore.x);
  candidateLight[4 * candidateId + 2] = vec4f(lightAfter1, transmittanceAfter.y);
  candidateLight[4 * candidateId + 3] = vec4f(lightBefore1, transmittanceBefore.y);
}`;
