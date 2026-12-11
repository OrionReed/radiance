import { TOUCH, WORKGROUP, common } from './header';
import { faceCode } from './faces';
import { adjointCode, sourceCode, tableCode } from './table';

const bounceCode = /* wgsl */ `
fn unpackRgb(packed: vec2u) -> vec3f {
  return vec3f(unpack2x16float(packed.x), unpack2x16float(packed.y).x);
}
fn bounceGather(entry: i32) -> vec4f {
  var gathered = vec4f(unpackRgb(sourceTerm[entry]), 0.0);
  let landing = landingNode[entry];
  if ((landing.z & 1) != 0) {
    let landingWeight = landingWeights[entry];
    let pathTransmittance = bitcast<f32>(landing.w);
    let cellWeights = unpack2x16float(landingWeight.x);
    let weight00 = (1.0 - cellWeights.x) * (1.0 - cellWeights.y);
    let weight01 = (1.0 - cellWeights.x) * cellWeights.y;
    let weight10 = cellWeights.x * (1.0 - cellWeights.y);
    let weight11 = cellWeights.x * cellWeights.y;
    let vNodes = i32(landingWeight.w & 65535u);
    let linkedVNodes = i32(landingWeight.w >> 16u);
    let copyCode = (landing.z >> 6u) & 3;
    let mask = select(
      vec4f(f32(copyCode == 1), f32(copyCode == 2), f32(copyCode == 3), f32(copyCode == 2)),
      vec4f(1.0),
      copyCode == 0
    );
    if ((landing.z & 256) != 0) {
      let rgbWeights = landingRgb[entry];
      let middleA = unpack2x16float(landingWeight.z);
      let middleB = unpack2x16float(rgbWeights.z);
      let reflectance0 = pathTransmittance * vec3f(unpack2x16float(landingWeight.y), middleA.x);
      let reflectance1 = pathTransmittance * vec3f(middleA.y, unpack2x16float(rgbWeights.x));
      let transmittance0 = pathTransmittance * vec3f(unpack2x16float(rgbWeights.y), middleB.x);
      let transmittance1 = pathTransmittance * vec3f(middleB.y, unpack2x16float(rgbWeights.w));
      if ((landing.z & 2) != 0) {
        let base = landing.x;
        gathered += vec4f(reflectance0, reflectance0.y)
        * (weight00 * readIncoming(base) + weight10 * readIncoming(base + vNodes))
        + vec4f(reflectance1, reflectance1.y)
        * (weight01 * readIncoming(base - 1) + weight11 * readIncoming(base + vNodes - 1));
      }
      if ((landing.z & 4) != 0) {
        let tStep = select(linkedVNodes, -linkedVNodes, (landing.z & 8) != 0);
        let vStep = select(-1, 1, (landing.z & 16) != 0);
        let channelStride = landing.z >> 9u;
        if (channelStride == 0) {
          let base = landing.y;
          gathered += vec4f(transmittance0, transmittance0.y)
          * (weight00 * readIncoming(base) + weight10 * readIncoming(base + tStep))
          + vec4f(transmittance1, transmittance1.y)
          * (weight01 * readIncoming(base + vStep) + weight11 * readIncoming(base + tStep + vStep));
        }
        else {
          for (var c = 0; c < 3; c++) {
            let base = landing.y + c * channelStride;
            let lane = vec4f(f32(c == 0), f32(c == 1), f32(c == 2), f32(c == 1));
            gathered += lane
            * (
              transmittance0[c]
                * (weight00 * readIncoming(base) + weight10 * readIncoming(base + tStep))
                + transmittance1[c]
                * (weight01 * readIncoming(base + vStep) + weight11 * readIncoming(base + tStep + vStep))
            );
          }
        }
      }
    } else {
      if ((landing.z & 2) != 0) {
        let pair = pathTransmittance * unpack2x16float(landingWeight.y);
        let base = landing.x;
        gathered += mask
        * (
          pair.x
            * (weight00 * readIncoming(base) + weight10 * readIncoming(base + vNodes))
            + pair.y
            * (weight01 * readIncoming(base - 1) + weight11 * readIncoming(base + vNodes - 1))
        );
      }
      if ((landing.z & 4) != 0) {
        let pair = pathTransmittance * unpack2x16float(landingWeight.z);
        let base = landing.y;
        let tStep = select(linkedVNodes, -linkedVNodes, (landing.z & 8) != 0);
        let vStep = select(-1, 1, (landing.z & 16) != 0);
        gathered += mask
        * (
          pair.x
            * (weight00 * readIncoming(base) + weight10 * readIncoming(base + tStep))
            + pair.y
            * (weight01 * readIncoming(base + vStep) + weight11 * readIncoming(base + tStep + vStep))
        );
      }
    }
  }
  return gathered;
}`;

export const bounceShader = (N: number, closeBounces: boolean) => /* wgsl */ `
${common(N)}
const CLOSE_BOUNCES: bool = ${closeBounces};
@group(0) @binding(5) var<storage, read> sourceTerm: array<vec2u>;
@group(0) @binding(6) var<storage, read> landingNode: array<vec4i>;
@group(0) @binding(7) var<storage, read> landingWeights: array<vec4u>;
@group(0) @binding(34) var<storage, read> landingRgb: array<vec4u>;
@group(0) @binding(11) var<storage, read_write> incomingWrite: array<vec2u>;
fn readIncoming(entry: i32) -> vec4f {
  let packed = incomingWrite[entry];
  let high = unpack2x16float(packed.y);
  return vec4f(unpack2x16float(packed.x), high.x, select(0.0, high.y, CLOSE_BOUNCES));
}
${bounceCode}
@compute @workgroup_size(${WORKGROUP})
fn bounce(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groups));
  if (entry >= params.entryCount) {
    return;
  }
  let gathered = bounceGather(entry);
  incomingWrite[entry] = vec2u(
    pack2x16float(gathered.rg),
    pack2x16float(vec2f(gathered.b, select(0.0, gathered.w, CLOSE_BOUNCES)))
  );
}`;

const litCode = (threshold: number) => /* wgsl */ `
const LIT_THRESHOLD: f32 = ${threshold.toExponential(3)};
fn unpack4(packed: vec2u) -> vec4f {
  return vec4f(unpack2x16float(packed.x), unpack2x16float(packed.y));
}
fn isLit(light: vec3f) -> bool {
  return dot(light, vec3f(0.3, 0.4, 0.3)) > LIT_THRESHOLD;
}`;

export const residualShader = (N: number, threshold: number) => /* wgsl */ `
${common(N)}
${litCode(threshold)}
@group(0) @binding(5) var<storage, read> sourceTerm: array<vec2u>;
@group(0) @binding(6) var<storage, read> landingNode: array<vec4i>;
@group(0) @binding(7) var<storage, read> landingWeights: array<vec4u>;
@group(0) @binding(34) var<storage, read> landingRgb: array<vec4u>;
@group(0) @binding(10) var<storage, read> incoming: array<vec2u>;
@group(0) @binding(11) var<storage, read_write> sums: array<vec4f>;
var<workgroup> reduction: array<vec4f, ${WORKGROUP}>;
fn readIncoming(entry: i32) -> vec4f {
  let light = unpack4(incoming[entry]);
  return vec4f(light.xyz, select(0.0, light.w, isLit(light.xyz)));
}
${bounceCode}
@compute @workgroup_size(${WORKGROUP})
fn residual(
  @builtin(global_invocation_id) globalId: vec3u,
  @builtin(num_workgroups) groups: vec3u,
  @builtin(local_invocation_index) lane: u32,
  @builtin(workgroup_id) groupId: vec3u
) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groups));
  var contrib = vec4f(0.0);
  if (entry < params.entryCount) {
    let gathered = bounceGather(entry);
    let current = readIncoming(entry);
    let measure = unpack2x16float(sourceTerm[entry].y).y;
    contrib = measure * vec4f(gathered.xyz - current.xyz, current.w - gathered.w);
  }
  reduction[lane] = contrib;
  workgroupBarrier();
  for (var k = ${WORKGROUP / 2}u; k > 0u; k >>= 1u) {
    if (lane < k) {
      reduction[lane] += reduction[lane + k];
    }
    workgroupBarrier();
  }
  let groupIndex = groupId.x + groupId.y * groups.x;
  if (lane == 0u && i32(groupIndex) * ${WORKGROUP} < params.entryCount) {
    sums[2u + groupIndex] = reduction[0];
  }
}`;

export const sumShader = (N: number) => /* wgsl */ `
${common(N)}
@group(0) @binding(11) var<storage, read_write> sums: array<vec4f>;
var<workgroup> reduction: array<vec4f, ${WORKGROUP}>;
@compute @workgroup_size(${WORKGROUP})
fn sum(@builtin(local_invocation_index) lane: u32) {
  ${TOUCH}
  let groupCount = (params.entryCount + ${WORKGROUP - 1}) / ${WORKGROUP};
  var total = vec4f(0.0);
  for (var k = i32(lane); k < groupCount; k += ${WORKGROUP}) {
    total += sums[2 + k];
  }
  reduction[lane] = total;
  workgroupBarrier();
  for (var k = ${WORKGROUP / 2}u; k > 0u; k >>= 1u) {
    if (lane < k) {
      reduction[lane] += reduction[lane + k];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let reduced = reduction[0];
    sums[0] = vec4f(select(vec3f(0.0), max(reduced.xyz / reduced.w, vec3f(0.0)), reduced.w > 1e-12), reduced.w);
    sums[1] = reduced;
  }
}`;

export const applyShader = (N: number, threshold: number) => /* wgsl */ `
${common(N)}
${faceCode()}
${tableCode}
${litCode(threshold)}
@group(0) @binding(11) var<storage, read_write> incomingWrite: array<vec2u>;
@group(0) @binding(10) var<storage, read> sums: array<vec4f>;
@compute @workgroup_size(${WORKGROUP})
fn apply(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groups));
  if (entry >= params.entryCount) {
    return;
  }
  let current = unpack4(incomingWrite[entry]);
  let address = entryAddress(entry);
  var mask = vec3f(1.0);
  var reference = current;
  if (copyCount(address[1], address[2]) == 3) {
    mask = channelMask(address[0]);
    reference = unpack4(
      incomingWrite[entry + (1 - address[0]) * faces[address[1]].tNodes * faces[address[1]].sides[address[2]].vNodes]
    );
  }
  if (!isLit(reference.xyz)) {
    return;
  }
  let updated = current.xyz + mask * sums[0].xyz * reference.w;
  incomingWrite[entry] = vec2u(pack2x16float(updated.xy), pack2x16float(vec2f(updated.z, current.w)));
}`;

const ADJOINT_LIGHT =
  'vec3f(f32(adjointAccumulator[8 * entry]), f32(adjointAccumulator[8 * entry + 1]), ' +
  'f32(adjointAccumulator[8 * entry + 2])) / (SEED_SCALE * cellMeasure(face, side, channel))';

export const landingSourceShader = (N: number, adjointGather: boolean) => /* wgsl */ `
${common(N)}
${faceCode()}
${tableCode}
${sourceCode}
${adjointGather ? adjointCode : 'fn adjointSource(entry: i32) -> vec3f { return vec3f(0.0); }'}
@group(0) @binding(6) var<storage, read> landingNode: array<vec4i>;
@group(0) @binding(7) var<storage, read> landingWeights: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> sourceTerm: array<vec2u>;
@group(0) @binding(11) var<storage, read_write> incomingWrite: array<vec2u>;
fn addToSource(packed: vec2u, light: vec3f) -> vec2u {
  let low = unpack2x16float(packed.x);
  let high = unpack2x16float(packed.y);
  return vec2u(
    pack2x16float(low + light.xy),
    (pack2x16float(vec2f(high.x + light.z, 0.0)) & 0xffffu) | (packed.y & 0xffff0000u)
  );
}
@compute @workgroup_size(${WORKGROUP})
fn landingSource(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groups: vec3u) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groups));
  if (entry >= params.entryCount) {
    return;
  }
  let address = entryAddress(entry);
  let face = address[1];
  let side = address[2];
  let channel = select(1, address[0], copyCount(face, side) == 3);
  var light = ${adjointGather ? ADJOINT_LIGHT : 'vec3f(0.0)'};
  let landing = landingNode[entry];
  if ((landing.z & 1) != 0) {
    let mirrorAddress = entryAddress(landing.x);
    let mirrorFace = mirrorAddress[1];
    let mirrorSide = mirrorAddress[2];
    let vNodes = faces[mirrorFace].sides[mirrorSide].vNodes;
    let mirrorV = mirrorAddress[4];
    let node00 = landing.x - mirrorV + (vNodes - 1 - mirrorV);
    let cellWeights = unpack2x16float(landingWeights[entry].x);
    let copyCode = (landing.z >> 6u) & 3;
    let mask = select(channelMask(copyCode - 1), vec3f(1.0), copyCode == 0);
    let source00 = sourceOf(node00, mirrorFace, mirrorSide) + adjointSource(node00);
    let source01 = sourceOf(node00 + 1, mirrorFace, mirrorSide) + adjointSource(node00 + 1);
    let source10 = sourceOf(node00 + vNodes, mirrorFace, mirrorSide) + adjointSource(node00 + vNodes);
    let source11 = sourceOf(node00 + vNodes + 1, mirrorFace, mirrorSide) + adjointSource(node00 + vNodes + 1);
    light += bitcast<f32>(landing.w)
    * mask
    * (
      (1.0 - cellWeights.x)
        * ((1.0 - cellWeights.y) * source00 + cellWeights.y * source01)
        + cellWeights.x
        * ((1.0 - cellWeights.y) * source10 + cellWeights.y * source11)
    );
  }
  if (all(light == vec3f(0.0))) {
    return;
  }
  sourceTerm[entry] = addToSource(sourceTerm[entry], light);
  incomingWrite[entry] = addToSource(incomingWrite[entry], light);
}`;
