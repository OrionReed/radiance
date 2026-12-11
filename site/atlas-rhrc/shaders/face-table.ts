import { TOUCH, WORKGROUP, common } from './header';
import { faceCode } from './faces';
import { baseRayCode } from './base-rays';
import { linkCode, tableCode } from './table';

const rayReadCode = /* wgsl */ `
fn rayTap(orientation: i32, level: i32, width: i32, block: i32, startRow: i32, endRow: i32) -> Ray {
  let rise = clamp(endRow - startRow, -width, width);
  if (width == 1) {
    return baseRay(orientation, block, rise, wrapRow(startRow));
  }
  return unpackRay(rays[orientation * RAY_TOTAL + rayOffset(level) + raySlot(width, block, rise, wrapRow(startRow))]);
}
fn lerpRay(first: Ray, second: Ray, weight: f32) -> Ray {
  return Ray(
    mix(first.forward, second.forward, weight),
    mix(first.backward, second.backward, weight),
    mix(first.transmittance, second.transmittance, weight)
  );
}
fn readBlock(orientation: i32, width: i32, block: i32, startY: f32, endY: f32) -> Ray {
  let level = i32(firstTrailingBit(u32(width)));
  let startFloor = floor(startY);
  let endFloor = floor(endY);
  let startFrac = startY - startFloor;
  let endFrac = endY - endFloor;
  let startRow = i32(startFloor);
  let endRow = i32(endFloor);
  return lerpRay(
    lerpRay(
      rayTap(orientation, level, width, block, startRow, endRow),
      rayTap(orientation, level, width, block, startRow, endRow + 1),
      endFrac
    ),
    lerpRay(
      rayTap(orientation, level, width, block, startRow + 1, endRow),
      rayTap(orientation, level, width, block, startRow + 1, endRow + 1),
      endFrac
    ),
    startFrac
  );
}
fn readPixel(orientation: i32, column: i32, rowY: f32, pathLength: f32) -> Ray {
  let pixelColumn = clamp(column, 0, N - 1);
  let row = clamp(i32(floor(rowY)), 0, N - 1);
  return mediumRay(scene[select(pixelColumn * N + row, row * N + pixelColumn, orientation == 1)], pathLength);
}
fn powerOfTwoBelow(value: i32) -> i32 {
  return 1 << firstLeadingBit(u32(value));
}
fn guardLength(slope: f32, tangent: vec2f) -> f32 {
  return min(f32(N), 1.5 * abs(tangent.x) / max(abs(tangent.y - slope * tangent.x), 1e-6) + 1.0);
}
fn gatherAlongRay(
  orientation: i32,
  startA: f32,
  startB: f32,
  endA: f32,
  endB: f32,
  guardStart: f32,
  guardEnd: f32
) -> Ray {
  let spanA = endA - startA;
  let slope = clamp((endB - startB) / max(spanA, 1e-9), -1.0, 1.0);
  let chord = CHORD_FLAT + (CHORD_DIAGONAL - CHORD_FLAT) * abs(slope);
  let firstColumn = i32(ceil(startA));
  let lastColumn = i32(floor(endA));
  let same = firstColumn > lastColumn;
  let headLength = select(f32(firstColumn) - startA, spanA, same);
  var ray = readPixel(orientation, i32(floor(startA)), startB + slope * headLength * 0.5, headLength * chord);
  if (same) {
    return ray;
  }
  let blocksStart = min(lastColumn, i32(ceil(startA + guardStart)));
  let blocksEnd = max(blocksStart, i32(floor(endA - guardEnd)));
  var j = firstColumn;
  loop {
    if (j >= blocksStart) {
      break;
    }
    ray = over(ray, readPixel(orientation, j, startB + slope * (f32(j) + 0.5 - startA), chord));
    j++;
  }
  loop {
    if (j >= blocksEnd) {
      break;
    }
    let width = min(select(j & -j, N, j == 0), powerOfTwoBelow(blocksEnd - j));
    let blockY = startB + slope * (f32(j) - startA) - 0.5;
    ray = over(ray, readBlock(orientation, width, j / width, blockY, blockY + slope * f32(width)));
    j += width;
  }
  loop {
    if (j >= lastColumn) {
      break;
    }
    ray = over(ray, readPixel(orientation, j, startB + slope * (f32(j) + 0.5 - startA), chord));
    j++;
  }
  let tailLength = endA - f32(lastColumn);
  return over(ray, readPixel(orientation, lastColumn, endB - slope * tailLength * 0.5, tailLength * chord));
}
fn transmittanceAlongRay(
  orientation: i32,
  startA: f32,
  startB: f32,
  endA: f32,
  endB: f32,
  guardStart: f32,
  guardEnd: f32
) -> f32 {
  let spanA = endA - startA;
  let slope = clamp((endB - startB) / max(spanA, 1e-9), -1.0, 1.0);
  let chord = CHORD_FLAT + (CHORD_DIAGONAL - CHORD_FLAT) * abs(slope);
  let firstColumn = i32(ceil(startA));
  let lastColumn = i32(floor(endA));
  let same = firstColumn > lastColumn;
  let headLength = select(f32(firstColumn) - startA, spanA, same);
  var transmittance = readPixel(
    orientation,
    i32(floor(startA)),
    startB + slope * headLength * 0.5,
    headLength * chord
  ).transmittance;
  if (same) {
    return transmittance;
  }
  let blocksStart = min(lastColumn, i32(ceil(startA + guardStart)));
  let blocksEnd = max(blocksStart, i32(floor(endA - guardEnd)));
  var j = firstColumn;
  loop {
    if (j >= blocksStart) {
      break;
    }
    transmittance *= readPixel(orientation, j, startB + slope * (f32(j) + 0.5 - startA), chord).transmittance;
    j++;
  }
  loop {
    if (j >= blocksEnd) {
      break;
    }
    let width = min(select(j & -j, N, j == 0), powerOfTwoBelow(blocksEnd - j));
    let blockY = startB + slope * (f32(j) - startA) - 0.5;
    transmittance *= readBlock(orientation, width, j / width, blockY, blockY + slope * f32(width)).transmittance;
    j += width;
  }
  loop {
    if (j >= lastColumn) {
      break;
    }
    transmittance *= readPixel(orientation, j, startB + slope * (f32(j) + 0.5 - startA), chord).transmittance;
    j++;
  }
  let tailLength = endA - f32(lastColumn);
  return transmittance
    * readPixel(orientation, lastColumn, endB - slope * tailLength * 0.5, tailLength * chord).transmittance;
}`;

export const faceTableShader = (N: number, closeBounces: boolean, adjointGather: boolean) => /* wgsl */ `
${common(N)}
const CLOSE_BOUNCES: bool = ${closeBounces};
${baseRayCode}
${faceCode()}
${tableCode}
@group(0) @binding(2) var<storage, read> rays: array<vec4u>;
@group(0) @binding(24) var<storage, read> scene: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> sourceTerm: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> landingNode: array<vec4i>;
@group(0) @binding(7) var<storage, read_write> landingWeights: array<vec4u>;
@group(0) @binding(8) var<storage, read_write> links: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> incomingWrite: array<vec2u>;
@group(0) @binding(34) var<storage, read_write> landingRgb: array<vec4u>;
var<private> closeSeedBits: u32;
var<private> measureBits: u32;
fn writeSource(entry: i32, packed: vec2u) {
  sourceTerm[entry] = vec2u(packed.x, packed.y | measureBits);
  incomingWrite[entry] = vec2u(packed.x, packed.y | closeSeedBits);
}
${rayReadCode}
${linkCode}
fn windowExit(point: vec2f, direction: vec2f) -> f32 {
  let size = f32(N);
  let exitX = select(
    select(1e30, -point.x / direction.x, direction.x < 0.0),
    (size - point.x) / direction.x,
    direction.x > 0.0
  );
  let exitY = select(
    select(1e30, -point.y / direction.y, direction.y < 0.0),
    (size - point.y) / direction.y,
    direction.y > 0.0
  );
  return max(min(exitX, exitY), 0.0);
}
const ADJOINT: bool = ${adjointGather};
fn lightBetween(point: vec2f, startTangent: vec2f, endPoint: vec2f, endFace: i32, direction: vec2f) -> Ray {
  let orientation = select(1, 0, abs(direction.x) >= abs(direction.y));
  let directionAxes = alongAxes(orientation, direction);
  let slope = directionAxes.y / directionAxes.x;
  let guardStart = guardLength(slope, alongAxes(orientation, startTangent));
  var guardEnd = 0.0;
  if (endFace >= 0) {
    guardEnd = guardLength(slope, alongAxes(orientation, tangentAt(endFace, endPoint)));
  }
  let startAxes = alongAxes(orientation, point);
  let endAxes = alongAxes(orientation, endPoint);
  let forwardOrder = endAxes.x >= startAxes.x;
  if (ADJOINT) {
    return Ray(
      vec3f(0.0),
      vec3f(0.0),
      select(
        transmittanceAlongRay(orientation, endAxes.x, endAxes.y, startAxes.x, startAxes.y, guardEnd, guardStart),
        transmittanceAlongRay(orientation, startAxes.x, startAxes.y, endAxes.x, endAxes.y, guardStart, guardEnd),
        forwardOrder
      )
    );
  }
  if (forwardOrder) {
    let along = gatherAlongRay(orientation, startAxes.x, startAxes.y, endAxes.x, endAxes.y, guardStart, guardEnd);
    return Ray(along.backward, along.backward, along.transmittance);
  }
  let along = gatherAlongRay(orientation, endAxes.x, endAxes.y, startAxes.x, startAxes.y, guardEnd, guardStart);
  return Ray(along.forward, along.forward, along.transmittance);
}
@compute @workgroup_size(${WORKGROUP})
fn faceTable(@builtin(global_invocation_id) globalId: vec3u, @builtin(num_workgroups) groupCount: vec3u) {
  ${TOUCH}
  let entry = i32(threadIndex(globalId, groupCount));
  if (entry >= params.entryCount) {
    return;
  }
  let address = entryAddress(entry);
  let copy = address[0];
  let face = address[1];
  let side = address[2];
  let tIndex = address[3];
  let vIndex = address[4];
  let sideData = faces[face].sides[side];
  let copies = copyCount(face, side);
  let channel = select(1, copy, copies == 3);
  closeSeedBits = select(0u, 0x3c000000u, CLOSE_BOUNCES && channel == 1);
  measureBits = select(
    0u,
    pack2x16float(vec2f(0.0, faces[face].length / f32(faces[face].tNodes))) & 0xffff0000u,
    CLOSE_BOUNCES
  );
  let linkedData = faces[sideData.linkedFace].sides[sideData.linkedSide];
  let ownLink = linkOfNode(min(copy, copies - 1), face, side, tIndex, vIndex, channel);
  let straight = sideData.mode == 0 && sideData.linkedFace == face;
  links[entry] = vec4f(
    bitcast<f32>(ownLink.mirrorEntry),
    bitcast<f32>(ownLink.otherEntry),
    ownLink.reflect,
    select(ownLink.transmit, ownLink.transmit - sideData.transmit, straight)
  );
  if (
    (copies == 1 && (differsPerChannel(face, side) || copyCount(sideData.linkedFace, sideData.linkedSide) == 3))
      || (copies == 3 && copyCount(sideData.linkedFace, sideData.linkedSide) == 1)
  ) {
    links[entry].z = -2.0;
  }
  writeSource(entry, vec2u(0u));
  landingNode[entry] = vec4i(0);
  landingWeights[entry] = vec4u(0u);
  let transverse = vOfNode(face, side, vIndex);
  let refractiveIndex = sideData.index[channel];
  if (abs(transverse) >= refractiveIndex) {
    return;
  }
  let sine = transverse / refractiveIndex;
  let point = pointAt(face, (f32(tIndex) + 0.5) * faces[face].length / f32(faces[face].tNodes));
  if (point.x < 0.0 || point.y < 0.0 || point.x > f32(N) || point.y > f32(N)) {
    return;
  }
  let tangent = tangentAt(face, point);
  let normal = vec2f(-tangent.y, tangent.x);
  let direction = sine * tangent + f32(1 - 2 * side) * sqrt(max(1.0 - sine * sine, 0.0)) * normal;
  let hit = firstHit(point, direction, 1e-4, windowExit(point, direction), face);
  let landingPoint = point + hit.x * direction;
  let landingFace = i32(hit.y);
  var footprint = 1.0;
  if (landingFace >= 0) {
    footprint = endWeight(landingFace, alongFace(landingFace, landingPoint));
  }
  var ray = lightBetween(point, tangent, landingPoint, landingFace, direction);
  var gathered = ray.forward;
  if (footprint < 1.0 && !ADJOINT) {
    let beyond = firstHit(landingPoint, direction, 1e-4, windowExit(landingPoint, direction), landingFace);
    let past = lightBetween(
      landingPoint,
      tangentAt(landingFace, landingPoint),
      landingPoint + beyond.x * direction,
      i32(beyond.y),
      direction
    );
    gathered += (1.0 - footprint) * ray.transmittance * past.forward;
  }
  ray.transmittance *= footprint;
  let mask = copyMask(face, side, copy);
  let copyBits = select(0, 64 * (copy + 1), copies == 3);
  if (landingFace < 0) {
    writeSource(entry, vec2u(pack2x16float((gathered * mask).rg), pack2x16float(vec2f((gathered * mask).b, 0.0))));
    return;
  }
  let landingSide = sideOf(landingFace, landingPoint, -direction);
  let cell = tableCell(
    landingFace,
    landingSide,
    alongFace(landingFace, landingPoint),
    faces[landingFace].sides[landingSide].index[channel] * dot(-direction, tangentAt(landingFace, landingPoint))
  );
  let landingCopy = min(channel, copyCount(landingFace, landingSide) - 1);
  let landingSideData = faces[landingFace].sides[landingSide];
  let perChannel = copies == 1
    && (
      differsPerChannel(landingFace, landingSide)
        || copyCount(landingSideData.linkedFace, landingSideData.linkedSide) == 3
    );
  let link00 = linkOfNode(landingCopy, landingFace, landingSide, cell.tNode, cell.vNode, channel);
  let link01 = linkOfNode(landingCopy, landingFace, landingSide, cell.tNode, cell.vNode + 1, channel);
  let link10 = linkOfNode(landingCopy, landingFace, landingSide, cell.tNode + 1, cell.vNode, channel);
  let tStep = link10.otherEntry - link00.otherEntry;
  let vStep = link01.otherEntry - link00.otherEntry;
  let vWeight = cell.vWeight;
  let tWeight = cell.tWeight;
  var flags = 1 | copyBits;
  var reflectance0 = vec3f(link00.reflect);
  var reflectance1 = vec3f(link01.reflect);
  var transmittance0 = vec3f(link00.transmit);
  var transmittance1 = vec3f(link01.transmit);
  if (perChannel) {
    for (var c = 0; c < 3; c++) {
      let channelLink0 = linkOfNode(landingCopy, landingFace, landingSide, cell.tNode, cell.vNode, c);
      let channelLink1 = linkOfNode(landingCopy, landingFace, landingSide, cell.tNode, cell.vNode + 1, c);
      reflectance0[c] = channelLink0.reflect;
      reflectance1[c] = channelLink1.reflect;
      transmittance0[c] = channelLink0.transmit;
      transmittance1[c] = channelLink1.transmit;
    }
    flags |= 256;
    if (copyCount(landingSideData.linkedFace, landingSideData.linkedSide) == 3) {
      flags |= (
        faces[landingSideData.linkedFace].tNodes
          * faces[landingSideData.linkedFace].sides[landingSideData.linkedSide].vNodes
      ) << 9u;
    }
  }
  if (any(reflectance0 != vec3f(0.0)) || any(reflectance1 != vec3f(0.0))) {
    flags |= 2;
  }
  if (any(transmittance0 != vec3f(0.0)) || any(transmittance1 != vec3f(0.0))) {
    flags |= 4;
  }
  if (tStep < 0) {
    flags |= 8;
  }
  if (vStep > 0) {
    flags |= 16;
  }
  let masked = gathered * mask;
  writeSource(entry, vec2u(pack2x16float(masked.rg), pack2x16float(vec2f(masked.b, 0.0))));
  landingNode[entry] = vec4i(
    link00.mirrorEntry,
    select(
      link00.otherEntry,
      linkOfNode(landingCopy, landingFace, landingSide, cell.tNode, cell.vNode, 0).otherEntry,
      perChannel
    ),
    flags,
    bitcast<i32>(ray.transmittance)
  );
  if (perChannel) {
    landingWeights[entry] = vec4u(
      pack2x16float(vec2f(tWeight, vWeight)),
      pack2x16float(reflectance0.rg),
      pack2x16float(vec2f(reflectance0.b, reflectance1.r)),
      u32(landingSideData.vNodes) | (
        u32(faces[landingSideData.linkedFace].sides[landingSideData.linkedSide].vNodes) << 16u
      )
    );
    landingRgb[entry] = vec4u(
      pack2x16float(reflectance1.gb),
      pack2x16float(transmittance0.rg),
      pack2x16float(vec2f(transmittance0.b, transmittance1.r)),
      pack2x16float(transmittance1.gb)
    );
    return;
  }
  landingWeights[entry] = vec4u(
    pack2x16float(vec2f(tWeight, vWeight)),
    pack2x16float(vec2f(link00.reflect, link01.reflect)),
    pack2x16float(vec2f(link00.transmit, link01.transmit)),
    u32(landingSideData.vNodes) | (
      u32(faces[landingSideData.linkedFace].sides[landingSideData.linkedSide].vNodes) << 16u
    )
  );
}`;
