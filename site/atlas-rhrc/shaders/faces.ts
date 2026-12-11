export const faceCode = () => /* wgsl */ `
struct Side {
  index: vec4f,
  reflectRgb: vec4f,
  transmitRgb: vec4f,
  reflect: f32,
  transmit: f32,
  linkedFace: i32,
  linkedSide: i32,
  mode: i32,
  base: i32,
  vNodes: i32,
  trim: i32,
  sourceBase: i32,
  rankBase: i32,
  rankSide: i32
};
struct Face {
  start: vec2f,
  end: vec2f,
  length: f32,
  base: i32,
  tNodes: i32,
  isArc: i32,
  center: vec2f,
  radius: f32,
  startAngle: f32,
  sweepAngle: f32,
  freeEnds: f32,
  pad1: f32,
  pad2: f32,
  sides: array<Side, 2>
};
@group(0) @binding(23) var<storage, read> faces: array<Face>;
fn cross2(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}
fn pointAt(face: i32, along: f32) -> vec2f {
  if (faces[face].isArc == 0) {
    return faces[face].start + along / faces[face].length * (faces[face].end - faces[face].start);
  }
  let angle = faces[face].startAngle + sign(faces[face].sweepAngle) * along / faces[face].radius;
  return faces[face].center + faces[face].radius * vec2f(cos(angle), sin(angle));
}
fn tangentAt(face: i32, point: vec2f) -> vec2f {
  if (faces[face].isArc == 0) {
    return (faces[face].end - faces[face].start) / faces[face].length;
  }
  let radial = (point - faces[face].center) / faces[face].radius;
  return sign(faces[face].sweepAngle) * vec2f(-radial.y, radial.x);
}
fn alongFace(face: i32, point: vec2f) -> f32 {
  if (faces[face].isArc == 0) {
    return dot(point - faces[face].start, tangentAt(face, point));
  }
  let offset = point - faces[face].center;
  var angle = sign(faces[face].sweepAngle) * (atan2(offset.y, offset.x) - faces[face].startAngle);
  angle = angle - 6.283185307 * floor((angle + 0.5 * (6.283185307 - abs(faces[face].sweepAngle))) / 6.283185307);
  return angle * faces[face].radius;
}
fn sideDistance(face: i32, point: vec2f, offset: vec2f) -> f32 {
  return -cross2(tangentAt(face, point), offset);
}
fn sideOf(face: i32, point: vec2f, offset: vec2f) -> i32 {
  return select(0, 1, sideDistance(face, point, offset) > 0.0);
}
fn endWeight(face: i32, along: f32) -> f32 {
  let free = i32(faces[face].freeEnds);
  let faceLength = faces[face].length;
  var weight = 1.0;
  if ((free & 1) != 0) {
    weight = min(weight, clamp(along + 0.5, 0.0, 1.0));
  }
  if ((free & 2) != 0) {
    weight = min(weight, clamp(faceLength - along + 0.5, 0.0, 1.0));
  }
  return weight;
}
fn endReach(face: i32, endBit: i32) -> f32 {
  return select(0.0, 0.5, (i32(faces[face].freeEnds) & endBit) != 0);
}
fn withinFace(face: i32, along: f32, alongRange: vec2f) -> bool {
  if (alongRange.x > alongRange.y) {
    return along >= -endReach(face, 1) && along <= faces[face].length + endReach(face, 2);
  }
  return along >= alongRange.x && along <= alongRange.y;
}
fn crossFace(face: i32, origin: vec2f, direction: vec2f, paramLow: f32, paramHigh: f32, alongRange: vec2f) -> vec2f {
  var crossing = vec2f(paramHigh, 0.0);
  if (faces[face].isArc != 0) {
    let fromCenter = origin - faces[face].center;
    let dirSquared = dot(direction, direction);
    let halfB = dot(fromCenter, direction);
    let constTerm = dot(fromCenter, fromCenter) - faces[face].radius * faces[face].radius;
    let discriminant = halfB * halfB - dirSquared * constTerm;
    if (discriminant < 0.0 || dirSquared < 1e-20) {
      return crossing;
    }
    let root = sqrt(discriminant);
    for (var k = 0; k < 2; k++) {
      let rayParam = (-halfB + select(-root, root, k == 1)) / dirSquared;
      if (rayParam > paramLow && rayParam < crossing.x) {
        let along = alongFace(face, origin + rayParam * direction);
        if (withinFace(face, along, alongRange)) {
          crossing = vec2f(rayParam, along);
        }
      }
    }
    return crossing;
  }
  let edge = faces[face].end - faces[face].start;
  let denominator = cross2(direction, edge);
  if (abs(denominator) < 1e-12) {
    return crossing;
  }
  let toStart = faces[face].start - origin;
  let rayParam = cross2(toStart, edge) / denominator;
  let along = cross2(toStart, direction) / denominator * faces[face].length;
  if (rayParam > paramLow && rayParam < paramHigh && withinFace(face, along, alongRange)) {
    crossing = vec2f(rayParam, along);
  }
  return crossing;
}
const WHOLE_FACE = vec2f(1.0, 0.0);
fn hitFace(face: i32, point: vec2f, direction: vec2f, nearest: f32, best: vec2f, skip: i32) -> vec2f {
  var low = nearest;
  if (face == skip) {
    if (faces[face].isArc == 0) {
      return best;
    }
    low = nearest + 2e-3 * inverseSqrt(dot(direction, direction));
  }
  let crossing = crossFace(face, point, direction, low, best.x, WHOLE_FACE);
  return select(best, vec2f(crossing.x, f32(face)), crossing.x < best.x);
}
fn firstHit(point: vec2f, direction: vec2f, nearest: f32, farthest: f32, skip: i32) -> vec2f {
  var best = vec2f(farthest, -1.0);
  for (var face = 0; face < params.faceCount; face++) {
    best = hitFace(face, point, direction, nearest, best, skip);
  }
  return best;
}`;

export const segmentCode = /* wgsl */ `
struct Segment {
  face: i32,
  tStart: f32,
  tEnd: f32,
  transmittance: f32,
  startReach: f32,
  endReach: f32,
  pad0: f32,
  pad1: f32
};
@group(0) @binding(22) var<storage, read> segments: array<Segment>;
fn hitSegment(segment: i32, rayStart: vec2f, rayEnd: vec2f) -> vec3f {
  let segmentData = segments[segment];
  let face = segmentData.face;
  let crossing = crossFace(
    face,
    rayStart,
    rayEnd - rayStart,
    -1e-30,
    1.0,
    vec2f(segmentData.tStart - segmentData.startReach, segmentData.tEnd + segmentData.endReach)
  );
  if (crossing.x >= 1.0) {
    return vec3f(-1.0);
  }
  return vec3f(crossing.x, crossing.y, endWeight(face, crossing.y));
}`;

export const candidateCode = (candidateLightWritable: boolean) => /* wgsl */ `
@group(0) @binding(18) var<storage, read> candidateRanges: array<i32>;
@group(0) @binding(19) var<storage, read> cells: array<vec4i>;
@group(0) @binding(20) var<storage, read> candidates: array<u32>;
@group(0) @binding(21) var<storage, ${candidateLightWritable ? 'read_write' : 'read'}> candidateLight: array<vec4f>;
const HEADER_BASE: i32 = ${8 * 0} + 8 * LEVELS;
struct Candidate {
  segment: i32,
  orientation: i32,
  level: i32,
  block: i32,
  rise: i32,
  row: i32
};
fn segmentHeader(segment: i32, orientation: i32, level: i32) -> vec4i {
  let base = HEADER_BASE + 4 * ((orientation * LEVELS + level) * params.segmentCount + segment);
  return vec4i(candidateRanges[base], candidateRanges[base + 1], candidateRanges[base + 2], candidateRanges[base + 3]);
}
fn levelRange(orientation: i32, level: i32) -> vec4i {
  let base = 4 * (orientation * LEVELS + level);
  return vec4i(candidateRanges[base], candidateRanges[base + 1], candidateRanges[base + 2], candidateRanges[base + 3]);
}
fn candidateAt(candidateId: i32) -> Candidate {
  let cell = i32(candidates[candidateId]);
  let cellHead = cells[2 * cell];
  let cellKey = cells[2 * cell + 1];
  return Candidate(cellHead.w, cellKey.x, cellKey.y, cellKey.z, cellKey.w, cellHead.y + (candidateId - cellHead.x));
}
fn findCandidate(segment: i32, orientation: i32, level: i32, block: i32, rise: i32, row: i32) -> i32 {
  let header = segmentHeader(segment, orientation, level);
  let blockOffset = block - header.y;
  if (blockOffset < 0 || blockOffset >= header.z) {
    return -1;
  }
  let width = 1 << u32(level);
  if (abs(rise) > width) {
    return -1;
  }
  let cell = header.x + blockOffset * (2 * width + 1) + rise + width;
  let cellHead = cells[2 * cell];
  let j = row - cellHead.y;
  if (j < 0 || j >= cellHead.z || cellHead.x + j >= params.candidateCapacity) {
    return -1;
  }
  return cellHead.x + j;
}
fn candidateIndex(globalId: vec3u, groups: vec3u) -> i32 {
  let thread = i32(threadIndex(globalId, groups));
  let levelSpan = levelRange(params.orientation, params.level);
  if (thread >= levelSpan.y) {
    return -1;
  }
  return levelSpan.x + thread;
}`;

export const crossingCode = /* wgsl */ `
fn topRayCrossing(candidate: Candidate) -> vec4f {
  let topStart = toWorld(candidate.orientation, 0.0, f32(candidate.row) + 0.5);
  let topEnd = toWorld(candidate.orientation, f32(N), f32(candidate.row + candidate.rise) + 0.5);
  let segmentData = segments[candidate.segment];
  let face = segmentData.face;
  let hit = hitSegment(candidate.segment, topStart, topEnd);
  if (hit.x >= 0.0) {
    let point = topStart + hit.x * (topEnd - topStart);
    return vec4f(point, 0.0, 1.0);
  }
  let rayDirection = normalize(topEnd - topStart);
  let tStart = segmentData.tStart - segmentData.startReach;
  let tEnd = segmentData.tEnd + segmentData.endReach;
  let distanceStart = abs(cross2(rayDirection, pointAt(face, tStart) - topStart));
  let distanceEnd = abs(cross2(rayDirection, pointAt(face, tEnd) - topStart));
  return vec4f(
    pointAt(face, tStart + (tEnd - tStart) * distanceStart / max(distanceStart + distanceEnd, 1e-12)),
    0.0,
    1.0
  );
}`;
