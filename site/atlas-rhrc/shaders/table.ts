export const tableCode = /* wgsl */ `
fn copyCount(face: i32, side: i32) -> i32 {
  return i32(faces[face].sides[side].index.w);
}
fn entryAt(copy: i32, face: i32, side: i32, tIndex: i32, vIndex: i32) -> i32 {
  let sideData = faces[face].sides[side];
  return sideData.base
    + (min(copy, i32(sideData.index.w) - 1) * faces[face].tNodes + tIndex)
    * sideData.vNodes
    + vIndex;
}
fn sideRankBase(rank: i32) -> i32 {
  return faces[rank / 2].sides[rank % 2].rankBase;
}
fn entryAddress(entry: i32) -> array<i32, 5> {
  var low = 0;
  var high = 2 * params.faceCount - 1;
  loop {
    if (low >= high) {
      break;
    }
    let mid = (low + high + 1) / 2;
    if (sideRankBase(mid) <= entry) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  let sideId = faces[low / 2].sides[low % 2].rankSide;
  let face = sideId / 2;
  let side = sideId % 2;
  let rank = entry - sideRankBase(low);
  let vNodes = faces[face].sides[side].vNodes;
  let tNodes = faces[face].tNodes;
  return array<i32, 5>(rank / (vNodes * tNodes), face, side, (rank / vNodes) % tNodes, rank % vNodes);
}
fn vOfNode(face: i32, side: i32, vIndex: i32) -> f32 {
  return (f32(vIndex + faces[face].sides[side].trim) + 0.5) * 2.0 * params.vRange / f32(params.vNodes) - params.vRange;
}
struct TableCell {
  tNode: i32,
  vNode: i32,
  tWeight: f32,
  vWeight: f32
};
fn tableCell(face: i32, side: i32, along: f32, transverse: f32) -> TableCell {
  let tNodes = faces[face].tNodes;
  let vNodes = faces[face].sides[side].vNodes;
  let tPosition = clamp(along * f32(tNodes) / faces[face].length - 0.5, 0.0, f32(tNodes - 1));
  let vGlobal = clamp(
    (transverse + params.vRange) * f32(params.vNodes) / (2.0 * params.vRange) - 0.5,
    0.0,
    f32(params.vNodes - 1)
  );
  let vPosition = clamp(vGlobal - f32(faces[face].sides[side].trim), 0.0, f32(vNodes - 1));
  let tNode = min(i32(floor(tPosition)), tNodes - 2);
  let vNode = min(i32(floor(vPosition)), vNodes - 2);
  return TableCell(tNode, vNode, tPosition - f32(tNode), vPosition - f32(vNode));
}
fn tableLookup(copy: i32, face: i32, side: i32, along: f32, transverse: f32) -> array<vec2f, 4> {
  let cell = tableCell(face, side, along, transverse);
  let tNode = cell.tNode;
  let vNode = cell.vNode;
  let tWeight = cell.tWeight;
  let vWeight = cell.vWeight;
  return array<vec2f, 4>(
    vec2f(f32(entryAt(copy, face, side, tNode, vNode)), (1.0 - tWeight) * (1.0 - vWeight)),
    vec2f(f32(entryAt(copy, face, side, tNode, vNode + 1)), (1.0 - tWeight) * vWeight),
    vec2f(f32(entryAt(copy, face, side, tNode + 1, vNode)), tWeight * (1.0 - vWeight)),
    vec2f(f32(entryAt(copy, face, side, tNode + 1, vNode + 1)), tWeight * vWeight)
  );
}
fn channelMask(channel: i32) -> vec3f {
  return vec3f(f32(channel == 0), f32(channel == 1), f32(channel == 2));
}
fn copyMask(face: i32, side: i32, channel: i32) -> vec3f {
  if (copyCount(face, side) == 1) {
    return vec3f(1.0);
  }
  return channelMask(channel);
}
fn differsPerChannel(face: i32, side: i32) -> bool {
  let sideData = faces[face].sides[side];
  let linkedData = faces[sideData.linkedFace].sides[sideData.linkedSide];
  return any(sideData.reflectRgb.xyz != vec3f(sideData.reflectRgb.x))
    || any(sideData.transmitRgb.xyz != vec3f(sideData.transmitRgb.x))
    || (
      (sideData.mode & 4) != 0
        && (
          any(sideData.index.xyz != vec3f(sideData.index.x)) || any(linkedData.index.xyz != vec3f(linkedData.index.x))
        )
    );
}`;

export const sourceCode = /* wgsl */ `
@group(0) @binding(33) var<storage, read> sources: array<vec4f>;
fn sourceOf(entry: i32, face: i32, side: i32) -> vec3f {
  let sideData = faces[face].sides[side];
  if (sideData.sourceBase < 0) {
    return vec3f(0.0);
  }
  return sources[entry - sideData.base + sideData.sourceBase].xyz;
}
`;

export const linkCode = /* wgsl */ `
fn fresnel(transverse: f32, indexFrom: f32, indexTo: f32) -> f32 {
  if (abs(transverse) >= indexTo) {
    return 1.0;
  }
  let cosFrom = sqrt(max(1.0 - (transverse / indexFrom) * (transverse / indexFrom), 0.0));
  let cosTo = sqrt(max(1.0 - (transverse / indexTo) * (transverse / indexTo), 0.0));
  let reflectS = (indexTo * cosTo - indexFrom * cosFrom) / max(indexTo * cosTo + indexFrom * cosFrom, 1e-12);
  let reflectP = (indexTo * cosFrom - indexFrom * cosTo) / max(indexTo * cosFrom + indexFrom * cosTo, 1e-12);
  return 0.5 * (reflectS * reflectS + reflectP * reflectP);
}
struct Link {
  mirrorEntry: i32,
  otherEntry: i32,
  reflect: f32,
  transmit: f32
};
fn linkOfEntry(entry: i32, channel: i32) -> Link {
  let address = entryAddress(entry);
  return linkOfNode(address[0], address[1], address[2], address[3], address[4], channel);
}
fn linkOfNode(copy: i32, face: i32, side: i32, tIndex: i32, vIndex: i32, channel: i32) -> Link {
  let sideData = faces[face].sides[side];
  let linkedData = faces[sideData.linkedFace].sides[sideData.linkedSide];
  var reflectance = sideData.reflectRgb[channel];
  var transmittance = sideData.transmitRgb[channel];
  if ((sideData.mode & 4) != 0) {
    let fresnelReflect = fresnel(vOfNode(face, side, vIndex), sideData.index[channel], linkedData.index[channel]);
    reflectance = fresnelReflect;
    transmittance = 1.0 - fresnelReflect;
  }
  if (
    sideData.mode == 3
      && abs(vOfNode(face, side, vIndex)) >= linkedData.index[channel]
      && abs(vOfNode(face, side, vIndex)) < sideData.index[channel]
  ) {
    reflectance = 1.0;
    transmittance = 0.0;
  }
  let vGlobal = vIndex + sideData.trim;
  let linkedT = select(tIndex, faces[sideData.linkedFace].tNodes - 1 - tIndex, (sideData.mode & 1) != 0);
  let linkedV = clamp(
    select(params.vNodes - 1 - vGlobal, vGlobal, (sideData.mode & 2) != 0) - linkedData.trim,
    0,
    linkedData.vNodes - 1
  );
  return Link(
    entryAt(copy, face, side, tIndex, sideData.vNodes - 1 - vIndex),
    entryAt(channel, sideData.linkedFace, sideData.linkedSide, linkedT, linkedV),
    reflectance,
    transmittance
  );
}
`;

export const adjointCode = /* wgsl */ `
@group(0) @binding(9) var<storage, read> adjointAccumulator: array<i32>;
fn cellMeasure(face: i32, side: i32, channel: i32) -> f32 {
  return 2.0
    * (faces[face].length / f32(faces[face].tNodes))
    * (2.0 * params.vRange / f32(params.vNodes))
    / faces[face].sides[side].index[channel];
}
fn adjointSource(entry: i32) -> vec3f {
  let address = entryAddress(entry);
  let channel = select(1, address[0], copyCount(address[1], address[2]) == 3);
  return vec3f(
    f32(adjointAccumulator[8 * entry + 4]),
    f32(adjointAccumulator[8 * entry + 5]),
    f32(adjointAccumulator[8 * entry + 6])
  )
    / (SEED_SCALE * cellMeasure(address[1], address[2], channel));
}`;
