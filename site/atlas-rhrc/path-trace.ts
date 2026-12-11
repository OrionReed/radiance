import { along, arcLength } from './scene';
import type { Face, Scene } from './types';

const WORKGROUP_SIZE = 64;
const GLASS_EVENTS = 64;

const shader = (faceEvents: number) => /* wgsl */ `
struct Params {
  resolution: u32,
  faceCount: u32,
  frame: u32,
  raysPerPixel: u32,
  primCount: u32,
  dispersive: u32,
  padding0: u32,
  padding1: u32
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> scene: array<vec2f>;
@group(0) @binding(2) var<storage, read> faces: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sum: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read> prims: array<vec4f>;
@group(0) @binding(6) var<storage, read> solids: array<vec4f>;
@group(0) @binding(7) var<storage, read> hologramImages: array<f32>;
fn glassHit(origin: vec2f, direction: vec2f, hitPrim: ptr<function, i32>) -> vec3f {
  var best = vec3f(1e30, 0.0, 0.0);
  for (var prim = 0u; prim < params.primCount; prim++) {
    let primHead = prims[2u * prim];
    let primTail = prims[2u * prim + 1u];
    if (primHead.x < 0.5) {
      let edge = primTail.xy - primHead.zw;
      let denominator = direction.x * edge.y - direction.y * edge.x;
      if (abs(denominator) < 1e-12) {
        continue;
      }
      let toStart = primHead.zw - origin;
      let hitDistance = (toStart.x * edge.y - toStart.y * edge.x) / denominator;
      let fraction = (toStart.x * direction.y - toStart.y * direction.x) / denominator;
      if (hitDistance > 1e-5 && hitDistance < best.x && fraction >= 0.0 && fraction <= 1.0) {
        best = vec3f(hitDistance, normalize(vec2f(edge.y, -edge.x)));
        *hitPrim = i32(prim);
      }
    } else {
      let fromCentre = origin - primHead.zw;
      let projection = dot(fromCentre, direction);
      let excess = dot(fromCentre, fromCentre) - primTail.x * primTail.x;
      let discriminant = projection * projection - excess;
      if (discriminant < 0.0) {
        continue;
      }
      let root = sqrt(discriminant);
      for (var r = 0; r < 2; r++) {
        let hitDistance = select(-projection + root, -projection - root, r == 0);
        if (!(hitDistance > 1e-5 && hitDistance < best.x)) {
          continue;
        }
        let hitOffset = fromCentre + hitDistance * direction;
        var angleFromStart = atan2(hitOffset.y, hitOffset.x) - primTail.y;
        angleFromStart = angleFromStart - 6.2831853 * floor(angleFromStart / 6.2831853);
        if (angleFromStart <= primTail.z) {
          best = vec3f(hitDistance, primTail.w * normalize(hitOffset));
          *hitPrim = i32(prim);
          break;
        }
      }
    }
  }
  return best;
}
fn pcg(value: u32) -> u32 {
  let state = value * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn random(state: ptr<function, u32>) -> f32 {
  *state = pcg(*state);
  return f32(*state >> 8u) / 16777216.0;
}
fn trace(start: vec2f, startDirection: vec2f, seed: ptr<function, u32>, channel: u32, startWeight: vec3f) -> vec3f {
  let gridSize = i32(params.resolution);
  var position = start;
  var direction = startDirection;
  var radiance = vec3f(0.0);
  var transmittance = startWeight;
  var faceEventCount = 0;
  for (var event = 0; event < ${faceEvents} + ${GLASS_EVENTS}; event++) {
    if (faceEventCount >= ${faceEvents}) {
      return radiance;
    }
    var glassPrim = -1;
    let glassResult = glassHit(position, direction, &glassPrim);
    let glassDistance = glassResult.x;
    var mediumIndex = 1.0;
    if (glassPrim >= 0 && dot(direction, glassResult.yz) > 0.0) {
      let solid = u32(prims[2u * u32(glassPrim)].y);
      mediumIndex = solids[solid][channel];
    }
    var faceDistance = 1e30;
    var hitFace = -1;
    var hitOffset = 0.0;
    var blocked = false;
    for (var face = 0u; face < params.faceCount; face++) {
      let chord = faces[4u * face];
      let info = faces[4u * face + 1u];
      let facing = dot(direction, chord.zw);
      if (facing != 0.0) {
        let hitDistance = dot(chord.xy - position, chord.zw) / facing;
        if (hitDistance > 1e-6) {
          let offset = position + hitDistance * direction - chord.xy;
          let alongChord = -offset.x * chord.w + offset.y * chord.z;
          let blocks = (facing > 0.0 && info.z < 0.5) || info.y < 0.0;
          if (
            abs(alongChord) <= 0.5 * info.x && (hitDistance < faceDistance || (hitDistance == faceDistance && !blocks))
          ) {
            faceDistance = hitDistance;
            hitFace = i32(face);
            hitOffset = alongChord;
            blocked = blocks;
          }
        }
      }
    }
    var cellX = i32(floor(position.x));
    var cellY = i32(floor(position.y));
    let stepX = select(-1, 1, direction.x > 0.0);
    let stepY = select(-1, 1, direction.y > 0.0);
    let deltaX = select(1e30, abs(1.0 / direction.x), direction.x != 0.0);
    let deltaY = select(1e30, abs(1.0 / direction.y), direction.y != 0.0);
    var nextX = select(
      1e30,
      select(position.x - f32(cellX), f32(cellX + 1) - position.x, direction.x > 0.0) * deltaX,
      direction.x != 0.0
    );
    var nextY = select(
      1e30,
      select(position.y - f32(cellY), f32(cellY + 1) - position.y, direction.y > 0.0) * deltaY,
      direction.y != 0.0
    );
    let eventDistance = min(faceDistance, glassDistance);
    var travelled = 0.0;
    for (var step = 0; step < 8 * gridSize; step++) {
      if (travelled >= eventDistance - 1e-3) {
        break;
      }
      let inWindow = cellX >= 0 && cellY >= 0 && cellX < gridSize && cellY < gridSize;
      let stepLength = min(min(nextX, nextY), eventDistance) - travelled;
      if (!inWindow) {
        return radiance;
      }
      else {
        // inside glass of index n, emission e has radiance n·e
        let cell = scene[u32(cellX * gridSize + cellY)];
        if (cell.y > 0.999) {
          return radiance + transmittance * mediumIndex * cell.x;
        }
        if (cell.y > 0.0) {
          let cellTransmittance = exp(log(1.0 - cell.y) * stepLength);
          radiance += transmittance * mediumIndex * cell.x * (1.0 - cellTransmittance);
          transmittance *= cellTransmittance;
        }
      }
      if (nextX < nextY) {
        travelled = nextX;
        nextX += deltaX;
        cellX += stepX;
      } else {
        travelled = nextY;
        nextY += deltaY;
        cellY += stepY;
      }
      if (travelled > 4.0 * f32(gridSize) && eventDistance > 1e29) {
        return radiance;
      }
    }
    if (glassDistance < faceDistance) {
      let solid = u32(prims[2u * u32(glassPrim)].y);
      let glassIndex = solids[solid][channel];
      let outward = glassResult.yz;
      let entering = dot(direction, outward) < 0.0;
      let indexFrom = select(glassIndex, 1.0, entering);
      let indexTo = select(1.0, glassIndex, entering);
      let incidentNormal = select(-outward, outward, entering);
      let cosIncident = clamp(-dot(direction, incidentNormal), 0.0, 1.0);
      let indexRatio = indexFrom / indexTo;
      let cosTransmittedSquared = 1.0 - indexRatio * indexRatio * (1.0 - cosIncident * cosIncident);
      let hitPoint = position + glassDistance * direction;
      var reflectance = 1.0;
      var cosTransmitted = 0.0;
      if (cosTransmittedSquared > 0.0) {
        cosTransmitted = sqrt(cosTransmittedSquared);
        let reflectS = (indexFrom * cosIncident - indexTo * cosTransmitted)
          / (indexFrom * cosIncident + indexTo * cosTransmitted);
        let reflectP = (indexFrom * cosTransmitted - indexTo * cosIncident)
          / (indexFrom * cosTransmitted + indexTo * cosIncident);
        reflectance = 0.5 * (reflectS * reflectS + reflectP * reflectP);
      }
      if (random(seed) < reflectance) {
        direction = normalize(direction + 2.0 * cosIncident * incidentNormal);
      }
      else {
        direction = normalize(indexRatio * direction + (indexRatio * cosIncident - cosTransmitted) * incidentNormal);
        transmittance *= indexRatio;
      }
      position = hitPoint + 3e-4 * direction;
      continue;
    }
    faceEventCount++;
    if (hitFace >= 0 && faces[4u * u32(hitFace) + 1u].w > 1.5) {
      let chord = faces[4u * u32(hitFace)];
      let info = faces[4u * u32(hitFace) + 1u];
      let image = faces[4u * u32(hitFace) + 2u];
      if (dot(direction, chord.zw) >= 0.0) {
        return radiance;
      }
      let positionAlong = clamp(0.5 + hitOffset / info.x, 0.0, 0.99999);
      let sine = direction.x * chord.w - direction.y * chord.z;
      let texel = u32(image.x)
        + 3u
        * (u32(clamp((sine + 1.0) * 0.5 * image.z, 0.0, image.z - 1.0)) * u32(image.y) + u32(positionAlong * image.y));
      return radiance
        + transmittance
        * vec3f(hologramImages[texel], hologramImages[texel + 1u], hologramImages[texel + 2u]);
    }
    if (hitFace < 0 || blocked) {
      return radiance;
    }
    let chord = faces[4u * u32(hitFace)];
    let info = faces[4u * u32(hitFace) + 1u];
    var targetFace = u32(info.y);
    if (info.z > 0.5) {
      let reflected = faces[4u * u32(hitFace) + 2u].xyz;
      let transmitted = faces[4u * u32(hitFace) + 3u].xyz;
      let meanReflected = (reflected.x + reflected.y + reflected.z) / 3.0;
      let meanTransmitted = (transmitted.x + transmitted.y + transmitted.z) / 3.0;
      if (!(meanReflected + meanTransmitted > 0.0)) {
        return radiance;
      }
      let reflectChance = meanReflected / (meanReflected + meanTransmitted);
      if (random(seed) < reflectChance) {
        targetFace = u32(hitFace);
        transmittance *= reflected / reflectChance;
      }
      else {
        transmittance *= transmitted / (1.0 - reflectChance);
        position = position + (faceDistance + 1e-4) * direction;
        continue;
      }
    }
    let normalPart = dot(direction, chord.zw);
    var tangentPart = -direction.x * chord.w + direction.y * chord.z;
    var outNormalPart = normalPart;
    if (info.w > 0.5 && targetFace != u32(hitFace)) {
      let scaledTangent = tangentPart * info.x / faces[4u * targetFace + 1u].x;
      if (abs(scaledTangent) >= 1.0) {
        targetFace = u32(hitFace);
      }
      else {
        tangentPart = scaledTangent;
        outNormalPart = sign(normalPart) * sqrt(1.0 - scaledTangent * scaledTangent);
      }
    }
    let targetChord = faces[4u * targetFace];
    let targetInfo = faces[4u * targetFace + 1u];
    if (info.w < -0.5 && targetFace != u32(hitFace)) {
      let lengthRatio = targetInfo.x / info.x;
      transmittance *= lengthRatio * lengthRatio * lengthRatio;
    }
    let tangent = vec2f(-targetChord.w, targetChord.z);
    var targetOffset = -hitOffset * targetInfo.x / info.x;
    var newDirection = -outNormalPart * targetChord.zw - tangentPart * tangent;
    if (targetFace == u32(hitFace)) {
      newDirection = -normalPart * targetChord.zw + tangentPart * tangent;
      targetOffset = hitOffset;
    }
    position = targetChord.xy + targetOffset * tangent + 1e-4 * newDirection;
    direction = newDirection;
  }
  return radiance;
}
@compute @workgroup_size(${WORKGROUP_SIZE}) fn main(@builtin(global_invocation_id) id: vec3u) {
  let pixel = id.x;
  let gridSize = params.resolution;
  if (pixel >= gridSize * gridSize) {
    return;
  }
  let pixelX = pixel / gridSize;
  let pixelY = pixel % gridSize;
  let pixelCount = gridSize * gridSize;
  if (scene[pixel].y >= 0.5) {
    output[pixel] = 0.0;
    output[pixel + pixelCount] = 0.0;
    output[pixel + 2u * pixelCount] = 0.0;
    return;
  }
  var seed = pcg(pixel * 9781u + params.frame * 6271u + 17u);
  let jitter = random(&seed);
  var radiance = vec3f(0.0);
  for (var rayIndex = 0u; rayIndex < params.raysPerPixel; rayIndex++) {
    let angle = 6.2831853 * (f32(rayIndex) + jitter) / f32(params.raysPerPixel);
    let origin = vec2f(f32(pixelX) + random(&seed), f32(pixelY) + random(&seed));
    var channel = 1u;
    var weight = vec3f(1.0);
    if (params.dispersive != 0u) {
      channel = (rayIndex + params.frame + pixel) % 3u;
      weight = vec3f(0.0);
      weight[channel] = 3.0;
    }
    radiance += trace(origin, vec2f(cos(angle), sin(angle)), &seed, channel, weight);
  }
  for (var c = 0u; c < 3u; c++) {
    sum[pixel + c * pixelCount] += radiance[c] * 6.2831853 / f32(params.raysPerPixel);
    output[pixel + c * pixelCount] = sum[pixel + c * pixelCount] / f32(params.frame + 1u);
  }
}
`;

export class PathTrace {
  readonly N: number;
  readonly output: GPUBuffer;
  readonly channels = 3;
  per: number;
  maxFrames: number;
  frames = 0;
  #device: GPUDevice;
  #pipeline: GPUComputePipeline;
  #scene: GPUBuffer;
  #sum: GPUBuffer;
  #faces: GPUBuffer;
  #uniform: GPUBuffer;
  #prims: GPUBuffer;
  #solids: GPUBuffer;
  #hologramImages: GPUBuffer;
  #faceCount = 0;
  #primCount = 0;
  #dispersive = 0;
  #bindGroup!: GPUBindGroup;

  constructor(
    device: GPUDevice,
    N: number,
    readonly maxChord = 0.25,
    readonly hops = 32,
  ) {
    this.#device = device;
    this.N = N;
    this.per = Math.max(32, Math.round(256 * (128 / N) ** 2));
    this.maxFrames = Math.ceil(8192 / this.per);
    const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.#scene = device.createBuffer({ size: N * N * 8, usage: STORAGE });
    this.#sum = device.createBuffer({ size: 3 * N * N * 4, usage: STORAGE });
    this.output = device.createBuffer({ size: 3 * N * N * 4, usage: STORAGE });
    this.#faces = device.createBuffer({ size: 32, usage: STORAGE });
    this.#uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#prims = device.createBuffer({ size: 32, usage: STORAGE });
    this.#solids = device.createBuffer({ size: 32, usage: STORAGE });
    this.#hologramImages = device.createBuffer({ size: 32, usage: STORAGE });
    this.#pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shader(hops) }), entryPoint: 'main' },
    });
    this.#bind();
  }

  #bind() {
    this.#bindGroup = this.#device.createBindGroup({
      layout: this.#pipeline.getBindGroupLayout(0),
      entries: [
        this.#uniform,
        this.#scene,
        this.#faces,
        this.#sum,
        this.output,
        this.#prims,
        this.#solids,
        this.#hologramImages,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  get pending() {
    return this.frames < this.maxFrames ? 1 : 0;
  }

  setScene(scene: Scene) {
    const N = this.N,
      cells = new Float32Array(N * N * 2);
    for (let i = 0; i < N * N; i++) {
      cells[2 * i] = scene.emission[i];
      cells[2 * i + 1] = scene.opacity[i];
    }
    this.#device.queue.writeBuffer(this.#scene, 0, cells);
    const { chords: chordList, glued } = chords(scene.faces, this.maxChord),
      holograms = scene.holograms;
    const faceData = new Float32Array(Math.max(1, chordList.length + holograms.length) * 16);
    chordList.forEach((chord, index) => {
      const face = scene.faces[chord.face],
        isSplitter = face.kind === 'splitter';
      const scaling =
        face.kind === 'portal' ? (face.scaling === 'etendue' ? 1 : face.scaling === 'redshift' ? -1 : 0) : 0;
      faceData.set(
        [
          chord.centreX,
          chord.centreY,
          chord.normalX,
          chord.normalY,
          chord.length,
          isSplitter ? index : glued[index],
          isSplitter ? 1 : 0,
          scaling,
          ...(isSplitter ? [...face.reflect, 0, ...face.transmit, 0] : [0, 0, 0, 0, 0, 0, 0, 0]),
        ],
        16 * index,
      );
    });
    const image: number[] = [];
    holograms.forEach((hologram, index) => {
      const hologramLength =
        Math.hypot(hologram.end[0] - hologram.start[0], hologram.end[1] - hologram.start[1]) || 1e-6;
      const tangentX = (hologram.end[0] - hologram.start[0]) / hologramLength,
        tangentY = (hologram.end[1] - hologram.start[1]) / hologramLength;
      faceData.set(
        [
          (hologram.start[0] + hologram.end[0]) / 2,
          (hologram.start[1] + hologram.end[1]) / 2,
          tangentY,
          -tangentX,
          hologramLength,
          -1,
          0,
          2,
          image.length,
          hologram.columns,
          hologram.rows,
          0,
        ],
        16 * (chordList.length + index),
      );
      for (const value of hologram.image) image.push(value * hologram.brightness);
    });
    const imageData = new Float32Array(Math.max(4, image.length));
    imageData.set(image);
    if (imageData.byteLength > this.#hologramImages.size) {
      this.#hologramImages.destroy();
      this.#hologramImages = this.#device.createBuffer({
        size: imageData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.#bind();
    }
    this.#device.queue.writeBuffer(this.#hologramImages, 0, imageData);
    if (faceData.byteLength > this.#faces.size) {
      this.#faces.destroy();
      this.#faces = this.#device.createBuffer({
        size: faceData.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.#bind();
    }
    this.#device.queue.writeBuffer(this.#faces, 0, faceData);
    this.#faceCount = chordList.length + holograms.length;
    const solids = scene.solids,
      primCount = solids.reduce((total, solid) => total + solid.primitives.length, 0);
    const primData = new Float32Array(Math.max(1, primCount) * 8),
      solidData = new Float32Array(Math.max(1, solids.length) * 4);
    let primIndex = 0;
    solids.forEach((solid, index) => {
      solidData.set([...solid.index, 0], 4 * index);
      for (const prim of solid.primitives)
        primData.set(
          prim.kind === 'segment'
            ? [0, index, ...prim.start, ...prim.end, 0, 0]
            : [1, index, ...prim.center, prim.radius, prim.startAngle, prim.sweepAngle, prim.outward],
          8 * primIndex++,
        );
    });
    const grow = (buffer: GPUBuffer, data: Float32Array) => {
      if (data.byteLength <= buffer.size) return buffer;
      buffer.destroy();
      return this.#device.createBuffer({
        size: data.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    };
    const [oldPrims, oldSolids] = [this.#prims, this.#solids];
    this.#prims = grow(this.#prims, primData);
    this.#solids = grow(this.#solids, solidData);
    if (oldPrims !== this.#prims || oldSolids !== this.#solids) this.#bind();
    this.#device.queue.writeBuffer(this.#prims, 0, primData);
    this.#device.queue.writeBuffer(this.#solids, 0, solidData);
    this.#primCount = primCount;
    this.per = primCount
      ? Math.max(8, Math.round(32 * (128 / N) ** 2))
      : Math.max(32, Math.round(256 * (128 / N) ** 2));
    this.maxFrames = Math.ceil(8192 / this.per);
    this.#dispersive = solids.some((solid) => solid.index[0] !== solid.index[2]) ? 1 : 0;
    this.#device.queue.writeBuffer(this.#sum, 0, new Float32Array(3 * N * N));
    this.frames = 0;
  }

  encode(encoder: GPUCommandEncoder, timestamps?: GPUComputePassTimestampWrites) {
    if (this.frames >= this.maxFrames) return;
    this.#device.queue.writeBuffer(
      this.#uniform,
      0,
      new Uint32Array([this.N, this.#faceCount, this.frames, this.per, this.#primCount, this.#dispersive, 0, 0]),
    );
    const pass = encoder.beginComputePass({ timestampWrites: timestamps });
    pass.setPipeline(this.#pipeline);
    pass.setBindGroup(0, this.#bindGroup);
    pass.dispatchWorkgroups(Math.ceil((this.N * this.N) / WORKGROUP_SIZE));
    pass.end();
    this.frames++;
  }

  status() {
    return `${this.frames * this.per} directions per pixel${this.frames >= this.maxFrames ? ' (done)' : ''}`;
  }

  destroy() {
    for (const buffer of [
      this.#scene,
      this.#sum,
      this.output,
      this.#faces,
      this.#uniform,
      this.#prims,
      this.#solids,
      this.#hologramImages,
    ])
      buffer.destroy();
  }
}

function chords(faces: Face[], maxChord: number) {
  const list: { face: number; centreX: number; centreY: number; normalX: number; normalY: number; length: number }[] =
      [],
    firstChord: number[] = [];
  const partnerOf = (face: Face, index: number) =>
    face.kind === 'portal' ? face.partner : face.kind === 'mirror' ? index : -1;
  const isCurved = (index: number) => Math.abs(faces[index].curve.bend) > 1e-6;
  const chordCount = (index: number) => {
    const face = faces[index],
      partner = partnerOf(face, index) < 0 ? index : partnerOf(face, index);
    if (!isCurved(index) && !isCurved(partner)) return 1;
    return Math.max(1, Math.ceil(Math.max(arcLength(face.curve), arcLength(faces[partner].curve)) / maxChord));
  };
  faces.forEach((face, index) => {
    const count = chordCount(index),
      points = along(face.curve, count);
    firstChord.push(list.length);
    for (let m = 0; m < count; m++) {
      const [x0, y0] = points[m],
        [x1, y1] = points[m + 1],
        chordLength = Math.hypot(x1 - x0, y1 - y0) || 1e-6;
      list.push({
        face: index,
        centreX: (x0 + x1) / 2,
        centreY: (y0 + y1) / 2,
        normalX: (y1 - y0) / chordLength,
        normalY: -(x1 - x0) / chordLength,
        length: chordLength,
      });
    }
  });
  const glued = list.map(() => -1);
  faces.forEach((face, index) => {
    const partner = partnerOf(face, index);
    if (partner < 0) return;
    const count = chordCount(index);
    for (let m = 0; m < count; m++)
      glued[firstChord[index] + m] = index === partner ? firstChord[index] + m : firstChord[partner] + (count - 1 - m);
  });
  return { chords: list, glued };
}
