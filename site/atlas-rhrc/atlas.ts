import { CHORD, FACE_BYTES, JOIN_REACH, MAX_GROUPS, SLOT_SIZE, WORKGROUP, offsets, rayCount } from './shaders/header';
import { programs } from './shaders/programs';
import { weightTable } from './shaders/weights';
import { arcOf, primCurve } from './scene';
import type { Curve, PlacedHologram, RGB, Scene } from './types';

type Point = [number, number];
export type Kind = 'mirror' | 'wall' | 'splitter' | 'portal' | 'glass';
export type Source = (along: number, transverse: number) => [number, number, number] | null;
export interface Arc {
  center: Point;
  radius: number;
  startAngle: number;
  sweepAngle: number;
}
export interface Face {
  start: Point;
  end: Point;
  arc?: Arc;
  kind: Kind;
  partner?: number;
  index?: [number, number];
  reflect?: number;
  transmit?: number;
  source?: Source;
}
export interface Options {
  bounces?: number;
  closeBounces?: boolean;
  adjointGather?: boolean;
}
interface Side {
  index: number;
  reflect: number;
  transmit: number;
  linkedFace: number;
  linkedSide: number;
  mode: number;
}
function sides(face: Face, faceIndex: number): [Side, Side] {
  const index = face.index ?? [1, 1];
  const closed = (side: number): Side => ({
    index: index[side],
    reflect: 0,
    transmit: 0,
    linkedFace: faceIndex,
    linkedSide: side,
    mode: 0,
  });
  const across = (side: number, reflect: number, transmit: number): Side => ({
    index: index[side],
    reflect,
    transmit,
    linkedFace: faceIndex,
    linkedSide: 1 - side,
    mode: 0,
  });
  switch (face.kind) {
    case 'splitter':
      return [across(0, face.reflect ?? 0, face.transmit ?? 0), across(1, face.reflect ?? 0, face.transmit ?? 0)];
    case 'glass':
      return [
        { ...across(0, 0, 0), mode: 4 },
        { ...across(1, 0, 0), mode: 4 },
      ];
    case 'mirror':
      return [closed(0), across(1, 1, 0)];
    case 'portal':
      return [
        closed(0),
        {
          index: index[1],
          reflect: 0,
          transmit: face.transmit ?? 1,
          linkedFace: face.partner!,
          linkedSide: 1,
          mode: 3,
        },
      ];
    case 'wall':
      return [closed(0), closed(1)];
  }
}

const T_NODES_PER_PIXEL = 1;
const V_NODES_PER_PIXEL = 2;
const MAX_FACES = 256;
const ARC_SEGMENT_LENGTH = 16;

type SideLayout = {
  face: number;
  side: number;
  inert: boolean;
  trim: number;
  vNodes: number;
  base: number;
  sourceBase: number;
  copies: number;
};
type Capacity = {
  entries: number;
  cells: number;
  candidates: number;
  slots: number;
  segments: number;
  ranges: number;
  sources: number;
};
interface Dispatch {
  label: string;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  count: number;
  workgroupSize: number;
  groups?: () => [number, number];
  indirect?: number;
}

export class AtlasCore {
  readonly device: GPUDevice;
  readonly N: number;
  readonly options: Options;
  bounces: number;
  vNodes = 2;
  copies = 1;
  tableSize = 0;
  readonly fluence: GPUBuffer;
  #buffers: Record<string, GPUBuffer> = {};
  #uploads: { baseRays: Float32Array; slopes: Float32Array; scene: Float32Array } | null = null;
  #rays: GPUBuffer;
  #seeds: GPUBuffer[] = [];
  #seedMasks: GPUBuffer[] = [];
  #downStates: GPUBuffer[] = [];
  #params: GPUBuffer;
  #pipelines: Record<string, { pipeline: GPUComputePipeline; bindings: number[] }> = {};
  #program: Dispatch[] = [];
  #paramSlot = 0;
  #paramInts: Int32Array;
  #paramFloats: Float32Array;
  #capacity: Capacity = { entries: 0, cells: 0, candidates: 0, slots: 0, segments: 0, ranges: 0, sources: 0 };
  faceCount = 0;
  segmentCount = 0;
  cellCount = 0;
  candidateCapacity = 0;
  slotCapacity = 0;
  entries = 0;
  inertEntries = 0;

  constructor(device: GPUDevice, N: number, options: Options = {}) {
    this.device = device;
    this.N = N;
    this.options = options;
    this.bounces = options.bounces ?? 16;
    const flags = GPUBufferUsage,
      usage = flags.STORAGE | flags.COPY_DST | flags.COPY_SRC;
    const create = (label: string, size: number, use = usage) =>
      (this.#buffers[label] = device.createBuffer({ label, size: Math.max(16, size), usage: use }));
    const { rayTotal, seedTotal } = offsets(N);
    this.#rays = create('rays', 2 * rayTotal * 16);
    for (let orientation = 0; orientation < 2; orientation++) {
      this.#seeds.push(create(`seeds${orientation}`, seedTotal * 32));
      this.#seedMasks.push(create(`seedMask${orientation}`, Math.ceil(seedTotal / 32) * 4 + 16));
    }
    for (let parity = 0; parity < 2; parity++)
      this.#downStates.push(create(`downState${parity}`, rayCount(N, 1 << parity) * 12));
    create('baseRays', 4 * N * N * 16);
    create('slopes', 4 * N * N * 16);
    create('scene', N * N * 16);
    create('axis', N * N * 16);
    this.fluence = create('fluence', N * N * 16);
    create('indexMap', N * N * 16);
    create('faces', MAX_FACES * FACE_BYTES);
    create('weights', weightTable(N).byteLength);
    create('baseRayMap', 6 * N * (N + 1) * 4);
    create('counters', 64);
    create('indirect', 2 * (Math.log2(N) + 1) * 12, flags.STORAGE | flags.INDIRECT | flags.COPY_DST);
    device.queue.writeBuffer(this.#buffers.weights, 0, weightTable(N));
    const paramSlots = 256 + (options.bounces ?? 16);
    this.#params = create('params', 256 * paramSlots, flags.UNIFORM | flags.COPY_DST);
    this.#paramInts = new Int32Array((256 * paramSlots) / 4);
    this.#paramFloats = new Float32Array(this.#paramInts.buffer);
    this.#pipelines = Object.fromEntries(
      Object.entries(programs(N, !!options.closeBounces, !!options.adjointGather)).map(([name, program]) => [
        name,
        {
          pipeline: device.createComputePipeline({
            label: program.entry,
            layout: 'auto',
            compute: {
              module: device.createShaderModule({ label: program.entry, code: program.code }),
              entryPoint: program.entry,
            },
          }),
          bindings: program.bindings,
        },
      ]),
    );
    this.#allocate({
      entries: 1 << 16,
      cells: 1 << 14,
      candidates: 1 << 18,
      slots: 1 << 14,
      segments: 256,
      ranges: 4096,
      sources: 1,
    });
  }

  #allocate(capacity: Capacity) {
    const flags = GPUBufferUsage,
      usage = flags.STORAGE | flags.COPY_DST | flags.COPY_SRC;
    const create = (label: string, size: number) => {
      this.#buffers[label]?.destroy();
      return (this.#buffers[label] = this.device.createBuffer({ label, size: Math.max(16, size), usage }));
    };
    const previous = this.#capacity;
    if (capacity.entries !== previous.entries) {
      const entries = capacity.entries;
      create('sourceTerm', entries * 8);
      create('landingNode', entries * 16);
      create('landingWeights', entries * 16);
      create('landingRgb', entries * 16);
      create('links', entries * 16);
      create('incoming', entries * 8);
      create('incomingSpare', entries * 8);
      create('outgoing', entries * 16);
      if (this.options.adjointGather) create('adjointAccumulator', entries * 32);
    }
    if (capacity.cells !== previous.cells) {
      create('cells', capacity.cells * 32);
      create('partial', (Math.ceil(capacity.cells / 1024) + 1) * 4);
    }
    if (capacity.candidates !== previous.candidates) {
      create('candidates', capacity.candidates * 4);
      create('candidateLight', capacity.candidates * 64);
    }
    if (capacity.slots !== previous.slots) create('slots', capacity.slots * SLOT_SIZE * 16);
    if (capacity.segments !== previous.segments) create('segments', capacity.segments * 32);
    if (capacity.ranges !== previous.ranges) create('candidateRanges', capacity.ranges * 4);
    if (capacity.sources !== previous.sources) create('sources', capacity.sources * 16);
    this.#capacity = capacity;
    this.#program = [];
    this.#paramSlot = 0;
    this.#build();
  }

  #defaultBindings(): Record<number, GPUBuffer> {
    const buffers = this.#buffers;
    return {
      1: buffers.baseRays,
      2: this.#rays,
      5: buffers.sourceTerm,
      6: buffers.landingNode,
      7: buffers.landingWeights,
      34: buffers.landingRgb,
      8: buffers.links,
      12: buffers.weights,
      15: buffers.outgoing,
      16: buffers.baseRayMap,
      17: buffers.slots,
      18: buffers.candidateRanges,
      19: buffers.cells,
      20: buffers.candidates,
      21: buffers.candidateLight,
      22: buffers.segments,
      23: buffers.faces,
      24: buffers.scene,
      25: buffers.slopes,
      26: buffers.axis,
      27: this.fluence,
      28: buffers.indexMap,
      29: buffers.partial,
      30: buffers.indirect,
      31: buffers.counters,
      33: buffers.sources,
      ...(this.options.adjointGather ? ({ 9: buffers.adjointAccumulator } as Record<number, GPUBuffer>) : {}),
    };
  }

  #add(
    label: string,
    pipelineName: string,
    count: number,
    params: Partial<{ width: number; orientation: number; level: number }>,
    overrides: Record<number, GPUBuffer> = {},
    extra: Partial<Dispatch> = {},
  ) {
    const offset = this.#paramSlot++ * 256;
    this.#paramInts.set([params.width ?? 0, count, params.orientation ?? 0, 0], offset / 4);
    this.#paramInts[offset / 4 + 10] = params.level ?? 0;
    const { pipeline, bindings } = this.#pipelines[pipelineName],
      buffers = { ...this.#defaultBindings(), ...overrides };
    const entries = bindings.map((binding) =>
      binding === 0
        ? { binding: 0, resource: { buffer: this.#params, offset, size: 64 } }
        : { binding, resource: { buffer: buffers[binding] } },
    );
    for (const entry of entries)
      if (!('size' in entry.resource) && !entry.resource.buffer)
        throw new Error(`${label}: no buffer for binding ${entry.binding}`);
    this.#program.push({
      label,
      pipeline,
      bindGroup: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }),
      count,
      workgroupSize: WORKGROUP,
      ...extra,
    });
  }

  #build() {
    const { N } = this,
      buffers = this.#buffers,
      levels = Math.log2(N) + 1;
    const downState = (width: number) => this.#downStates[Math.log2(width) % 2];
    const indirect = (orientation: number, level: number) => ({ indirect: 12 * (orientation * levels + level) });
    const scanGroups = (perGroup: number) => (): [number, number] => [
      Math.min(Math.ceil(this.cellCount / perGroup), MAX_GROUPS),
      Math.ceil(Math.ceil(this.cellCount / perGroup) / MAX_GROUPS),
    ];
    this.#add('cells', 'cells', 0, {});
    this.#add('scan1', 'scan1', 0, {}, {}, { groups: scanGroups(1024) });
    this.#add('scan2', 'scan2', 0, {}, {}, { groups: () => [1, 1] });
    this.#add('scan3', 'scan3', 0, {}, {}, { groups: scanGroups(256) });
    this.#add('ranges', 'ranges', 0, {}, {}, { groups: () => [1, 1] });
    this.#add('writeCandidates', 'writeCandidates', 0, {});
    this.#add('indexMap', 'indexMap', N * N, {});
    const baseRayPasses = ['baseRaysA', 'overlapA', 'baseRaysB', 'baseRaysC', 'overlapB', 'overlapC'];
    for (let orientation = 0; orientation < 2; orientation++)
      for (const name of baseRayPasses)
        this.#add(`${name} ${orientation}`, name, 0, { orientation, level: 0 }, {}, indirect(orientation, 0));
    this.#add('cutBaseRays', 'cutBaseRays', 0, {});
    for (let orientation = 0; orientation < 2; orientation++)
      for (let width = 2; width <= N; width *= 2)
        this.#add(`up ${orientation} ${width}`, 'up', rayCount(N, width), { width, orientation });
    for (let orientation = 0; orientation < 2; orientation++)
      for (let level = 1; level < levels; level++)
        this.#add(
          `faceUp ${orientation} ${level}`,
          'faceUp',
          0,
          { orientation, level },
          {},
          indirect(orientation, level),
        );
    if (this.options.adjointGather)
      for (let orientation = 0; orientation < 2; orientation++)
        this.#add(
          `gatherAdjoint ${orientation}`,
          'gatherAdjoint',
          0,
          { orientation, level: levels - 1 },
          {},
          indirect(orientation, levels - 1),
        );
    this.#add('faceTable', 'faceTable', 0, {}, { 11: buffers.incoming });
    this.#add('landingSource', 'landingSource', 0, {}, { 11: buffers.incoming });
    for (let bounce = 0; bounce < this.bounces; bounce++)
      this.#add(bounce === this.bounces - 1 ? 'bounce last' : 'bounce', 'bounce', 0, {}, { 11: buffers.incoming });
    if (this.options.closeBounces) {
      this.#add('bounce close residual', 'residual', 0, {}, { 10: buffers.incoming, 11: buffers.incomingSpare });
      this.#add('bounce close sum', 'sum', 0, {}, { 11: buffers.incomingSpare }, { groups: () => [1, 1] });
      this.#add('bounce close apply', 'apply', 0, {}, { 10: buffers.incomingSpare, 11: buffers.incoming });
    }
    this.#add('outgoing', 'outgoing', 0, {}, { 10: buffers.incoming });
    for (let orientation = 0; orientation < 2; orientation++)
      this.#add(
        `deposit ${orientation}`,
        'deposit',
        0,
        { orientation, level: levels - 1 },
        { 10: buffers.incoming },
        indirect(orientation, levels - 1),
      );
    for (let orientation = 0; orientation < 2; orientation++)
      for (let level = levels - 2; level >= 0; level--)
        this.#add(
          `faceDown ${orientation} ${level}`,
          'faceDown',
          0,
          { orientation, level },
          { 14: this.#seeds[orientation], 13: this.#seedMasks[orientation] },
          indirect(orientation, level),
        );
    for (let orientation = 0; orientation < 2; orientation++) {
      const seeds = { 14: this.#seeds[orientation], 13: this.#seedMasks[orientation] };
      this.#add(`down top ${orientation}`, 'top', rayCount(N, N), { orientation }, { 4: downState(N), ...seeds });
      for (let width = N / 2; width >= 1; width /= 2)
        this.#add(
          `down ${orientation} ${width}`,
          'down',
          rayCount(N, width),
          { width, orientation },
          { 3: downState(2 * width), 4: downState(width), ...seeds },
        );
      this.#add(`pixels ${orientation}`, 'pixels', N * N, { orientation }, { 3: downState(1) });
    }
  }

  upload(emission: Float32Array, opacity: Float32Array) {
    const { N } = this,
      pixelCount = N * N,
      perChannel = emission.length === 3 * pixelCount;
    if (!this.#uploads || this.#uploads.scene.length !== pixelCount * 4) {
      this.#uploads = {
        baseRays: new Float32Array(4 * pixelCount * 4),
        slopes: new Float32Array(4 * pixelCount * 4),
        scene: new Float32Array(pixelCount * 4),
      };
    }
    const { baseRays, slopes, scene } = this.#uploads,
      chordTerms = [0, 0, 0, 0];
    let lastKappa = NaN;
    for (let x = 0; x < N; x++)
      for (let y = 0; y < N; y++) {
        const pixel = x * N + y,
          clamped = Math.min(opacity[pixel], 1 - 1e-7),
          kappa = -Math.log1p(-clamped);
        const red = perChannel ? emission[3 * pixel] : emission[pixel],
          green = perChannel ? emission[3 * pixel + 1] : emission[pixel],
          blue = perChannel ? emission[3 * pixel + 2] : emission[pixel];
        scene[4 * pixel] = red;
        scene[4 * pixel + 1] = green;
        scene[4 * pixel + 2] = blue;
        scene[4 * pixel + 3] = kappa;
        if (kappa !== lastKappa) {
          for (let chord = 0; chord < 2; chord++) {
            const depth = kappa * (CHORD[chord] / 2);
            chordTerms[2 * chord] = depth < 1e-5 ? 1 - depth / 2 : -Math.expm1(-depth) / depth;
            chordTerms[2 * chord + 1] = Math.exp(-depth);
          }
          lastKappa = kappa;
        }
        for (let chord = 0; chord < 2; chord++) {
          const halfChord = CHORD[chord] / 2,
            meanFactor = chordTerms[2 * chord],
            transmittance = chordTerms[2 * chord + 1];
          for (let orientation = 0; orientation < 2; orientation++) {
            const offset =
              4 * (((orientation * 2 + chord) * N + (orientation === 0 ? x : y)) * N + (orientation === 0 ? y : x));
            baseRays[offset] = red * (1 - transmittance);
            baseRays[offset + 1] = green * (1 - transmittance);
            baseRays[offset + 2] = blue * (1 - transmittance);
            baseRays[offset + 3] = transmittance;
            slopes[offset] = halfChord * meanFactor;
            slopes[offset + 1] = 4 * red * halfChord * (1 - meanFactor);
            slopes[offset + 2] = 4 * green * halfChord * (1 - meanFactor);
            slopes[offset + 3] = 4 * blue * halfChord * (1 - meanFactor);
          }
        }
      }
    const queue = this.device.queue;
    queue.writeBuffer(this.#buffers.baseRays, 0, baseRays);
    queue.writeBuffer(this.#buffers.slopes, 0, slopes);
    queue.writeBuffer(this.#buffers.scene, 0, scene);
  }

  setFaces(input: Face[] | Face[][]) {
    const perChannel: Face[][] =
      input.length && Array.isArray(input[0])
        ? (input as Face[][])
        : [input as Face[], input as Face[], input as Face[]];
    const faces = perChannel[0],
      N = this.N,
      levels = Math.log2(N) + 1;
    if (faces.length > MAX_FACES) throw new Error('too many faces');
    this.faceCount = faces.length;
    const dispersive = faces.some(
      (face, faceIndex) =>
        face.kind === 'glass' &&
        perChannel.some((channelFaces) =>
          (channelFaces[faceIndex].index ?? [1, 1]).some((value, side) => value !== (face.index ?? [1, 1])[side]),
        ),
    );
    this.copies = dispersive ? 3 : 1;
    const lengths = faces.map(lengthOf);
    const tNodes = lengths.map((length) => Math.max(2, Math.ceil(T_NODES_PER_PIXEL * length)));
    faces.forEach((face, faceIndex) => {
      if (face.kind.startsWith('portal'))
        tNodes[faceIndex] = tNodes[face.partner!] = Math.max(tNodes[faceIndex], tNodes[face.partner!]);
    });
    const faceData = new ArrayBuffer(Math.max(FACE_BYTES, faces.length * FACE_BYTES)),
      faceFloats = new Float32Array(faceData),
      faceInts = new Int32Array(faceData);
    const vRange = Math.max(
      1,
      ...perChannel.flatMap((channelFaces) =>
        channelFaces.flatMap((face, faceIndex) => sides(face, faceIndex).map((side) => side.index)),
      ),
    );
    this.vNodes = 2 * Math.ceil((V_NODES_PER_PIXEL * vRange * this.N) / 2);
    const vNodes = this.vNodes;
    const channelSides = faces.map((_, faceIndex) =>
      perChannel.map((channelFaces) => sides(channelFaces[faceIndex], faceIndex)),
    );
    const layout: SideLayout[] = faces.flatMap((_, faceIndex) =>
      [0, 1].map((side): SideLayout => {
        const sideCopies = channelSides[faceIndex];
        const maxIndex = Math.max(...sideCopies.map((copy) => copy[side].index));
        const inert = sideCopies.every(
          (copy) => copy[side].mode === 0 && copy[side].reflect === 0 && copy[side].transmit === 0,
        );
        let dark = 0;
        while (dark < vNodes / 2 && ((dark + 0.5) * 2 * vRange) / vNodes - vRange <= -maxIndex) dark++;
        const trim = Math.max(0, dark - 2);
        const copies = sideCopies.some((copy) => copy[side].index !== sideCopies[0][side].index) ? 3 : 1;
        return { face: faceIndex, side, inert, trim, vNodes: vNodes - 2 * trim, base: 0, sourceBase: -1, copies };
      }),
    );
    const ranked = [...layout.filter((entry) => !entry.inert), ...layout.filter((entry) => entry.inert)];
    let base = 0,
      activeEntries = -1,
      sourceTotal = 0;
    ranked.forEach((entry) => {
      if (entry.inert && activeEntries < 0) activeEntries = base;
      entry.base = base;
      base += entry.copies * tNodes[entry.face] * entry.vNodes;
      if (entry.side === 1 && faces[entry.face].source) {
        entry.sourceBase = sourceTotal;
        sourceTotal += entry.copies * tNodes[entry.face] * entry.vNodes;
      }
    });
    if (activeEntries < 0) activeEntries = base;
    const ends = faces.flatMap(
      (face, faceIndex) =>
        [
          [faceIndex, face.start],
          [faceIndex, face.end],
        ] as [number, Point][],
    );
    const freeAt = (faceIndex: number, point: Point) =>
      !ends.some(([other, end]) => other !== faceIndex && Math.hypot(end[0] - point[0], end[1] - point[1]) < 1e-3);
    const freeEnds = faces.map(
      (face, faceIndex) => (freeAt(faceIndex, face.start) ? 1 : 0) + (freeAt(faceIndex, face.end) ? 2 : 0),
    );
    const faceWords = FACE_BYTES / 4;
    faces.forEach((face, faceIndex) => {
      const offset = faceIndex * faceWords;
      faceFloats.set([face.start[0], face.start[1], face.end[0], face.end[1], lengths[faceIndex]], offset);
      faceInts[offset + 5] = layout[2 * faceIndex].base;
      faceInts[offset + 6] = tNodes[faceIndex];
      faceInts[offset + 7] = face.arc ? 1 : 0;
      if (face.arc)
        faceFloats.set(
          [face.arc.center[0], face.arc.center[1], face.arc.radius, face.arc.startAngle, face.arc.sweepAngle],
          offset + 8,
        );
      faceFloats[offset + 13] = freeEnds[faceIndex];
      const copies = channelSides[faceIndex];
      for (let side = 0; side < 2; side++) {
        const sideOffset = offset + 16 + 24 * side,
          sideLayout = layout[2 * faceIndex + side],
          rankedLayout = ranked[2 * faceIndex + side];
        const [red, green, blue] = copies.map((copy) => copy[side]);
        faceFloats.set(
          [
            red.index,
            green.index,
            blue.index,
            sideLayout.copies,
            red.reflect,
            green.reflect,
            blue.reflect,
            0,
            red.transmit,
            green.transmit,
            blue.transmit,
            0,
            green.reflect,
            green.transmit,
          ],
          sideOffset,
        );
        faceInts[sideOffset + 14] = red.linkedFace;
        faceInts[sideOffset + 15] = red.linkedSide;
        faceInts[sideOffset + 16] = red.mode;
        faceInts[sideOffset + 17] = sideLayout.base;
        faceInts[sideOffset + 18] = sideLayout.vNodes;
        faceInts[sideOffset + 19] = sideLayout.trim;
        faceInts[sideOffset + 20] = sideLayout.sourceBase;
        faceInts[sideOffset + 21] = rankedLayout.base;
        faceInts[sideOffset + 22] = 2 * rankedLayout.face + rankedLayout.side;
      }
    });
    this.tableSize = base;
    const total = base;
    this.entries = total;
    this.inertEntries = total - activeEntries;

    const pointAt = (faceIndex: number, along: number): Point => {
      const face = faces[faceIndex];
      if (!face.arc)
        return [
          face.start[0] + (along / lengths[faceIndex]) * (face.end[0] - face.start[0]),
          face.start[1] + (along / lengths[faceIndex]) * (face.end[1] - face.start[1]),
        ];
      const angle = face.arc.startAngle + Math.sign(face.arc.sweepAngle) * (along / face.arc.radius);
      return [
        face.arc.center[0] + face.arc.radius * Math.cos(angle),
        face.arc.center[1] + face.arc.radius * Math.sin(angle),
      ];
    };
    const segments: number[][] = [];
    faces.forEach((face, faceIndex) => {
      const side = sides(perChannel[1][faceIndex], faceIndex)[0],
        transmittance = side.mode === 0 && side.linkedFace === faceIndex ? side.transmit : 0;
      const count = face.arc
        ? Math.max(
            1,
            Math.ceil(lengths[faceIndex] / ARC_SEGMENT_LENGTH),
            Math.ceil(Math.abs(face.arc.sweepAngle) / (Math.PI / 8)),
          )
        : 1;
      for (let i = 0; i < count; i++) {
        const tStart = (lengths[faceIndex] * i) / count,
          tEnd = (lengths[faceIndex] * (i + 1)) / count;
        const startReach = i === 0 ? (freeEnds[faceIndex] & 1 ? 0.5 : JOIN_REACH) : 0,
          endReach = i === count - 1 ? (freeEnds[faceIndex] & 2 ? 0.5 : JOIN_REACH) : 0;
        segments.push([faceIndex, tStart, tEnd, transmittance, startReach, endReach]);
      }
    });
    const segmentCount = (this.segmentCount = segments.length);
    const ranges = new Int32Array(8 * levels + 4 * 2 * levels * segmentCount);
    let cell = 0,
      candidateBound = 0,
      slotBound = 0;
    const samples = segments.map(([faceIndex, tStart, tEnd, , startReach, endReach]) =>
      Array.from({ length: 17 }, (_, i) =>
        pointAt(faceIndex, tStart - startReach + ((tEnd + endReach - tStart + startReach) * i) / 16),
      ),
    );
    for (let orientation = 0; orientation < 2; orientation++)
      for (let level = 0; level < levels; level++) {
        const width = 1 << level,
          margin = 0.5 * level + 0.5,
          cellStart = cell;
        let levelBound = 0;
        for (let segment = 0; segment < segmentCount; segment++) {
          const points = samples[segment].map(([x, y]) => (orientation === 0 ? [x, y] : [y, x]));
          const pad = faces[segments[segment][0]].arc ? 0.3 : 0;
          const xs = points.map((point) => point[0]),
            minX = Math.min(...xs) - pad,
            maxX = Math.max(...xs) + pad;
          let firstBlock = Math.floor((minX - 1e-3) / width),
            lastBlock = Math.floor((maxX + 1e-3) / width);
          firstBlock = Math.max(firstBlock, 0);
          lastBlock = Math.min(lastBlock, N / width - 1);
          const blockCount = Math.max(0, lastBlock - firstBlock + 1);
          const header = 8 * levels + 4 * ((orientation * levels + level) * segmentCount + segment);
          ranges[header] = cell;
          ranges[header + 1] = firstBlock;
          ranges[header + 2] = blockCount;
          cell += blockCount * (2 * width + 1);
          for (let block = firstBlock; block <= lastBlock; block++) {
            const blockStart = block * width,
              blockEnd = blockStart + width;
            let minY = Infinity,
              maxY = -Infinity,
              hitMinX = Infinity,
              hitMaxX = -Infinity;
            for (let i = 0; i < 16; i++) {
              const [fromX, fromY] = points[i],
                [toX, toY] = points[i + 1];
              const deltaX = toX - fromX;
              let clipStart = 0,
                clipEnd = 1;
              if (Math.abs(deltaX) < 1e-9) {
                if (fromX < blockStart - pad || fromX > blockEnd + pad) continue;
              } else {
                const enter = (blockStart - pad - fromX) / deltaX,
                  exit = (blockEnd + pad - fromX) / deltaX;
                clipStart = Math.max(0, Math.min(enter, exit));
                clipEnd = Math.min(1, Math.max(enter, exit));
                if (clipEnd < clipStart) continue;
              }
              for (const param of [clipStart, clipEnd]) {
                const x = fromX + param * deltaX,
                  y = fromY + param * (toY - fromY);
                minY = Math.min(minY, y);
                maxY = Math.max(maxY, y);
                hitMinX = Math.min(hitMinX, x);
                hitMaxX = Math.max(hitMaxX, x);
              }
            }
            if (minY > maxY) continue;
            if (pad > 0) {
              const ys = points.map((point) => point[1]);
              minY = Math.min(...ys);
              maxY = Math.max(...ys);
            }
            const height = maxY - minY + 2 * pad + 0.1,
              reach = Math.min(width, hitMaxX - hitMinX + 2 * pad);
            levelBound += Math.min(
              (2 * width + 1) * (N + 1),
              Math.ceil((2 * width + 1) * (height + 2 * margin + 3) + Math.ceil(reach + 1) * (width + 1)),
            );
          }
        }
        const rangeIndex = 4 * (orientation * levels + level);
        ranges[rangeIndex + 2] = cellStart;
        ranges[rangeIndex + 3] = cell - cellStart;
        candidateBound += levelBound;
        if (level === 0) slotBound += levelBound;
      }
    this.cellCount = cell;
    this.candidateCapacity = Math.ceil(candidateBound * 1.02) + 1024;
    this.slotCapacity = slotBound + 1024;
    const capacity = this.#capacity;
    const need: Capacity = {
      entries: Math.max(capacity.entries, total),
      cells: Math.max(capacity.cells, cell),
      candidates: Math.max(capacity.candidates, this.candidateCapacity),
      slots: Math.max(capacity.slots, this.slotCapacity),
      segments: Math.max(capacity.segments, segmentCount),
      ranges: Math.max(capacity.ranges, ranges.length),
      sources: Math.max(capacity.sources, sourceTotal),
    };
    const keys = Object.keys(need) as (keyof Capacity)[];
    if (keys.some((key) => need[key] > capacity[key]))
      this.#allocate(
        Object.fromEntries(
          keys.map((key) => [key, need[key] > capacity[key] ? Math.ceil(need[key] * 1.25) : capacity[key]]),
        ) as Capacity,
      );
    this.candidateCapacity = this.#capacity.candidates;
    this.slotCapacity = this.#capacity.slots;
    const segmentData = new ArrayBuffer(Math.max(32, segmentCount * 32)),
      segmentFloats = new Float32Array(segmentData),
      segmentInts = new Int32Array(segmentData);
    segments.forEach((segment, i) => {
      segmentInts[8 * i] = segment[0];
      segmentFloats.set(segment.slice(1), 8 * i + 1);
    });
    const queue = this.device.queue;
    queue.writeBuffer(this.#buffers.faces, 0, faceData);
    queue.writeBuffer(this.#buffers.segments, 0, segmentData);
    queue.writeBuffer(this.#buffers.candidateRanges, 0, ranges);
    if (sourceTotal) this.#writeSources(perChannel[0], lengths, tNodes, sourceTotal, vRange, layout);
    for (let slot = 0; slot < this.#paramSlot; slot++) {
      const offset = slot * 64;
      this.#paramInts[offset + 4] = this.faceCount;
      this.#paramInts[offset + 5] = this.vNodes;
      this.#paramFloats[offset + 6] = vRange;
      this.#paramInts[offset + 7] = total;
      this.#paramInts[offset + 8] = this.copies;
      this.#paramInts[offset + 9] = Math.max(1, base);
      this.#paramInts[offset + 11] = segmentCount;
      this.#paramInts[offset + 12] = cell;
      this.#paramInts[offset + 13] = this.candidateCapacity;
      this.#paramInts[offset + 14] = this.slotCapacity;
    }
    for (const dispatch of this.#program) {
      if (dispatch.label === 'landingSource') dispatch.count = sourceTotal || this.options.adjointGather ? total : 0;
      if (
        dispatch.label === 'faceTable' ||
        dispatch.label === 'bounce last' ||
        dispatch.label === 'outgoing' ||
        dispatch.label.startsWith('bounce close')
      )
        dispatch.count = total;
      if (dispatch.label === 'bounce') dispatch.count = activeEntries;
      if (dispatch.label === 'cells' || dispatch.label === 'writeCandidates') dispatch.count = cell;
      if (dispatch.label === 'cutBaseRays') dispatch.count = this.slotCapacity;
    }
    queue.writeBuffer(this.#params, 0, this.#paramInts, 0, this.#paramSlot * 64);
  }

  #writeSources(
    faces: Face[],
    lengths: number[],
    tNodes: number[],
    total: number,
    vRange: number,
    layout: SideLayout[],
  ) {
    const emitted = new Float32Array(4 * total),
      vNodes = this.vNodes;
    faces.forEach((face, faceIndex) => {
      const sideLayout = layout[2 * faceIndex + 1];
      if (!face.source) return;
      for (let copy = 0; copy < sideLayout.copies; copy++)
        for (let i = 0; i < tNodes[faceIndex]; i++)
          for (let j = 0; j < sideLayout.vNodes; j++) {
            const transverse = ((j + sideLayout.trim + 0.5) * 2 * vRange) / vNodes - vRange,
              along = ((i + 0.5) * lengths[faceIndex]) / tNodes[faceIndex];
            const color = Math.abs(transverse) < 1 ? face.source(along, transverse) : null,
              entry = sideLayout.sourceBase + (copy * tNodes[faceIndex] + i) * sideLayout.vNodes + j;
            if (color)
              for (let channel = 0; channel < 3; channel++)
                if (sideLayout.copies === 1 || channel === copy) emitted[4 * entry + channel] = color[channel];
          }
    });
    this.device.queue.writeBuffer(this.#buffers.sources, 0, emitted);
  }

  get labels() {
    return this.#program.map((dispatch) => dispatch.label);
  }

  encode(
    encoder: GPUCommandEncoder,
    only?: (label: string) => boolean,
    timestamps?: { set: GPUQuerySet; base: number },
  ) {
    encoder.clearBuffer(this.#seedMasks[0]);
    encoder.clearBuffer(this.#seedMasks[1]);
    const hasFaces = this.faceCount > 0;
    encoder.clearBuffer(this.#buffers.baseRayMap);
    if (hasFaces) {
      encoder.clearBuffer(this.#buffers.counters);
      if (this.#buffers.adjointAccumulator) encoder.clearBuffer(this.#buffers.adjointAccumulator);
    }
    const pass = encoder.beginComputePass(
      timestamps
        ? {
            timestampWrites: {
              querySet: timestamps.set,
              beginningOfPassWriteIndex: timestamps.base,
              endOfPassWriteIndex: timestamps.base + 1,
            },
          }
        : undefined,
    );
    for (const dispatch of this.#program) {
      if (only && !only(dispatch.label)) continue;
      const faceWork = !/^(up \d|down top|down \d|pixels|indexMap)/.test(dispatch.label);
      if (!hasFaces && faceWork) continue;
      pass.setPipeline(dispatch.pipeline);
      pass.setBindGroup(0, dispatch.bindGroup);
      if (dispatch.indirect !== undefined) {
        pass.dispatchWorkgroupsIndirect(this.#buffers.indirect, dispatch.indirect);
        continue;
      }
      let groupsX: number, groupsY: number;
      if (dispatch.groups) [groupsX, groupsY] = dispatch.groups();
      else {
        if (dispatch.count === 0) continue;
        const groups = Math.ceil(dispatch.count / dispatch.workgroupSize);
        groupsX = Math.min(groups, MAX_GROUPS);
        groupsY = Math.ceil(groups / MAX_GROUPS);
      }
      if (groupsX > 0) pass.dispatchWorkgroups(groupsX, Math.max(1, groupsY));
    }
    pass.end();
  }

  async read(name: string = 'fluence') {
    const source = name === 'fluence' ? this.fluence : this.#buffers[name];
    const staging = this.device.createBuffer({
      size: source.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const integer = name === 'counters' || name === 'candidateRanges' || name === 'baseRayMap';
    const data = integer
      ? new Uint32Array(staging.getMappedRange().slice(0))
      : new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return data;
  }

  destroy() {
    for (const buffer of [
      ...Object.values(this.#buffers),
      this.#rays,
      ...this.#seeds,
      ...this.#seedMasks,
      ...this.#downStates,
    ])
      buffer.destroy();
  }
}

const lengthOf = (face: Face) =>
  face.arc
    ? face.arc.radius * Math.abs(face.arc.sweepAngle)
    : Math.hypot(face.end[0] - face.start[0], face.end[1] - face.start[1]);

function hologramFace(hologram: PlacedHologram): Face {
  const face: Face = {
      start: [hologram.start[0], hologram.start[1]],
      end: [hologram.end[0], hologram.end[1]],
      kind: 'wall',
    },
    length = lengthOf(face);
  face.source = (along, transverse) => {
    const column = Math.min(hologram.columns - 1, Math.floor((along / length) * hologram.columns)),
      row = Math.min(hologram.rows - 1, Math.max(0, Math.floor(((transverse + 1) / 2) * hologram.rows))),
      offset = 3 * (row * hologram.columns + column);
    return [
      hologram.image[offset] * hologram.brightness,
      hologram.image[offset + 1] * hologram.brightness,
      hologram.image[offset + 2] * hologram.brightness,
    ];
  };
  return face;
}

export function facesOf(scene: Scene): Face[][] {
  type Part = { curve: Curve; face?: number; index?: RGB };
  const parts: Part[] = [
    ...scene.faces.map((sceneFace, face) => ({ curve: sceneFace.curve, face })),
    ...scene.solids.flatMap((solid) =>
      solid.primitives.map((prim) => ({ curve: primCurve(prim), index: solid.index })),
    ),
  ];
  const kept = parts.filter(
    (part) => Math.hypot(part.curve.end[0] - part.curve.start[0], part.curve.end[1] - part.curve.start[1]) >= 0.25,
  );
  const keptIndex = new Map(
    kept.flatMap((part, index) => (part.face === undefined ? [] : [[part.face, index] as const])),
  );
  const geometry = kept.map(({ curve }): Face => {
    const face: Face = { start: [curve.start[0], curve.start[1]], end: [curve.end[0], curve.end[1]], kind: 'wall' };
    if (Math.abs(curve.bend) > 1e-6) face.arc = arcOf(curve);
    return face;
  });
  const lengths = geometry.map(lengthOf),
    hologramFaces = scene.holograms.map(hologramFace).filter((face) => lengthOf(face) >= 0.25);
  return [0, 1, 2].map((channel) => [
    ...kept.map((part, index): Face => {
      const face = geometry[index];
      if (part.index) return { ...face, kind: 'glass', index: [part.index[channel], 1] };
      const sceneFace = scene.faces[part.face!];
      if (sceneFace.kind === 'splitter')
        return {
          ...face,
          kind: 'splitter',
          reflect: sceneFace.reflect[channel],
          transmit: sceneFace.transmit[channel],
        };
      if (sceneFace.kind === 'mirror') return { ...face, kind: 'mirror' };
      if (sceneFace.kind !== 'portal' || !keptIndex.has(sceneFace.partner)) return face;
      const partner = keptIndex.get(sceneFace.partner)!,
        portal: Face = { ...face, kind: 'portal', partner },
        ratio = lengths[index] / lengths[partner];
      if (Math.abs(ratio - 1) < 1e-3) return portal;
      if (sceneFace.scaling === 'etendue') portal.index = [1, Math.max(1, ratio)];
      if (sceneFace.scaling === 'redshift') portal.transmit = ratio ** -3;
      return portal;
    }),
    ...hologramFaces,
  ]);
}

const COPY = /* wgsl */ `
@group(0) @binding(0) var<storage, read> fluence: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> channels: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) globalId: vec3u) {
  let count = arrayLength(&fluence);
  let index = globalId.x + 65535u * 256u * globalId.y;
  if (index >= count) {
    return;
  }
  let value = fluence[index];
  channels[index] = value.x;
  channels[index + count] = value.y;
  channels[index + 2u * count] = value.z;
}`;

export class AtlasRHRC {
  readonly N: number;
  readonly output: GPUBuffer;
  pending = 1;
  #core: AtlasCore;
  #copy: GPUComputePipeline;
  #bindGroup: GPUBindGroup;
  #faceCount = -1;
  #holograms = '';

  constructor(device: GPUDevice, N: number, options: Options = {}) {
    this.N = N;
    this.#core = new AtlasCore(device, N, options);
    this.output = device.createBuffer({ size: 3 * N * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.#copy = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: COPY }), entryPoint: 'main' },
    });
    this.#bindGroup = device.createBindGroup({
      layout: this.#copy.getBindGroupLayout(0),
      entries: [this.#core.fluence, this.output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  setScene(scene: Scene, facesChanged: boolean) {
    this.#core.upload(scene.emission, scene.opacity);
    const holograms = JSON.stringify(scene.holograms);
    if (facesChanged || this.#faceCount < 0 || holograms !== this.#holograms) {
      this.#holograms = holograms;
      const faces = facesOf(scene);
      this.#core.setFaces(faces);
      this.#faceCount = faces[0].length;
    }
    this.pending = 1;
  }

  encode(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites) {
    this.#core.encode(
      encoder,
      undefined,
      timestampWrites ? { set: timestampWrites.querySet, base: timestampWrites.beginningOfPassWriteIndex! } : undefined,
    );
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.#copy);
    pass.setBindGroup(0, this.#bindGroup);
    const groups = Math.ceil((this.N * this.N) / 256);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    pass.end();
    this.pending = 0;
  }

  status() {
    return `${this.#faceCount} faces, ${this.#core.entries} entries`;
  }

  destroy() {
    this.#core.destroy();
    this.output.destroy();
  }
}
