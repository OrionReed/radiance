import type { Curve, Face, GlassSolid, Point, PlacedHologram, Primitive, RGB, Scene } from './types';

export const SPAN = 64;

export interface Lamp {
  kind: 'lamp';
  x: number;
  y: number;
  radius: number;
  brightness: number;
}
export interface Block {
  kind: 'block';
  left: number;
  bottom: number;
  right: number;
  top: number;
  opacity: number;
  emission: number;
}
export interface Disc {
  kind: 'disc';
  x: number;
  y: number;
  radius: number;
  hole?: boolean;
}
export interface GlassShape {
  kind: 'glass';
  form: 'disc' | 'lens' | 'rect' | 'prism' | 'ring' | 'poly';
  x: number;
  y: number;
  angle: number;
  radius?: number;
  aperture?: number;
  thickness?: number;
  frontCurvature?: number;
  backCurvature?: number;
  width?: number;
  height?: number;
  side?: number;
  apex?: number;
  innerRadius?: number;
  outerRadius?: number;
  sweep?: number;
  points?: Point[];
  index: number;
  dispersion: number;
}
export interface Spot {
  kind: 'spot';
  x: number;
  y: number;
  aim: number;
  aperture: number;
  brightness: number;
  width: number;
  profile: 'cone' | 'soft' | 'cosine';
  color: RGB;
}
export interface Hologram {
  kind: 'hologram';
  x: number;
  y: number;
  aim: number;
  aperture: number;
  brightness: number;
  image: HologramImage;
}
export interface HologramImage {
  columns: number;
  rows: number;
  pixels: number[];
}
export type Shape = Lamp | Block | Disc | GlassShape | Spot | Hologram;
export interface Stroke {
  start: Point;
  end: Point;
  width: number;
  kind: 'light' | 'wall' | 'fog';
  brightness: number;
  opacity: number;
}
export interface Splitter {
  reflect: number;
  transmit: number;
  tint: RGB;
  dichroic?: boolean;
}
export interface ModelFace {
  id: number;
  start: Point;
  end: Point;
  bend: number;
  // a portal's partner; its own id for a mirror; null for a wall
  partner: number | null;
  splitter?: Splitter;
  scaling?: 'angles' | 'redshift';
}
export interface SceneModel {
  shapes: Shape[];
  strokes: Stroke[];
  faces: ModelFace[];
}

let nextId = 1;
export const newId = () => nextId++;
export const noteId = (id: number) => (nextId = Math.max(nextId, id + 1));
export function link(first: ModelFace, second: ModelFace) {
  first.partner = second.id;
  second.partner = first.id;
}
export const splitterWeights = (splitter: Splitter) => ({
  reflect: splitter.tint.map((channel) => splitter.reflect * (splitter.dichroic ? 1 - channel : 1)) as RGB,
  transmit: splitter.tint.map((channel) => splitter.transmit * channel) as RGB,
});

export const HOLOGRAM_COLUMNS = 48,
  HOLOGRAM_ROWS = 32;
export const stamp = {
  point: (image: HologramImage, position: number, color: RGB) => {
    for (let row = 0; row < image.rows; row++) addToCell(image, position, (2 * row + 1) / image.rows - 1, color);
  },
  beam: (image: HologramImage, sine: number, from: number, to: number, color: RGB) => {
    for (let column = 0; column < image.columns; column++) {
      const position = (column + 0.5) / image.columns;
      if (position >= from && position <= to) addToCell(image, position, sine, color);
    }
  },
  focus: (image: HologramImage, centre: number, distance: number, color: RGB) => {
    for (let column = 0; column < 4 * image.columns; column++) {
      const position = (column + 0.5) / (4 * image.columns),
        offset = centre - position;
      addToCell(image, position, offset / Math.hypot(offset, distance), color);
    }
  },
};
function addToCell(image: HologramImage, position: number, sine: number, color: RGB) {
  const column = Math.min(image.columns - 1, Math.max(0, Math.floor(position * image.columns)));
  const row = Math.min(image.rows - 1, Math.max(0, Math.floor(((sine + 1) / 2) * image.rows)));
  const offset = 3 * (row * image.columns + column);
  for (let i = 0; i < 3; i++) image.pixels[offset + i] = color[i];
}
export function newHologramImage(): HologramImage {
  const image: HologramImage = {
    columns: HOLOGRAM_COLUMNS,
    rows: HOLOGRAM_ROWS,
    pixels: new Array(3 * HOLOGRAM_COLUMNS * HOLOGRAM_ROWS).fill(0),
  };
  stamp.focus(image, 0.5, 0.6, [1, 0.62, 0.25]);
  stamp.point(image, 0.12, [0.3, 0.55, 1]);
  stamp.beam(image, 0.45, 0.62, 0.92, [0.35, 1, 0.45]);
  return image;
}

export function rasterise(model: SceneModel, resolution: number, cursor: Stroke | null = null): Scene {
  const scale = resolution / SPAN,
    opacity = new Float32Array(resolution * resolution),
    emission = new Float32Array(resolution * resolution);
  const forPixelsIn = (
    left: number,
    bottom: number,
    right: number,
    top: number,
    visit: (index: number, centreX: number, centreY: number) => void,
  ) => {
    const xStart = Math.max(0, Math.floor(left * scale)),
      xEnd = Math.min(resolution - 1, Math.ceil(right * scale));
    const yStart = Math.max(0, Math.floor(bottom * scale)),
      yEnd = Math.min(resolution - 1, Math.ceil(top * scale));
    for (let i = xStart; i <= xEnd; i++)
      for (let j = yStart; j <= yEnd; j++) visit(i * resolution + j, (i + 0.5) / scale, (j + 0.5) / scale);
  };
  const fogOpacity = (given: number) => (given >= 1 ? 1 : 1 - (1 - given) ** (128 / resolution));
  for (const shape of [
    ...model.shapes.filter((candidate) => candidate.kind !== 'lamp'),
    ...model.shapes.filter((candidate) => candidate.kind === 'lamp'),
  ]) {
    if (shape.kind === 'block')
      forPixelsIn(shape.left, shape.bottom, shape.right, shape.top, (index, centreX, centreY) => {
        if (centreX > shape.left && centreX < shape.right && centreY > shape.bottom && centreY < shape.top) {
          opacity[index] = fogOpacity(shape.opacity);
          emission[index] = shape.emission;
        }
      });
    else if (shape.kind === 'disc')
      forPixelsIn(
        shape.x - shape.radius,
        shape.y - shape.radius,
        shape.x + shape.radius,
        shape.y + shape.radius,
        (index, centreX, centreY) => {
          if ((centreX - shape.x) ** 2 + (centreY - shape.y) ** 2 < shape.radius * shape.radius) {
            opacity[index] = shape.hole ? 0 : 1;
            emission[index] = 0;
          }
        },
      );
    else if (shape.kind === 'lamp')
      forPixelsIn(
        shape.x - shape.radius,
        shape.y - shape.radius,
        shape.x + shape.radius,
        shape.y + shape.radius,
        (index, centreX, centreY) => {
          if ((centreX - shape.x) ** 2 + (centreY - shape.y) ** 2 < shape.radius * shape.radius) {
            opacity[index] = 1;
            emission[index] = shape.brightness;
          }
        },
      );
  }
  for (const stroke of cursor ? [...model.strokes, cursor] : model.strokes) {
    const halfWidth = stroke.width / 2,
      [startX, startY] = stroke.start,
      [endX, endY] = stroke.end;
    const deltaX = endX - startX,
      deltaY = endY - startY,
      lengthSquared = deltaX * deltaX + deltaY * deltaY;
    forPixelsIn(
      Math.min(startX, endX) - halfWidth,
      Math.min(startY, endY) - halfWidth,
      Math.max(startX, endX) + halfWidth,
      Math.max(startY, endY) + halfWidth,
      (index, centreX, centreY) => {
        const fraction =
          lengthSquared > 0
            ? Math.max(0, Math.min(1, ((centreX - startX) * deltaX + (centreY - startY) * deltaY) / lengthSquared))
            : 0;
        if (
          Math.max(Math.abs(centreX - startX - fraction * deltaX), Math.abs(centreY - startY - fraction * deltaY)) >
          halfWidth
        )
          return;
        opacity[index] = stroke.kind === 'fog' ? fogOpacity(stroke.opacity) : 1;
        emission[index] = stroke.kind === 'light' ? stroke.brightness : 0;
      },
    );
  }
  for (const face of model.faces) {
    const points = chordPoints(toPixels(face, scale));
    for (let segment = 0; segment + 1 < points.length; segment++) {
      const [x0, y0] = points[segment],
        [x1, y1] = points[segment + 1],
        chordLength = Math.hypot(x1 - x0, y1 - y0);
      if (chordLength < 1e-9) continue;
      const tangentX = (x1 - x0) / chordLength,
        tangentY = (y1 - y0) / chordLength,
        normalX = tangentY,
        normalY = -tangentX;
      const midX = (x0 + x1) / 2,
        midY = (y0 + y1) / 2;
      const pixelHalfDepth = (Math.abs(normalX) + Math.abs(normalY)) / 2,
        reach = chordLength / 2 + 3;
      const xStart = Math.max(0, Math.floor(midX - reach)),
        xEnd = Math.min(resolution - 1, Math.ceil(midX + reach));
      const yStart = Math.max(0, Math.floor(midY - reach)),
        yEnd = Math.min(resolution - 1, Math.ceil(midY + reach));
      for (let i = xStart; i <= xEnd; i++)
        for (let j = yStart; j <= yEnd; j++) {
          const offsetX = i + 0.5 - midX,
            offsetY = j + 0.5 - midY;
          const depth = offsetX * normalX + offsetY * normalY,
            alongChord = offsetX * tangentX + offsetY * tangentY;
          if (
            Math.abs(alongChord) <= chordLength / 2 &&
            depth >= (face.splitter ? -1 : -pixelHalfDepth + 1e-9) &&
            depth < 1
          ) {
            opacity[i * resolution + j] = 0;
            emission[i * resolution + j] = 0;
          }
        }
    }
  }
  return {
    size: resolution,
    opacity,
    emission,
    faces: sceneFaces(model, scale),
    solids: glassSolids(model, resolution),
    holograms: placedHolograms(model, resolution),
  };
}

const toPixels = (curve: Curve, scale: number): Curve => ({
  start: [curve.start[0] * scale, curve.start[1] * scale],
  end: [curve.end[0] * scale, curve.end[1] * scale],
  bend: curve.bend * scale,
});

function sceneFaces(model: SceneModel, scale: number): Face[] {
  const indexOfId = new Map(model.faces.map((face, index) => [face.id, index]));
  return model.faces.map((face): Face => {
    const curve = toPixels(face, scale);
    if (face.splitter) return { kind: 'splitter', curve, ...splitterWeights(face.splitter) };
    if (face.partner === face.id) return { kind: 'mirror', curve };
    const partner = face.partner === null ? undefined : indexOfId.get(face.partner);
    if (partner === undefined || model.faces[partner].splitter) return { kind: 'wall', curve };
    return { kind: 'portal', curve, partner, scaling: face.scaling ?? model.faces[partner].scaling ?? 'etendue' };
  });
}

export function scaleLoop(model: SceneModel): number | null {
  if (!model.faces.some((face) => face.scaling === 'redshift')) return null;
  const resolution = 128,
    scale = resolution / SPAN,
    { opacity } = rasterise(model, resolution);
  const roomOfPixel = new Int32Array(resolution * resolution).fill(-1);
  let roomCount = 0;
  for (let seed = 0; seed < resolution * resolution; seed++) {
    if (roomOfPixel[seed] >= 0 || opacity[seed] >= 0.999) continue;
    const stack = [seed];
    roomOfPixel[seed] = roomCount;
    while (stack.length) {
      const pixel = stack.pop()!,
        pixelX = Math.floor(pixel / resolution),
        pixelY = pixel % resolution;
      for (const [stepX, stepY] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ]) {
        const nextX = pixelX + stepX,
          nextY = pixelY + stepY,
          neighbour = nextX * resolution + nextY;
        if (
          nextX < 0 ||
          nextY < 0 ||
          nextX >= resolution ||
          nextY >= resolution ||
          roomOfPixel[neighbour] >= 0 ||
          opacity[neighbour] >= 0.999
        )
          continue;
        roomOfPixel[neighbour] = roomCount;
        stack.push(neighbour);
      }
    }
    roomCount++;
  }
  const roomBehind = (face: ModelFace) => {
    const curve = toPixels(face, scale),
      [midX, midY] = along(curve, 2)[1];
    const chordLength = Math.hypot(curve.end[0] - curve.start[0], curve.end[1] - curve.start[1]) || 1;
    const pixelX = Math.floor(midX + (1.5 * (curve.end[1] - curve.start[1])) / chordLength),
      pixelY = Math.floor(midY - (1.5 * (curve.end[0] - curve.start[0])) / chordLength);
    return pixelX >= 0 && pixelY >= 0 && pixelX < resolution && pixelY < resolution
      ? roomOfPixel[pixelX * resolution + pixelY]
      : -1;
  };
  const faceById = new Map(model.faces.map((face) => [face.id, face])),
    edges: [number, number, number][] = [];
  for (const face of model.faces) {
    const partner =
      face.partner === null || face.partner === face.id || face.splitter ? undefined : faceById.get(face.partner);
    if (!partner) continue;
    const fromRoom = roomBehind(face),
      toRoom = roomBehind(partner);
    if (fromRoom < 0 || toRoom < 0) continue;
    const logScale =
      face.scaling === 'redshift' || partner.scaling === 'redshift'
        ? Math.log(arcLength(partner) / arcLength(face))
        : 0;
    edges.push([fromRoom, toRoom, logScale], [toRoom, fromRoom, -logScale]);
  }
  const logScaleOfRoom = new Map<number, number>();
  for (const [startRoom] of edges) {
    if (logScaleOfRoom.has(startRoom)) continue;
    logScaleOfRoom.set(startRoom, 0);
    const queue = [startRoom];
    while (queue.length) {
      const room = queue.shift()!;
      for (const [fromRoom, toRoom, logScale] of edges) {
        if (fromRoom !== room) continue;
        const expected = logScaleOfRoom.get(room)! + logScale;
        if (!logScaleOfRoom.has(toRoom)) {
          logScaleOfRoom.set(toRoom, expected);
          queue.push(toRoom);
        } else if (Math.abs(logScaleOfRoom.get(toRoom)! - expected) > 1e-3)
          return Math.exp(Math.abs(logScaleOfRoom.get(toRoom)! - expected));
      }
    }
  }
  return null;
}

export function apertureEnds(opening: Spot | Hologram, resolution: number) {
  const scale = resolution / SPAN,
    aim = (opening.aim * Math.PI) / 180,
    halfLength = Math.max(0.5, (opening.aperture * scale) / 2);
  const tangent: Point = [-Math.sin(aim), Math.cos(aim)],
    centre: Point = [opening.x * scale, opening.y * scale];
  return {
    start: [centre[0] - tangent[0] * halfLength, centre[1] - tangent[1] * halfLength] as Point,
    end: [centre[0] + tangent[0] * halfLength, centre[1] + tangent[1] * halfLength] as Point,
  };
}

const GAUSS_NODES = [
  -0.9602898565, -0.7966664774, -0.5255324099, -0.1834346425, 0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565,
];
const GAUSS_WEIGHTS = [
  0.1012285363, 0.2223810345, 0.3137066459, 0.3626837834, 0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363,
];
const SPOT_ROWS = 1024;
function spotImage(spot: Spot): number[] {
  const width =
      spot.profile === 'cosine' ? Math.PI : spot.width > 0 ? (spot.width * Math.PI) / 180 : (0.05 * Math.PI) / 180,
    halfWidth = width / 2;
  const profile =
    spot.profile === 'soft' && spot.width > 0
      ? (angle: number) => Math.cos((Math.min(1, Math.abs(angle) / halfWidth) * Math.PI) / 2) ** 2 / halfWidth
      : spot.profile === 'cosine'
        ? Math.cos
        : () => 1 / width;
  const rgb: number[] = [];
  for (let row = 0; row < SPOT_ROWS; row++) {
    const angleLow = Math.asin((2 * row) / SPOT_ROWS - 1),
      angleHigh = Math.asin((2 * row + 2) / SPOT_ROWS - 1),
      angleMid = (angleLow + angleHigh) / 2;
    const clippedLow = Math.max(angleMid - (angleHigh - angleLow) / 2, -halfWidth),
      clippedHigh = Math.min(angleMid + (angleHigh - angleLow) / 2, halfWidth);
    let integral = 0;
    for (let q = 0; q < 8 && clippedHigh > clippedLow; q++)
      integral +=
        0.5 *
        (clippedHigh - clippedLow) *
        GAUSS_WEIGHTS[q] *
        profile(0.5 * (clippedLow + clippedHigh) + 0.5 * (clippedHigh - clippedLow) * GAUSS_NODES[q]);
    rgb.push(...spot.color.map((channel) => (channel * integral) / (angleHigh - angleLow)));
  }
  return rgb;
}

function placedHolograms(model: SceneModel, resolution: number): PlacedHologram[] {
  const holograms: PlacedHologram[] = [];
  for (const shape of model.shapes) {
    if (shape.kind === 'hologram')
      holograms.push({
        ...apertureEnds(shape, resolution),
        columns: shape.image.columns,
        rows: shape.image.rows,
        image: shape.image.pixels,
        brightness: shape.brightness,
      });
    else if (shape.kind === 'spot')
      holograms.push({
        ...apertureEnds(shape, resolution),
        columns: 1,
        rows: SPOT_ROWS,
        image: spotImage(shape),
        brightness: shape.brightness,
      });
  }
  return holograms;
}

function chordPoints(curve: Curve): Point[] {
  if (Math.abs(curve.bend) < 1e-6) return [curve.start, curve.end];
  const chordLength = Math.hypot(curve.end[0] - curve.start[0], curve.end[1] - curve.start[1]);
  return along(curve, Math.max(2, Math.ceil(chordLength * 1.5)));
}

export const glassSize = (glass: GlassShape) =>
  glass.form === 'disc'
    ? glass.radius ?? 4
    : glass.form === 'lens'
      ? glass.aperture ?? 12
      : glass.form === 'rect'
        ? glass.width ?? 10
        : glass.form === 'prism'
          ? glass.side ?? 12
          : glass.form === 'ring'
            ? glass.outerRadius ?? 12
            : 8;
export function setGlassSize(glass: GlassShape, size: number) {
  size = Math.max(0.75, size);
  if (glass.form === 'disc') glass.radius = size;
  else if (glass.form === 'lens') glass.aperture = size;
  else if (glass.form === 'rect') glass.width = size;
  else if (glass.form === 'prism') glass.side = size;
  else if (glass.form === 'ring') {
    glass.innerRadius = Math.max(0.5, (glass.innerRadius ?? 8) + size - (glass.outerRadius ?? 12));
    glass.outerRadius = size;
  }
}
const MIN_EDGE_THICKNESS = 0.3;

function localPrims(glass: GlassShape): Primitive[] {
  const polygon = (corners: Point[]): Primitive[] => {
    let twiceArea = 0;
    for (let i = 0; i < corners.length; i++)
      twiceArea +=
        corners[i][0] * corners[(i + 1) % corners.length][1] - corners[(i + 1) % corners.length][0] * corners[i][1];
    const counterClockwise = twiceArea < 0 ? [...corners].reverse() : corners;
    return counterClockwise.map((corner, i) => ({
      kind: 'segment',
      start: corner,
      end: counterClockwise[(i + 1) % counterClockwise.length],
    }));
  };
  switch (glass.form) {
    case 'disc': {
      const radius = glass.radius ?? 4;
      return [0, 1, 2, 3].map((quarter) => ({
        kind: 'arc',
        center: [0, 0],
        radius,
        startAngle: (quarter * Math.PI) / 2,
        sweepAngle: Math.PI / 2,
        outward: 1,
      }));
    }
    case 'rect': {
      const halfWidth = (glass.width ?? 10) / 2,
        halfHeight = (glass.height ?? 2) / 2;
      return polygon([
        [-halfWidth, -halfHeight],
        [halfWidth, -halfHeight],
        [halfWidth, halfHeight],
        [-halfWidth, halfHeight],
      ]);
    }
    case 'prism': {
      const side = glass.side ?? 12,
        apexAngle = ((glass.apex ?? 60) * Math.PI) / 180;
      const halfBase = side * Math.sin(apexAngle / 2),
        height = side * Math.cos(apexAngle / 2);
      return polygon([
        [-halfBase, -height / 3],
        [halfBase, -height / 3],
        [0, (2 * height) / 3],
      ]);
    }
    case 'poly':
      return polygon(
        glass.points ?? [
          [-3, -3],
          [3, -3],
          [0, 3],
        ],
      );
    case 'ring': {
      const innerRadius = Math.max(0.25, Math.min(glass.innerRadius ?? 8, (glass.outerRadius ?? 12) - 0.25)),
        outerRadius = glass.outerRadius ?? 12;
      const sweep = (Math.min(359, Math.max(5, glass.sweep ?? 90)) * Math.PI) / 180,
        startAngle = -sweep / 2;
      const pointAt = (radius: number, angle: number): Point => [radius * Math.cos(angle), radius * Math.sin(angle)];
      return [
        { kind: 'segment', start: pointAt(innerRadius, startAngle), end: pointAt(outerRadius, startAngle) },
        { kind: 'arc', center: [0, 0], radius: outerRadius, startAngle: startAngle, sweepAngle: sweep, outward: 1 },
        {
          kind: 'segment',
          start: pointAt(outerRadius, startAngle + sweep),
          end: pointAt(innerRadius, startAngle + sweep),
        },
        { kind: 'arc', center: [0, 0], radius: innerRadius, startAngle: startAngle, sweepAngle: sweep, outward: -1 },
      ];
    }
    case 'lens': {
      const halfAperture = (glass.aperture ?? 12) / 2,
        frontCurvature = glass.frontCurvature ?? 0,
        backCurvature = glass.backCurvature ?? 0;
      const surface = (curvature: number) => {
        if (Math.abs(curvature) < 1e-4) return { sag: 0, radius: 0, halfAngle: 0 };
        const radius = Math.max(1 / Math.abs(curvature), halfAperture + 1e-6),
          halfAngle = Math.asin(halfAperture / radius);
        return { sag: radius - Math.sqrt(radius * radius - halfAperture * halfAperture), radius, halfAngle };
      };
      const front = surface(frontCurvature),
        back = surface(backCurvature);
      let thickness = glass.thickness ?? 3;
      const edgeThickness = thickness - Math.sign(frontCurvature) * front.sag - Math.sign(backCurvature) * back.sag;
      if (edgeThickness < MIN_EDGE_THICKNESS) thickness += MIN_EDGE_THICKNESS - edgeThickness;
      const frontX = -thickness / 2 + (frontCurvature > 0 ? front.sag : frontCurvature < 0 ? -front.sag : 0);
      const backX = thickness / 2 - (backCurvature > 0 ? back.sag : backCurvature < 0 ? -back.sag : 0);
      const prims: Primitive[] = [{ kind: 'segment', start: [frontX, -halfAperture], end: [backX, -halfAperture] }];
      if (Math.abs(backCurvature) < 1e-4)
        prims.push({ kind: 'segment', start: [backX, -halfAperture], end: [backX, halfAperture] });
      else if (backCurvature > 0)
        prims.push({
          kind: 'arc',
          center: [thickness / 2 - back.radius, 0],
          radius: back.radius,
          startAngle: -back.halfAngle,
          sweepAngle: 2 * back.halfAngle,
          outward: 1,
        });
      else
        prims.push({
          kind: 'arc',
          center: [thickness / 2 + back.radius, 0],
          radius: back.radius,
          startAngle: Math.PI - back.halfAngle,
          sweepAngle: 2 * back.halfAngle,
          outward: -1,
        });
      prims.push({ kind: 'segment', start: [backX, halfAperture], end: [frontX, halfAperture] });
      if (Math.abs(frontCurvature) < 1e-4)
        prims.push({ kind: 'segment', start: [frontX, halfAperture], end: [frontX, -halfAperture] });
      else if (frontCurvature > 0)
        prims.push({
          kind: 'arc',
          center: [-thickness / 2 + front.radius, 0],
          radius: front.radius,
          startAngle: Math.PI - front.halfAngle,
          sweepAngle: 2 * front.halfAngle,
          outward: 1,
        });
      else
        prims.push({
          kind: 'arc',
          center: [-thickness / 2 - front.radius, 0],
          radius: front.radius,
          startAngle: -front.halfAngle,
          sweepAngle: 2 * front.halfAngle,
          outward: -1,
        });
      return prims.filter(
        (prim) =>
          prim.kind !== 'segment' || Math.hypot(prim.end[0] - prim.start[0], prim.end[1] - prim.start[1]) > 1e-6,
      );
    }
  }
}

export function glassPrims(glass: GlassShape, scale = 1): Primitive[] {
  const angle = (glass.angle * Math.PI) / 180,
    cos = Math.cos(angle),
    sin = Math.sin(angle);
  const place = (point: Point): Point => [
    (glass.x + cos * point[0] - sin * point[1]) * scale,
    (glass.y + sin * point[0] + cos * point[1]) * scale,
  ];
  return localPrims(glass).flatMap((prim): Primitive[] => {
    if (prim.kind === 'segment') return [{ kind: 'segment', start: place(prim.start), end: place(prim.end) }];
    const count = Math.ceil(prim.sweepAngle / (Math.PI / 2) - 1e-9);
    return Array.from({ length: count }, (_, i) => ({
      kind: 'arc' as const,
      center: place(prim.center),
      radius: prim.radius * scale,
      startAngle: prim.startAngle + angle + ((prim.outward > 0 ? i : count - 1 - i) * prim.sweepAngle) / count,
      sweepAngle: prim.sweepAngle / count,
      outward: prim.outward,
    }));
  });
}

export function primCurve(prim: Primitive): Curve {
  if (prim.kind === 'segment') return { start: prim.start, end: prim.end, bend: 0 };
  const pointAt = (angle: number): Point => [
    prim.center[0] + prim.radius * Math.cos(angle),
    prim.center[1] + prim.radius * Math.sin(angle),
  ];
  const sagitta = prim.radius * (1 - Math.cos(prim.sweepAngle / 2));
  return prim.outward > 0
    ? { start: pointAt(prim.startAngle), end: pointAt(prim.startAngle + prim.sweepAngle), bend: sagitta }
    : { start: pointAt(prim.startAngle + prim.sweepAngle), end: pointAt(prim.startAngle), bend: -sagitta };
}

export function outline(
  prims: Primitive[],
  perArc = (prim: Primitive & { kind: 'arc' }) => Math.max(4, Math.ceil((24 * prim.sweepAngle) / (Math.PI / 2))),
): Point[] {
  const points: Point[] = [];
  for (const prim of prims) {
    if (prim.kind === 'segment') points.push(prim.start);
    else {
      const count = perArc(prim);
      for (let i = 0; i < count; i++) {
        const angle =
          prim.outward > 0
            ? prim.startAngle + (prim.sweepAngle * i) / count
            : prim.startAngle + prim.sweepAngle - (prim.sweepAngle * i) / count;
        points.push([prim.center[0] + prim.radius * Math.cos(angle), prim.center[1] + prim.radius * Math.sin(angle)]);
      }
    }
  }
  return points;
}
export const glassOutline = (glass: GlassShape) => outline(glassPrims(glass));
export function inside(polygon: Point[], point: Point) {
  let isInside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++)
    if (
      polygon[i][1] > point[1] !== polygon[j][1] > point[1] &&
      point[0] <
        ((polygon[j][0] - polygon[i][0]) * (point[1] - polygon[i][1])) / (polygon[j][1] - polygon[i][1]) + polygon[i][0]
    )
      isInside = !isInside;
  return isInside;
}
export const insideGlass = (glass: GlassShape, point: Point) =>
  inside(
    outline(glassPrims(glass), (prim) => Math.max(4, Math.ceil((12 * prim.sweepAngle) / (Math.PI / 2)))),
    point,
  );
export const glassIndex = (glass: GlassShape): RGB => [
  glass.index - glass.dispersion / 2,
  glass.index,
  glass.index + glass.dispersion / 2,
];

function glassSolids(model: SceneModel, resolution: number): GlassSolid[] {
  const scale = resolution / SPAN;
  return model.shapes
    .filter((shape): shape is GlassShape => shape.kind === 'glass')
    .map((glass) => ({
      index: glassIndex(glass),
      primitives: glassPrims(glass, scale),
    }));
}

export function along(curve: Curve, count: number): Point[] {
  const [startX, startY] = curve.start,
    [endX, endY] = curve.end;
  const deltaX = endX - startX,
    deltaY = endY - startY,
    chordLength = Math.hypot(deltaX, deltaY);
  if (Math.abs(curve.bend) < 1e-6 || chordLength < 1e-9)
    return Array.from({ length: count + 1 }, (_, i) => [startX + (deltaX * i) / count, startY + (deltaY * i) / count]);
  const { center: centre, radius, startAngle, sweepAngle: sweep } = arcOf(curve);
  return Array.from({ length: count + 1 }, (_, i) => {
    const angle = startAngle + (sweep * i) / count;
    return [centre[0] + radius * Math.cos(angle), centre[1] + radius * Math.sin(angle)] as Point;
  });
}

export function arcOf(curve: Curve): { center: Point; radius: number; startAngle: number; sweepAngle: number } {
  const [startX, startY] = curve.start,
    [endX, endY] = curve.end,
    sagitta = curve.bend;
  const deltaX = endX - startX,
    deltaY = endY - startY,
    chordLength = Math.hypot(deltaX, deltaY),
    normalX = deltaY / chordLength,
    normalY = -deltaX / chordLength;
  const radius = (chordLength * chordLength) / 4 / (2 * sagitta) + sagitta / 2;
  const centreX = (startX + endX) / 2 + (sagitta - radius) * normalX,
    centreY = (startY + endY) / 2 + (sagitta - radius) * normalY;
  const wrap = (angle: number) => angle - 2 * Math.PI * Math.floor(angle / (2 * Math.PI));
  const startAngle = Math.atan2(startY - centreY, startX - centreX);
  let sweep = wrap(Math.atan2(endY - centreY, endX - centreX) - startAngle);
  if (
    wrap(
      Math.atan2((startY + endY) / 2 + sagitta * normalY - centreY, (startX + endX) / 2 + sagitta * normalX - centreX) -
        startAngle,
    ) > sweep
  )
    sweep -= 2 * Math.PI;
  return { center: [centreX, centreY], radius: Math.abs(radius), startAngle, sweepAngle: sweep };
}

export function arcLength(curve: Curve) {
  const chordLength = Math.hypot(curve.end[0] - curve.start[0], curve.end[1] - curve.start[1]);
  if (Math.abs(curve.bend) < 1e-6) return chordLength;
  const sagitta = Math.abs(curve.bend),
    radius = (chordLength * chordLength) / (8 * sagitta) + sagitta / 2;
  const halfAngle = Math.asin(Math.min(1, chordLength / (2 * radius)));
  return 2 * radius * (sagitta > radius ? Math.PI - halfAngle : halfAngle);
}
