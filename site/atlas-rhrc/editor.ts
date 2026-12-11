import { $, el, type Control, type Spec } from '../_shared/ui';
import {
  SPAN,
  along,
  arcLength,
  glassIndex,
  glassOutline,
  glassSize,
  insideGlass,
  link,
  newId,
  newHologramImage,
  scaleLoop,
  setGlassSize,
  splitterWeights,
  type Hologram,
  type ModelFace,
  type GlassShape,
  type SceneModel,
  type Shape,
  type Spot,
  type Stroke,
} from './scene';
import { hologramEditor } from './hologram-editor';
import type { Point, RGB } from './types';

type Make = (parent: HTMLElement, spec: Spec) => void;

export const editor = {
  model: { shapes: [], strokes: [], faces: [] } as SceneModel,
  selected: null as { kind: 'face'; face: ModelFace } | { kind: 'shape'; shape: Shape } | null,
  pen: { tool: 'select', width: 1, brightness: 1, fog: 0.1, glass: 'ball', shape: 'lamp' },
  gizmos: true,
  hover: null as Point | null,
};
let pairing: ModelFace | null = null,
  drawing: { a: Point; b: Point } | null = null;

interface Page {
  overlay: HTMLCanvasElement;
  controls: Control[];
  segmented: Make;
  slider: Make;
  touch: (faces?: boolean) => void;
  redraw: () => void;
  changed: () => void;
  size: () => number;
}
let page: Page;

const spotPen: Spot = {
  kind: 'spot',
  x: 0,
  y: 0,
  aim: 0,
  aperture: 1,
  brightness: 4,
  width: 30,
  profile: 'cone',
  color: [1, 1, 1],
};
const hologramPen: Hologram = {
  kind: 'hologram',
  x: 0,
  y: 0,
  aim: 0,
  aperture: 19.2,
  brightness: 12,
  image: newHologramImage(),
};

export const TOOLS: [string, string, string][] = [
  ['select', 'select', 'drag faces, their ends, bend (yellow dot) and turn (blue knob); drag lamps, blocks and solids'],
  ['portal', 'portal', 'draw a face, front on the right of the stroke; then pair it (l) and draw or click its partner'],
  ['mirror', 'mirror', 'a face glued to itself'],
  ['splitter', 'splitter', 'a two-sided face that partly reflects and partly transmits'],
  ['shape', 'shape', 'click: a lamp, block or disc'],
  ['wall', 'wall', 'paint a wall'],
  ['fog', 'fog', 'paint an absorbing medium'],
  ['eraser', 'eraser', 'erase strokes'],
  ['spot', 'spot', 'click: a spotlight (drag while placing to aim it)'],
  ['hologram', 'hologram', 'click: a hologram, light set per position and sin θ (drag while placing to aim it)'],
  ['glass', 'glass', 'click: a glass solid'],
];

const curveOf = (face: ModelFace) => ({ start: face.start, end: face.end, bend: face.bend });
const pointsOf = (face: ModelFace, samples = 48) => along(curveOf(face), Math.abs(face.bend) > 1e-6 ? samples : 1);
function frame(face: ModelFace) {
  const dx = face.end[0] - face.start[0],
    dy = face.end[1] - face.start[1],
    length = Math.hypot(dx, dy) || 1e-9;
  const tangent: Point = [dx / length, dy / length],
    normal: Point = [tangent[1], -tangent[0]],
    mid: Point = [(face.start[0] + face.end[0]) / 2, (face.start[1] + face.end[1]) / 2];
  return {
    tangent,
    normal,
    mid,
    length,
    top: [mid[0] + face.bend * normal[0], mid[1] + face.bend * normal[1]] as Point,
  };
}
const BEND_GAP = 2.2;
const bendOf = (face: ModelFace): Point => {
  const { normal, top } = frame(face);
  return [top[0] + BEND_GAP * normal[0], top[1] + BEND_GAP * normal[1]];
};
const knobOf = (face: ModelFace): Point => {
  const { normal, mid } = frame(face),
    distance = Math.min(-2.5, face.bend - 2.5);
  return [mid[0] + distance * normal[0], mid[1] + distance * normal[1]];
};
function distToFace(face: ModelFace, point: Point) {
  const points = pointsOf(face, 32);
  let best = Infinity;
  for (let i = 0; i + 1 < points.length; i++) {
    const [ax, ay] = points[i],
      [bx, by] = points[i + 1],
      dx = bx - ax,
      dy = by - ay,
      lengthSq = dx * dx + dy * dy;
    const fraction =
      lengthSq > 0 ? Math.max(0, Math.min(1, ((point[0] - ax) * dx + (point[1] - ay) * dy) / lengthSq)) : 0;
    best = Math.min(best, Math.hypot(ax + fraction * dx - point[0], ay + fraction * dy - point[1]));
  }
  return best;
}
const aimKnob = (light: Spot | Hologram): Point => [
  light.x + 4 * Math.cos((light.aim * Math.PI) / 180),
  light.y + 4 * Math.sin((light.aim * Math.PI) / 180),
];
function glassHandle(glass: GlassShape): Point {
  const local: Point =
    glass.form === 'lens'
      ? [0, glassSize(glass) / 2]
      : glass.form === 'disc' || glass.form === 'ring'
        ? [glassSize(glass), 0]
        : [glassSize(glass) / 2, 0];
  const angle = (glass.angle * Math.PI) / 180;
  return [
    glass.x + Math.cos(angle) * local[0] - Math.sin(angle) * local[1],
    glass.y + Math.sin(angle) * local[0] + Math.cos(angle) * local[1],
  ];
}

const PAIR_COLOURS = ['#4fc3f7', '#ffb454', '#c792ea', '#7fdbca', '#ff8a80', '#e6c07b', '#82aaff', '#f78fb3'];
const MIRROR_COLOUR = '#d6dde6',
  WALL_COLOUR = '#7d8590';
const rgbOf = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const rgba = (hex: string, alpha: number) => `rgba(${rgbOf(hex).join(',')},${alpha})`;
const backOf = (hex: string) => {
  const [red, green, blue] = rgbOf(hex).map((value) => value / 255),
    max = Math.max(red, green, blue),
    min = Math.min(red, green, blue),
    delta = max - min;
  const hue =
    delta === 0
      ? 0
      : max === red
        ? ((green - blue) / delta + 6) % 6
        : max === green
          ? (blue - red) / delta + 2
          : (red - green) / delta + 4;
  const lightness = (max + min) / 2,
    saturation = delta === 0 ? 0 : delta / (1 - Math.abs(2 * lightness - 1));
  return `hsl(${(hue * 60 - 40 + 360) % 360}, ${Math.round(Math.min(1, saturation) * 45)}%, 24%)`;
};
function labels() {
  const out = new Map<number, { text: string; colour: string }>(),
    faces = editor.model.faces;
  let pairCount = 0;
  for (const face of faces) {
    if (out.has(face.id)) continue;
    if (face.splitter) {
      const settings = face.splitter,
        weights = splitterWeights(settings),
        toHex = (value: number) =>
          Math.round(255 * Math.min(1, 0.35 + 0.65 * value))
            .toString(16)
            .padStart(2, '0');
      out.set(face.id, {
        text: `r ${settings.reflect.toFixed(2)} t ${settings.transmit.toFixed(2)}`,
        colour: `#${weights.transmit.map((value) => toHex(value / Math.max(1e-3, settings.transmit))).join('')}`,
      });
    } else if (face.partner === face.id) out.set(face.id, { text: 'mirror', colour: MIRROR_COLOUR });
    else if (face.partner === null || !faces.some((other) => other.id === face.partner))
      out.set(face.id, { text: 'wall', colour: WALL_COLOUR });
    else {
      const letter = String.fromCharCode(65 + (pairCount % 26)),
        colour = PAIR_COLOURS[pairCount % PAIR_COLOURS.length];
      out.set(face.id, { text: letter, colour });
      out.set(face.partner, { text: letter + '′', colour });
      pairCount++;
    }
  }
  return out;
}
const spotCss = (colour: number[], alpha: number) =>
  `rgba(${colour.map((value) => Math.round((255 * value) / Math.max(1e-6, ...colour))).join(',')},${alpha})`;

export function drawOverlay(context: CanvasRenderingContext2D) {
  const width = page.overlay.width,
    dpr = window.devicePixelRatio || 1,
    gizmos = editor.gizmos,
    faceLabels = labels();
  const toPx = (point: Point): Point => [(point[0] / SPAN) * width, (1 - point[1] / SPAN) * width];
  context.clearRect(0, 0, width, width);
  const stroke = (points: Point[], colour: string, lineWidth: number, dash: number[] = []) => {
    context.strokeStyle = colour;
    context.lineWidth = lineWidth * dpr;
    context.setLineDash(dash.map((length) => length * dpr));
    context.beginPath();
    points.map(toPx).forEach(([x, y], i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
    context.stroke();
    context.setLineDash([]);
  };
  const dot = (point: Point, radius: number, fill: string, outline = '#111') => {
    const [x, y] = toPx(point);
    context.beginPath();
    context.arc(x, y, radius * dpr, 0, 2 * Math.PI);
    context.fillStyle = fill;
    context.fill();
    context.strokeStyle = outline;
    context.lineWidth = 1.5 * dpr;
    context.stroke();
  };
  for (const shape of editor.model.shapes) {
    if (!gizmos) break;
    if (shape.kind === 'glass') {
      const outline = glassOutline(shape).map(toPx);
      context.beginPath();
      outline.forEach(([x, y], i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
      context.closePath();
      context.fillStyle = `rgba(255,255,255,${0.05 + 0.03 * (shape.index - 1)})`;
      context.fill();
      context.strokeStyle = 'rgba(255,255,255,0.10)';
      context.lineWidth = 4 * dpr;
      context.stroke();
      context.strokeStyle = 'rgba(255,255,255,0.75)';
      context.lineWidth = 1.1 * dpr;
      context.stroke();
    } else if (shape.kind === 'spot' || shape.kind === 'hologram') {
      const aimAngle = (shape.aim * Math.PI) / 180,
        across: Point = [-Math.sin(aimAngle), Math.cos(aimAngle)],
        halfLength = shape.aperture / 2;
      const ends: Point[] = [
        [shape.x - across[0] * halfLength, shape.y - across[1] * halfLength],
        [shape.x + across[0] * halfLength, shape.y + across[1] * halfLength],
      ];
      if (shape.kind === 'hologram') {
        stroke(ends, 'rgba(214,170,255,1)', 3);
        continue;
      }
      const halfSpread = shape.profile === 'cosine' ? Math.PI / 2 : (shape.width * Math.PI) / 360;
      for (const [end, side] of [
        [0, -1],
        [1, 1],
      ]) {
        const origin = shape.width > 0 || shape.profile === 'cosine' ? ([shape.x, shape.y] as Point) : ends[end],
          edgeAngle = aimAngle + side * halfSpread;
        stroke(
          [origin, [origin[0] + 7 * Math.cos(edgeAngle), origin[1] + 7 * Math.sin(edgeAngle)]],
          spotCss(shape.color, 0.4),
          1,
          [3, 3],
        );
      }
      stroke(ends, spotCss(shape.color, 1), 3);
    }
  }
  const selectedFace = editor.selected?.kind === 'face' ? editor.selected.face : null;
  const partnerId =
    selectedFace && selectedFace.partner !== null && selectedFace.partner !== selectedFace.id
      ? selectedFace.partner
      : null;
  if (partnerId !== null) {
    const partner = editor.model.faces.find((other) => other.id === partnerId);
    if (partner) stroke([frame(selectedFace!).top, frame(partner).top], 'rgba(255,255,255,0.35)', 1, [4, 4]);
  }
  const unitsPerDevicePx = SPAN / width;
  const offset = (points: Point[], css: number): Point[] => {
    const distance = css * dpr * unitsPerDevicePx;
    return points.map((point, i) => {
      const prev = points[Math.max(0, i - 1)],
        next = points[Math.min(points.length - 1, i + 1)],
        length = Math.hypot(next[0] - prev[0], next[1] - prev[1]) || 1;
      return [
        point[0] + (distance * (next[1] - prev[1])) / length,
        point[1] - (distance * (next[0] - prev[0])) / length,
      ] as Point;
    });
  };
  context.lineCap = 'butt';
  for (const face of editor.model.faces) {
    const { text, colour } = faceLabels.get(face.id)!,
      points = pointsOf(face);
    const isSelected = face === selectedFace || face === pairing,
      shown = isSelected || face.id === partnerId;
    if (!gizmos && !shown) continue;
    const dash = text === 'wall' ? [5, 4] : [];
    stroke(offset(points, -1), backOf(colour), 3, dash);
    stroke(offset(points, 1.5), colour, 2, dash);
    if (!shown) continue;
    const tickPoints =
      Math.abs(face.bend) > 1e-6
        ? pointsOf(face, 12)
        : along(curveOf(face), Math.max(2, Math.round(frame(face).length / 3)));
    for (let i = 0; i + 1 < tickPoints.length; i++) {
      const [ax, ay] = tickPoints[i],
        [bx, by] = tickPoints[i + 1],
        length = Math.hypot(bx - ax, by - ay) || 1;
      const centre: Point = [(ax + bx) / 2, (ay + by) / 2],
        normal: Point = [(by - ay) / length, -(bx - ax) / length];
      stroke(
        [
          [centre[0] + 0.35 * normal[0], centre[1] + 0.35 * normal[1]],
          [centre[0] + normal[0], centre[1] + normal[1]],
        ],
        rgba(colour, isSelected ? 0.85 : 0.5),
        1.25,
      );
    }
    const { normal, top } = frame(face);
    const labelDistance = isSelected ? BEND_GAP + 2.6 : 2.6,
      [labelX, labelY] = toPx([top[0] + labelDistance * normal[0], top[1] + labelDistance * normal[1]]);
    context.font = `600 ${Math.round(11 * dpr)}px system-ui`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillStyle = 'rgba(0,0,0,0.6)';
    context.fillText(text, labelX + dpr, labelY + dpr);
    context.fillStyle = isSelected ? colour : rgba(colour, 0.7);
    context.fillText(text, labelX, labelY);
    const [startX, startY] = toPx(face.start);
    context.fillStyle = colour;
    context.fillRect(startX - 2 * dpr, startY - 2 * dpr, 4 * dpr, 4 * dpr);
  }
  if (selectedFace) {
    dot(selectedFace.start, 3.5, '#f4f4f4', 'rgba(0,0,0,0.7)');
    dot(selectedFace.end, 3.5, '#f4f4f4', 'rgba(0,0,0,0.7)');
    stroke([frame(selectedFace).top, bendOf(selectedFace)], 'rgba(255,211,77,0.45)', 1);
    dot(bendOf(selectedFace), 3.5, '#ffd34d', 'rgba(0,0,0,0.7)');
    stroke([frame(selectedFace).mid, knobOf(selectedFace)], 'rgba(159,211,255,0.45)', 1);
    dot(knobOf(selectedFace), 3.5, '#9fd3ff', 'rgba(0,0,0,0.7)');
  }
  if (editor.selected?.kind === 'shape') {
    const shape = editor.selected.shape;
    if (shape.kind === 'block') {
      stroke(
        [
          [shape.left, shape.bottom],
          [shape.right, shape.bottom],
          [shape.right, shape.top],
          [shape.left, shape.top],
          [shape.left, shape.bottom],
        ],
        'rgba(255,255,255,0.9)',
        1.5,
      );
      dot([shape.right, shape.bottom], 4, '#fff');
    } else if (shape.kind === 'glass') {
      const outline = glassOutline(shape);
      stroke([...outline, outline[0]], 'rgba(255,255,255,0.9)', 1.5);
      dot(glassHandle(shape), 4, '#fff');
      const [labelX, labelY] = toPx([shape.x, shape.y]);
      context.font = `${Math.round(11 * dpr)}px system-ui`;
      context.textAlign = 'center';
      context.fillStyle = 'rgba(255,255,255,0.8)';
      context.fillText(`n ${shape.index.toFixed(2)}`, labelX, labelY);
    } else if (shape.kind === 'spot' || shape.kind === 'hologram') {
      dot([shape.x, shape.y], 3, '#f4f4f4', 'rgba(0,0,0,0.7)');
      stroke([[shape.x, shape.y], aimKnob(shape)], 'rgba(159,211,255,0.45)', 1);
      dot(aimKnob(shape), 3.5, '#9fd3ff', 'rgba(0,0,0,0.7)');
    } else {
      stroke(
        Array.from(
          { length: 49 },
          (_, i) =>
            [
              shape.x + shape.radius * Math.cos((i / 48) * 2 * Math.PI),
              shape.y + shape.radius * Math.sin((i / 48) * 2 * Math.PI),
            ] as Point,
        ),
        'rgba(255,255,255,0.9)',
        1.5,
      );
      dot([shape.x + shape.radius, shape.y], 4, '#fff');
    }
  }
  if (drawing) {
    const { a: start, b: end } = drawing,
      length = Math.hypot(end[0] - start[0], end[1] - start[1]);
    stroke([start, end], '#fff', 2);
    if (length > 0.1) {
      const normal: Point = [(end[1] - start[1]) / length, -(end[0] - start[0]) / length],
        mid: Point = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2];
      stroke([mid, [mid[0] + 2 * normal[0], mid[1] + 2 * normal[1]]], '#fff', 1.5);
    }
  }
  if (pairing && editor.hover) stroke([frame(pairing).top, editor.hover], 'rgba(255,255,255,0.7)', 1, [3, 3]);
  if (editor.hover && ['wall', 'fog', 'eraser'].includes(editor.pen.tool)) {
    const [x, y] = toPx(editor.hover),
      halfSize = (editor.pen.width / 2 / SPAN) * width;
    context.strokeStyle = 'rgba(255,255,255,0.6)';
    context.lineWidth = dpr;
    context.strokeRect(x - halfSize, y - halfSize, 2 * halfSize, 2 * halfSize);
  }
}

const GLASS_FORMS: [string, string, string][] = [
  ['ball', 'ball', 'a glass ball'],
  ['lens', 'lens', 'a biconvex lens'],
  ['prism', 'prism', 'a prism with dispersion (n per channel)'],
  ['slab', 'slab', 'a glass slab'],
];
const newGlass = (form: string, at: Point): GlassShape | null => {
  const base = { kind: 'glass' as const, x: at[0], y: at[1], angle: 0, index: 1.5, dispersion: 0 };
  if (form === 'ball') return { ...base, form: 'disc', radius: 5 };
  if (form === 'lens')
    return { ...base, form: 'lens', aperture: 16, thickness: 3, frontCurvature: 1 / 14, backCurvature: 1 / 14 };
  if (form === 'prism') return { ...base, form: 'prism', side: 14, apex: 60, index: 1.6, dispersion: 0.08 };
  if (form === 'slab') return { ...base, form: 'rect', width: 4, height: 16 };
  return null;
};
function setGlassForm(glass: GlassShape, form: string) {
  const fresh = newGlass(form, [glass.x, glass.y]);
  if (!fresh || fresh.form === glass.form) return;
  for (const key of [
    'radius',
    'aperture',
    'thickness',
    'frontCurvature',
    'backCurvature',
    'side',
    'apex',
    'width',
    'height',
    'innerRadius',
    'outerRadius',
    'sweep',
  ] as const)
    delete (glass as Partial<GlassShape>)[key];
  const { kind: _kind, x: _x, y: _y, angle: _angle, ...fields } = fresh;
  Object.assign(glass, fields);
}
const newShape = (kind: string, at: Point): Shape =>
  kind === 'block'
    ? { kind: 'block', left: at[0] - 3, bottom: at[1] - 3, right: at[0] + 3, top: at[1] + 3, opacity: 1, emission: 0 }
    : kind === 'disc'
      ? { kind: 'disc', x: at[0], y: at[1], radius: 3 }
      : { kind: 'lamp', x: at[0], y: at[1], radius: 2, brightness: 1 };
const shapeCentre = (shape: Shape): Point =>
  shape.kind === 'block' ? [(shape.left + shape.right) / 2, (shape.bottom + shape.top) / 2] : [shape.x, shape.y];

export const setTool = (tool: string) => {
  editor.pen.tool = tool;
  editor.selected = null;
  pairing = null;
  drawing = null;
  page.redraw();
};
const selectedShape = () =>
  editor.pen.tool === 'select' && editor.selected?.kind === 'shape' ? editor.selected.shape : null;
const selectedGlass = () => {
  const shape = selectedShape();
  return shape?.kind === 'glass' ? shape : null;
};
const selectedPlain = () => {
  const shape = selectedShape();
  return shape && (shape.kind === 'lamp' || shape.kind === 'block' || shape.kind === 'disc') ? shape : null;
};
const selectedSpot = () =>
  editor.selected?.kind === 'shape' && editor.selected.shape.kind === 'spot' ? editor.selected.shape : null;
const selectedHologram = () =>
  editor.selected?.kind === 'shape' && editor.selected.shape.kind === 'hologram' ? editor.selected.shape : null;
const spotShown = () => editor.pen.tool === 'spot' || !!selectedSpot();
export const hologramShown = () => editor.pen.tool === 'hologram' || !!selectedHologram();
function field<T extends Spot | Hologram, K extends keyof T>(
  selected: () => T | null,
  pen: T,
  key: K,
  enabled: () => boolean,
) {
  return {
    get: () => (selected() ?? pen)[key],
    set: (value: T[K]) => {
      const target = selected();
      if (target) {
        target[key] = value;
        page.touch(false);
      } else pen[key] = value;
    },
    enabled,
  };
}

export function createEditor(host: Page) {
  page = host;
  const { segmented, slider } = host;
  segmented($('tool-fields'), { cols: 4, options: TOOLS, get: () => editor.pen.tool, set: setTool });
  segmented($('shape-fields'), {
    label: 'glass shape',
    options: GLASS_FORMS,
    enabled: () => editor.pen.tool === 'glass' || !!selectedGlass(),
    get: () => {
      const glass = selectedGlass();
      return glass
        ? ({ disc: 'ball', lens: 'lens', prism: 'prism', rect: 'slab' } as Record<string, string>)[glass.form] ?? ''
        : editor.pen.glass;
    },
    set: (form: string) => {
      editor.pen.glass = form;
      const glass = selectedGlass();
      if (glass) {
        setGlassForm(glass, form);
        host.touch();
      }
    },
  });
  segmented($('shape-fields'), {
    label: 'kind',
    options: [
      ['lamp', 'lamp', 'a round light'],
      ['block', 'block', 'an opaque block'],
      ['disc', 'disc', 'an opaque disc'],
    ],
    enabled: () => editor.pen.tool === 'shape' || !!selectedPlain(),
    get: () => selectedPlain()?.kind ?? editor.pen.shape,
    set: (kind: string) => {
      editor.pen.shape = kind;
      const current = selectedPlain();
      if (current && current.kind !== kind) {
        const replacement = newShape(kind, shapeCentre(current));
        editor.model.shapes[editor.model.shapes.indexOf(current)] = replacement;
        editor.selected = { kind: 'shape', shape: replacement };
        host.touch();
      }
    },
  });
  slider($('pen-fields'), {
    label: 'brush width (the window is 64 units)',
    min: 0.25,
    max: 8,
    step: 0.25,
    get: () => editor.pen.width,
    set: (value: number) => (editor.pen.width = value),
    enabled: () => ['wall', 'fog', 'eraser'].includes(editor.pen.tool),
  });
  slider($('pen-fields'), {
    label: 'fog opacity per pixel at 128',
    min: 0.01,
    max: 0.5,
    step: 0.01,
    get: () => editor.pen.fog,
    set: (value: number) => (editor.pen.fog = value),
    format: (value: number) => value.toFixed(2),
    enabled: () => editor.pen.tool === 'fog',
  });
  segmented($('pen-fields'), {
    label: 'spot profile',
    ...field(selectedSpot, spotPen, 'profile', spotShown),
    options: [
      ['cone', 'cone', 'a hard cone'],
      ['soft', 'soft', 'cos² across the cone'],
      ['cosine', 'cosine', 'a Lambertian line light'],
    ],
  });
  slider($('pen-fields'), {
    label: 'spot width (degrees)',
    min: 0,
    max: 120,
    step: 1,
    ...field(selectedSpot, spotPen, 'width', spotShown),
    format: (value: number) => (value > 0 ? `${value}°` : 'beam'),
  });
  slider($('pen-fields'), {
    label: 'spot aperture (units)',
    min: 0.125,
    max: 16,
    step: 0.125,
    ...field(selectedSpot, spotPen, 'aperture', spotShown),
    format: (value: number) => value.toFixed(3).replace(/0+$/, '').replace(/\.$/, ''),
  });
  slider($('pen-fields'), {
    label: 'spot brightness',
    min: 0,
    max: 16,
    step: 0.25,
    ...field(selectedSpot, spotPen, 'brightness', spotShown),
    format: (value: number) => value.toFixed(2),
  });
  {
    const toHex = (colour: number[]) =>
      '#' +
      colour
        .map((value) =>
          Math.round(255 * Math.max(0, Math.min(1, value / Math.max(1e-6, ...colour))))
            .toString(16)
            .padStart(2, '0'),
        )
        .join('');
    const input = el('input', { type: 'color' }) as HTMLInputElement,
      colourField = field(selectedSpot, spotPen, 'color', spotShown);
    input.addEventListener('input', () => {
      colourField.set(rgbOf(input.value).map((value) => value / 255) as RGB);
      host.changed();
    });
    const wrap = el(
      'div',
      { className: 'field' },
      el('div', { className: 'label' }, el('span', { textContent: 'spot colour' })),
      input,
    );
    $('pen-fields').append(wrap);
    host.controls.push({
      spec: { get: colourField.get, set: colourField.set, enabled: spotShown },
      sync: () => (input.value = toHex(colourField.get())),
      wrap,
    });
  }
  const imageFields = hologramEditor(
    $('hologram-fields'),
    () => (selectedHologram() ?? hologramPen).image,
    () => (selectedHologram() ? host.touch(false) : undefined),
  );
  host.controls.push({
    spec: { get: () => 0, set: () => {}, enabled: hologramShown },
    sync: imageFields.draw,
    wrap: imageFields.wrap,
  });
  slider($('hologram-fields'), {
    label: 'length (units)',
    min: 1,
    max: 40,
    step: 0.25,
    ...field(selectedHologram, hologramPen, 'aperture', hologramShown),
    format: (value: number) => value.toFixed(2),
  });
  slider($('hologram-fields'), {
    label: 'radiance of a full cell',
    min: 0,
    max: 64,
    step: 0.5,
    ...field(selectedHologram, hologramPen, 'brightness', hologramShown),
    format: (value: number) => value.toFixed(1),
  });
  pointer();
}

export function inspect() {
  const box = $('inspect'),
    touch = page.touch;
  box.innerHTML = '';
  const faceLabels = labels();
  const button = (text: string, title: string, act: () => void, on = false) => {
    const element = el('button', { textContent: text, title, className: on ? 'on' : '' });
    element.addEventListener('click', () => {
      act();
      touch();
      page.changed();
    });
    return element;
  };
  const num = (
    label: string,
    min: number,
    max: number,
    step: number,
    get: () => number,
    set: (value: number) => void,
    format = (value: number) => value.toFixed(2),
    faces = true,
  ) => {
    const valueLabel = el('span', { className: 'val', textContent: format(get()) });
    const input = el('input', { type: 'range', min, max, step, value: String(get()) });
    input.addEventListener('input', () => {
      set(Number(input.value));
      valueLabel.textContent = format(get());
      touch(faces);
    });
    box.append(
      el(
        'div',
        { className: 'field' },
        el('div', { className: 'label' }, el('span', { textContent: label }), valueLabel),
        input,
      ),
    );
  };
  const hint = (text: string) => box.append(el('div', { className: 'hint', textContent: text }));
  const remove = (shape: Shape) =>
    button('delete', 'remove it (Delete)', () => {
      editor.model.shapes = editor.model.shapes.filter((other) => other !== shape);
      editor.selected = null;
    });
  const selected = editor.selected;
  if (!selected) {
    const message = pairing
      ? 'draw its partner, or click a face (itself: a mirror); Esc to stop'
      : editor.pen.tool === 'select'
        ? 'click a face, a lamp or a solid'
        : '';
    if (message) hint(message);
    return;
  }
  if (selected.kind === 'face') {
    const face = selected.face,
      faceFrame = frame(face);
    const description = face.splitter
      ? 'beam splitter'
      : face.partner === null
        ? 'wall'
        : face.partner === face.id
          ? 'mirror'
          : `portal, glued to ${faceLabels.get(face.partner)?.text ?? '?'}`;
    box.append(
      el('div', {
        className: 'what',
        innerHTML: `face ${face.splitter ? '' : faceLabels.get(face.id)!.text} <small>· ${description}</small>`,
      }),
    );
    const setLengthAngle = (length: number, angle: number) => {
      const centre = faceFrame.mid,
        tangent: Point = [Math.cos(angle), Math.sin(angle)];
      face.start = [centre[0] - (tangent[0] * length) / 2, centre[1] - (tangent[1] * length) / 2];
      face.end = [centre[0] + (tangent[0] * length) / 2, centre[1] + (tangent[1] * length) / 2];
    };
    const angleOf = () => Math.atan2(face.end[1] - face.start[1], face.end[0] - face.start[0]);
    num(
      'length (units)',
      1,
      60,
      0.5,
      () => frame(face).length,
      (value) => setLengthAngle(value, angleOf()),
      (value) => value.toFixed(1),
    );
    num(
      'front faces (degrees)',
      -180,
      180,
      1,
      () => (Math.atan2(-Math.cos(angleOf()), Math.sin(angleOf())) * 180) / Math.PI,
      (value) => setLengthAngle(frame(face).length, ((value + 90) * Math.PI) / 180),
      (value) => String(Math.round(value) || 0),
    );
    num(
      'bend (sagitta, units)',
      -20,
      20,
      0.1,
      () => face.bend,
      (value) => (face.bend = Math.abs(value) < 0.05 ? 0 : value),
      (value) => value.toFixed(1),
    );
    const partner =
      face.partner !== null && face.partner !== face.id && !face.splitter
        ? editor.model.faces.find((other) => other.id === face.partner)
        : undefined;
    const ratio = partner ? arcLength(curveOf(partner)) / arcLength(curveOf(face)) : 1;
    if (partner && Math.abs(ratio - 1) > 1e-3) {
      const larger = Math.max(ratio, 1 / ratio),
        scaling = face.scaling ?? partner.scaling,
        cube = larger ** 3;
      const loopScale = scaling === 'redshift' ? scaleLoop(editor.model) : null;
      const ratioText = `one face ×${larger.toFixed(2)} the other`;
      const loopText = loopScale
        ? `. A loop through the portals has net scale ×${loopScale.toFixed(2)}: light around it gains without bound`
        : '';
      const redshiftText =
        `${ratioText}, angles kept, radiance ÷${cube.toFixed(2)} going into the bigger side` +
        ` and ×${cube.toFixed(2)} back (a redshift)${loopText}`;
      const anglesText = `${ratioText}, angles kept: the bigger side gets ×${larger.toFixed(2)} the power`;
      const etendueText =
        `${ratioText}: positions ×${larger.toFixed(2)}, sin θ ÷${larger.toFixed(2)} (étendue kept).` +
        ` Rays at the bigger face steeper than sin θ = ${(1 / larger).toFixed(2)} reflect`;
      hint(scaling === 'redshift' ? redshiftText : scaling === 'angles' ? anglesText : etendueText);
      const setScaling = (mode: ModelFace['scaling']) => () =>
        (face.scaling = partner.scaling = scaling === mode ? undefined : mode);
      box.append(
        el(
          'div',
          { className: 'row' },
          button('keep angles', 'keep angles instead of étendue', setScaling('angles'), scaling === 'angles'),
          button(
            'redshift',
            'keep angles, radiance × the length ratio cubed',
            setScaling('redshift'),
            scaling === 'redshift',
          ),
        ),
      );
    }
    if (face.splitter) {
      const settings = face.splitter,
        format = (value: number) => value.toFixed(2);
      num(
        'reflect r',
        0,
        1,
        0.01,
        () => settings.reflect,
        (value) => (settings.reflect = value),
        format,
        false,
      );
      num(
        'transmit t',
        0,
        1,
        0.01,
        () => settings.transmit,
        (value) => (settings.transmit = value),
        format,
        false,
      );
      (['red', 'green', 'blue'] as const).forEach((channel, i) =>
        num(
          `tint ${channel}`,
          0,
          1,
          0.01,
          () => settings.tint[i],
          (value) => (settings.tint[i] = value),
          format,
          false,
        ),
      );
      const weights = splitterWeights(settings),
        gain = Math.max(...weights.reflect.map((reflected, i) => reflected + weights.transmit[i]));
      const listed = (values: number[]) => values.map((value) => value.toFixed(2)).join(' ');
      const passiveText = gain > 1 + 1e-6 ? ' · r + t > 1: not passive' : '';
      hint(`r ${listed(weights.reflect)} · t ${listed(weights.transmit)}${passiveText}`);
    }
    box.append(
      el(
        'div',
        { className: 'row' },
        button('flip', 'turn the front over (x)', () => flip(face)),
        button(
          Math.abs(face.bend) > 1e-6 ? 'straighten' : 'curve',
          'bend it into an arc, or back (c)',
          () => (face.bend = Math.abs(face.bend) > 1e-6 ? 0 : faceFrame.length / 6),
        ),
        button('pair…', 'then draw its partner, or click a face (l)', () => pairFrom(face), pairing === face),
        button('mirror', 'glue it to itself (m)', () => setPartner(face, face.partner === face.id ? null : face)),
        button('unpair', 'make it a wall (u)', () => setPartner(face, null)),
        button(
          face.splitter ? 'unsplit' : 'splitter',
          'a beam splitter (g)',
          () => toggleSplitter(face),
          !!face.splitter,
        ),
        ...(face.splitter
          ? [
              button(
                'dichroic',
                'reflect the channels the tint holds back: r × (1 − tint)',
                () => (face.splitter!.dichroic = !face.splitter!.dichroic),
                !!face.splitter.dichroic,
              ),
            ]
          : []),
        button('delete', 'remove it (Delete)', () => removeFace(face)),
      ),
    );
    return;
  }
  const shape = selected.shape;
  if (shape.kind === 'glass') {
    const FORM_NAMES = {
        disc: 'ball',
        lens: 'lens',
        rect: 'slab',
        prism: 'prism',
        ring: 'bent guide',
        poly: 'polygon',
      },
      indices = glassIndex(shape),
      oneDecimal = (value: number) => value.toFixed(1);
    const indexText =
      shape.dispersion > 0 ? indices.map((value) => value.toFixed(3)).join(' / ') + ' (r/g/b)' : shape.index.toFixed(2);
    const criticalAngle = ((Math.asin(1 / shape.index) * 180) / Math.PI).toFixed(1);
    const detailText = `· n ${indexText} · critical angle ${criticalAngle}°`;
    box.append(
      el('div', {
        className: 'what',
        innerHTML: `glass ${FORM_NAMES[shape.form]} <small>${detailText}</small>`,
      }),
    );
    num(
      'index n (green)',
      1,
      2.5,
      0.01,
      () => shape.index,
      (value) => (shape.index = value),
    );
    num(
      'dispersion n(blue) − n(red)',
      0,
      0.2,
      0.005,
      () => shape.dispersion,
      (value) => (shape.dispersion = value),
      (value) => value.toFixed(3),
    );
    num(
      'turn (degrees)',
      -180,
      180,
      1,
      () => shape.angle,
      (value) => (shape.angle = value),
      (value) => String(Math.round(value)),
    );
    if (shape.form === 'disc')
      num(
        'radius',
        0.75,
        24,
        0.25,
        () => shape.radius ?? 4,
        (value) => (shape.radius = value),
        oneDecimal,
      );
    if (shape.form === 'lens') {
      num(
        'aperture',
        2,
        50,
        0.5,
        () => shape.aperture ?? 12,
        (value) => (shape.aperture = value),
        oneDecimal,
      );
      num(
        'centre thickness',
        0.5,
        20,
        0.25,
        () => shape.thickness ?? 3,
        (value) => (shape.thickness = value),
        oneDecimal,
      );
      num(
        'front curvature 1/R',
        -0.25,
        0.25,
        0.005,
        () => shape.frontCurvature ?? 0,
        (value) => (shape.frontCurvature = value),
        (value) => value.toFixed(3),
      );
      num(
        'back curvature 1/R',
        -0.25,
        0.25,
        0.005,
        () => shape.backCurvature ?? 0,
        (value) => (shape.backCurvature = value),
        (value) => value.toFixed(3),
      );
    }
    if (shape.form === 'rect') {
      num(
        'length',
        0.5,
        60,
        0.25,
        () => shape.width ?? 10,
        (value) => (shape.width = value),
        oneDecimal,
      );
      num(
        'width',
        0.5,
        40,
        0.25,
        () => shape.height ?? 2,
        (value) => (shape.height = value),
        oneDecimal,
      );
    }
    if (shape.form === 'prism') {
      num(
        'side',
        2,
        50,
        0.5,
        () => shape.side ?? 12,
        (value) => (shape.side = value),
        oneDecimal,
      );
      num(
        'apex angle',
        10,
        150,
        1,
        () => shape.apex ?? 60,
        (value) => (shape.apex = value),
        (value) => String(Math.round(value)),
      );
    }
    if (shape.form === 'ring') {
      num(
        'inner radius',
        0.5,
        40,
        0.25,
        () => shape.innerRadius ?? 8,
        (value) => (shape.innerRadius = value),
        oneDecimal,
      );
      num(
        'outer radius',
        1,
        40,
        0.25,
        () => shape.outerRadius ?? 12,
        (value) => (shape.outerRadius = value),
        oneDecimal,
      );
      num(
        'arc (degrees)',
        5,
        359,
        1,
        () => shape.sweep ?? 90,
        (value) => (shape.sweep = value),
        (value) => String(Math.round(value)),
      );
    }
    box.append(
      el(
        'div',
        { className: 'row' },
        button('turn 15°', 'r / R', () => (shape.angle += 15)),
        remove(shape),
      ),
    );
    return;
  }
  if (shape.kind === 'spot' || shape.kind === 'hologram') {
    box.append(el('div', { className: 'what', textContent: shape.kind === 'hologram' ? 'hologram' : 'spot' }));
    num(
      'aim (degrees)',
      -180,
      180,
      1,
      () => shape.aim,
      (value) => (shape.aim = value),
      (value) => `${Math.round(value)}°`,
      false,
    );
    box.append(el('div', { className: 'row' }, remove(shape)));
    return;
  }
  box.append(
    el('div', {
      className: 'what',
      textContent:
        shape.kind === 'lamp'
          ? 'lamp'
          : shape.kind === 'disc'
            ? shape.hole
              ? 'hole'
              : 'disc'
            : shape.opacity < 1
              ? 'medium'
              : 'block',
    }),
  );
  if (shape.kind === 'lamp') {
    num(
      'radius',
      0.5,
      12,
      0.25,
      () => shape.radius,
      (value) => (shape.radius = value),
    );
    num(
      'brightness',
      0,
      4,
      0.05,
      () => shape.brightness,
      (value) => (shape.brightness = value),
    );
  } else if (shape.kind === 'disc')
    num(
      'radius',
      0.5,
      20,
      0.25,
      () => shape.radius,
      (value) => (shape.radius = value),
    );
  else {
    num(
      'opacity per pixel at 128',
      0.01,
      1,
      0.01,
      () => shape.opacity,
      (value) => (shape.opacity = value),
    );
    num(
      'emission',
      0,
      4,
      0.05,
      () => shape.emission,
      (value) => (shape.emission = value),
    );
  }
  box.append(el('div', { className: 'row' }, remove(shape)));
}

function pairFrom(face: ModelFace) {
  editor.pen.tool = 'portal';
  pairing = face;
  editor.selected = null;
}
function flip(face: ModelFace) {
  [face.start, face.end] = [face.end, face.start];
  face.bend = -face.bend;
}
function toggleSplitter(face: ModelFace) {
  if (face.splitter) return void delete face.splitter;
  setPartner(face, null);
  face.splitter = { reflect: 0.5, transmit: 0.5, tint: [1, 1, 1] };
}
function setPartner(face: ModelFace, other: ModelFace | null) {
  delete face.splitter;
  const findOther = (id: number | null) =>
    editor.model.faces.find((candidate) => candidate.id === id && candidate !== face);
  const oldPartner = findOther(face.partner);
  if (oldPartner && oldPartner.partner === face.id) oldPartner.partner = null;
  if (other && other !== face) {
    const othersOldPartner = findOther(other.partner);
    if (othersOldPartner && othersOldPartner.partner === other.id && othersOldPartner !== face)
      othersOldPartner.partner = null;
    link(face, other);
  } else face.partner = other ? face.id : null;
}
function removeFace(face: ModelFace) {
  setPartner(face, null);
  editor.model.faces = editor.model.faces.filter((other) => other !== face);
  if (editor.selected?.kind === 'face' && editor.selected.face === face) editor.selected = null;
}
function rotate(face: ModelFace, degrees: number) {
  const { mid } = frame(face),
    cos = Math.cos((degrees * Math.PI) / 180),
    sin = Math.sin((degrees * Math.PI) / 180);
  const turn = (point: Point): Point => [
    mid[0] + cos * (point[0] - mid[0]) - sin * (point[1] - mid[1]),
    mid[1] + sin * (point[0] - mid[0]) + cos * (point[1] - mid[1]),
  ];
  face.start = turn(face.start);
  face.end = turn(face.end);
}

export const KEYS = [
  ['1–9', 'tools: select, portal, mirror, splitter, shape, wall, fog, eraser, spot'],
  ['g', 'make the selected face a beam splitter'],
  ['x', 'flip the selected face'],
  ['c', 'curve / straighten it'],
  ['r R', 'turn it 15°'],
  ['l', 'pair it: then draw its partner or click a face'],
  ['m', 'make it a mirror'],
  ['u', 'make it a wall'],
  ['Del', 'delete'],
  ['Esc', 'cancel'],
];

export function editKey(event: KeyboardEvent): boolean {
  const face = editor.selected?.kind === 'face' ? editor.selected.face : null,
    touch = page.touch;
  const digit = event.code.match(/^Digit(\d)$/);
  if (digit && +digit[1] >= 1 && +digit[1] <= Math.min(9, TOOLS.length)) return setTool(TOOLS[+digit[1] - 1][0]), true;
  switch (event.key) {
    case 'x':
    case 'X':
      if (face) {
        flip(face);
        touch();
      }
      return true;
    case 'c':
    case 'C':
      if (face) {
        face.bend = Math.abs(face.bend) > 1e-6 ? 0 : frame(face).length / 6;
        touch();
      }
      return true;
    case 'r':
    case 'R': {
      const degrees = event.key === 'r' ? 15 : -15,
        shape = editor.selected?.kind === 'shape' ? editor.selected.shape : null;
      if (face) {
        rotate(face, degrees);
        touch();
      } else if (shape?.kind === 'glass') {
        shape.angle += degrees;
        touch();
      } else if (shape?.kind === 'spot' || shape?.kind === 'hologram') {
        shape.aim += degrees;
        touch(false);
      }
      return true;
    }
    case 'l':
    case 'L':
      if (face) pairFrom(face);
      return true;
    case 'm':
    case 'M':
      if (face) {
        setPartner(face, face.partner === face.id ? null : face);
        touch();
      }
      return true;
    case 'u':
    case 'U':
      if (face) {
        setPartner(face, null);
        touch();
      }
      return true;
    case 'g':
    case 'G':
      if (face) {
        toggleSplitter(face);
        touch();
      }
      return true;
    case 'Delete':
    case 'Backspace':
      if (face) {
        removeFace(face);
        touch();
      } else if (editor.selected?.kind === 'shape') {
        editor.model.shapes = editor.model.shapes.filter(
          (other) => other !== (editor.selected as { shape: Shape }).shape,
        );
        editor.selected = null;
        touch();
      }
      return true;
    case 'Escape':
      pairing = null;
      drawing = null;
      return true;
  }
  return false;
}

export function loaded(model: SceneModel) {
  editor.model = model;
  editor.selected = null;
  pairing = null;
}

export const cursorStroke = (): Stroke | null =>
  editor.hover && !drag && ['wall', 'fog'].includes(editor.pen.tool)
    ? {
        start: editor.hover,
        end: editor.hover,
        width: editor.pen.width,
        kind: editor.pen.tool as Stroke['kind'],
        brightness: editor.pen.brightness,
        opacity: editor.pen.fog,
      }
    : null;

type Drag =
  | { kind: 'end'; face: ModelFace; which: 'start' | 'end' }
  | { kind: 'bend'; face: ModelFace }
  | { kind: 'turn'; face: ModelFace; startAngle: number; startA: Point; startB: Point }
  | { kind: 'face'; face: ModelFace; grabbedAt: Point; startA: Point; startB: Point }
  | { kind: 'shape'; shape: Shape; grabbedAt: Point; original: Shape }
  | { kind: 'resize'; shape: Shape }
  | { kind: 'aim'; light: Spot | Hologram; placing: boolean }
  | { kind: 'draw' }
  | { kind: 'paint'; lastPoint: Point };
let drag: Drag | null = null;
const near = (point: Point, target: Point, radius: number) =>
  Math.hypot(point[0] - target[0], point[1] - target[1]) < radius;
const unitsPerCss = () => SPAN / page.size();

function shapeAt(point: Point): Shape | null {
  for (let i = editor.model.shapes.length - 1; i >= 0; i--) {
    const shape = editor.model.shapes[i];
    if (shape.kind === 'block') {
      const border =
        (shape.left <= 0 && shape.right >= 64) ||
        (shape.bottom <= 0 && shape.top >= 64) ||
        (shape.right - shape.left >= 60 && shape.top - shape.bottom >= 60);
      if (!border && point[0] > shape.left && point[0] < shape.right && point[1] > shape.bottom && point[1] < shape.top)
        return shape;
    } else if (shape.kind === 'glass') {
      if (insideGlass(shape, point)) return shape;
    } else if (shape.kind === 'spot' || shape.kind === 'hologram') {
      if (Math.hypot(point[0] - shape.x, point[1] - shape.y) < Math.max(1, shape.aperture / 2) + 0.5) return shape;
    } else if (Math.hypot(point[0] - shape.x, point[1] - shape.y) < shape.radius + 0.5) return shape;
  }
  return null;
}
function faceAt(point: Point): ModelFace | null {
  let best: ModelFace | null = null,
    bestDistance = 1.5 * Math.max(1, unitsPerCss() * 6);
  for (const face of editor.model.faces) {
    const distance = distToFace(face, point);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = face;
    }
  }
  return best;
}
function handleAt(point: Point): Drag | null {
  const radius = unitsPerCss() * 9,
    selected = editor.selected;
  if (selected?.kind === 'face') {
    const face = selected.face;
    if (near(point, face.start, radius)) return { kind: 'end', face, which: 'start' };
    if (near(point, face.end, radius)) return { kind: 'end', face, which: 'end' };
    if (near(point, bendOf(face), radius)) return { kind: 'bend', face };
    if (near(point, knobOf(face), radius))
      return {
        kind: 'turn',
        face,
        startAngle: Math.atan2(point[1] - frame(face).mid[1], point[0] - frame(face).mid[0]),
        startA: face.start,
        startB: face.end,
      };
  }
  if (selected?.kind === 'shape') {
    const shape = selected.shape;
    if (shape.kind === 'block')
      return near(point, [shape.right, shape.bottom], radius) ? { kind: 'resize', shape } : null;
    if (shape.kind === 'glass') return near(point, glassHandle(shape), radius) ? { kind: 'resize', shape } : null;
    if (shape.kind === 'spot' || shape.kind === 'hologram')
      return near(point, aimKnob(shape), radius) ? { kind: 'aim', light: shape, placing: false } : null;
    if (near(point, [shape.x + shape.radius, shape.y], radius)) return { kind: 'resize', shape };
  }
  return null;
}

function brushStroke(from: Point, to: Point) {
  const pen = editor.pen;
  if (pen.tool === 'eraser') {
    const radius = Math.max(pen.width, 1);
    const hit = (stroke: Stroke) => {
      const dx = stroke.end[0] - stroke.start[0],
        dy = stroke.end[1] - stroke.start[1],
        lengthSq = dx * dx + dy * dy;
      const fraction =
        lengthSq > 0
          ? Math.max(0, Math.min(1, ((to[0] - stroke.start[0]) * dx + (to[1] - stroke.start[1]) * dy) / lengthSq))
          : 0;
      return Math.hypot(stroke.start[0] + fraction * dx - to[0], stroke.start[1] + fraction * dy - to[1]) < radius;
    };
    editor.model.strokes = editor.model.strokes.filter((stroke) => !hit(stroke));
  } else
    editor.model.strokes.push({
      start: from,
      end: to,
      width: pen.width,
      kind: pen.tool as Stroke['kind'],
      brightness: pen.brightness,
      opacity: pen.fog,
    });
  page.touch(false);
}

function pointer() {
  const overlay = page.overlay,
    touch = page.touch;
  const snap = (point: Point, event: PointerEvent): Point =>
    event.altKey ? point : [Math.round(point[0] * 2) / 2, Math.round(point[1] * 2) / 2];
  const toUnits = (event: PointerEvent): Point => {
    const rect = overlay.getBoundingClientRect();
    return [((event.clientX - rect.left) / rect.width) * SPAN, (1 - (event.clientY - rect.top) / rect.height) * SPAN];
  };
  const selectShape = (shape: Shape, point: Point, event: PointerEvent) => {
    editor.selected = { kind: 'shape', shape };
    drag = { kind: 'shape', shape, grabbedAt: snap(point, event), original: { ...shape } };
  };
  overlay.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    const point = toUnits(event),
      tool = editor.pen.tool;
    overlay.setPointerCapture(event.pointerId);
    event.preventDefault();
    page.redraw();
    if (pairing) {
      const target = faceAt(point);
      if (target || tool !== 'portal') {
        if (target) setPartner(pairing, target);
        editor.selected = { kind: 'face', face: pairing };
        pairing = null;
        touch();
        page.changed();
        return;
      }
    }
    if (tool === 'portal' || tool === 'mirror' || tool === 'splitter') {
      const snapped = snap(point, event);
      drawing = { a: snapped, b: snapped };
      drag = { kind: 'draw' };
      return;
    }
    if (tool === 'spot' || tool === 'hologram') {
      const handle = handleAt(point),
        existing = shapeAt(point);
      if (handle?.kind === 'aim') drag = handle;
      else if (existing?.kind === tool) selectShape(existing, point, event);
      else {
        const snapped = snap(point, event);
        const placed: Spot | Hologram =
          tool === 'spot'
            ? { ...spotPen, color: [...spotPen.color], x: snapped[0], y: snapped[1] }
            : {
                ...hologramPen,
                image: { ...hologramPen.image, pixels: [...hologramPen.image.pixels] },
                x: snapped[0],
                y: snapped[1],
              };
        editor.model.shapes.push(placed);
        editor.selected = { kind: 'shape', shape: placed };
        drag = { kind: 'aim', light: placed, placing: true };
        touch(false);
      }
      page.changed();
      return;
    }
    if (tool === 'glass' || tool === 'shape') {
      const existing = shapeAt(point);
      if (
        existing &&
        (tool === 'glass' ? existing.kind === 'glass' : ['lamp', 'block', 'disc'].includes(existing.kind))
      ) {
        const handle = handleAt(point);
        selectShape(existing, point, event);
        if (handle?.kind === 'resize') drag = handle;
        overlay.className = 'grabbing';
        page.changed();
        return;
      }
      const created =
        tool === 'glass'
          ? newGlass(editor.pen.glass, snap(point, event))
          : newShape(editor.pen.shape, snap(point, event));
      if (created) {
        editor.model.shapes.push(created);
        selectShape(created, point, event);
        touch();
        page.changed();
        return;
      }
    }
    if (tool === 'wall' || tool === 'fog' || tool === 'eraser') {
      drag = { kind: 'paint', lastPoint: point };
      brushStroke(point, point);
      return;
    }
    const handle = handleAt(point);
    if (handle) {
      drag = handle;
      overlay.className = 'grabbing';
      return;
    }
    const face = faceAt(point);
    if (face) {
      editor.selected = { kind: 'face', face };
      drag = { kind: 'face', face, grabbedAt: snap(point, event), startA: face.start, startB: face.end };
    } else {
      const shape = shapeAt(point);
      editor.selected = null;
      if (shape) selectShape(shape, point, event);
    }
    overlay.className = drag ? 'grabbing' : '';
    page.changed();
  });
  overlay.addEventListener('pointermove', (event) => {
    const point = toUnits(event),
      tool = editor.pen.tool;
    editor.hover = point;
    page.redraw();
    if (!drag) {
      const grab =
        (tool === 'select' && (handleAt(point) || faceAt(point) || shapeAt(point))) ||
        ((tool === 'spot' || tool === 'hologram') && (handleAt(point) || shapeAt(point)?.kind === tool));
      overlay.className = pairing ? 'pointer' : grab ? 'grab' : '';
      if (tool === 'wall' || tool === 'fog') touch(false);
      return;
    }
    const snapped = snap(point, event);
    switch (drag.kind) {
      case 'draw':
        drawing!.b = snapped;
        break;
      case 'paint':
        if (Math.hypot(point[0] - drag.lastPoint[0], point[1] - drag.lastPoint[1]) >= 0.4) {
          brushStroke(drag.lastPoint, point);
          drag.lastPoint = point;
        }
        return;
      case 'end': {
        const face = drag.face,
          other = drag.which === 'start' ? face.end : face.start;
        let target = snapped;
        if (event.shiftKey) {
          const angle =
              Math.round(Math.atan2(point[1] - other[1], point[0] - other[0]) / (Math.PI / 12)) * (Math.PI / 12),
            length = Math.hypot(point[0] - other[0], point[1] - other[1]);
          target = [other[0] + length * Math.cos(angle), other[1] + length * Math.sin(angle)];
        }
        face[drag.which] = target;
        break;
      }
      case 'bend': {
        const { normal, mid } = frame(drag.face),
          bend = (point[0] - mid[0]) * normal[0] + (point[1] - mid[1]) * normal[1] - BEND_GAP;
        drag.face.bend = Math.abs(bend) < 0.3 ? 0 : event.altKey ? bend : Math.round(bend * 4) / 4;
        break;
      }
      case 'turn': {
        const { mid } = frame(drag.face);
        let delta = Math.atan2(point[1] - mid[1], point[0] - mid[0]) - drag.startAngle;
        if (!event.altKey) delta = Math.round(delta / (Math.PI / 36)) * (Math.PI / 36);
        const cos = Math.cos(delta),
          sin = Math.sin(delta),
          turn = (end: Point): Point => [
            mid[0] + cos * (end[0] - mid[0]) - sin * (end[1] - mid[1]),
            mid[1] + sin * (end[0] - mid[0]) + cos * (end[1] - mid[1]),
          ];
        drag.face.start = turn(drag.startA);
        drag.face.end = turn(drag.startB);
        break;
      }
      case 'face': {
        const delta: Point = [snapped[0] - drag.grabbedAt[0], snapped[1] - drag.grabbedAt[1]];
        drag.face.start = [drag.startA[0] + delta[0], drag.startA[1] + delta[1]];
        drag.face.end = [drag.startB[0] + delta[0], drag.startB[1] + delta[1]];
        break;
      }
      case 'shape': {
        const delta: Point = [snapped[0] - drag.grabbedAt[0], snapped[1] - drag.grabbedAt[1]],
          shape = drag.shape,
          original = drag.original;
        if (shape.kind === 'block' && original.kind === 'block') {
          shape.left = original.left + delta[0];
          shape.right = original.right + delta[0];
          shape.bottom = original.bottom + delta[1];
          shape.top = original.top + delta[1];
        } else if (shape.kind !== 'block' && original.kind !== 'block') {
          shape.x = original.x + delta[0];
          shape.y = original.y + delta[1];
        }
        break;
      }
      case 'aim': {
        const light = drag.light;
        if (drag.placing && Math.hypot(point[0] - light.x, point[1] - light.y) < 1) return;
        const angle = (Math.atan2(point[1] - light.y, point[0] - light.x) * 180) / Math.PI;
        light.aim = event.altKey ? angle : Math.round(angle / 5) * 5;
        if (drag.placing) (light.kind === 'spot' ? spotPen : hologramPen).aim = light.aim;
        break;
      }
      case 'resize': {
        const shape = drag.shape;
        if (shape.kind === 'block') {
          shape.right = Math.max(shape.left + 0.5, snapped[0]);
          shape.bottom = Math.min(shape.top - 0.5, snapped[1]);
        } else if (shape.kind === 'glass') {
          const distance = Math.hypot(snapped[0] - shape.x, snapped[1] - shape.y);
          setGlassSize(shape, shape.form === 'disc' || shape.form === 'ring' ? distance : 2 * distance);
        } else if (shape.kind === 'lamp' || shape.kind === 'disc')
          shape.radius = Math.max(0.5, Math.hypot(snapped[0] - shape.x, snapped[1] - shape.y));
        break;
      }
    }
    const current = drag;
    touch(
      current.kind === 'end' ||
        current.kind === 'bend' ||
        current.kind === 'turn' ||
        current.kind === 'face' ||
        current.kind === 'draw' ||
        ((current.kind === 'shape' || current.kind === 'resize') && current.shape.kind === 'glass'),
    );
  });
  const endDrag = () => {
    if (drag?.kind === 'draw' && drawing) {
      const { a: start, b: end } = drawing;
      if (Math.hypot(end[0] - start[0], end[1] - start[1]) >= 1) {
        const face: ModelFace = { id: newId(), start: start, end: end, bend: 0, partner: null };
        editor.model.faces.push(face);
        if (editor.pen.tool === 'mirror') face.partner = face.id;
        if (editor.pen.tool === 'splitter') face.splitter = { reflect: 0.5, transmit: 0.5, tint: [1, 1, 1] };
        if (editor.pen.tool === 'portal' && pairing && editor.model.faces.includes(pairing)) {
          setPartner(pairing, face);
          pairing = null;
        }
        editor.selected = { kind: 'face', face };
        touch();
      }
      drawing = null;
    }
    drag = null;
    overlay.className = '';
    page.changed();
    page.redraw();
  };
  overlay.addEventListener('pointerup', endDrag);
  overlay.addEventListener('pointercancel', endDrag);
  overlay.addEventListener('pointerleave', () => {
    editor.hover = null;
    page.redraw();
    touch(false);
  });
}
