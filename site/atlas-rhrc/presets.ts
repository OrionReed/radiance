import {
  link,
  newId,
  newHologramImage,
  type Block,
  type Disc,
  type Hologram,
  type ModelFace,
  type GlassShape,
  type Lamp,
  type SceneModel,
  type Shape,
  type Splitter,
} from './scene';
import type { Point } from './types';

export interface Preset {
  id: string;
  name: string;
  group: string;
  make: () => SceneModel;
  N?: number;
}

const block = (left: number, bottom: number, right: number, top: number, opacity = 1, emission = 0): Block => ({
  kind: 'block',
  left,
  bottom,
  right,
  top,
  opacity,
  emission,
});
const lamp = (x: number, y: number, radius: number, brightness = 1): Lamp => ({
  kind: 'lamp',
  x,
  y,
  radius,
  brightness,
});
const disc = (x: number, y: number, radius: number, hole = false): Disc => ({ kind: 'disc', x, y, radius, hole });
const hologram = (x: number, y: number, aim: number): Hologram => ({
  kind: 'hologram',
  x,
  y,
  aim,
  aperture: 19.2,
  brightness: 12,
  image: newHologramImage(),
});
const ball = (x: number, y: number, radius: number, index = 1.5, overrides: Partial<GlassShape> = {}): GlassShape => ({
  kind: 'glass',
  form: 'disc',
  x,
  y,
  angle: 0,
  radius,
  index,
  dispersion: 0,
  ...overrides,
});
const lens = (
  x: number,
  y: number,
  aperture: number,
  thickness: number,
  frontCurvature: number,
  backCurvature: number,
  index = 1.5,
  overrides: Partial<GlassShape> = {},
): GlassShape => ({
  kind: 'glass',
  form: 'lens',
  x,
  y,
  angle: 0,
  aperture,
  thickness,
  frontCurvature,
  backCurvature,
  index,
  dispersion: 0,
  ...overrides,
});
const seededRandom = (seed: number) => () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 2 ** 32;
};

function faceAt(centre: Point, normal: Point, length: number): ModelFace {
  const norm = Math.hypot(normal[0], normal[1]),
    tangentX = -normal[1] / norm,
    tangentY = normal[0] / norm;
  return {
    id: newId(),
    start: [centre[0] - (tangentX * length) / 2, centre[1] - (tangentY * length) / 2],
    end: [centre[0] + (tangentX * length) / 2, centre[1] + (tangentY * length) / 2],
    bend: 0,
    partner: null,
  };
}
const pair = (first: ModelFace, second: ModelFace) => {
  link(first, second);
  return [first, second];
};
const splitter = (face: ModelFace, settings: Splitter) => {
  face.splitter = settings;
  return face;
};
const room = () => [block(0, 0, 2, 64), block(62, 0, 64, 64), block(0, 0, 64, 2), block(0, 62, 64, 64)];
const tube = (y: number, left = 2) => [
  block(left, y + 1.5, left + 16, y + 2.5),
  block(left, y - 2.5, left + 16, y - 1.5),
  block(left, y - 1.5, left + 1, y + 1.5),
  block(left + 1, y - 1.5, left + 2.5, y + 1.5, 1, 1),
];
const direction = (degrees: number): Point => [
  Math.cos((degrees * Math.PI) / 180),
  Math.sin((degrees * Math.PI) / 180),
];
const GLASS_HEAVY_N = 128;

export const PRESETS: Preset[] = [
  {
    id: 'shadows',
    name: 'shadows',
    group: 'portals',
    make: () => ({
      shapes: [block(30, 0, 34, 64), lamp(14, 40, 3), disc(50, 36, 2.5), block(40, 18, 43, 26)],
      strokes: [],
      faces: pair(faceAt([16, 62], [0, -1], 16), faceAt([62, 32], [-1, 0], 16)),
    }),
  },
  {
    id: 'chain',
    name: 'in sequence',
    group: 'portals',
    make: () => ({
      shapes: [block(20, 0, 24, 64), block(40, 0, 44, 64), lamp(10, 36, 3), disc(32, 19, 1.5)],
      strokes: [],
      faces: [
        ...pair(faceAt([10, 62], [0, -1], 12), faceAt([24, 20], [1, 0], 12)),
        ...pair(faceAt([40, 18], [-1, 0], 16), faceAt([54, 2], [0, 1], 16)),
      ],
    }),
  },
  {
    id: 'facing',
    name: 'facing',
    group: 'portals',
    make: () => ({
      shapes: [lamp(24, 34, 3), block(40, 44, 44, 50)],
      strokes: [],
      faces: pair(faceAt([2, 40], [1, 0], 24), faceAt([62, 40], [-1, 0], 24)),
    }),
  },
  {
    id: 'scaled',
    name: 'scaled',
    group: 'portals',
    make: () => ({
      shapes: [block(30, 0, 34, 64), lamp(14, 40, 3), block(22, 52, 24, 54)],
      strokes: [],
      faces: pair(faceAt([16, 62], [0, -1], 10), faceAt([62, 32], [-1, 0], 30)),
    }),
  },
  {
    id: 'crossing',
    name: 'crossing',
    group: 'portals',
    make: () => {
      const top = faceAt([32, 33], [0, 1], 40),
        left = faceAt([31, 32], [-1, 0], 40),
        bottom = faceAt([32, 31], [0, -1], 40),
        right = faceAt([33, 32], [1, 0], 40);
      link(top, left);
      link(bottom, right);
      return {
        shapes: [lamp(14, 50, 2.5), block(12, 31, 52, 33), block(31, 12, 33, 52)],
        strokes: [],
        faces: [top, left, bottom, right],
      };
    },
  },
  {
    id: 'free',
    name: 'both turned',
    group: 'portals',
    make: () => ({
      shapes: [block(26, 20, 30, 34), lamp(12, 20, 3)],
      strokes: [],
      faces: pair(faceAt([22, 44], direction(-60), 14), faceAt([46, 22], direction(150), 14)),
    }),
  },
  {
    id: 'bent',
    name: 'arc to flat',
    group: 'portals',
    make: () => {
      const [arc, flat] = pair(faceAt([22, 44], direction(-60), 14), faceAt([46, 22], direction(150), 14));
      arc.bend = -4;
      return { shapes: [block(26, 20, 30, 34), lamp(12, 20, 3)], strokes: [], faces: [arc, flat] };
    },
  },
  {
    id: 'curved',
    name: 'pillar to niche',
    group: 'portals',
    make: () => {
      const radius = 7,
        halfAngle = (70 * Math.PI) / 180,
        pillarCentre: Point = [20, 40],
        nicheCentre: Point = [46, 40];
      const onCircle = (centre: Point, angle: number): Point => [
        centre[0] + radius * Math.cos(angle),
        centre[1] + radius * Math.sin(angle),
      ];
      const sagitta = radius * (1 - Math.cos(halfAngle));
      const pillar: ModelFace = {
        id: newId(),
        start: onCircle(pillarCentre, -halfAngle),
        end: onCircle(pillarCentre, halfAngle),
        bend: sagitta,
        partner: null,
      };
      const niche: ModelFace = {
        id: newId(),
        start: onCircle(nicheCentre, halfAngle),
        end: onCircle(nicheCentre, -halfAngle),
        bend: -sagitta,
        partner: null,
      };
      link(pillar, niche);
      return {
        shapes: [lamp(30, 14, 2.5), disc(20, 40, 7), block(44, 24, 56, 56), disc(46, 40, 7, true)],
        strokes: [],
        faces: [pillar, niche],
      };
    },
  },
  {
    id: 'many',
    name: 'six pairs',
    group: 'portals',
    make: () => {
      const placements: [Point, Point][] = [
        [
          [62, 38],
          [-1, 0],
        ],
        [
          [2, 50],
          [1, 0],
        ],
        [
          [30, 2],
          [0, 1],
        ],
        [
          [36, 42],
          [-1, 0],
        ],
        [
          [8, 62],
          [0, -1],
        ],
        [
          [2, 30],
          [1, 0],
        ],
        [
          [38, 62],
          [0, -1],
        ],
        [
          [42, 36],
          [0, -1],
        ],
        [
          [62, 28],
          [-1, 0],
        ],
        [
          [40, 2],
          [0, 1],
        ],
        [
          [62, 8],
          [-1, 0],
        ],
        [
          [18, 62],
          [0, -1],
        ],
      ];
      const faces = placements.map(([centre, normal]) => faceAt(centre, normal, 8));
      for (let i = 0; i < 6; i++) link(faces[2 * i], faces[2 * i + 1]);
      return { shapes: [lamp(20, 20, 2.5), block(36, 36, 48, 48)], strokes: [], faces };
    },
  },
  {
    id: 'furnace',
    name: 'furnace',
    group: 'portals',
    make: () => ({
      shapes: [block(2, 2, 62, 62, 0.25, 1), block(30, 0, 34, 64), lamp(14, 40, 3)],
      strokes: [],
      faces: pair(faceAt([16, 62], [0, -1], 16), faceAt([62, 32], [-1, 0], 16)),
    }),
  },
  {
    id: 'curved-mirror',
    name: 'curved mirror',
    group: 'portals',
    make: () => {
      const mirror: ModelFace = { id: newId(), start: [53, 52], end: [53, 12], bend: -6, partner: null };
      mirror.partner = mirror.id;
      return { shapes: [lamp(16, 32, 2.5), block(30, 30, 32, 34)], strokes: [], faces: [mirror] };
    },
  },
  {
    id: 'ring',
    name: 'ring of four',
    group: 'portals',
    make: () => {
      const faces: ModelFace[] = [];
      for (let k = 0; k < 4; k++) {
        const angle = (k * Math.PI) / 2 + Math.PI / 4;
        const centre: Point = [32 + 14 * Math.cos(angle), 32 + 14 * Math.sin(angle)];
        faces.push(faceAt(centre, [-Math.cos(angle), -Math.sin(angle)], 10));
      }
      link(faces[0], faces[2]);
      link(faces[1], faces[3]);
      return { shapes: [lamp(12, 12, 2.5), block(44, 8, 48, 20)], strokes: [], faces };
    },
  },
  {
    id: 'hologram',
    name: 'hologram',
    group: 'hologram',
    make: () => ({ shapes: [block(44, 20, 46, 26), hologram(8, 32, 0)], strokes: [], faces: [] }),
  },
  {
    id: 'splitter',
    name: 'dichroic',
    group: 'splitters',
    make: () => ({
      shapes: [...room(), ...tube(32)],
      strokes: [],
      faces: [
        splitter(faceAt([32, 32.25], [-1, 1], 18), {
          reflect: 1,
          transmit: 1,
          tint: [0.15, 0.5, 0.85],
          dichroic: true,
        }),
      ],
    }),
  },
  {
    id: 'half-arc',
    name: 'half-mirror',
    group: 'splitters',
    make: () => {
      const centre: Point = [17, 32],
        radius = 28,
        halfAngle = Math.PI / 4;
      const face: ModelFace = {
        id: newId(),
        start: [centre[0] + radius * Math.cos(-halfAngle), centre[1] + radius * Math.sin(-halfAngle)],
        end: [centre[0] + radius * Math.cos(halfAngle), centre[1] + radius * Math.sin(halfAngle)],
        bend: radius * (1 - Math.cos(halfAngle)),
        partner: null,
      };
      return {
        shapes: [...room(), lamp(22, 39, 1.35)],
        strokes: [],
        faces: [splitter(face, { reflect: 0.5, transmit: 0.5, tint: [1, 1, 1] })],
      };
    },
  },
  {
    id: 'cavity',
    name: 'cavity',
    group: 'splitters',
    make: () => ({
      shapes: [...room(), ...tube(32)],
      strokes: [],
      faces: [28, 36].map((x) =>
        splitter(faceAt([x, 32], [-1, 0], 32), { reflect: 0.7, transmit: 0.3, tint: [1, 1, 1] }),
      ),
    }),
  },
  {
    id: 'ball-lens',
    name: 'ball lens',
    group: 'glass',
    make: () => ({ shapes: [lamp(9, 34, 1.2), ball(30, 32, 9, 1.5, { dispersion: 0.1 })], strokes: [], faces: [] }),
  },
  {
    id: 'lens-train',
    name: 'lens train',
    group: 'glass',
    N: GLASS_HEAVY_N,
    make: () => ({
      shapes: [
        lamp(6, 32, 0.8),
        lens(17, 32, 22, 4, 1 / 16, 1 / 16, 1.5, { dispersion: 0.2 }),
        lens(33, 32, 22, 3, -1 / 20, -1 / 20, 1.6),
        lens(42, 32, 24, 5, 1 / 14, 1 / 30),
        lens(55, 32, 18, 3, 1 / 12, 1 / 12),
      ],
      strokes: [],
      faces: [],
    }),
  },
  {
    id: 'prism',
    name: 'prism',
    group: 'glass',
    make: () => ({
      shapes: [
        ...tube(26, 5),
        { kind: 'glass', form: 'prism', x: 32, y: 29, angle: -8, side: 18, apex: 60, index: 1.6, dispersion: 0.12 },
      ],
      strokes: [],
      faces: [],
    }),
  },
  {
    id: 'pebbles',
    name: 'pebbles',
    group: 'glass',
    N: GLASS_HEAVY_N,
    make: () => {
      const random = seededRandom(7),
        shapes: Shape[] = [lamp(32, 32, 1.6)];
      const placed: [number, number, number][] = [[32, 32, 4]];
      for (let k = 0; shapes.length < 16 && k < 400; k++) {
        const x = 6 + 52 * random(),
          y = 6 + 52 * random(),
          radius = 1.6 + 3.2 * random();
        if (
          placed.some(([otherX, otherY, otherRadius]) => Math.hypot(otherX - x, otherY - y) < otherRadius + radius + 1)
        )
          continue;
        placed.push([x, y, radius]);
        random();
        const index = 1.4 + 0.4 * random();
        shapes.push(
          random() < 0.55
            ? ball(x, y, radius, index)
            : lens(x, y, 2 * radius, 0.9 * radius, 0.8 / radius, 0.5 / radius, index, { angle: 360 * random() }),
        );
      }
      return { shapes, strokes: [], faces: [] };
    },
  },
  {
    id: 'fibre',
    name: 'light guide',
    group: 'glass',
    make: () => ({
      shapes: [
        block(23, 16, 31, 17),
        block(23, 21, 31, 22),
        block(23, 17, 24, 21),
        lamp(26, 19, 1.1),
        {
          kind: 'glass',
          form: 'ring',
          x: 32,
          y: 42,
          angle: -90,
          innerRadius: 20,
          outerRadius: 25,
          sweep: 170,
          index: 1.5,
          dispersion: 0,
        },
      ],
      strokes: [],
      faces: [],
    }),
  },
  {
    id: 'ring-of-balls',
    name: 'ring of balls',
    group: 'glass',
    N: GLASS_HEAVY_N,
    make: () => {
      const shapes: Shape[] = [lamp(32, 32, 1.2)];
      for (let k = 0; k < 12; k++)
        shapes.push(
          ball(32 + 15 * Math.cos((k * Math.PI) / 6), 32 + 15 * Math.sin((k * Math.PI) / 6), 3, 1.7, {
            dispersion: k % 2 ? 0.15 : 0,
          }),
        );
      return { shapes, strokes: [], faces: [] };
    },
  },
  {
    id: 'glass-portal',
    name: 'lens, portal',
    group: 'glass',
    make: () => ({
      shapes: [
        block(30, 0, 34, 64),
        lamp(10, 40, 1.4),
        lens(18, 22, 14, 3, 1 / 9, 1 / 9, 1.5, { angle: 90 }),
        ball(48, 44, 5, 1.5, { dispersion: 0.12 }),
      ],
      strokes: [],
      faces: pair(faceAt([16, 62], [0, -1], 16), faceAt([62, 32], [-1, 0], 16)),
    }),
  },
  {
    id: 'glass-furnace',
    name: 'glass furnace',
    group: 'glass',
    make: () => ({
      shapes: [
        block(0, 0, 2, 64, 1, 0.47),
        block(62, 0, 64, 64, 1, 0.47),
        block(0, 0, 64, 2, 1, 0.47),
        block(0, 62, 64, 64, 1, 0.47),
        ball(32, 32, 14, 1.5),
      ],
      strokes: [],
      faces: [],
    }),
  },
  { id: 'empty', name: 'empty', group: 'paint', make: () => ({ shapes: [], strokes: [], faces: [] }) },
];
