export type Point = [number, number];
export type RGB = [number, number, number];

// the front is on the right of start → end; bend is the arc's midpoint offset from the chord
export interface Curve {
  start: Point;
  end: Point;
  bend: number;
}

export type Face =
  | { kind: 'wall'; curve: Curve }
  | { kind: 'mirror'; curve: Curve }
  | { kind: 'portal'; curve: Curve; partner: number; scaling: 'etendue' | 'angles' | 'redshift' }
  | { kind: 'splitter'; curve: Curve; reflect: RGB; transmit: RGB };

export type Primitive =
  | { kind: 'segment'; start: Point; end: Point }
  | { kind: 'arc'; center: Point; radius: number; startAngle: number; sweepAngle: number; outward: 1 | -1 };

export interface GlassSolid {
  index: RGB;
  primitives: Primitive[];
}

export interface PlacedHologram {
  start: Point;
  end: Point;
  columns: number;
  rows: number;
  image: number[];
  brightness: number;
}

export interface Scene {
  size: number;
  opacity: Float32Array;
  emission: Float32Array;
  faces: Face[];
  solids: GlassSolid[];
  holograms: PlacedHologram[];
}
