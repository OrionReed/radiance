// Scenes drawn in pixels at any N: single pixels, pins and walls, and two media. put(x, y, opacity, rgb) with y up.

export type Put = (x: number, y: number, opacity: number, rgb?: readonly number[]) => void;
export interface Preset {
  id: string;
  name: string;
  group: string;
  draw: (N: number, put: Put) => void;
}

export const pixelOpacity = (opacity: number, N: number) => (opacity >= 1 ? 1 : 1 - (1 - opacity) ** (256 / N));

const WHITE = [1, 1, 1];
export const presets: Preset[] = [];
const pixels = (id: string, draw: (N: number, put: Put, at: (a: number) => number, centre: number) => void) =>
  presets.push({ id, name: id.replace(/_/g, ' '), group: 'pixels', draw: (N, put) => draw(N, put, (a) => Math.trunc(a * N), N / 2) });

pixels('light', (N, put, at, c) => put(at(0.25), c, 1, WHITE));
pixels('light4', (N, put, at, c) => {
  for (let x = at(0.25); x < at(0.25) + 4; x++) for (let y = c - 2; y < c + 2; y++) put(x, y, 1, WHITE);
});
pixels('two_lights_one_wall', (N, put, at) => {
  put(at(0.2), at(0.3), 1, WHITE);
  put(at(0.2), at(0.7), 1, WHITE);
  for (let y = at(0.55); y < at(0.9); y++) put(at(0.5), y, 1);
});
for (const [id, dx, dy] of [['pin_axis', 1, 0], ['pin_45', 1, 1], ['pin_1:2', 2, 1], ['pin_1:3', 3, 1]] as const)
  pixels(id, (N, put, at) => {
    const x = at(0.15), y = at(0.25), step = Math.max(1, Math.floor(N / 16));
    put(x, y, 1, WHITE);
    put(x + dx * step, y + dy * step, 1);
  });
pixels('corridor_45', (N, put, at) => {
  for (let k = at(0.15); k < at(0.85); k++) (put(k, k - at(0.1), 1), put(k, k - at(0.1) + 4, 1));
  put(at(0.12), at(0.12) - at(0.1) + 2, 1, WHITE);
});
pixels('diagonal_wall', (N, put, at) => {
  for (let k = at(0.3); k < at(0.7); k++) put(k, N - k, 1);
  put(at(0.25), at(0.25), 1, WHITE);
});
pixels('slit', (N, put, at, c) => {
  for (let y = 0; y < N; y++) if (y !== c) put(c, y, 1);
  put(at(0.2), c - 3, 1, WHITE);
});
pixels('comb', (N, put, at, c) => {
  for (let y = 0; y < N; y += 2) put(c, y, 1);
  put(at(0.2), c, 1, WHITE);
});
pixels('light_on_wall', (N, put, at, c) => {
  for (let y = at(0.3); y < at(0.7); y++) put(at(0.3), y, 1);
  put(at(0.3) - 1, c, 1, WHITE);
});

const rectangle = (N: number, put: Put, x0: number, x1: number, y0: number, y1: number, opacity: number, rgb?: readonly number[]) => {
  const at = (a: number) => Math.trunc(a * N);
  for (let x = at(x0); x < at(x1); x++) for (let y = at(y0); y < at(y1); y++) put(x, y, opacity, rgb);
};
presets.push({
  id: 'glowing_medium',
  name: 'glowing medium',
  group: 'pixel media',
  draw: (N, put) => {
    rectangle(N, put, 0.25, 0.4, 0.35, 0.65, pixelOpacity(0.3, N), [1, 0.55, 0.2]);
    rectangle(N, put, 0.6, 0.62, 0.2, 0.8, 1);
    rectangle(N, put, 0.75, 0.78, 0.45, 0.48, 1, [0.3, 0.5, 1]);
  },
});
presets.push({
  id: 'light_through_fog',
  name: 'light through fog',
  group: 'pixel media',
  draw: (N, put) => {
    rectangle(N, put, 0.12, 0.15, 0.48, 0.52, 1, WHITE);
    rectangle(N, put, 0.35, 0.55, 0, 1, pixelOpacity(0.03, N));
    rectangle(N, put, 0.7, 0.72, 0.1, 0.45, 1);
  },
});
