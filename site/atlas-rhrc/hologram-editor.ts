import { el } from '../_shared/ui';
import { stamp, type HologramImage } from './scene';
import type { RGB } from './types';

const CELL_PX = 6;

export function hologramEditor(parent: HTMLElement, target: () => HologramImage, edited: () => void) {
  const canvas = el('canvas', {
    title: 'the light leaving the hologram: position along it across, sin of the leaving angle up',
  }) as HTMLCanvasElement;
  const context = canvas.getContext('2d')!;
  let colour: RGB = [1, 0.85, 0.6];
  const draw = () => {
    const image = target();
    if (canvas.width !== image.columns * CELL_PX) {
      canvas.width = image.columns * CELL_PX;
      canvas.height = image.rows * CELL_PX;
    }
    context.fillStyle = '#000';
    context.fillRect(0, 0, canvas.width, canvas.height);
    for (let row = 0; row < image.rows; row++)
      for (let column = 0; column < image.columns; column++) {
        const offset = 3 * (row * image.columns + column);
        if (!(image.pixels[offset] + image.pixels[offset + 1] + image.pixels[offset + 2] > 0)) continue;
        const rgb = [0, 1, 2].map((channel) => Math.round(255 * Math.min(1, image.pixels[offset + channel])));
        context.fillStyle = `rgb(${rgb.join(',')})`;
        context.fillRect(column * CELL_PX, (image.rows - 1 - row) * CELL_PX, CELL_PX, CELL_PX);
      }
    context.strokeStyle = 'rgba(255,255,255,0.18)';
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(0, canvas.height / 2);
    context.lineTo(canvas.width, canvas.height / 2);
    context.stroke();
    context.setLineDash([]);
    context.font = '10px system-ui';
    context.fillStyle = 'rgba(255,255,255,0.45)';
    context.textBaseline = 'top';
    context.fillText('sin θ = 1', 3, 2);
    context.textBaseline = 'bottom';
    context.fillText('a', 3, canvas.height - 2);
    context.textAlign = 'right';
    context.fillText('b', canvas.width - 3, canvas.height - 2);
    context.textBaseline = 'middle';
    context.fillText('0', canvas.width - 3, canvas.height / 2);
    context.textAlign = 'left';
  };
  const changed = () => {
    draw();
    edited();
  };
  let last: [number, number] | null = null,
    erase = false;
  const cellUnder = (event: PointerEvent): [number, number] => {
    const rect = canvas.getBoundingClientRect(),
      image = target();
    return [
      ((event.clientX - rect.left) / rect.width) * image.columns,
      (1 - (event.clientY - rect.top) / rect.height) * image.rows,
    ];
  };
  const dab = (from: [number, number], to: [number, number]) => {
    const image = target(),
      steps = Math.max(1, Math.ceil(2 * Math.hypot(to[0] - from[0], to[1] - from[1])));
    for (let i = 0; i <= steps; i++) {
      const column = Math.floor(from[0] + ((to[0] - from[0]) * i) / steps),
        row = Math.floor(from[1] + ((to[1] - from[1]) * i) / steps);
      if (column < 0 || row < 0 || column >= image.columns || row >= image.rows) continue;
      for (let channel = 0; channel < 3; channel++)
        image.pixels[3 * (row * image.columns + column) + channel] = erase ? 0 : colour[channel];
    }
  };
  canvas.addEventListener('contextmenu', (event) => event.preventDefault());
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId);
    erase = event.button === 2 || event.altKey;
    last = cellUnder(event);
    dab(last, last);
    changed();
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!last) return;
    const cell = cellUnder(event);
    dab(last, cell);
    last = cell;
    changed();
  });
  const release = () => (last = null);
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);
  const input = el('input', { type: 'color', value: '#ffd99a', title: 'brush colour' }) as HTMLInputElement;
  input.addEventListener(
    'input',
    () => (colour = [1, 3, 5].map((i) => parseInt(input.value.slice(i, i + 2), 16) / 255) as RGB),
  );
  const action = (text: string, title: string, apply: (image: HologramImage) => void) => {
    const button = el('button', { textContent: text, title });
    button.addEventListener('click', () => {
      apply(target());
      changed();
    });
    return button;
  };
  const row = el(
    'div',
    { className: 'row hologram-row' },
    action('clear', 'erase the image', (image) => image.pixels.fill(0)),
    action('point', 'one position, every angle: a point source on the hologram', (image) =>
      stamp.point(image, 0.1 + 0.8 * Math.random(), colour),
    ),
    action('beam', 'one angle along part of the hologram: a collimated beam', (image) =>
      stamp.beam(image, 1.6 * Math.random() - 0.8, 0.3, 0.7, colour),
    ),
    action('focus', 'the angles towards a point in front of the hologram: light that converges there', (image) =>
      stamp.focus(image, 0.5, 0.3 + 0.7 * Math.random(), colour),
    ),
    input,
  );
  canvas.style.cssText =
    'width: 100%; image-rendering: pixelated; border-radius: 4px; ' +
    'cursor: crosshair; touch-action: none; display: block;';
  const wrap = el(
    'div',
    { className: 'field' },
    el('div', { className: 'label' }, el('span', { textContent: 'position along the hologram →, sin θ ↑' })),
    canvas,
    row,
  );
  parent.append(wrap);
  return { draw, wrap };
}
