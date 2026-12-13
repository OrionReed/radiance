import { ReciprocalHRC } from './rhrc';
import { presets, type Preset } from './presets';
import { scenesFor, pixelTransmittance, SPAN } from '../_shared/scenes';
import { cover, type Stroke } from '../_shared/raster';
import { Reference } from '../_shared/reference';
import { Profiler } from '../_shared/profiler';
import { DISPLAY_WGSL, EXPOSURE, MAP_INDEX } from '../_shared/display';
import { DRAW_WGSL } from '../_shared/draw';
import { $, el, createControls, fieldFor, writeControls, readControls, sceneFromURL, replaceURL } from '../_shared/ui';
import { outputPanel, EXACT_DENSITY } from '../_shared/output-panel';
import { sceneList, penPointer, PEN_SIZES, nextPenSize, type SceneEntry } from '../_shared/scene-panel';

interface Material { b: number; rgb: number[]; o?: number }
interface Shape extends Material { x: number; y: number; w: number; h: number }
type PenStroke = Stroke & Material;
type Entry = SceneEntry & { shapes?: Shape[]; draw?: Preset['draw'] };

const SIZES = [64, 128, 256, 512, 1024, 2048];
const config = { N: 256, tent: false };
const display = { scene: false, map: 'tone', stops: 0 };
const pen = { kind: 'light', brightness: 1, opacity: 0.2, size: 2 };
const KINDS: [string, string, string][] = [['light', 'light', 'opaque and glowing'], ['solid', 'solid', 'opaque and dark'], ['medium', 'medium', 'partly opaque; glows with brightness above 0'], ['eraser', 'eraser', 'erase strokes']];

const entries: Entry[] = [
  ...scenesFor({ volumes: true }).map((s) => ({ ...s, shapes: s.shapes.map(({ x, y, w, h, brightness, color, opacity }) => ({ x, y, w, h, b: brightness, rgb: color ? [...color] : [brightness, brightness, brightness], o: opacity })) })),
  ...presets,
];

const view = $('view') as HTMLCanvasElement;
let referenceView = 0, reference: Reference | null = null, drawnVersion = -1;
const locked = () => referenceView !== 0;
const pathTracing = () => referenceView === 1 || referenceView === 3;
let dirty = true, redraw = true;
const touch = () => (dirty = true);
const { controls, toggle, segmented, slider, pill, syncControls } = createControls(() => changed());
const field = fieldFor(() => touch());
const refresh = () => (syncControls(), output.legend($('legend')));
const changed = () => (refresh(), syncURL());

let shapes: Shape[] = [], strokes: PenStroke[] = [], selected: Shape | null = null, cursor: [number, number] | null = null;
const sceneUI = sceneList({
  list: $('scene-list'),
  label: $('scene-id'),
  scenes: entries,
  resolution: { get: () => config.N, set: (n) => (config.N = n) },
  load: (s) => ((shapes = ((s as Entry).shapes ?? []).map((shape) => ({ ...shape, rgb: [...shape.rgb] }))), (strokes = []), (selected = null)),
  after: () => (touch(), syncURL()),
  changed: () => changed(),
});

const material = (): Material => {
  const b = pen.kind === 'solid' ? 0 : pen.brightness;
  return { b, rgb: [b, b, b], ...(pen.kind === 'medium' ? { o: pen.opacity } : {}) };
};

let sceneData = new Float32Array(0);
function rasterise(N: number) {
  sceneData.fill(0);
  const put = (i: number, opacity: number, rgb: ArrayLike<number> | null) => {
    sceneData[4 * i] = rgb ? rgb[0] : 0;
    sceneData[4 * i + 1] = rgb ? rgb[1] : 0;
    sceneData[4 * i + 2] = rgb ? rgb[2] : 0;
    sceneData[4 * i + 3] = opacity;
  };
  (entries[sceneUI.current].draw)?.(N, (x, y, opacity, rgb) => put(x * N + y, opacity, rgb ?? null));
  const preview = cursor && !locked() && pen.kind !== 'eraser' && !pointer.dragging();
  cover(N, { shapes, strokes, cursor: preview ? { x: cursor![0], y: cursor![1], size: pen.size, m: material() } : null }, (i, m) => {
    const volume = m.o !== undefined && m.o < 1;
    put(i, volume ? 1 - pixelTransmittance(m.o!, N) : 1, m.b > 0 ? m.rgb : null);
  });
}

segmented($('pen-fields'), { cols: 4, options: KINDS, get: () => pen.kind, set: (k) => ((pen.kind = k), touch()) });
slider($('pen-fields'), { label: 'brightness', title: "a light's radiance, or a medium's source radiance S", min: 0, max: 4, step: 0.01, get: () => pen.brightness, set: (v) => ((pen.brightness = v), touch()), format: (v) => v.toFixed(2), enabled: () => pen.kind === 'light' || pen.kind === 'medium' });
slider($('pen-fields'), { label: 'opacity', title: 'per reference pixel (1/256 of the square)', min: 0.001, max: 0.999, step: 0.001, get: () => pen.opacity, set: (v) => ((pen.opacity = v), touch()), format: (v) => v.toFixed(3), enabled: () => pen.kind === 'medium' });
segmented($('size-field'), { label: 'size', options: PEN_SIZES.map((n) => [n, String(n)]), get: () => pen.size, set: (v) => ((pen.size = v), touch()) });

segmented($('scene-params'), { label: 'resolution', title: 'tests set their own', options: SIZES.map((n) => [n, String(n)]), ...field(config, 'N'), enabled: () => !entries[sceneUI.current].N, url: ['N', 256] });
const pairRow = el('div', { className: 'pair' });
$('scene-params').append(pairRow);
toggle(pairRow, { label: 'tent', key: 'k', title: 'at even slopes 2 ≤ |rise| ≤ length − 2 a ray averages three bent paths (⅛ ¾ ⅛), not the straight one alone', ...field(config, 'tent'), url: ['tent', false] });

const output = outputPanel($('output'), {
  controls: { segmented, slider, pill },
  display,
  redraw: () => (redraw = true),
  reference: { get: () => referenceView, set: setReference },
  referenceTitle: "a reference of the same scene (each pixel's mean), or the difference from it; the scene locks while one is shown",
  sceneTitle: 'lights red, solids blue, media blue by opacity',
  luminance: true,
});

let urlReady = false;
function syncURL() {
  if (!urlReady) return;
  const p = new URLSearchParams();
  if (sceneUI.current !== 0) p.set('scene', entries[sceneUI.current].id);
  writeControls(p, controls);
  replaceURL(p);
}

const fail = (message: string) => ($('error').textContent = message, $('error').classList.add('open'));
const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) {
  fail('WebGPU is not available in this browser.');
  throw new Error('no WebGPU');
}
const device = await adapter.requestDevice({
  requiredFeatures: Profiler.features(adapter),
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
const profiler = new Profiler(device);
$('canvas-area').append(profiler.panel());
device.addEventListener('uncapturederror', (e) => (console.error((e as GPUUncapturedErrorEvent).error.message), fail((e as GPUUncapturedErrorEvent).error.message)));
const context = view.getContext('webgpu')!;
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });

const drawModule = device.createShaderModule({
  code: /* wgsl */ `
  @group(0) @binding(0) var<storage, read> fluence: array<vec4f>;
  @group(0) @binding(1) var<storage, read> scene: array<vec4f>;
  struct Draw { view: vec4f, canvas: vec4f, clip: vec4f }
  @group(0) @binding(2) var<uniform> draw: Draw;
  @group(0) @binding(3) var<storage, read> reference: array<f32>;
  ${DISPLAY_WGSL}
  ${DRAW_WGSL}
  @fragment fn fragmentMain(@builtin(position) fragment: vec4f) -> @location(0) vec4f {
    let N = i32(draw.view.x);
    let pixel = vec2i(floor(fragment.xy / draw.canvas.xy * draw.view.x));
    let i = u32(pixel.x * N + (N - 1 - pixel.y));
    let material = scene[i];
    let overlay = draw.canvas.w > 0.5;
    let mode = i32(draw.view.w);
    if (material.w >= 1.0) { return solidColour(material.rgb, draw.view.y, draw.view.z, fragment.xy, overlay, mode >= 3); }
    let scheme = fluence[i];
    let exact = reference[i] * 6.2831853;
    if (mode >= 3) { return vec4f(errorColour(scheme.w, exact, draw.view.y, draw.clip.x), 1.0); }
    var colour = displayed(select(vec3f(exact), scheme.rgb, mode == 0) * draw.view.y, draw.view.z);
    if (overlay && material.w > 0.0) { colour = mix(colour, vec3f(0.15, 0.3, 1.0), 0.25 + 0.6 * material.w); }
    return dither(colour, fragment.xy);
  }`,
});
const drawPipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: drawModule, entryPoint: 'vertexMain' },
  fragment: { module: drawModule, entryPoint: 'fragmentMain', targets: [{ format }] },
  primitive: { topology: 'triangle-list' },
});
const drawUniforms = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

let cascade: ReciprocalHRC | null = null;
const current = (c: ReciprocalHRC | null) => c?.N === config.N && c.tent === config.tent;
function engine() {
  if (current(cascade)) return cascade!;
  const N = config.N;
  cascade?.destroy();
  cascade = new ReciprocalHRC(device, N, { tent: config.tent });
  profiler.reset();
  if (reference?.N !== N) {
    reference?.destroy();
    reference = new Reference(device, N, { probes: 'cell' });
  }
  sceneData = new Float32Array(4 * N * N);
  layout();
  return cascade;
}

function encodeDraw(encoder: GPUCommandEncoder, c: ReciprocalHRC, timestampWrites?: GPURenderPassTimestampWrites) {
  device.queue.writeBuffer(drawUniforms, 0, new Float32Array([c.N, (EXPOSURE * 2 ** display.stops) / (2 * Math.PI), MAP_INDEX[display.map], referenceView, view.width, view.height, 0, display.scene ? 1 : 0, output.clip(), 0, 0, 0]));
  const bindGroup = device.createBindGroup({
    layout: drawPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: c.fluence } },
      { binding: 1, resource: { buffer: c.scene } },
      { binding: 2, resource: { buffer: drawUniforms } },
      { binding: 3, resource: { buffer: pathTracing() ? reference!.pathTraceOutput : reference!.exactOutput } },
    ],
  });
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], timestampWrites });
  pass.setPipeline(drawPipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
}

function setReference(v: number) {
  referenceView = v;
  document.body.classList.toggle('locked', locked());
  if (locked()) ((cursor = null), (selected = null));
  if (!(referenceView === 2 || referenceView === 4)) reference?.pauseExact();
  touch();
}
function uploadReference() {
  const n = sceneData.length / 4, radiance = new Float32Array(n), transmittance = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    radiance[i] = 0.2126 * sceneData[4 * i] + 0.7152 * sceneData[4 * i + 1] + 0.0722 * sceneData[4 * i + 2];
    transmittance[i] = 1 - sceneData[4 * i + 3];
  }
  reference!.upload(radiance, transmittance);
}

function layout() {
  const r = $('canvas-area').getBoundingClientRect();
  const d = Math.max(64, Math.floor(Math.min(r.width - 64, r.height - 64)));
  Object.assign(view.style, { width: d + 'px', height: d + 'px', left: Math.floor((r.width - d) / 2) + 'px', top: Math.floor((r.height - d) / 2) + 'px' });
  view.width = view.height = Math.round(d * (window.devicePixelRatio || 1));
  redraw = true;
}
window.addEventListener('resize', layout);

let timedMs = 0;
async function time(solves = 20) {
  const c = engine();
  rasterise(c.N);
  c.upload(sceneData);
  for (let warm = 0; warm < 2; warm++) {
    const encoder = device.createCommandEncoder();
    c.encode(encoder);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
  const start = performance.now();
  const encoder = device.createCommandEncoder();
  for (let k = 0; k < solves; k++) c.encode(encoder);
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const ms = (performance.now() - start) / solves;
  timedMs = ms;
  return ms;
}

let inFlight = 0, frameMs = 0, solvedN = 0, lastSolved = 0;
async function frame() {
  requestAnimationFrame(frame);
  if (referenceView && reference && (reference.version !== drawnVersion || (pathTracing() && reference.pathTraceFrames < 1024))) redraw = true;
  if (inFlight >= 2 || !(dirty || redraw || profiler.enabled)) return;
  inFlight++;
  const sceneChanged = dirty, solve = dirty || profiler.enabled;
  dirty = redraw = false;
  const fresh = !current(cascade);
  const c = engine();
  if (sceneChanged) {
    rasterise(c.N);
    c.upload(sceneData);
  }
  profiler.beginFrame();
  const encoder = device.createCommandEncoder();
  if (solve) {
    const pass = profiler.computePass(encoder, 'solve');
    c.encode(encoder, pass, (label) => profiler.name(pass, label));
  }
  if (referenceView) {
    if (sceneChanged) uploadReference();
    if (pathTracing() && reference!.pathTraceFrames < 1024) reference!.encodePathTrace(encoder);
    if (referenceView === 2 || referenceView === 4) reference!.startExact(EXACT_DENSITY * c.N);
    drawnVersion = reference!.version;
    output.status(reference);
  }
  encodeDraw(encoder, c, profiler.timestampWrites('draw'));
  profiler.endFrame(encoder);
  device.queue.submit([encoder.finish()]);
  profiler.collect();
  await device.queue.onSubmittedWorkDone();
  inFlight--;
  const now = performance.now(), gap = now - lastSolved;
  if (fresh) frameMs = 0;
  else if (sceneChanged && solvedN === c.N && gap < 500) frameMs = frameMs ? frameMs + (gap - frameMs) * 0.2 : gap;
  if (sceneChanged) ((solvedN = c.N), (lastSolved = now), (timedMs = 0));
}
setInterval(() => ($('fps').textContent = profiler.enabled ? `${config.N}² · GPU ${profiler.stats().gpuMs.toFixed(1)} ms, profiled`
  : timedMs ? `${config.N}² · ${timedMs.toFixed(2)} ms/solve, 20 back to back`
  : solvedN === config.N && frameMs ? `${solvedN}² · ${frameMs.toFixed(1)} ms/frame` : `${config.N}² · draw to time`), 250);
$('fps').addEventListener('click', () => (profiler.enabled = !profiler.enabled));
$('time-btn').addEventListener('click', () => time());

const KEYS = [['← →', 'previous / next scene'], ['1–4', 'pen: light, solid, medium, eraser'], ['+ −', 'pen size'], ['drag', 'move a shape'], ['⌫', 'delete the shape last moved'], ['k', 'tent'], ['v', 'scene overlay'], ['b', 'next map'], ['c', 'clear strokes'], ['t', 'time 20 solves'], ['?', 'this help']];
const help = $('help');
KEYS.forEach(([k, d]) => help.append(el('div', { className: 'row' }, el('span', {}, ...k.split(' ').map((x) => el('kbd', { textContent: x }))), el('span', { textContent: d }))));
const toggleHelp = (force?: boolean) => (help.classList.toggle('open', force), $('help-btn').classList.toggle('on', help.classList.contains('open')));
$('help-btn').addEventListener('click', () => toggleHelp());
document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const target = e.target;
  if (target instanceof HTMLInputElement && target.type === 'range' && e.key.startsWith('Arrow')) return;
  const digit = e.code.match(/^Digit(\d)$/);
  if (digit && !locked() && +digit[1] >= 1 && +digit[1] <= KINDS.length) return ((pen.kind = KINDS[+digit[1] - 1][0]), touch(), refresh());
  let handled = true;
  switch (e.key) {
    case 'v': case 'V': display.scene = !display.scene; redraw = true; changed(); break;
    case 'k': case 'K': config.tent = !config.tent; changed(); touch(); break;
    case 'b': case 'B': display.map = display.map === 'tone' ? 'banded' : 'tone'; redraw = true; changed(); break;
    case 't': case 'T': time(); break;
    case '?': toggleHelp(); break;
    case 'Escape': toggleHelp(false); break;
    case '=': case '+': pen.size = nextPenSize(pen.size, 1); touch(); refresh(); break;
    case '-': case '_': pen.size = nextPenSize(pen.size, -1); touch(); refresh(); break;
    case 'c': case 'C': if (!locked()) ((strokes = []), touch()); break;
    case 'Backspace': case 'Delete': if (selected && !locked()) ((shapes = shapes.filter((s) => s !== selected)), (selected = null), touch()); break;
    case 'ArrowRight': sceneUI.switchTo(sceneUI.current + 1); changed(); break;
    case 'ArrowLeft': sceneUI.switchTo(sceneUI.current - 1); changed(); break;
    default: handled = false;
  }
  if (handled) (e.preventDefault(), target !== document.body && (target as HTMLElement | null)?.blur?.());
});

const pointer = penPointer<Shape>(view, {
  span: SPAN, N: () => config.N, locked,
  shapes: () => shapes,
  rect: (s) => [s.x, s.y, s.w, s.h],
  move: (s, x, y) => ((s.x = x), (s.y = y)),
  select: (s) => (selected = s),
  eraser: () => pen.kind === 'eraser', size: () => pen.size,
  strokes: { get: () => strokes, set: (s) => (strokes = s as PenStroke[]), material },
  cursor: (p) => (cursor = p),
  touch,
});

async function solveScene(id: string, N: number, options: Partial<typeof config> = {}) {
  Object.assign(config, { N, tent: false, ...options });
  sceneUI.switchTo(entries.findIndex((s) => s.id === id));
  config.N = N;
  const c = engine();
  rasterise(N);
  c.upload(sceneData);
  const encoder = device.createCommandEncoder();
  c.encode(encoder);
  device.queue.submit([encoder.finish()]);
  const out = await c.read();
  const rgb = new Float32Array(3 * N * N), emission = new Float32Array(3 * N * N), opacity = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    rgb.set(out.subarray(4 * i, 4 * i + 3), 3 * i);
    emission.set(sceneData.subarray(4 * i, 4 * i + 3), 3 * i);
    opacity[i] = sceneData[4 * i + 3];
  }
  return { rgb, emission, opacity };
}
Object.assign(window, { reciprocalHRC: { config, display, device, engine, entries, solveScene, time, touch, setReference, redraw: () => (redraw = true) } });

const params = new URLSearchParams(location.search);
readControls(params, controls);
if (!SIZES.includes(config.N)) config.N = 256;
urlReady = true;
refresh();
layout();
sceneUI.switchTo(sceneFromURL(params, entries));
requestAnimationFrame(frame);
