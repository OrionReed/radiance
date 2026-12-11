import { DISPLAY_WGSL, EXPOSURE, MAP_INDEX } from '../_shared/display';
import { DRAW_WGSL } from '../_shared/draw';
import { outputPanel } from '../_shared/output-panel';
import { Profiler } from '../_shared/profiler';
import { sceneList } from '../_shared/scene-panel';
import { $, el, createControls, readControls, replaceURL, sceneFromURL, writeControls } from '../_shared/ui';
import { AtlasRHRC } from './atlas';
import {
  KEYS,
  createEditor,
  cursorStroke,
  hologramShown,
  drawOverlay,
  editKey,
  editor,
  inspect,
  loaded,
} from './editor';
import { PathTrace } from './path-trace';
import { PRESETS } from './presets';
import { noteId, rasterise } from './scene';
import type { Scene } from './types';

const config = { N: 256 };
let viewMode = 0;
const solverOptions = { bounces: 8, closeBounces: false, adjointGather: false };
const BOUNCE_COUNTS = [0, 1, 2, 4, 8, 16, 32, 64];
const display = { map: 'tone', stops: 0, gizmos: true };
let raster: Scene | null = null;
let sceneDirty = true,
  facesDirty = true,
  redraw = true;
const touch = (faces = true) => {
  sceneDirty = true;
  facesDirty ||= faces;
  redraw = true;
};

const { controls, segmented, slider, pill, syncControls } = createControls(() => changed());
const syncAll = () => {
  syncControls();
  for (const control of controls)
    if (control.spec.enabled) control.wrap.style.display = control.spec.enabled() ? '' : 'none';
  $('hologram').style.display = hologramShown() ? '' : 'none';
};
const changed = () => {
  syncAll();
  output.legend($('legend'));
  syncURL();
  inspect();
  redraw = true;
};

const fail = (message: string) => {
  $('error').textContent = message;
  $('error').classList.add('open');
};
const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) {
  fail('WebGPU is not available in this browser.');
  throw new Error('no WebGPU');
}
const device = await adapter.requestDevice({
  requiredFeatures: Profiler.features(adapter),
  requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
  },
});
const profiler = new Profiler(device);
$('canvas-area').append(profiler.panel());
device.addEventListener('uncapturederror', (event) => {
  const message = (event as GPUUncapturedErrorEvent).error.message;
  console.error(message);
  fail(message);
});
const canvas = $('view') as HTMLCanvasElement,
  overlay = $('overlay') as HTMLCanvasElement;
const context = canvas.getContext('webgpu')!;
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });
const overlayContext = overlay.getContext('2d')!;

type SolverId = 'atlas' | 'trace';
const solvers = new Map<SolverId, AtlasRHRC | PathTrace>();
const needsScene = new Set<SolverId>();
function solver(id: SolverId) {
  let instance = solvers.get(id);
  if (instance && instance.N === config.N) return instance;
  instance?.destroy();
  instance = id === 'trace' ? new PathTrace(device, config.N) : new AtlasRHRC(device, config.N, solverOptions);
  solvers.set(id, instance);
  needsScene.add(id);
  return instance;
}
const rebuildAtlas = () => {
  solvers.get('atlas')?.destroy();
  solvers.delete('atlas');
  touch();
};
const activeSolvers = (): SolverId[] => (viewMode === 1 ? ['trace'] : viewMode === 3 ? ['atlas', 'trace'] : ['atlas']);

const drawModule = device.createShaderModule({
  code: /* wgsl */ `
struct Draw {
  N: f32,
  exposure: f32,
  map: f32,
  mode: f32,
  width: f32,
  height: f32,
  clip: f32,
  pad: f32
}
@group(0) @binding(0) var<uniform> draw: Draw;
@group(0) @binding(1) var<storage, read> scene: array<vec2f>;
@group(0) @binding(2) var<storage, read> shown: array<f32>;
@group(0) @binding(3) var<storage, read> traced: array<f32>;
fn shownRadiance(pixel: u32) -> vec3f {
  let count = u32(draw.N) * u32(draw.N);
  return vec3f(shown[pixel], shown[pixel + count], shown[pixel + 2u * count]);
}
fn tracedRadiance(pixel: u32) -> vec3f {
  let count = u32(draw.N) * u32(draw.N);
  return vec3f(traced[pixel], traced[pixel + count], traced[pixel + 2u * count]);
}
fn luminance(rgb: vec3f) -> f32 {
  return dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
}
${DISPLAY_WGSL}
${DRAW_WGSL}
@fragment fn fragmentMain(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let size = u32(draw.N);
  let uv = frag.xy / vec2f(draw.width, draw.height);
  let x = min(u32(uv.x * draw.N), size - 1u);
  let y = min(u32((1.0 - uv.y) * draw.N), size - 1u);
  let pixel = x * size + y;
  let cell = scene[pixel];
  let mode = i32(draw.mode);
  let scale = draw.exposure / 6.2831853;
  if (cell.y >= 0.5) {
    return solidColour(vec3f(cell.x), scale, draw.map, frag.xy, false, mode >= 3);
  }
  if (mode >= 3) {
    return vec4f(errorColour(luminance(shownRadiance(pixel)), luminance(tracedRadiance(pixel)), scale, draw.clip), 1.0);
  }
  return vec4f(dither(displayed(shownRadiance(pixel) * scale, draw.map), frag.xy).rgb, 1.0);
}`,
});
const drawPipeline = device.createRenderPipeline({
  layout: 'auto',
  vertex: { module: drawModule, entryPoint: 'vertexMain' },
  fragment: { module: drawModule, entryPoint: 'fragmentMain', targets: [{ format }] },
});
const drawUniforms = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
let drawScene = device.createBuffer({ size: 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
let zeros = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE });

function encodeDraw(encoder: GPUCommandEncoder, timestampWrites?: GPURenderPassTimestampWrites) {
  const shown = solver(viewMode === 1 ? 'trace' : 'atlas'),
    reference = viewMode === 3 ? solver('trace').output : zeros;
  device.queue.writeBuffer(
    drawUniforms,
    0,
    new Float32Array([
      config.N,
      EXPOSURE * 2 ** display.stops,
      MAP_INDEX[display.map],
      viewMode,
      canvas.width,
      canvas.height,
      output.clip(),
      0,
    ]),
  );
  const bindGroup = device.createBindGroup({
    layout: drawPipeline.getBindGroupLayout(0),
    entries: [drawUniforms, drawScene, shown.output, reference].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  });
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      { view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
    ],
    timestampWrites,
  });
  pass.setPipeline(drawPipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
}

function uploadDrawScene(scene: Scene) {
  const N = scene.size,
    cells = new Float32Array(N * N * 2);
  for (let i = 0; i < N * N; i++) {
    cells[2 * i] = scene.emission[i];
    cells[2 * i + 1] = scene.opacity[i];
  }
  if (drawScene.size !== cells.byteLength) {
    drawScene.destroy();
    zeros.destroy();
    drawScene = device.createBuffer({
      size: cells.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    zeros = device.createBuffer({ size: 3 * N * N * 4, usage: GPUBufferUsage.STORAGE });
  }
  device.queue.writeBuffer(drawScene, 0, cells);
}

let size = 1;
function layout() {
  const area = $('canvas-area').getBoundingClientRect();
  size = Math.max(64, Math.floor(Math.min(area.width, area.height) - 48));
  const dpr = window.devicePixelRatio || 1;
  for (const target of [canvas, overlay]) {
    Object.assign(target.style, {
      left: Math.floor((area.width - size) / 2) + 'px',
      top: Math.floor((area.height - size) / 2) + 'px',
      width: size + 'px',
      height: size + 'px',
    });
    target.width = target.height = Math.round(size * dpr);
  }
  redraw = true;
}
window.addEventListener('resize', layout);

const list = sceneList({
  list: $('scene-list'),
  label: $('scene-id'),
  scenes: PRESETS,
  resolution: { get: () => config.N, set: (resolution) => (config.N = resolution) },
  load: (preset) => {
    const model = (preset as (typeof PRESETS)[number]).make();
    for (const face of model.faces) noteId(face.id);
    loaded(model);
  },
  after: () => {
    touch();
    syncURL();
  },
  changed: () => changed(),
});
createEditor({ overlay, controls, segmented, slider, touch, changed, redraw: () => (redraw = true), size: () => size });

segmented($('solver'), {
  label: 'resolution',
  options: [128, 256, 512].map((resolution) => [resolution, String(resolution)]),
  get: () => config.N,
  set: (value: number) => {
    config.N = value;
    touch();
  },
  url: ['N', 256],
});
segmented($('solver'), {
  label: 'bounces',
  url: ['bounces', 8],
  get: () => solverOptions.bounces,
  set: (value: number) => {
    solverOptions.bounces = BOUNCE_COUNTS.includes(value) ? value : 8;
    rebuildAtlas();
  },
  options: BOUNCE_COUNTS.map((count): [number, string, string] => [
    count,
    String(count),
    count === 0
      ? 'one face event per path (a reflection, a portal crossing, light into glass)'
      : `paths with up to ${count + 1} face events, some with more`,
  ]),
});
segmented($('solver'), {
  label: 'after the bounces',
  url: ['close', false],
  get: () => solverOptions.closeBounces,
  set: (value: boolean) => {
    solverOptions.closeBounces = value;
    rebuildAtlas();
  },
  options: [
    [false, 'drop', 'light still in flight is dropped (closed rooms come out dark)'],
    [true, 'close', 'light still in flight is put back in one step, by energy balance'],
  ],
});
segmented($('solver'), {
  label: 'gather',
  url: ['gather', 'rays'],
  get: () => (solverOptions.adjointGather ? 'adjoint' : 'rays'),
  set: (value: string) => {
    solverOptions.adjointGather = value === 'adjoint';
    rebuildAtlas();
  },
  options: [
    ['rays', 'along rays', 'each face node gathers the radiance along its own ray'],
    [
      'adjoint',
      'adjoint',
      'experimental: the adjoint of how faces feed the cascade; ' +
        'about the same still image, more flicker on glass, +8–11 % frame time',
    ],
  ],
});
const output = outputPanel($('output'), {
  controls: { segmented, slider, pill },
  display,
  redraw: () => (redraw = true),
  reference: {
    get: () => viewMode,
    set: (value: number) => {
      viewMode = value;
      redraw = true;
    },
  },
  referenceTitle:
    'rays traced through the faces and glass, accumulating while nothing moves; or the error against them',
  sceneTitle: 'faces, glass, holograms and labels drawn over the image; off shows only the selection',
  pill: { name: 'gizmos', label: 'gizmos', url: ['gizmos', true] },
  errorScheme: () => 'Atlas RHRC',
  luminance: true,
  views: [
    [1, 'path trace'],
    [3, 'Δ path trace', 'error against the path trace'],
  ],
});

const help = $('help');
[
  ...KEYS,
  ['v', 'gizmos'],
  ['b', 'next map'],
  ['s', 'screenshot'],
  ['← →', 'previous / next scene'],
  ['?', 'this help'],
].forEach(([keys, description]) =>
  help.append(
    el(
      'div',
      { className: 'row' },
      el('span', {}, ...keys.split(' ').map((key) => el('kbd', { textContent: key }))),
      el('span', { textContent: description }),
    ),
  ),
);
const toggleHelp = (force?: boolean) => {
  help.classList.toggle('open', force);
  $('help-btn').classList.toggle('on', help.classList.contains('open'));
};
$('help-btn').addEventListener('click', () => toggleHelp());
document.addEventListener('keydown', (event) => {
  if (event.metaKey || event.ctrlKey || event.target instanceof HTMLInputElement) return;
  let handled = true;
  if (editKey(event)) {
    if (event.key === 'Escape') toggleHelp(false);
  } else
    switch (event.key) {
      case 'v':
      case 'V':
        display.gizmos = !display.gizmos;
        break;
      case 'b':
      case 'B':
        display.map = display.map === 'tone' ? 'banded' : 'tone';
        break;
      case 's':
      case 'S':
        screenshot();
        break;
      case '?':
        toggleHelp();
        break;
      case 'ArrowRight':
        list.switchTo(list.current + 1);
        break;
      case 'ArrowLeft':
        list.switchTo(list.current - 1);
        break;
      default:
        handled = false;
    }
  if (handled) {
    event.preventDefault();
    changed();
  }
});

let urlReady = false;
function syncURL() {
  if (!urlReady) return;
  const params = new URLSearchParams();
  if (list.current !== 0) params.set('scene', PRESETS[list.current].id);
  writeControls(params, controls);
  replaceURL(params);
}

function screenshot() {
  const encoder = device.createCommandEncoder();
  encodeDraw(encoder);
  device.queue.submit([encoder.finish()]);
  canvas.toBlob(
    (blob) =>
      blob &&
      Object.assign(document.createElement('a'), {
        href: URL.createObjectURL(blob),
        download: `atlas-${PRESETS[list.current]?.id ?? 'scene'}-${config.N}-${Date.now()}.png`,
      }).click(),
  );
}
$('shot-btn').addEventListener('click', screenshot);
$('fps').addEventListener('click', () => {
  profiler.enabled = !profiler.enabled;
  redraw = true;
});

let busy = false,
  frameMs = 0;
async function tick() {
  if (busy) return;
  const ids = activeSolvers();
  if (!sceneDirty && !redraw && !ids.some((id) => solver(id).pending > 0 || needsScene.has(id))) return;
  busy = true;
  const start = performance.now();
  if (sceneDirty || ids.some((id) => needsScene.has(id))) {
    raster = rasterise(editor.model, config.N, cursorStroke());
    uploadDrawScene(raster);
    for (const id of ids) {
      const instance = solver(id);
      if (instance instanceof PathTrace) instance.setScene(raster);
      else instance.setScene(raster, facesDirty || needsScene.has(id));
      needsScene.delete(id);
    }
    for (const id of solvers.keys()) if (!ids.includes(id)) needsScene.add(id);
    sceneDirty = facesDirty = false;
  }
  profiler.beginFrame();
  const encoder = device.createCommandEncoder();
  for (const id of ids) {
    const instance = solver(id);
    if (instance.pending > 0) instance.encode(encoder, profiler.timestampWrites(id));
  }
  encodeDraw(encoder, profiler.timestampWrites('draw'));
  profiler.endFrame(encoder);
  device.queue.submit([encoder.finish()]);
  profiler.collect();
  drawOverlay(overlayContext, display.gizmos);
  redraw = false;
  await device.queue.onSubmittedWorkDone();
  frameMs = frameMs * 0.8 + (performance.now() - start) * 0.2;
  busy = false;
}
setInterval(() => {
  $('fps').textContent = profiler.enabled
    ? `${config.N}² · GPU ${profiler.stats().gpuMs.toFixed(1)} ms, profiled`
    : `${config.N}² · ${frameMs.toFixed(1)} ms wall`;
  const atlas = solvers.get('atlas') as AtlasRHRC | undefined,
    trace = solvers.get('trace') as PathTrace | undefined;
  profiler.info = atlas ? `Atlas RHRC: ${atlas.status()}` : '';
  output.status(viewMode && trace ? { pathTraceFrames: trace.frames, samplesPerFrame: trace.per } : null);
}, 250);

const step = async (frames = 1) => {
  for (let i = 0; i < frames; i++) {
    while (busy) await new Promise((resolve) => setTimeout(resolve, 1));
    redraw = true;
    await tick();
  }
};
Object.assign(window, {
  atlas: {
    device,
    config,
    PRESETS,
    list,
    solver: (id: SolverId = 'atlas') => solver(id),
    model: () => editor.model,
    raster: () => raster,
    touch: () => touch(),
    step,
  },
});

const params = new URLSearchParams(location.search);
readControls(params, controls);
if (![128, 256, 512].includes(config.N)) config.N = 256;
urlReady = true;
layout();
list.switchTo(sceneFromURL(params, PRESETS));
changed();
const loop = () => {
  requestAnimationFrame(loop);
  tick();
};
requestAnimationFrame(loop);
