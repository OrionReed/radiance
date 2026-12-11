// WebGPU setup every page shares: the adapter, a device with the largest storage buffers the adapter allows, errors
// shown in the page's #error panel, and the canvas configured for the preferred format.

/** shows msg in the page's #error panel (if it has one) */
export function fail(msg: string) {
  const panel = document.getElementById('error');
  if (!panel) return;
  panel.textContent = msg;
  panel.classList.add('open');
}

export interface GPUOptions {
  /** features the page needs, given the adapter (a page asks only for those the adapter has) */
  features?: (adapter: GPUAdapter) => GPUFeatureName[];
  /** limits beyond maxStorageBufferBindingSize and maxBufferSize, which are always the adapter's maximum */
  limits?: (adapter: GPUAdapter) => Record<string, number>;
}

/** the device and the canvas's context; shows an error and throws without WebGPU */
export async function openGPU(canvas: HTMLCanvasElement, options?: GPUOptions): Promise<{ adapter: GPUAdapter; device: GPUDevice; ctx: GPUCanvasContext; format: GPUTextureFormat; fail: typeof fail }>;
/** the device, for a page that draws no WebGPU canvas */
export async function openGPU(canvas: null, options?: GPUOptions): Promise<{ adapter: GPUAdapter; device: GPUDevice; ctx: null; format: GPUTextureFormat; fail: typeof fail }>;
export async function openGPU(canvas: HTMLCanvasElement | null, options: GPUOptions = {}) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) {
    fail('WebGPU is not available in this browser.');
    throw new Error('no WebGPU');
  }
  const device = await adapter.requestDevice({
    requiredFeatures: options.features?.(adapter) ?? [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      ...options.limits?.(adapter),
    },
  });
  device.addEventListener('uncapturederror', (e) => {
    console.error(e.error.message);
    fail(e.error.message);
  });
  // e.g. a dispatch that outlasts the GPU watchdog: say so rather than leave a frozen page
  device.lost.then((info) => {
    console.error('GPU device lost:', info.reason, info.message);
    if (info.reason !== 'destroyed') fail(`The GPU device was lost (${info.message || info.reason}). Reload the page; lower the work per frame if it recurs.`);
  });
  const format = navigator.gpu.getPreferredCanvasFormat();
  const ctx = canvas?.getContext('webgpu') ?? null;
  ctx?.configure({ device, format, alphaMode: 'opaque' });
  return { adapter, device, ctx, format, fail };
}
