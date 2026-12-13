// Records a clip offline: frame k is advanced to t = k / fps, drawn, and encoded (VP9 through WebCodecs) into WebM.
// draw() must put the frame on the canvas in the same task, so that a WebGPU canvas can still be read.

export interface ClipRecording {
  canvas: HTMLCanvasElement;
  overlay?: HTMLCanvasElement | null;
  seconds: number;
  fps?: number;
  bitrate?: number;
  advance: (time: number) => Promise<void> | void;
  draw: () => void;
  progress?: (done: number, total: number) => void;
}

const ID = {
  EBML: [0x1a, 0x45, 0xdf, 0xa3],
  EBMLVersion: [0x42, 0x86],
  EBMLReadVersion: [0x42, 0xf7],
  EBMLMaxIDLength: [0x42, 0xf2],
  EBMLMaxSizeLength: [0x42, 0xf3],
  DocType: [0x42, 0x82],
  DocTypeVersion: [0x42, 0x87],
  DocTypeReadVersion: [0x42, 0x85],
  Segment: [0x18, 0x53, 0x80, 0x67],
  Info: [0x15, 0x49, 0xa9, 0x66],
  TimecodeScale: [0x2a, 0xd7, 0xb1],
  Duration: [0x44, 0x89],
  MuxingApp: [0x4d, 0x80],
  WritingApp: [0x57, 0x41],
  Tracks: [0x16, 0x54, 0xae, 0x6b],
  TrackEntry: [0xae],
  TrackNumber: [0xd7],
  TrackUID: [0x73, 0xc5],
  TrackType: [0x83],
  CodecID: [0x86],
  Video: [0xe0],
  PixelWidth: [0xb0],
  PixelHeight: [0xba],
  Cluster: [0x1f, 0x43, 0xb6, 0x75],
  Timecode: [0xe7],
  SimpleBlock: [0xa3],
};

function sizeBytes(size: number) {
  let length = 1;
  while (length < 8 && size >= 2 ** (7 * length) - 1) length++;
  const bytes = new Uint8Array(length);
  for (let index = length - 1, value = size; index >= 0; index--, value = Math.floor(value / 256))
    bytes[index] = value & 0xff;
  bytes[0] |= 0x80 >> (length - 1);
  return bytes;
}

function unsignedBytes(value: number) {
  const bytes: number[] = [];
  do {
    bytes.unshift(value & 0xff);
    value = Math.floor(value / 256);
  } while (value > 0);
  return new Uint8Array(bytes);
}

function concatenate(parts: Uint8Array[]) {
  const joined = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    joined.set(part, offset);
    offset += part.length;
  }
  return joined;
}

const element = (id: number[], body: Uint8Array) => concatenate([new Uint8Array(id), sizeBytes(body.length), body]);
const unsigned = (id: number[], value: number) => element(id, unsignedBytes(value));
const text = (id: number[], value: string) => element(id, new TextEncoder().encode(value));
const parent = (id: number[], children: Uint8Array[]) => element(id, concatenate(children));
function float(id: number[], value: number) {
  const body = new Uint8Array(8);
  new DataView(body.buffer).setFloat64(0, value);
  return element(id, body);
}

interface EncodedFrame {
  time: number;
  key: boolean;
  data: Uint8Array;
}

function webm(width: number, height: number, seconds: number, frames: EncodedFrame[]) {
  const clusters: { time: number; frames: EncodedFrame[] }[] = [];
  for (const frame of frames) {
    const last = clusters.at(-1);
    if (frame.key || !last || frame.time - last.time > 30000) clusters.push({ time: frame.time, frames: [frame] });
    else last.frames.push(frame);
  }
  const header = parent(ID.EBML, [
    unsigned(ID.EBMLVersion, 1),
    unsigned(ID.EBMLReadVersion, 1),
    unsigned(ID.EBMLMaxIDLength, 4),
    unsigned(ID.EBMLMaxSizeLength, 8),
    text(ID.DocType, 'webm'),
    unsigned(ID.DocTypeVersion, 4),
    unsigned(ID.DocTypeReadVersion, 2),
  ]);
  const info = parent(ID.Info, [
    unsigned(ID.TimecodeScale, 1000000),
    float(ID.Duration, seconds * 1000),
    text(ID.MuxingApp, 'record'),
    text(ID.WritingApp, 'record'),
  ]);
  const tracks = parent(ID.Tracks, [
    parent(ID.TrackEntry, [
      unsigned(ID.TrackNumber, 1),
      unsigned(ID.TrackUID, 1),
      unsigned(ID.TrackType, 1),
      text(ID.CodecID, 'V_VP9'),
      parent(ID.Video, [unsigned(ID.PixelWidth, width), unsigned(ID.PixelHeight, height)]),
    ]),
  ]);
  const body = clusters.map((cluster) =>
    parent(ID.Cluster, [
      unsigned(ID.Timecode, cluster.time),
      ...cluster.frames.map((frame) => {
        const block = new Uint8Array(4 + frame.data.length);
        block[0] = 0x81;
        new DataView(block.buffer).setInt16(1, frame.time - cluster.time);
        block[3] = frame.key ? 0x80 : 0;
        block.set(frame.data, 4);
        return element(ID.SimpleBlock, block);
      }),
    ]),
  );
  return new Blob([header, parent(ID.Segment, [info, tracks, ...body])], { type: 'video/webm' });
}

export async function recordClip(recording: ClipRecording) {
  const { canvas, overlay, seconds, fps = 60, bitrate = 24e6, advance, draw, progress } = recording;
  const width = canvas.width,
    height = canvas.height,
    total = Math.round(seconds * fps);
  const composed = new OffscreenCanvas(width, height),
    context = composed.getContext('2d')!;
  const frames: EncodedFrame[] = [];
  let failure: unknown = null;
  const encoder = new VideoEncoder({
    output: (chunk) => {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      frames.push({ time: Math.round(chunk.timestamp / 1000), key: chunk.type === 'key', data });
    },
    error: (error) => (failure = error),
  });
  encoder.configure({ codec: 'vp09.00.10.08', width, height, bitrate, framerate: fps, latencyMode: 'quality' });
  for (let index = 0; index < total; index++) {
    await advance(index / fps);
    draw();
    context.drawImage(canvas, 0, 0);
    if (overlay) context.drawImage(overlay, 0, 0, width, height);
    const frame = new VideoFrame(composed, {
      timestamp: Math.round((index * 1e6) / fps),
      duration: Math.round(1e6 / fps),
    });
    encoder.encode(frame, { keyFrame: index % fps === 0 });
    frame.close();
    while (encoder.encodeQueueSize > 4) await new Promise((resolve) => setTimeout(resolve, 1));
    if (failure) throw failure;
    progress?.(index + 1, total);
  }
  await encoder.flush();
  encoder.close();
  if (failure) throw failure;
  return webm(width, height, total / fps, frames);
}
