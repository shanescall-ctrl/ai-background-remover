import * as ort from 'onnxruntime-web';

const MODEL_SIZE = 1024;
const MASK_SIZE = 256;

type Sessions = {
  encoder: ort.InferenceSession;
  decoder: ort.InferenceSession;
};

type SegmentInput = {
  image: ImageData;
  promptPoints: Array<{ x: number; y: number; label: 0 | 1 }>;
};

type SegmentOutput = {
  mask: Uint8Array;
  width: number;
  height: number;
  provider: string;
};

let sessionsPromise: Promise<Sessions> | null = null;

function guessName(names: string[], candidates: string[], fallbackIndex = 0): string {
  for (const candidate of candidates) {
    const found = names.find((name) => name.toLowerCase() === candidate.toLowerCase());
    if (found) return found;
  }
  return names[fallbackIndex] ?? candidates[0];
}

function resizeImageToModel(image: ImageData): Float32Array {
  const canvas = document.createElement('canvas');
  canvas.width = MODEL_SIZE;
  canvas.height = MODEL_SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not create preprocessing canvas context.');

  const sourceCanvas = document.createElement('canvas');
  sourceCanvas.width = image.width;
  sourceCanvas.height = image.height;
  const sourceCtx = sourceCanvas.getContext('2d');
  if (!sourceCtx) throw new Error('Could not create source canvas context.');

  sourceCtx.putImageData(image, 0, 0);
  ctx.drawImage(sourceCanvas, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const resized = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);

  const output = new Float32Array(1 * 3 * MODEL_SIZE * MODEL_SIZE);
  const pixels = resized.data;
  const channelOffset = MODEL_SIZE * MODEL_SIZE;

  for (let i = 0; i < MODEL_SIZE * MODEL_SIZE; i += 1) {
    const r = pixels[i * 4] / 255;
    const g = pixels[i * 4 + 1] / 255;
    const b = pixels[i * 4 + 2] / 255;

    output[i] = (r - 0.485) / 0.229;
    output[channelOffset + i] = (g - 0.456) / 0.224;
    output[channelOffset * 2 + i] = (b - 0.406) / 0.225;
  }

  return output;
}

function pointsToTensor(
  points: Array<{ x: number; y: number; label: 0 | 1 }>,
  width: number,
  height: number
): { coords: Float32Array; labels: Float32Array } {
  const n = Math.max(points.length, 1);
  const coords = new Float32Array(1 * n * 2);
  const labels = new Float32Array(1 * n);

  if (points.length === 0) {
    coords[0] = 0;
    coords[1] = 0;
    labels[0] = -1;
    return { coords, labels };
  }

  for (let i = 0; i < points.length; i += 1) {
    const point = points[i];
    coords[i * 2] = (point.x / width) * MODEL_SIZE;
    coords[i * 2 + 1] = (point.y / height) * MODEL_SIZE;
    labels[i] = point.label;
  }

  return { coords, labels };
}

function upsampleMask(mask256: Float32Array, width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const sy = Math.floor((y / height) * MASK_SIZE);
    for (let x = 0; x < width; x += 1) {
      const sx = Math.floor((x / width) * MASK_SIZE);
      const source = sy * MASK_SIZE + sx;
      out[y * width + x] = mask256[source] > 0 ? 1 : 0;
    }
  }
  return out;
}

async function createSessions(): Promise<Sessions> {
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = 1;

  const executionProviders = navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];

  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: executionProviders as ort.InferenceSession.SessionOptions['executionProviders']
  };

  const [encoder, decoder] = await Promise.all([
    ort.InferenceSession.create('/models/sam_encoder.onnx', sessionOptions),
    ort.InferenceSession.create('/models/sam_decoder.onnx', sessionOptions)
  ]);

  return { encoder, decoder };
}

async function getSessions(): Promise<Sessions> {
  if (!sessionsPromise) {
    sessionsPromise = createSessions();
  }
  return sessionsPromise;
}

export async function runSamSegmentation(input: SegmentInput): Promise<SegmentOutput> {
  const sessions = await getSessions();
  const { image, promptPoints } = input;

  const encoderInputName = guessName(sessions.encoder.inputNames, ['input_image', 'images', 'image']);
  const encoderOutputName = guessName(sessions.encoder.outputNames, ['image_embeddings', 'embeddings', 'output']);

  const imageTensor = new ort.Tensor('float32', resizeImageToModel(image), [1, 3, MODEL_SIZE, MODEL_SIZE]);
  const encoderResults = await sessions.encoder.run({ [encoderInputName]: imageTensor });

  const imageEmbedding = encoderResults[encoderOutputName] as ort.Tensor;
  if (!imageEmbedding) {
    throw new Error('SAM encoder did not produce image embeddings. Check your model files.');
  }

  const { coords, labels } = pointsToTensor(promptPoints, image.width, image.height);
  const pointCount = Math.max(promptPoints.length, 1);

  const coordTensor = new ort.Tensor('float32', coords, [1, pointCount, 2]);
  const labelTensor = new ort.Tensor('float32', labels, [1, pointCount]);
  const maskInput = new ort.Tensor('float32', new Float32Array(MASK_SIZE * MASK_SIZE), [1, 1, MASK_SIZE, MASK_SIZE]);
  const hasMaskInput = new ort.Tensor('float32', new Float32Array([0]), [1]);
  const origSize = new ort.Tensor('float32', new Float32Array([image.height, image.width]), [2]);

  const decoderInputNames = sessions.decoder.inputNames;
  const decoderOutputName = guessName(sessions.decoder.outputNames, ['masks', 'output', 'low_res_masks']);

  const feeds: Record<string, ort.Tensor> = {
    [guessName(decoderInputNames, ['image_embeddings', 'image_embedding'])]: imageEmbedding,
    [guessName(decoderInputNames, ['point_coords'])]: coordTensor,
    [guessName(decoderInputNames, ['point_labels'])]: labelTensor,
    [guessName(decoderInputNames, ['mask_input'])]: maskInput,
    [guessName(decoderInputNames, ['has_mask_input'])]: hasMaskInput,
    [guessName(decoderInputNames, ['orig_im_size', 'orig_im_shape'])]: origSize
  };

  const decoderResults = await sessions.decoder.run(feeds);
  const maskTensor = decoderResults[decoderOutputName] as ort.Tensor;
  if (!maskTensor) {
    throw new Error('SAM decoder did not return masks. Check expected input/output names for your model variant.');
  }

  const raw = maskTensor.data as Float32Array;
  const maskOffset = raw.length >= MASK_SIZE * MASK_SIZE ? raw.length - MASK_SIZE * MASK_SIZE : 0;
  const lowResMask = raw.slice(maskOffset, maskOffset + MASK_SIZE * MASK_SIZE);

  return {
    mask: upsampleMask(lowResMask, image.width, image.height),
    width: image.width,
    height: image.height,
    provider: navigator.gpu ? 'webgpu' : 'wasm'
  };
}
