'use client';

import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { runSamSegmentation } from '@/lib/sam';

type Point = { x: number; y: number };

function centroid(points: Point[]): Point {
  if (points.length === 0) return { x: 0, y: 0 };
  let x = 0;
  let y = 0;
  for (const p of points) {
    x += p.x;
    y += p.y;
  }
  return { x: x / points.length, y: y / points.length };
}

function samplePoints(points: Point[], count: number): Point[] {
  if (points.length <= count) return points;
  const step = points.length / count;
  const sampled: Point[] = [];
  for (let i = 0; i < count; i += 1) {
    sampled.push(points[Math.floor(i * step)]);
  }
  return sampled;
}

function clamp(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, n));
}

export default function Page() {
  const imageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const tempCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [imageData, setImageData] = useState<ImageData | null>(null);
  const [imageName, setImageName] = useState<string>('');
  const [mask, setMask] = useState<Uint8Array | null>(null);
  const [lassoPath, setLassoPath] = useState<Point[]>([]);
  const [isDrawing, setIsDrawing] = useState(false);
  const [status, setStatus] = useState<string>('Upload an image to start.');
  const [isRunningSam, setIsRunningSam] = useState(false);

  const dimensions = useMemo(() => {
    if (!imageData) return { width: 900, height: 560 };
    return { width: imageData.width, height: imageData.height };
  }, [imageData]);

  const renderImage = useCallback(() => {
    const canvas = imageCanvasRef.current;
    const overlay = overlayCanvasRef.current;
    if (!canvas || !overlay) return;

    canvas.width = dimensions.width;
    canvas.height = dimensions.height;
    overlay.width = dimensions.width;
    overlay.height = dimensions.height;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (imageData) {
      ctx.putImageData(imageData, 0, 0);
    }
  }, [dimensions.height, dimensions.width, imageData]);

  const renderOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !imageData) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (mask) {
      const pixels = new Uint8ClampedArray(mask.length * 4);
      for (let i = 0; i < mask.length; i += 1) {
        if (!mask[i]) continue;
        pixels[i * 4] = 16;
        pixels[i * 4 + 1] = 185;
        pixels[i * 4 + 2] = 129;
        pixels[i * 4 + 3] = 100;
      }
      ctx.putImageData(new ImageData(pixels, imageData.width, imageData.height), 0, 0);
    }

    if (lassoPath.length > 1) {
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(lassoPath[0].x, lassoPath[0].y);
      for (let i = 1; i < lassoPath.length; i += 1) {
        ctx.lineTo(lassoPath[i].x, lassoPath[i].y);
      }
      if (!isDrawing) ctx.closePath();
      ctx.stroke();
    }
  }, [imageData, isDrawing, lassoPath, mask]);

  useEffect(() => {
    renderImage();
    renderOverlay();
  }, [renderImage, renderOverlay]);

  const loadImage = async (file: File): Promise<void> => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.src = url;

    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Could not load image.'));
    });

    const maxDim = 1200;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.floor(img.naturalWidth * scale);
    const height = Math.floor(img.naturalHeight * scale);

    const temp = tempCanvasRef.current ?? document.createElement('canvas');
    tempCanvasRef.current = temp;
    temp.width = width;
    temp.height = height;

    const ctx = temp.getContext('2d');
    if (!ctx) throw new Error('Could not get 2D context.');

    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);

    setImageData(ctx.getImageData(0, 0, width, height));
    setMask(null);
    setLassoPath([]);
    setImageName(file.name.replace(/\.[^.]+$/, ''));
    setStatus('Use the lasso to draw a rough foreground area, then run Segment Anything.');

    URL.revokeObjectURL(url);
  };

  const pointerToCanvas = (event: PointerEvent<HTMLCanvasElement>): Point | null => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (!imageData || rect.width === 0 || rect.height === 0) return null;

    const x = clamp(((event.clientX - rect.left) / rect.width) * imageData.width, 0, imageData.width - 1);
    const y = clamp(((event.clientY - rect.top) / rect.height) * imageData.height, 0, imageData.height - 1);
    return { x, y };
  };

  const applyLassoAsMask = (path: Point[]): void => {
    if (!imageData || path.length < 3) return;

    const canvas = document.createElement('canvas');
    canvas.width = imageData.width;
    canvas.height = imageData.height;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.beginPath();
    ctx.moveTo(path[0].x, path[0].y);
    for (let i = 1; i < path.length; i += 1) ctx.lineTo(path[i].x, path[i].y);
    ctx.closePath();
    ctx.fillStyle = '#fff';
    ctx.fill();

    const filled = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    const next = new Uint8Array(imageData.width * imageData.height);

    for (let i = 0; i < next.length; i += 1) {
      next[i] = filled[i * 4 + 3] > 0 ? 1 : 0;
    }

    setMask(next);
  };

  const onPointerDown = (event: PointerEvent<HTMLCanvasElement>): void => {
    if (!imageData) return;
    const point = pointerToCanvas(event);
    if (!point) return;

    event.currentTarget.setPointerCapture(event.pointerId);
    setIsDrawing(true);
    setLassoPath([point]);
  };

  const onPointerMove = (event: PointerEvent<HTMLCanvasElement>): void => {
    if (!isDrawing) return;
    const point = pointerToCanvas(event);
    if (!point) return;

    setLassoPath((prev) => [...prev, point]);
  };

  const onPointerUp = (event: PointerEvent<HTMLCanvasElement>): void => {
    if (!isDrawing) return;
    event.currentTarget.releasePointerCapture(event.pointerId);
    setIsDrawing(false);

    setLassoPath((prev) => {
      applyLassoAsMask(prev);
      return prev;
    });

    setStatus('Lasso mask created. Run SAM to refine or export directly.');
  };

  const runSam = async (): Promise<void> => {
    if (!imageData) return;

    const center = centroid(lassoPath);
    const supportPoints = samplePoints(lassoPath, 8).map((p) => ({ ...p, label: 1 as const }));
    const promptPoints = lassoPath.length > 2
      ? [{ x: center.x, y: center.y, label: 1 as const }, ...supportPoints]
      : [{ x: imageData.width / 2, y: imageData.height / 2, label: 1 as const }];

    try {
      setIsRunningSam(true);
      setStatus('Running Segment Anything...');

      const result = await runSamSegmentation({
        image: imageData,
        promptPoints
      });

      setMask(result.mask);
      setStatus(`SAM mask generated via ${result.provider.toUpperCase()}.`);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unknown SAM error.';
      setStatus(`SAM failed: ${message}`);
    } finally {
      setIsRunningSam(false);
    }
  };

  const exportPng = async (): Promise<void> => {
    if (!imageData || !mask) {
      setStatus('Create a mask before exporting.');
      return;
    }

    const out = document.createElement('canvas');
    out.width = imageData.width;
    out.height = imageData.height;

    const ctx = out.getContext('2d');
    if (!ctx) return;

    const rgba = new Uint8ClampedArray(imageData.data);
    for (let i = 0; i < mask.length; i += 1) {
      rgba[i * 4 + 3] = mask[i] ? 255 : 0;
    }

    ctx.putImageData(new ImageData(rgba, imageData.width, imageData.height), 0, 0);

    const blob = await new Promise<Blob | null>((resolve) => out.toBlob(resolve, 'image/png'));
    if (!blob) {
      setStatus('Failed to create PNG blob.');
      return;
    }

    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `${imageName || 'cutout'}.png`;
    link.click();
    URL.revokeObjectURL(link.href);

    setStatus('PNG exported.');
  };

  return (
    <main className="min-h-screen p-6 md:p-10">
      <div className="mx-auto grid w-full max-w-7xl gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <section className="rounded-2xl border border-white/10 bg-black/40 p-5 backdrop-blur-xl">
          <h1 className="text-2xl font-bold tracking-tight">AI Background Remover</h1>
          <p className="mt-2 text-sm text-slate-300">
            Next.js 14 + Segment Anything + ONNX Runtime WebGPU
          </p>

          <label className="mt-6 block text-sm font-medium text-slate-100">Image upload</label>
          <input
            className="mt-2 w-full rounded-lg border border-white/20 bg-slateblue px-3 py-2 text-sm"
            type="file"
            accept="image/*"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) {
                void loadImage(file);
              }
            }}
          />

          <div className="mt-6 space-y-2">
            <button
              className="w-full rounded-lg bg-mint px-3 py-2 text-sm font-semibold text-slate-950 disabled:cursor-not-allowed disabled:opacity-50"
              onClick={() => void runSam()}
              disabled={!imageData || isRunningSam}
            >
              {isRunningSam ? 'Running SAM...' : 'Run Segment Anything'}
            </button>
            <button
              className="w-full rounded-lg border border-white/20 bg-white/5 px-3 py-2 text-sm font-semibold"
              onClick={() => {
                setMask(null);
                setLassoPath([]);
                setStatus('Mask cleared. Draw a new lasso.');
              }}
              disabled={!imageData}
            >
              Clear Mask
            </button>
            <button
              className="w-full rounded-lg border border-emerald-300/30 bg-emerald-500/20 px-3 py-2 text-sm font-semibold"
              onClick={() => void exportPng()}
              disabled={!mask}
            >
              Export PNG
            </button>
          </div>

          <div className="mt-6 rounded-lg border border-white/10 bg-black/30 p-3 text-xs text-slate-300">
            <p className="font-semibold text-slate-100">Mask overlay + lasso tool</p>
            <p className="mt-1">Drag on the preview to draw a closed lasso. The fill becomes your initial mask.</p>
          </div>

          <p className="mt-6 rounded-lg border border-cyan-300/20 bg-cyan-500/10 p-3 text-xs text-cyan-100">
            {status}
          </p>
        </section>

        <section className="rounded-2xl border border-white/10 bg-black/30 p-4 backdrop-blur-xl">
          <div className="relative overflow-auto rounded-xl border border-white/10 bg-slate-950/80">
            <canvas
              ref={imageCanvasRef}
              className="block h-auto max-h-[78vh] w-full object-contain"
              width={dimensions.width}
              height={dimensions.height}
            />
            <canvas
              ref={overlayCanvasRef}
              className="absolute inset-0 h-full w-full cursor-crosshair"
              width={dimensions.width}
              height={dimensions.height}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
            />
          </div>
        </section>
      </div>
    </main>
  );
}
