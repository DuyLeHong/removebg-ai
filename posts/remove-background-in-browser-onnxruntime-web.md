# Remove image backgrounds in the browser with onnxruntime-web and U²-Net

No server, no upload: this runs a background-removal model fully inside the browser with WebAssembly. It is the approach used by the [online background remover](https://removebg-ai.app/tool/) of [BG Eraser AI](https://removebg-ai.app/) (I'm its developer).

## 1. Get a model

- **U²-Netp** (about 4.5 MB, 320x320 input): fast, good for a first pass.
- **IS-Net** quantized to uint8 (about 46 MB, 1024x1024 input): finer hair and edges.

Both are available as ONNX files from the open-source U²-Net and DIS (IS-Net) projects.

## 2. Run it in a Web Worker

```js
// worker.js  (type: module)
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs';

ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let session;
async function getSession() {
  if (session) return session;
  // Cache the model, not the photo: the second visit starts instantly.
  const cache = await caches.open('bg-models-v1');
  let res = await cache.match('u2netp.onnx');
  if (!res) { res = await fetch('u2netp.onnx'); await cache.put('u2netp.onnx', res.clone()); }
  session = await ort.InferenceSession.create(new Uint8Array(await res.arrayBuffer()), { executionProviders: ['wasm'] });
  return session;
}

onmessage = async ({ data: { rgba, size } }) => {        // rgba: size x size image
  const s = await getSession(), n = size * size, px = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) px[c * n + i] = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];

  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', px, [1, 3, size, size]) });
  const d = out[s.outputNames[0]].data;
  let lo = Infinity, hi = -Infinity;
  for (const v of d) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const mask = new Uint8ClampedArray(n);
  for (let i = 0; i < n; i++) mask[i] = (d[i] - lo) / (hi - lo || 1) * 255;
  postMessage({ mask }, [mask.buffer]);
};
```

For IS-Net, use 1024 as the size and normalize with `v / 255 - 0.5` instead of mean and std.

## 3. Apply the mask at full resolution

```js
// page.js
const S = 320;
const small = new OffscreenCanvas(S, S).getContext('2d');
small.drawImage(img, 0, 0, S, S);
worker.postMessage({ rgba: small.getImageData(0, 0, S, S).data, size: S });

worker.onmessage = ({ data: { mask } }) => {
  // mask -> grayscale canvas -> scale to the original size
  const m = new OffscreenCanvas(S, S), mc = m.getContext('2d'), md = mc.createImageData(S, S);
  for (let i = 0; i < S * S; i++) { md.data[i * 4 + 3] = mask[i]; }
  mc.putImageData(md, 0, 0);

  const out = document.createElement('canvas');
  out.width = img.naturalWidth; out.height = img.naturalHeight;
  const ctx = out.getContext('2d');
  ctx.drawImage(m, 0, 0, out.width, out.height);          // alpha mask, smoothly upscaled
  ctx.globalCompositeOperation = 'source-in';
  ctx.drawImage(img, 0, 0);                                // keep only the subject
  out.toBlob(b => download(b, 'cutout.png'), 'image/png'); // transparent PNG
};
```

## Notes

- Single-threaded WASM is fine: about 1 to 2 seconds for U²-Netp on a normal laptop. Multi-threading needs cross-origin isolation (COOP/COEP headers).
- Keep the soft grey values of the mask. Thresholding them to 0/255 makes hair look cut with scissors.
- Hard photos (thin hair on a busy background) still need a quick manual fix with erase and restore brushes.

Try the finished tool: https://removebg-ai.app/tool/ · Project page: https://github.com/DuyLeHong/removebg-ai · Apps for [iPhone and iPad](https://apps.apple.com/app/id1415773887) and [Android](https://play.google.com/store/apps/details?id=com.hdpsolution.changebackground2025).
