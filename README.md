<p align="center"><img src="images/logo.webp" width="96" alt="BG Eraser AI logo"></p>

<h1 align="center">BG Eraser AI</h1>

<p align="center"><b>BG Eraser AI removes the background from any photo in one tap, right on your device. Transparent PNG, no watermark. Web, iPhone, iPad and Android.</b></p>

<p align="center">
  <a href="https://removebg-ai.app/">Website</a> ·
  <a href="https://removebg-ai.app/tool/">Remove background online</a> ·
  <a href="https://apps.apple.com/app/id1415773887">App Store</a> ·
  <a href="https://play.google.com/store/apps/details?id=com.hdpsolution.changebackground2025">Google Play</a> ·
  <a href="https://removebg-ai.app/blog/">Guides</a> ·
  <a href="https://duylehong.github.io/removebg-ai/">Project page</a>
</p>

![Before and after: hair and fur cut out cleanly](images/cut-out-hair-and-fur-before-after.jpg)

## What it is

[BG Eraser AI](https://removebg-ai.app/) is a background remover for the web, iPhone, iPad and Android, made by me, Duy Le. The AI runs on your own device, so your photos are never uploaded and the apps even work offline.

- **One-tap AI background removal** for people, pets, products, logos and objects.
- **Precise manual tools**: erase and restore brushes, a smart edge brush, magic wand and lasso.
- **Transparent PNG or JPG** at full resolution, up to 20 photos at once.
- **New backgrounds**: colors, gradients, blur or your own photo.
- **No watermark, no in-app purchases** (the apps show ads). 45 languages, 840,000+ downloads.

On the stores the apps have their own names:

| Platform | Name on the store | Link |
|---|---|---|
| iPhone and iPad (iOS 17+) | Background Eraser & Remover AI | [App Store](https://apps.apple.com/app/id1415773887) |
| Android (7.0+) | Remove BG: Background Eraser | [Google Play](https://play.google.com/store/apps/details?id=com.hdpsolution.changebackground2025) |
| Any browser | Remove background online | [removebg-ai.app/tool](https://removebg-ai.app/tool/) |

<p align="center">
  <img src="images/screen-1.webp" width="200" alt="One-tap background removal">
  <img src="images/screen-2.webp" width="200" alt="Smart brush for precise edges">
  <img src="images/screen-3.webp" width="200" alt="Swap in any background">
  <img src="images/screen-4.webp" width="200" alt="Clean product photos">
</p>

## How the web tool works

The [online background remover](https://removebg-ai.app/tool/) runs a segmentation model fully inside your browser with [onnxruntime-web](https://onnxruntime.ai/) (WebAssembly). Nothing is sent to a server.

1. The page resizes your photo to the model's input size (320 px for the fast mode, 1024 px for "Better edges").
2. A Web Worker runs the model: **U²-Netp** (4.5 MB) for fast mode, or an **IS-Net** model quantized to uint8 (46 MB) for finer hair and edges. The model file is cached with the Cache API, so it downloads only once.
3. The output is normalized into an alpha mask, scaled back to the original size and applied to your photo, which you save as a transparent PNG.

A minimal version of the worker:

```js
import * as ort from 'onnxruntime-web';

const session = await ort.InferenceSession.create('u2netp.onnx', { executionProviders: ['wasm'] });

// rgba: Uint8ClampedArray of a 320 x 320 image
function toTensor(rgba, S = 320) {
  const n = S * S, px = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) px[c * n + i] = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];
  return new ort.Tensor('float32', px, [1, 3, S, S]);
}

const out = await session.run({ [session.inputNames[0]]: toTensor(rgba) });
const d = out[session.outputNames[0]].data;           // saliency map, S x S
let lo = Math.min(...d), hi = Math.max(...d);
const alpha = Uint8ClampedArray.from(d, v => (v - lo) / (hi - lo || 1) * 255);
```

On iPhone and iPad the app uses Apple's Vision framework on iOS 17+ with U²-Net as a fallback. On Android it uses an on-device model with LiteRT.

## Examples

| Change a photo background | Transparent logo or signature | Profile picture |
|---|---|---|
| ![Change photo background](images/change-photo-background-before-after.jpg) | ![Transparent logo](images/transparent-logo-signature-before-after.jpg) | ![Profile picture](images/professional-profile-picture-before-after.jpg) |

## Guides

- [How to Remove the Background from a Photo: The Complete Guide (2026)](https://removebg-ai.app/blog/remove-background-from-photo-guide/)
- [How to Make a Transparent PNG on iPhone or Android](https://removebg-ai.app/blog/transparent-png-on-phone/)
- [How to Make a Passport or ID Photo with a White Background at Home](https://removebg-ai.app/blog/passport-photo-white-background/)
- [Product Photos with a White Background: A Guide for Online Sellers](https://removebg-ai.app/blog/product-photos-white-background/)
- [How to Turn a Photo into a Sticker on Your Phone](https://removebg-ai.app/blog/photo-to-sticker/)
- [How to Cut Out Hair and Fur Cleanly When Removing a Background](https://removebg-ai.app/blog/cut-out-hair-and-fur/)
- [How to Change the Background of a Photo on Your Phone](https://removebg-ai.app/blog/change-photo-background/)
- [How to Make a Professional Profile Picture with Your Phone](https://removebg-ai.app/blog/professional-profile-picture/)
- [How to Make a Logo or Signature Transparent](https://removebg-ai.app/blog/transparent-logo-signature/)
- [How to Make a YouTube Thumbnail with a Cutout Photo of Yourself](https://removebg-ai.app/blog/youtube-thumbnail-cutout/)
- [On-Device vs Cloud Background Removal: Privacy, Speed and Quality](https://removebg-ai.app/blog/on-device-vs-cloud-background-removal/)

The website is available in 47 languages, for example [Español](https://removebg-ai.app/es/), [Português](https://removebg-ai.app/pt-br/), [Tiếng Việt](https://removebg-ai.app/vi/) and [简体中文](https://removebg-ai.app/zh-cn/).

## Videos

- [BG Eraser AI on iPhone and iPad](https://youtu.be/pVNEcx7BJ5E)
- [BG Eraser AI on Android](https://youtu.be/Htod21xU4bc)

## Contact

Questions or feedback: support@hdpsolutions.com · [Privacy policy](https://duylehong.github.io/onet-game/bg-privacy-policy.html)
