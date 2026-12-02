# 新样例的生成与修复

原图由内置 ImageGen 生成，处理为 512 × 512。每组的 `mask.png` 直接复制自项目的 `gradio_examples/masks/`，黑色代表待补全的区域。修复使用项目的 MAT 生成器、原有预训练权重和默认推理种子 240。

| 样例 | MAT 权重 | 原掩码文件名 | 遮挡面积 |
| --- | --- | --- | --- |
| 人像 1 | FFHQ | [000003.png](portrait-01/mask.png) | 52.3% |
| 人像 2 | CelebA-HQ | [000014.png](portrait-02/mask.png) | 63.7% |
| 山湖 | Places | [000006.png](scene-01/mask.png) | 55.7% |
| 石板街巷 | Places | [000008.png](scene-02/mask.png) | 70.4% |

## ImageGen 提示词

**人像 1**

> Photorealistic square head-and-shoulders portrait of a fictional adult East Asian woman with straight dark hair, centered face looking directly at the camera, both eyes and all facial features clearly visible, subtle relaxed expression, natural daylight, simple slate blue background, realistic skin texture, no text or watermarks. One single image for an image inpainting project.

**人像 2**

> Photorealistic square head-and-shoulders portrait of a fictional adult Black man with short curly hair and a close-cropped beard, centered face looking at the camera with both eyes visible, muted warm backdrop, soft natural daylight and realistic skin texture, no text or watermarks. One single image for an image inpainting project.

**山湖**

> Photorealistic square landscape photograph for an image inpainting project, clear alpine lake with evergreen shores on both sides, a dramatic centered mountain ridge in the distance, pale clouds and visible reflections in foreground, natural afternoon light, no people, text or watermark. One single image.

**石板街巷**

> Photorealistic square scene photograph for an image inpainting project, empty old-town cobblestone lane with warm stone façades, storefront arches and the lane receding down the center, soft overcast daylight, realistic textures, no legible signs, text, people or watermarks. One single image.
