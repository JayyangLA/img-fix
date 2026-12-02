# Img Fix

基于 MAT 的图像修复项目。Gradio 网页接收原图和黑白掩码，支持用 FFHQ、CelebA-HQ 或 Places 权重补全 512 × 512 图像，并显示 PSNR、SSIM 和 MAE。仓库也包含模型、训练和评估源码。

## 修复前后对比

每行从左到右展示完整原图、加掩码的原图和 MAT 修复结果。中间图的黑色部分是模型需要补全的区域。

### 项目原有示例与生成场景

| 图片与模型 | 原图 | 加掩码的原图 | 修复结果 |
| --- | --- | --- | --- |
| 原有示例 1 · FFHQ | ![FFHQ 原图](docs/examples/ffhq/before.png) | ![FFHQ 加掩码](docs/examples/ffhq/masked.png) | ![FFHQ 修复结果](docs/examples/ffhq/after.png) |
| 原有示例 2 · FFHQ | ![n1 原图](docs/examples/legacy/ffhq-n1/original.png) | ![n1 加掩码](docs/examples/legacy/ffhq-n1/masked.png) | ![n1 修复结果](docs/examples/legacy/ffhq-n1/repaired.png) |
| 原有示例 3 · CelebA-HQ | ![CelebA-HQ 原图](docs/examples/celeba-hq/before.png) | ![CelebA-HQ 加掩码](docs/examples/celeba-hq/masked.png) | ![CelebA-HQ 修复结果](docs/examples/celeba-hq/after.png) |
| 原有示例 4 · CelebA-HQ | ![nn3 原图](docs/examples/legacy/celeba-hq-nn3/original.png) | ![nn3 加掩码](docs/examples/legacy/celeba-hq-nn3/masked.png) | ![nn3 修复结果](docs/examples/legacy/celeba-hq-nn3/repaired.png) |
| 原有示例 5 · Places | ![Places 原图](docs/examples/places/before.png) | ![Places 加掩码](docs/examples/places/masked.png) | ![Places 修复结果](docs/examples/places/after.png) |
| 原有示例 6 · Places | ![f4 原图](docs/examples/legacy/places-f4/original.png) | ![f4 加掩码](docs/examples/legacy/places-f4/masked.png) | ![f4 修复结果](docs/examples/legacy/places-f4/repaired.png) |
| 生成场景 · 山湖 · Places | ![山湖原图](docs/examples/generated/scene-01/original.png) | ![山湖加掩码](docs/examples/generated/scene-01/masked.png) | ![山湖修复结果](docs/examples/generated/scene-01/repaired.png) |
| 生成场景 · 石板街巷 · Places | ![石板街巷原图](docs/examples/generated/scene-02/original.png) | ![石板街巷加掩码](docs/examples/generated/scene-02/masked.png) | ![石板街巷修复结果](docs/examples/generated/scene-02/repaired.png) |

### 新生成的人像

两张人像和上表的两张生成场景均由 ImageGen 生成。人像掩码将一侧脸颊和部分鼻子连起来遮挡，两只眼睛仍可见。[查看生成提示词和掩码来源](docs/examples/generated/README.md)。

| 图片与模型 | 原图 | 加掩码的原图 | 修复结果 |
| --- | --- | --- | --- |
| 人像 1 · FFHQ | ![人像 1 原图](docs/examples/generated/portrait-01/original.png) | ![人像 1 加掩码](docs/examples/generated/portrait-01/masked.png) | ![人像 1 修复结果](docs/examples/generated/portrait-01/repaired.png) |
| 人像 2 · CelebA-HQ | ![人像 2 原图](docs/examples/generated/portrait-02/original.png) | ![人像 2 加掩码](docs/examples/generated/portrait-02/masked.png) | ![人像 2 修复结果](docs/examples/generated/portrait-02/repaired.png) |

## 本地运行

推理需要支持 CUDA 的 NVIDIA GPU。已验证的本机环境为 `imgfixfinal`，使用 Python 3.8、PyTorch 1.12.0 + CUDA 11.3 和 Gradio 4.44.1。`requirements.txt` 记录了项目原先配置的另一组 PyTorch 与 CUDA 版本。

从 [MAT 官方下载说明](https://github.com/fenglinglwb/MAT#quick-test) 获取 512 × 512 权重，按模型放在 `pretrained/` 下：

| 网页模型选项 | 本地文件 |
| --- | --- |
| FFHQ | `pretrained/FFHQ_512.pkl` |
| CelebA-HQ | `pretrained/CelebA-HQ_512.pkl` |
| Places | `pretrained/Places_512_FullData.pkl` |

从仓库根目录启动网页：

```sh
conda activate imgfixfinal
python main.py
```

打开 `http://127.0.0.1:9500`，上传图片和掩码。掩码的黑色区域需要补全，白色区域保留。结果保存在 `gradio_img/result/`。如有本地示例，将图片和掩码放回 `gradio_examples/` 下的对应位置即可在界面显示。

`train_256.sh` 和 `train_512.sh` 记录了原项目的训练配置。使用时请按实际数据位置设置 `--data` 和 `--data_val`。

## 上游代码与许可

- 核心模型及部分训练、评估代码来自 Wenbo Li 等人的 [MAT: Mask-Aware Transformer for Large Hole Image Inpainting](https://github.com/fenglinglwb/MAT)（CVPR 2022）。本项目在其基础上加入 Gradio/FastAPI 界面和本地修复流程。上游代码适用 [CC BY-NC 4.0](licenses/MAT-LICENSE.md)。
- MAT 基于 NVIDIA 的 [StyleGAN2-ADA PyTorch](https://github.com/NVlabs/stylegan2-ada-pytorch)。仓库中的 NVIDIA 代码保留原版权标记，并附 [NVIDIA 源码许可证](licenses/NVIDIA-StyleGAN2-ADA-LICENSE.txt)。
