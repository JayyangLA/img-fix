import gradio as gr
import cv2
import os
import datetime
from PIL import Image
import numpy as np

import uvicorn
from fastapi import FastAPI

import legacy
import re
from typing import List, Optional
import random
import torch
import pyspng
import dnnlib
from datasets.mask_generator_512 import RandomMask
from networks.mat import Generator

logs = []

#将输入的字符串解析为整数列表，方便处理一些参数输入
def num_range(s: str) -> List[int]:
    range_re = re.compile(r'^(\d+)-(\d+)$')
    m = range_re.match(s)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    vals = s.split(',')
    return [int(x) for x in vals]

#将源模块的参数和缓冲区复制到目标模块
def copy_params_and_buffers(src_module, dst_module, require_all=False):
    assert isinstance(src_module, torch.nn.Module)
    assert isinstance(dst_module, torch.nn.Module)
    src_tensors = {name: tensor for name, tensor in named_params_and_buffers(src_module)}
    for name, tensor in named_params_and_buffers(dst_module):
        assert (name in src_tensors) or (not require_all)
        if name in src_tensors:
            tensor.copy_(src_tensors[name].detach()).requires_grad_(tensor.requires_grad)

#获取模块的参数和缓冲区列表，便于对模型的参数进行操作和管理
def params_and_buffers(module):
    assert isinstance(module, torch.nn.Module)
    return list(module.parameters()) + list(module.buffers())

#使参数和缓冲区具有可读的名称，方便调试和管理
def named_params_and_buffers(module):
    assert isinstance(module, torch.nn.Module)
    return list(module.named_parameters()) + list(module.named_buffers())

#核心，负责加载预训练模型并进行图像修复
def generate_images(
        ori_img: str,
        mask_img: str,
        network_pkl: str,
        resolution: int = 512,
        truncation_psi: float = 1,
        noise_mode: str = "const",
        outdir: str = "./gradio_img/result"
):
    seed = 240  # 固定一个随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    print(f'阶段3:加载模型: {os.path.basename(network_pkl)}')
    logs.append(f'阶段3:加载模型: {os.path.basename(network_pkl)}……完成\n================================')

    device = torch.device('cuda')
    with dnnlib.util.open_url(network_pkl) as f:
        G_saved = legacy.load_network_pkl(f)['G_ema'].to(device).eval().requires_grad_(False)  # type: ignore
    net_res = 512 if resolution > 512 else resolution
    G = Generator(z_dim=512, c_dim=0, w_dim=512, img_resolution=net_res, img_channels=3).to(
        device).eval().requires_grad_(False)
    copy_params_and_buffers(G_saved, G, require_all=True)

    os.makedirs("./gradio_img", exist_ok=True)
    os.makedirs(outdir, exist_ok=True)

    # no Labels.
    label = torch.zeros([1, G.c_dim], device=device)

    def read_image(image_path):
        with open(image_path, 'rb') as f:
            if pyspng is not None and image_path.endswith('.png'):
                image = pyspng.load(f.read())
            else:
                image = np.array(Image.open(f))
        if image.ndim == 2:
            image = image[:, :, np.newaxis]  # HW => HWC
            image = np.repeat(image, 3, axis=2)
        image = image.transpose(2, 0, 1)  # HWC => CHW
        image = image[:3]
        return image

    def to_image(image, lo, hi):
        image = np.asarray(image, dtype=np.float32)
        image = (image - lo) * (255 / (hi - lo))
        image = np.rint(image).clip(0, 255).astype(np.uint8)
        image = np.transpose(image, (1, 2, 0))
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        return image

    if resolution != 512:
        noise_mode = 'random'
    with torch.no_grad():
        iname = os.path.basename(ori_img).replace('.jpg', '.png')
        print(f'阶段4:修复用户上传图像:{iname}')
        logs.append(f'阶段4:修复用户上传图像:{iname}……完成\n================================')

        image = read_image(ori_img)
        image = (torch.from_numpy(image).float().to(device) / 127.5 - 1).unsqueeze(0)

        mask = cv2.imread(mask_img, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        mask = torch.from_numpy(mask).float().to(device).unsqueeze(0).unsqueeze(0)

        z = torch.from_numpy(np.random.randn(1, G.z_dim)).to(device)
        output = G(image, mask, z, label, truncation_psi=truncation_psi, noise_mode=noise_mode)
        output = (output.permute(0, 2, 3, 1) * 127.5 + 127.5).round().clamp(0, 255).to(torch.uint8)
        output = output[0].cpu().numpy()
        Image.fromarray(output, 'RGB').save(f'{outdir}/{iname}')
        return f'{outdir}/{iname}'


# 将mask覆盖在原图上
def img_replace(origin_img_path, mask_img_path, timestamp):
    origin_img = Image.open(origin_img_path)
    mask_img = Image.open(mask_img_path)

    # 将图像转换为numpy数组
    origin_arr = np.array(origin_img)
    mask_arr = np.array(mask_img)

    # 获取图像尺寸
    height, width = origin_img.size

    # 逐像素点对比和替换
    for y in range(height):
        for x in range(width):
            # 如果掩码图像当前像素值为黑色
            if np.all(mask_arr[y, x] == [0, 0, 0]):
                # 使用当前像素值替换原始图像的像素值
                origin_arr[y, x] = mask_arr[y, x]

    # 创建替换后的图像对象
    result_img = Image.fromarray(origin_arr)

    # 保存替换后的图像
    result_img.save(f'./gradio_img/ori+mask_{timestamp}.png')


# 缩放图片大小为512*512   tag = 1 代表是mask     tag = 0代表是原图
def resize_image_to512(input_image_path, tag):
    original_image = Image.open(input_image_path)
    width, height = original_image.size
    if width == height == 512:
        return
    if tag == 1:
        gr.Warning("您上传的待修复图大小为{width}x{height}, 准备缩放至512x512pix")
    elif tag == 2:
        gr.Warning("您上传的Mask大小为{width}x{height}, 准备缩放至512x512pix")

    print(f"用户输入的图像为 {width} x {height} 大小")
    logs.append(f"用户输入的图像为 {width} x {height} 大小\n================================")

    resized_image = original_image.resize((512, 512))
    width, height = resized_image.size

    print(f"由于输入图像与模型学习的尺寸不一致,故需缩放到 {width} x {height} 大小")
    logs.append(
        f"由于输入图像与模型学习的尺寸不一致,故需缩放到 {width} x {height} 大小\n================================")

    resized_image.save(input_image_path)




# ==============================计算本次修复评估指标==============================
import math


def calculate_psnr(img1, img2):
    # img1 and img2 have range [0, 255]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def calculate_ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    #sigma13_sq = cv2.filter2D(img1)

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean()

#计算两张图像的平均绝对误差（L1 损失）
def calculate_l1(img1, img2):
    img1 = img1.astype(np.float64) / 255.0
    img2 = img2.astype(np.float64) / 255.0
    l1 = np.mean(np.abs(img1 - img2))

    return l1

#读取图像文件，并将其转换为 numpy 数组形式，方便后续的图像处理和计算
def read_image(image_path):
    with open(image_path, 'rb') as f:
        if pyspng is not None and image_path.endswith('.png'):
            image = pyspng.load(f.read())
        else:
            image = np.array(Image.open(f))
    if image.ndim == 2:
        image = image[:, :, np.newaxis]  # HW => HWC
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    # image = image.transpose(2, 0, 1)  # HWC => CHW

    return image

# 调用上述的 PSNR、SSIM 和 L1 计算函数
# 对修复图像和原始图像进行质量评估，并返回评估结果
def calculate_metrics(image_path1, image_path2):
    img1 = read_image(image_path1).astype(np.float64)
    img2 = read_image(image_path2).astype(np.float64)
    assert img1.shape == img2.shape, '两张图片的形状不一致'
    psnr = calculate_psnr(img1, img2)
    ssim = calculate_ssim(img1, img2)
    dl1 = calculate_l1(img1, img2)
    return psnr, ssim, dl1

# ==============================评估指标计算完毕==============================

import json

#主流程函数，协调各个步骤的执行。
# 它首先根据用户选择的模型进行加载，然后对输入图像和掩码进行处理和缩放
# 接着调用 generate_images 函数进行图像修复，并计算修复结果的评估指标
# 最后输出修复结果和相关日志。
def process_image(input_image, input_mask, radio):
    logs.clear()

    if radio == 0:
        gr.Info("阶段1:模型FFHQ_512加载至GPU")
    elif radio == 1:
        gr.Info("阶段1:模型CelebA-HQ_512加载至GPU")
    elif radio == 2:
        gr.Info("阶段1:模型Places_512_FullData加载至GPU")

    logs.append(f"================================\n阶段1:模型装载……完成\n================================")

    output_directory = "./gradio_img"
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        logs.append(f"创建目录: {output_directory}……完成\n================================")
        yield None, None, '\n'.join(logs), "test0"

    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    img_output_path = os.path.join(output_directory, f"origin_img_{timestamp}.png")
    mask_output_path = os.path.join(output_directory, f"mask_img_{timestamp}.png")

    rgb_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
    cv2.imwrite(img_output_path, rgb_image)
    resize_image_to512(img_output_path, 0)

    cv2.imwrite(mask_output_path, input_mask)
    resize_image_to512(mask_output_path, 1)

    img_replace(img_output_path, mask_output_path, timestamp)
    gr.Info("阶段2:基于Msask标记破损位置完成")
    logs.append("阶段2:基于Msask标记破损位置……完成\n================================")
    yield None, None, '\n'.join(logs), ""

    try:
        if radio == 0:
            res_img = generate_images(img_output_path, mask_output_path, "./pretrained/FFHQ_512.pkl")
        elif radio == 1:
            res_img = generate_images(img_output_path, mask_output_path, "./pretrained/CelebA-HQ_512.pkl")
        elif radio == 2:
            res_img = generate_images(img_output_path, mask_output_path, "./pretrained/Places_512_FullData.pkl")
        else:
            logs.append("用户未选择修复类型,进程退出!\n================================")
            yield f'./gradio_img/ori+mask_{timestamp}.png', None, "\n".join(logs), ""
            raise gr.Warning("您还未选择所使用的模型!")

        # 缩放图片到512大小
        resize_image_to512(res_img, 1)

        # ===计算指标===
        psnr, ssim, dl1 = calculate_metrics(img_output_path, res_img)
        evaluatet_result = (
            f'峰值信噪比(PSNR): {psnr:.4f}\n'
            f'结构相似性指数(SSIM): {ssim:.4f}\n'
            f'平均绝对误差(MAE): {dl1:.4f}'
        )
        # ===计算指标完成===

        gr.Info("修复完成!")
        logs.append("修复完成!\n================================")
        yield f'./gradio_img/ori+mask_{timestamp}.png', res_img, "\n".join(logs), evaluatet_result

    finally:
        # 释放显存
        torch.cuda.empty_cache()

# 用于清空用户界面中的输入图像、掩码、选择的模型等信息
def clear_inputs():
    return None, None, "基于FFHQ的人脸修复", None, None, "", ""


custom_css = """
.start-button {
    color: blue;
    margin: 4px 2px;
}

.clear-button {
    color: red;
    margin: 4px 2px;
}
"""

title_text = """
<center><h1>图像修复</h1></center>
"""

with gr.Blocks(css=custom_css,
               title='基于卷积神经网络的图像修复算法') as demo:
    gr.Markdown(title_text)


    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="待修复的破损图像")
            input_mask = gr.Image(label="表示破损位置的Mask黑白图")
            radio = gr.Radio(
                ["基于FFHQ的人脸修复", "基于CelebA-HQ的人脸修复", "基于Places数据集的其他图像修复"],
                type="index",
                label="选择本次修复使用的模型",
                value="基于FFHQ的人脸修复",
            )
            with gr.Row():
                clear_button = gr.Button("清空所有图片", elem_classes="clear-button")
                submit_button = gr.Button("开始修复", elem_classes="start-button")
        with gr.Column():
            real_input = gr.Image(label="模型真实输入")
            result = gr.Image(label="图像修复结果")
            elavuation_logs = gr.Textbox(label="本次修复图片与原图的PSNR、SSIM与MAE指标计算", lines=3)
            output_logs = gr.Textbox(label="后端服务器日志", lines=5)

    # 添加样例输入
    examples = [
        ["./gradio_examples/images/n5.jpg", "./gradio_examples/masks/000000.png", "基于FFHQ的人脸修复"],
        ["./gradio_examples/images/nn5.jpg", "./gradio_examples/masks/000001.png", "基于CelebA-HQ的人脸修复"],
        ["./gradio_examples/images/f1.jpg", "./gradio_examples/masks/000002.png","基于Places数据集的其他图像修复"],
        ["./gradio_examples/images/n4.jpg", "./gradio_examples/masks/000003.png", "基于FFHQ的人脸修复"],
        ["./gradio_examples/images/nn2.jpg", "./gradio_examples/masks/000004.png", "基于CelebA-HQ的人脸修复"],
        ["./gradio_examples/images/f2.jpg", "./gradio_examples/masks/000005.png","基于Places数据集的其他图像修复"],
        ["./gradio_examples/images/n3.jpg", "./gradio_examples/masks/000006.png", "基于FFHQ的人脸修复"],
        ["./gradio_examples/images/nn3.jpg", "./gradio_examples/masks/000007.png", "基于CelebA-HQ的人脸修复"],
        ["./gradio_examples/images/f3.jpg", "./gradio_examples/masks/000008.png","基于Places数据集的其他图像修复"],
        ["./gradio_examples/images/n1.jpg", "./gradio_examples/masks/000009.png", "基于FFHQ的人脸修复"],
        ["./gradio_examples/images/nn4.jpg", "./gradio_examples/masks/000010.png", "基于CelebA-HQ的人脸修复"],
        ["./gradio_examples/images/f4.jpg", "./gradio_examples/masks/000011.png","基于Places数据集的其他图像修复"]
    ]

    examples = [example for example in examples if all(os.path.isfile(path) for path in example[:2])]
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[input_image, input_mask, radio],
            label="以下是一些示例输入, 点击即可使用"
        )

    submit_button.click(
        process_image,
        inputs=[input_image, input_mask, radio],
        outputs=[real_input, result, output_logs, elavuation_logs]
    )

    clear_button.click(
        clear_inputs,
        inputs=[],
        outputs=[input_image, input_mask, radio, real_input, result, output_logs, elavuation_logs]
    )


app = FastAPI()
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == '__main__':
    uvicorn.run(host='127.0.0.1', app='main:app', port=9500, reload=False)
