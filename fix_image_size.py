"""
缩放图像大小
"""
from PIL import Image
import os

input_dir = 'write your image path' # 填写图片路径
target_size = (512, 512) # 选择缩放图片的大小，例(512, 512) \ (256, 256)

# 遍历输入文件夹中的图片文件
for filename in os.listdir(input_dir):
    if filename.endswith('.jpg') or filename.endswith('.jpeg') or filename.endswith('.png'):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(input_dir, filename)

        # 打开图片文件
        image = Image.open(input_path)

        # 缩放图片
        resized_image = image.resize(target_size)

        # 保存缩放后的图片
        resized_image.save(output_path)

        print(f'Successfully resized {filename}')