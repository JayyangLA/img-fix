# 如下配置训练大小为512的图片，如果使用如下配置，显卡显存最少48G
python train.py \
--outdir=output_path \
--gpus=2 \
--batch=8 \     #批量大小是8
--metrics=fid36k5_full \      #metrics/metric_main.py
--data=/home/imgfix/img_fix/data/celeba_hq/train \    #训练集目录
--data_val=/home/imgfix/img_fix/data/celeba_hq/val \  #验证集目录
--dataloader=datasets.dataset_512.ImageFolderMaskDataset \  #数据加载器
--mirror=True \   #是否使用翻转增强
--cond=False \    #使用类信息，默认值是false
--cfg=places512 \   #configuration的简写，在train.py
--aug=noaug \     #是否使用样式gan
--generator=networks.mat.Generator \    #生成器
--discriminator=networks.mat.Discriminator \  #鉴别器
--loss=losses.loss.TwoStageLoss \   #损失函数
--pr=0.1 \    #感知损失率
--pl=False \    #是否使用路径长度正则化
--truncation=0.5 \    #stylegan中提出的截断比
--style_mix=0.5 \   #stylegan中提出的风格混合比
--ema=10 \    #经验移动平均值
--lr=0.001    #学习率

训练:metrics/metric_main.py和train.py，使用样式增强