import os
from PIL import Image
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# 初始化Faster R-CNN模型并加载预训练权重
model = fasterrcnn_resnet50_fpn(pretrained=True).cuda()
model.eval()  # 设置模型为评估模式

# 图像转换，Faster R-CNN需要tensor类型的输入
transform = T.Compose([T.ToTensor()])

frame_person_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/frames_person_"
frame_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/frames"

img_dirs = os.listdir(frame_person_path)

for img_dir in img_dirs:
    frame_person_dir = os.path.join(frame_person_path, img_dir)
    all_imgs = os.listdir(frame_person_dir)
    if len(all_imgs) <16:
        print(f"{img_dir} 数量不对!只有 {len(all_imgs)}")

        ori_img_path = os.path.join(frame_path, img_dir)
        ori_img_names = sorted(os.listdir(ori_img_path))
        for ori_img_name in ori_img_names:
            img_path = os.path.join(frame_path, img_dir, ori_img_name)
            
            # 加载图像并转换为张量
            with Image.open(img_path) as img:
                img_tensor = transform(img).unsqueeze(0).cuda() # 增加batch维度

            # 模型预测
            with torch.no_grad():  # 不计算梯度以节省内存
                results = model(img_tensor)[0]  # Faster R-CNN返回一个列表，每个元素对应一个batch元素

            # 获取检测的详细信息
            for i in range(len(results["boxes"])):
                confidence = results["scores"][i].item()
                cls = results["labels"][i].item()
                # 检测人体（COCO数据集的人体class id 为 1）
                if cls == 1 and confidence > 0.7:  # 过滤掉低置信度的检测结果
                    x_min, y_min, x_max, y_max = map(int, results["boxes"][i].tolist())
                    
                    # 裁剪人体区域
                    with Image.open(img_path) as img:
                        cropped = img.crop((x_min, y_min, x_max, y_max))
                        img_save_path = os.path.join(frame_person_dir, ori_img_name)
                        cropped.save(img_save_path)

        all_imgs = os.listdir(frame_person_dir)
        print(f"{img_dir} 重新检测，有 {len(all_imgs)}")
