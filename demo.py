import torch
import torchvision.transforms.functional as TF
from torchvision.models.optical_flow import raft_large, raft_small
from torchvision.utils import flow_to_image
import matplotlib.pyplot as plt
# 加载预训练模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = raft_small(pretrained=True).to(device).eval()

# 输入两张图片 (必须是 3xHxW 格式)
img1 = torch.randn(1, 3, 512, 512).to(device)  # 模拟第一帧
img2 = torch.randn(1, 3, 512, 512).to(device)  # 模拟第二帧

# 计算光流
with torch.no_grad():
    flow = model(img1, img2)[-1]  # RAFT 输出多个流场，取最后一个

# 可视化光流
flow_img = flow_to_image(flow)[0].permute(1, 2, 0).cpu().numpy() # 归一化到 [0,1]
# 显示图像
plt.figure(figsize=(6, 6))
plt.imshow(flow_img)
plt.axis("off")
plt.title("Optical Flow Visualization")
plt.show()