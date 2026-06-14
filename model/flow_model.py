import torch.nn as nn
import torch
from torchvision.models.optical_flow import raft_large, raft_small
from torchvision.models.video import r3d_18

from torchvision.utils import flow_to_image



class Flow_Model(nn.Module):
    """提取视频光流特征"""
    def __init__(self):
        super(Flow_Model, self).__init__()

        self.raft = raft_small(pretrained=True)

    # [B , C ,T , H ,W]
    def compute_flow_images(self, video_batch):
        B, C, T, W, H = video_batch.shape
        flow_images = []

        for i in range(T - 1):  # 计算 T-1 组光流
            img1 = video_batch[:, :, i, :, :].cuda()  # 第 i 帧
            img2 = video_batch[:, :, i + 1, :, :].cuda()  # 第 i+1 帧

            flow = self.raft(img1, img2)[-1]  # 计算光流 (B, 2, W, H)
            flow_images.append(flow)

        flow_images = torch.stack(flow_images, dim=2)  # 变成 [B, 2, T-1, W, H]
        return flow_images
    # [B , 3 ,T , H ,W]
    def forward(self, x):
        # [B, 2, T-1, W, H]
        flow_images = self.compute_flow_images(x)

        return flow_images


if __name__ == '__main__':
    video = torch.randn((1,3,16,224,224)).cuda()
    model = Flow_Model().cuda()
    output = model(video)
    print(output.size())
