import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights,vit_b_32,ViT_B_32_Weights


class CNN2ViT(nn.Module):
    def __init__(self,num_classes=120):
        super().__init__()
        # 加载预训练的 ViT 模型
        self.vit = vit_b_32(weights=ViT_B_32_Weights.DEFAULT)

        # 修改 patch embedding 层以适配你的输入 channel = 256
        self.vit.conv_proj = nn.Conv2d(16*3, self.vit.hidden_dim, kernel_size=32, stride=32)
        # 修改分类头，输出类别数为 num_classes
        in_features = self.vit.heads.head.in_features  # 获取原始的输入特征数
        self.vit.heads.head = nn.Linear(in_features, num_classes)
    def forward(self, x):
        return self.vit(x)

if __name__ == '__main__':
    video = torch.randn((2,3*16,224,224)).cuda()
    vit = CNN2ViT().cuda()
    x = vit(video)
    print(x.shape)


