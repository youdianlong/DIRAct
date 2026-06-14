import torch
import torch.nn as nn
from torchvision.models import resnet18
from torch.nn.init import trunc_normal_
from torchvision.models.video import r3d_18
from model.flow_model import Flow_Model



class RGB_Model_static(nn.Module):
    """处理Video中的静态特征"""
    def __init__(self,out_channel=128, num_samples=3):
        super(RGB_Model_static, self).__init__()
        self.num_samples = num_samples
        self.model = resnet18(pretrained=True)
        del self.model.fc
        self.freezen_model()


        self.avg = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Linear(512, out_channel),
            nn.LayerNorm(out_channel),
        )

    def freezen_model(self):
        # 固定模型参数
        for param in self.model.parameters():
            param.requires_grad = False

    # [1,16,3,224,224]
    def forward(self, x):
        B , C, T , H, W = x.shape
        indices = torch.linspace(0, T - 1, steps=self.num_samples).round().int().tolist()
        outputs = []
        for i in indices:
            frame = x[:,:,i]
            x0 = self.model.conv1(frame)
            x1 = self.model.layer1(x0)
            x2 = self.model.layer2(x1)
            x3 = self.model.layer3(x2)
            x4 = self.model.layer4(x3)
            x5 = self.model.relu(x4)
            x6 = self.model.maxpool(x5)
            x7 = self.avg(x6).view(B , -1)
            output = self.fc(x7)
            outputs.append(output)
        # [B,num_sample , C]
        static_feature = torch.stack(outputs,dim=1)

        return static_feature


class RGB_Model_dynamic(nn.Module):
    """处理Video中的动态特征"""
    def __init__(self ,  out_channel=128 , use_flow = False):
        super(RGB_Model_dynamic, self).__init__()
        self.model = r3d_18(pretrained=True)

        if use_flow:
            self.model.stem[0] = nn.Conv3d(2, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)

        self.pool = nn.MaxPool3d((1, 5, 5))

        self.fc = nn.Sequential(
            nn.Linear(512, out_channel),
        )

        del self.model.fc

    # x: [1,3,16,224,224]
    def forward(self, x):
        x = x.to(torch.float32)
        """前向传播，返回最后输出和中间层特征。"""



        x1 = self.model.stem(x)

        x2 = self.model.layer1(x1) # [B(1) , channel(64), T(16) , W(112) , H(112)]

        x3 = self.model.layer2(x2) # [B(1) , channel(128), T(8) , W(56) , H(56)]

        x4 = self.model.layer3(x3) # [B(1) , channel(256), T(4) , W(28) , H(28)]

        x5 = self.model.layer4(x4) # [B(1) , channel(512), T(2) , W(14) , H(14)]

        x6 = self.pool(x5).view(x5.size(0), x5.size(1),-1).transpose(1, 2)

        output = self.fc(x6)
        return output


class RGB_Model(nn.Module):
    """处理RGB模态的Model"""
    def __init__(self,out_channel=128 , num_samples=3 , use_flow=False , use_static = True):
        super(RGB_Model,self).__init__()
        self.use_flow = use_flow
        self.use_static = use_static

        if use_static:
            # 加载静态处理模块
            self.model_static= RGB_Model_static(out_channel,num_samples)
        # 加载动态处理模块
        self.model_dynamic= RGB_Model_dynamic(out_channel,use_flow)
        if use_flow:
            # 加载获取flow模块
            self.model_flow = Flow_Model()

    # x [1,3,16,224,224]
    def forward(self,x):
        B , C,  T , H, W = x.shape
        # [B(1),num_sample(3),C(128)]
        if self.use_static:
            feature_static = self.model_static(x)
        if self.use_flow:
            x = self.model_flow(x)
        # [B(1),T',C(128)]
        feature_dynamic = self.model_dynamic(x)

        if self.use_static:
            return feature_dynamic.transpose(0,1),feature_static.transpose(0,1)
        else:
            return feature_dynamic.transpose(0,1)






if __name__ == '__main__':
    img = torch.randn((1,3,16,224,224)).cuda()
    model = RGB_Model(use_flow=False).cuda()
    output = model(img)

    print(output)

