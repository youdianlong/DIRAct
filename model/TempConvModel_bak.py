import torch
from torch import nn
from model.common import *
from model.STGCN import Model as ST_GCN
class Projection(nn.Module):
    def __init__(self, in_channel,out_channel):
        super(Projection, self).__init__()
        self.conv = nn.Conv2d(in_channel,out_channel,kernel_size=(3,3),stride=(1,3),padding=(1,0))
        self.norm = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
    # x[ B,C , H ,W ]
    def forward(self ,x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        return x

class TempConv(nn.Module):
    def __init__(self , in_channel , out_channel, kernel_size=(3,3) , stride=(1,1), padding=(1,0)):
        super(TempConv,self).__init__()
        self.conv = nn.Conv2d(in_channel , out_channel , kernel_size , stride , padding)
        self.norm = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()

    def forward(self, x ):
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        return x


class ConvSE(nn.Module):
    def __init__(self , in_channel , out_channel, kernel_size=(3,3) , stride=(1,1), padding=(1,0),ratio=4,dropout=0.5):
        super(ConvSE,self).__init__()
        self.conv = nn.Conv2d(in_channel , out_channel , kernel_size , stride , padding ,groups=in_channel)
        self.squeeze = nn.AdaptiveAvgPool2d((1,1))

        self.excitation = nn.Sequential(
            nn.Linear(out_channel , int(out_channel // ratio)),
            nn.Linear(int(out_channel // ratio)  , out_channel),
        )
        self.conv_ = nn.Conv2d(out_channel , out_channel , kernel_size , (2,1) , padding ,groups=in_channel)
        self.max_pool = nn.MaxPool2d(3, stride=1,padding=1)
        self.norm = nn.BatchNorm2d(out_channel)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x ):
        x_ = self.conv(x)

        # SE
        # [B,C]
        x1 = self.squeeze(x_).view(x_.size(0), -1)
        # [B,C,1,1]
        x1 = self.excitation(x1).unsqueeze(-1).unsqueeze(-1)
        x_ = x_ * x1

        x_ = self.conv_(x_)
        x_ = self.max_pool(x_)
        x_ = self.dropout(x_)
        x_ = self.norm(x_)

        # x = x+x_
        return x_

class DynamicFusion(nn.Module):
    def __init__(self , C):

        super(DynamicFusion,self).__init__()
        self.gate = nn.Sequential(
            nn.Linear(C * 2, C),
            nn.ReLU(),
            nn.Linear(C, 2)
        )
    def forward(self,feat_skel,feat_img):
        fusion_input = torch.cat([feat_skel,feat_img],dim=-1)
        weights = F.softmax(self.gate(fusion_input), dim=-1)  # [B, 2]
        w_skel = weights[:, 0:1]  # [B, 1]
        w_img  = weights[:, 1:2]  # [B, 1]
        fused = w_skel * feat_skel + w_img * feat_img
        return fused, weights


class Fusion(nn.Module):
    def __init__(self,hidden_dim=128,out_dim = 512):
        super(Fusion,self).__init__()
        self.lstm1 = nn.LSTM(hidden_dim,hidden_dim,num_layers=2,batch_first=True)
        self.lstm2 = nn.LSTM(hidden_dim,hidden_dim,num_layers=2,batch_first=True)
        self.lstm3 = nn.LSTM(hidden_dim,hidden_dim,num_layers=2,batch_first=True)

        attn = Attention(hidden_dim,8,dropout=0.5)
        self.fusion = TransformerBlock(hidden_dim,attn,0.5)

        cross_attn_1 = CrossAttention(hidden_dim,8,dropout=0.5)
        self.cross_fusion_1 = TransformerBlock(hidden_dim,cross_attn_1,0.5)

        cross_attn_2 = CrossAttention(hidden_dim,8,dropout=0.5)
        self.cross_fusion_2 = TransformerBlock(hidden_dim,cross_attn_2,0.5)

        self.fusion_project = nn.Linear(hidden_dim,out_dim)

    def forward(self,x1,x2,x3,sk):
        """
        x: [B,C,W，H]
        """
        B,C,W,H = x1.shape
        x1 = x1.reshape(B,C,-1).transpose(1,2)
        x2 = x2.reshape(B,C,-1).transpose(1,2)
        x3 = x3.reshape(B,C,-1).transpose(1,2)

        x1 = self.lstm1(x1)[0]
        x2 = self.lstm2(x2)[0]
        x3 = self.lstm3(x3)[0]

        x = torch.cat([x1,x2,x3],dim=1)

        x = self.fusion(x)

        sk_x = self.cross_fusion_1(sk,x)
        x_sk = self.cross_fusion_2(x,sk)
        x = torch.concat([sk_x,x_sk],dim=1)

        x = self.fusion_project(x)

        return x

class Model(nn.Module):
    def __init__(self,
                 in_channel=3,
                 projection_dim = 64,
                 hidden_dim = [128,128,256],
                 fusion_dim = 256,
                 output_dim  = 512,
                 num_convse_block=3,
                 dropout=0.5,
                 num_class=120,
                 get_feature=False
                 ):
        super(Model,self).__init__()
        self.fusion_dim = fusion_dim
        self.get_feature = get_feature
        self.projection = Projection(in_channel,projection_dim)

        # 1帧一步
        self.temp_conv_1_1 = TempConv(projection_dim+1,hidden_dim[0],kernel_size=(3,5),stride=(1,5),padding=(1,0))
        self.dw_conv_1_1 = nn.Conv2d(hidden_dim[0],hidden_dim[0],kernel_size=(3,3),stride=(3,1),padding=(0,1),groups=hidden_dim[0])
        self.temp_block_1_1 = nn.ModuleList(
            [ConvSE(hidden_dim[0] , hidden_dim[0], kernel_size=(3,3) , stride=(1,1), padding=(1,1),ratio=4)  for i in range(num_convse_block)]
        )
        self.fusion_conv_1_1 = nn.Conv2d(hidden_dim[0] , fusion_dim , kernel_size=(1,1))
        # self.avg_1_1 = nn.AdaptiveAvgPool2d((1,1))
        # self.linear_1_1 = nn.Linear(hidden_dim[0],int(hidden_dim[0] /2))

        # 3帧一步
        self.temp_conv_3_1 = TempConv(projection_dim+1,hidden_dim[1],kernel_size=(3,15),stride=(1,5),padding=(1,0))
        self.dw_conv_3_1 = nn.Conv2d(hidden_dim[1],hidden_dim[1],kernel_size=(3,3),stride=(3,1),padding=(0,1),groups=hidden_dim[1])
        self.temp_block_3_1 = nn.ModuleList(
            [ConvSE(hidden_dim[1] , hidden_dim[1], kernel_size=(3,3) , stride=(1,1), padding=(1,1),ratio=4 , dropout=dropout)  for i in range(num_convse_block)]
        )
        self.fusion_conv_3_1 = nn.Conv2d(hidden_dim[1] , fusion_dim , kernel_size=(1,1))

        # self.avg_3_1 = nn.AdaptiveAvgPool2d((1,1))
        # self.linear_3_1 = nn.Linear(hidden_dim[1],int(hidden_dim[1] /2))
        # 5帧一步
        self.temp_conv_5_1 = TempConv(projection_dim+1,hidden_dim[2],kernel_size=(3,25),stride=(1,5),padding=(1,0))
        self.dw_conv_5_1 = nn.Conv2d(hidden_dim[2],hidden_dim[2],kernel_size=(3,3),stride=(3,1),padding=(0,1),groups=hidden_dim[2])
        self.temp_block_5_1 = nn.ModuleList(
            [ConvSE(hidden_dim[2] , hidden_dim[2], kernel_size=(3,3) , stride=(1,1), padding=(1,1),ratio=4)  for i in range(num_convse_block)]
        )
        self.fusion_conv_5_1 = nn.Conv2d(hidden_dim[2] , fusion_dim , kernel_size=(1,1))

        # self.avg_5_1 = nn.AdaptiveAvgPool2d((1,1))
        # self.linear_5_1 = nn.Linear(hidden_dim[2],int(hidden_dim[2] /2))


        self.fusion = Fusion(fusion_dim ,output_dim)
        self.cls = nn.Linear( output_dim,num_class)

        # stgcn
        self.stgcn = ST_GCN(in_channels=3, num_class=120,num_joint=25,get_feature=True)

      #  self.dy_fusion = DynamicFusion(fusion_dim)

    # x[ B,C , H ,W ]
    def forward(self ,sk,x ):


        # [B,L,C]
        sk_feature = self.stgcn(sk).view(sk.shape[0],self.fusion_dim,-1).transpose(1,2)
        # [B,C]
        # sk_feature = sk_feature.mean(dim=1)

        # 加入时间位置编码


        # [B, 64 , 45 , 5*16]
        x= self.projection(x)
        x = self.add_linear_time_channel(x, num_frames=16, patch_width=5)

        x_1_1 = self.temp_conv_1_1(x)
        x_1_1 = self.dw_conv_1_1(x_1_1)
        for block in self.temp_block_1_1:
            x_1_1 = block(x_1_1)
        x_1_1 = self.fusion_conv_1_1(x_1_1)


        # x_1_1 = self.avg_1_1(x_1_1).squeeze(-1).squeeze(-1)
        # x_1_1 = self.linear_1_1(x_1_1)
        # ------------
        x_3_1 = self.temp_conv_3_1(x)
        x_3_1 = self.dw_conv_3_1(x_3_1)
        for block in self.temp_block_3_1:
            x_3_1 = block(x_3_1)
        x_3_1=self.fusion_conv_3_1(x_3_1)
        # x_3_1 = self.avg_3_1(x_3_1).squeeze(-1).squeeze(-1)
        # x_3_1 = self.linear_3_1(x_3_1)
    # --------------

        x_5_1 = self.temp_conv_5_1(x)
        x_5_1 = self.dw_conv_5_1(x_5_1)
        for block in self.temp_block_5_1:
            x_5_1 = block(x_5_1)
        x_5_1 = self.fusion_conv_5_1(x_5_1)
        # x_5_1 = self.avg_5_1(x_5_1).squeeze(-1).squeeze(-1)
        # x_5_1 = self.linear_5_1(x_5_1)

        x = self.fusion(x_1_1,x_3_1,x_5_1,sk_feature) # [B,630,fusion_dim]
        x = x.mean(dim=1)

        # x,_ =self.dy_fusion(sk_feature,x)
        # x  = torch.concat([x_1_1 , x_3_1, x_5_1],dim=-1)
        output = self.cls(x)

        if self.get_feature:
            return output , x

        return output


    def add_linear_time_channel(self,big_img_tensor, num_frames=16, patch_width=15):
        """
        big_img_tensor: Tensor of shape (C, H=45, W=240) or (B, C, H, W)
        returns: tensor with extra time channel, shape (C+1, H, W) or (B, C+1, H, W)
        """
        if big_img_tensor.dim() == 3:
            C, H, W = big_img_tensor.shape
            B = None
        elif big_img_tensor.dim() == 4:
            B, C, H, W = big_img_tensor.shape
        else:
            raise ValueError("Unsupported shape")

        assert W == patch_width * num_frames, "宽度必须是 num_frames * patch_width"

        # 生成每帧归一化时间 t
        ts = torch.linspace(0, 1, steps=num_frames)  # (F,)
        # 构造 time map: 每帧生成一个 (H, patch_width) 填满 t[i]
        patch_maps = []
        for t in ts:
            block = torch.full((H, patch_width), fill_value=t)  # (H, pw)
            patch_maps.append(block)
        time_map = torch.cat(patch_maps, dim=1).cuda()  # (H, W)

        if big_img_tensor.dim() == 3:
            time_map = time_map.unsqueeze(0)  # (1, H, W)
            return torch.cat([big_img_tensor, time_map], dim=0)  # (C+1, H, W)
        else:
            time_map = time_map.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)  # (B,1,H,W)
            return torch.cat([big_img_tensor, time_map], dim=1)  # (B, C+1, H, W)


if __name__ == '__main__':

    sk = torch.randn(8,3,64,25,2).cuda()
    x = torch.randn(8,3,45,15*16).cuda()
    model = Model(get_feature=True).cuda()
    y,x = model(sk,x)

    print(x.shape)

    # conv1 = nn.Conv2d(3, 64 ,kernel_size=(3,3),stride=(1,3),padding=(1,0))
    #
    # x1 = conv1(x) # [2, 64, 45, 80]
    #
    # # 1帧一步
    # conv2_0 = nn.Conv2d(64, 128 ,kernel_size=(3,5),stride=(1,5),padding=(1,0))
    # x2_0 = conv2_0(x1) # [2, 128, 45, 16]
    #
    # # 3帧一步
    # conv2_1 = nn.Conv2d(64, 256 ,kernel_size=(3,15),stride=(1,5),padding=(1,0))
    # x2_1 = conv2_1(x1) # [2, 256, 45, 14]
    #
    # # 5帧一步
    # conv2_2 = nn.Conv2d(64, 512 ,kernel_size=(3,25),stride=(1,5),padding=(1,0))
    # x2_2 = conv2_2(x1) # [2, 512, 45, 12]
    #
    #
    # # ----------
    # conv3_0 = nn.Conv2d(128,512,kernel_size=3,groups=128 , stride=(3,1), padding=(0,1))
    # x3_0 = conv3_0(x2_0)
    #
    #
    # conv3_1 = nn.Conv2d(256,512,kernel_size=3,groups=256 , stride=(3,1) , padding=(0,1))
    # x3_1 = conv3_1(x2_1)
    #
    # conv3_2 = nn.Conv2d(512,512,kernel_size=3,groups=512 , stride=(3,1) , padding=(0,1))
    # x3_2 = conv3_2(x2_2)
    #
    #
    # # ----------
    # conv4_0 = nn.Conv2d(512,512,kernel_size=3,groups=512,padding=(1,1))
    # avg_pool_4_0 = nn.AdaptiveAvgPool2d((1, 1))  # 输出尺寸为 (1, 1)
    # x4_0  = conv4_0(x3_0)
    # x4_0_1 = avg_pool_4_0(x4_0).view(x.size(0), -1)
    # ex_4_0 = nn.Sequential(
    #     nn.Linear(x4_0_1.size(1), int(x4_0_1.size(1)/4)),
    #     nn.Linear(int(x4_0_1.size(1)/4), x4_0_1.size(1) ),
    # )
    # x4_0_2 = ex_4_0(x4_0_1).unsqueeze(-1).unsqueeze(-1)
    # x4_0 = x4_0 * x4_0_2
    #
    #
    # max_pool_5_0 = nn.MaxPool2d(3, stride=1,padding=1)
    # x5_0 = max_pool_5_0(x4_0)
    # print(x5_0.shape)
