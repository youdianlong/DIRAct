import torch
import torch.nn as nn
from model.STGCN import Model as ST_GCN
from model.common import *


class CBR(nn.Module):
    def __init__(self,in_channels , out_channels , kernel_size=(3,3),
                 stride = 1, padding =1):
        super(CBR,self).__init__()
        self.cbr = nn.Sequential(
            nn.Conv2d(in_channels=in_channels,out_channels=out_channels,
                      kernel_size=kernel_size,stride=stride,padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self,x):
        """
        Args:
            x: shape of [B,C,H,W]
        Returns:
            x: shape of [B,C,H,W]
        """

        output = self.cbr(x)
        return output

class PatchEmbedding(nn.Module):
    def __init__(self,in_channel=3, hidden_dim = 64, out_channel=128,
                 k1 = (7,7) , s1 = 7 , k2 =(8,8) , s2=8
                 ):
        super(PatchEmbedding,self).__init__()
        self.embedding_1  = CBR(in_channel,hidden_dim,k1,s1,padding=0)
        self.embedding_2  = CBR(hidden_dim,out_channel,k2,s2,padding=0)

    def forward(self,x):
        """
        Args:
            x: shape of [B,C,H,W]
        Returns:
            embedding1: shape of [B,hidden_dim,H/7,W/7]
            embedding2: shape of [B,out_channel,H/56,W/56]
        """

        embedding1 = self.embedding_1(x)
        embedding2 = self.embedding_2(embedding1)

        return embedding1,embedding2




class ConvSE3D(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), ratio=4,
                 dropout=0.5):
        super(ConvSE3D, self).__init__()

        # 深度可分离卷积 (groups=in_channel)
        self.conv = nn.Conv3d(in_channel, out_channel, kernel_size, stride, padding, groups=in_channel)

        # 全局时空池化 [B,C,T,H,W] -> [B,C,1,1,1]
        self.squeeze = nn.AdaptiveAvgPool3d((1, 1, 1))

        # 通道注意力 (SE block)
        self.excitation = nn.Sequential(
            nn.Linear(out_channel, out_channel // ratio),
            nn.ReLU(inplace=True),
            nn.Linear(out_channel // ratio, out_channel),
            nn.Sigmoid()
        )

        # 时空池化 + norm
        self.max_pool = nn.MaxPool3d(kernel_size=3, stride=1, padding=1)
        self.norm = nn.BatchNorm3d(out_channel)
        self.dropout = nn.Dropout3d(dropout)

    def forward(self, x):
        # 卷积
        x_ = self.conv(x)  # [B,C,T,H,W]

        # squeeze: [B,C,1,1,1] -> [B,C]
        x1 = self.squeeze(x_).view(x_.size(0), -1)

        # excitation: [B,C]
        x1 = self.excitation(x1).view(x_.size(0), x_.size(1), 1, 1, 1)

        # 通道加权
        x_ = x_ * x1

        # pooling + norm
        x_ = self.max_pool(x_)
        x_ = self.dropout(x_)
        x_ = self.norm(x_)

        return x_

class Fusion(nn.Module):
    def __init__(self,hidden_dim=128):
        super(Fusion,self).__init__()

        cross_attn_1 = CrossAttention(hidden_dim,8,dropout=0.5)
        self.cross_fusion_1 = TransformerBlock(hidden_dim,cross_attn_1,0.5)

        cross_attn_2 = CrossAttention(hidden_dim,8,dropout=0.5)
        self.cross_fusion_2 = TransformerBlock(hidden_dim,cross_attn_2,0.5)


    def forward(self,x,sk):
        """
        x: [B,L,C]
        """

        sk_x = self.cross_fusion_1(sk,x)
        x_sk = self.cross_fusion_2(x,sk)
        x = torch.concat([sk_x,x_sk],dim=1)

        return x


class SpatialConvBlock(nn.Module):
    def __init__(self,in_channel , out_channel, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1),ratio=4,dropout=0.5):
        super(SpatialConvBlock,self).__init__()
        self.convse = ConvSE3D(in_channel , out_channel, kernel_size , stride, padding,ratio,dropout)
        self.CBR =  CBR(out_channel,out_channel,(8,8),8,padding=0)

    def split_grid(self,x, grid_h=4, grid_w=4):
        """
        [B,C,H,W] -> [B,C,T,h,w]
        """
        B, C, H, W = x.shape
        h, w = H // grid_h, W // grid_w
        x = x.reshape(B, C, grid_h, h, grid_w, w)
        x = x.permute(0, 2, 4, 1, 3, 5)  # [B, grid_h, grid_w, C, h, w]
        x = x.reshape(B, grid_h * grid_w, C, h, w)
        return x.permute(0, 2, 1, 3, 4)  # [B,C,T,h,w]

    def merge_grid(self,x, grid_h=4, grid_w=4):
        """
        [B,C,T,h,w] -> [B,C,H,W]
        """
        B, C, T, h, w = x.shape
        assert T == grid_h * grid_w, "T 不等于 grid_h*grid_w"
        x = x.permute(0, 2, 1, 3, 4)  # [B,T,C,h,w]
        x = x.reshape(B, grid_h, grid_w, C, h, w)
        x = x.permute(0, 3, 1, 4, 2, 5)  # [B,C,grid_h,h,grid_w,w]
        return x.reshape(B, C, grid_h * h, grid_w * w)

    def forward(self,x):
        """
        Args:
            x: shape of [B,C,H,W]
        Returns:

        """
        B,C, H ,W  = x.shape
        #   [B,C,H,W] -> [B,C,T,h,w]
        x = self.split_grid(x)

        y = self.convse(x)
        #    [B,C,T,h,w] -> [B,C,H,W]
        y = self.merge_grid(y)
        fusion_feature = self.CBR(y)

        return y , fusion_feature

class Model(nn.Module):
    def __init__(self,in_channel=3, hidden_dim = 64, out_channel=256,
                 k1 = (7,7) , s1 = 7 , k2 =(8,8) , s2=8,
                 num_transformer_layer = 6,
                 num_frames = 16,
                    num_class = 120,
                 ):
        super(Model,self).__init__()
        # ------- embedding ---------- #
        self.patch_embedding = PatchEmbedding(in_channel, hidden_dim, out_channel,
                 k1 , s1 , k2  , s2)




        # ------- casual transformer blocks and spatial conv blocks ---------- #
        # self.casual_transformer_block_list = nn.ModuleList()
        self.spatial_conv_block_list = nn.ModuleList()
        self.lstm_list = nn.ModuleList()
        self.layernorm_list = nn.ModuleList()
        self.gelu_list = nn.ModuleList()
        for i in range(num_transformer_layer):
            # ------- casual transformer blocks  ---------- #
            # casual_attention = Attention(out_channel,4,0.5,True)
            # transformer_block = TransformerBlock(out_channel,casual_attention,0.5)
            # self.casual_transformer_block_list.append(transformer_block)

            # -------  lstms ---------- #
            self.lstm_list.append(nn.LSTM(out_channel,out_channel,num_layers=2,batch_first=True))
            self.layernorm_list.append(nn.LayerNorm(out_channel))
            self.gelu_list.append(nn.GELU())

            # -------  spatial conv blocks ---------- #
            spatial_conv_block =  SpatialConvBlock( hidden_dim if i ==0 else out_channel , out_channel )
            self.spatial_conv_block_list.append(spatial_conv_block)

        # ------- stgcn ---------- #
        self.stgcn = ST_GCN(in_channels=3, num_class=120, num_joint=25, get_feature=True)

        # ------- fusion ---------- #
        self.fusion = Fusion(out_channel )


        # ------- classier head ---------- #

        self.head = nn.Linear(out_channel, num_class)



    def forward(self,sk,x):
        """
        Args:
            x: shape of [B,C,H,W]
            sk: shape of [B,C,T,N,P]
        Returns:
            output: shape of [B,num_class]
        """
        sk_feature = self.stgcn(sk)
        sk_feature = sk_feature.view(sk.shape[0],256,-1).transpose(1,2)
        embedding1 , embedding2 = self.patch_embedding(x)

        # [B,C ,H ,W] -> [B,L,C]
        B,C,H,W = embedding2.shape
        embedding2 = embedding2.reshape(B,C,-1).transpose(1,2)

        for layernorm,gelu, spatial_conv_block,lstm in zip(self.layernorm_list ,
                                                      self.gelu_list,
                                                                self.spatial_conv_block_list,
                                                                self.lstm_list):
            embedding2,_ = lstm(embedding2)
            # embedding2 = casual_transformer_block(embedding2)
            embedding1 , spatial_feature = spatial_conv_block(embedding1)
            spatial_feature = spatial_feature.reshape(B,C,-1).transpose(1,2)
            embedding2 = embedding2 + spatial_feature
            embedding2 = layernorm(embedding2)
            embedding2 = gelu(embedding2)


        fusion_feature = self.fusion(embedding2,sk_feature)

        output = self.head(fusion_feature.mean(dim=1))

        return output


if __name__ == '__main__':
    B = 2
    C = 3
    W = 4 * 56
    H = 4 * 56
    x = torch.rand((B,C,H,W))
    sk = torch.randn((2,3,64,25,2))

    model = Model()
    y = model(sk ,x)
    print(y.shape)




