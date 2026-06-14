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
        # self.embedding_2  = CBR(hidden_dim,out_channel,k2,s2,padding=0)

    def forward(self,x):
        """
        Args:
            x: shape of [B,C,H,W]
        Returns:
            embedding1: shape of [B,hidden_dim,H/7,W/7]
            embedding2: shape of [B,out_channel,H/56,W/56]
        """

        embedding1 = self.embedding_1(x)
        # embedding2 = self.embedding_2(embedding1)

        return embedding1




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
    def __init__(self,in_channel=3, hidden_dim = 64, out_channel=128,
                 k1 = (7,7) , s1 = 7 , k2 =(8,8) , s2=8,
                 num_transformer_layer = 6,
                 num_frames = 16,
                    num_class = 120,
                 use_meta_label=False

                 ):
        super(Model,self).__init__()
        self.use_meta_label = use_meta_label

        # ------- embedding ---------- #
        self.patch_embedding = PatchEmbedding(in_channel, out_channel, out_channel,
                 k1 , s1 , k2  , s2)

        # ------- frame tokens ---------- #
        self.num_frames = num_frames
        self.frame_tokens = nn.Parameter(torch.randn(num_frames, out_channel))  # [num_frames, C]




        # ------- casual transformer blocks and spatial conv blocks ---------- #
        self.casual_transformer_block_list = nn.ModuleList()
        # self.spatial_conv_block_list = nn.ModuleList()
        for i in range(num_transformer_layer):
            # ------- casual transformer blocks  ---------- #
            casual_attention = FlashAttention(out_channel,8,0.5,False)
            transformer_block = TransformerBlock(out_channel,casual_attention,0.5)
            self.casual_transformer_block_list.append(transformer_block)

            # -------  spatial conv blocks ---------- #
            # spatial_conv_block =  SpatialConvBlock( hidden_dim if i ==0 else out_channel , out_channel )
            # self.spatial_conv_block_list.append(spatial_conv_block)




        # ------- classier head ---------- #

        self.head = nn.Linear(out_channel, num_class)

        if self.use_meta_label:
            self.meta_setup_label = nn.Linear(out_channel,33)
            self.meta_camera_label = nn.Linear(out_channel,4)
            self.meta_performer_label = nn.Linear(out_channel,107)

    def build_sequence_and_mask(self, x):
        """
        x: [B, C, H, W]
        return:
            seq: [B, L, C]
            mask: [L, L] (bool)
            special_idx: [num_frames] 每帧特殊 token 在序列中的位置
        """
        B, C, H, W = x.shape
        h, w = H // 4, W // 4
        frame_len = h * w
        seq_len = self.num_frames * (frame_len + 1)

        # (1) 切分成帧
        x = x.reshape(B, C, 4, h, 4, w)  # [B, C, 4, h, 4, w]
        x = x.permute(0, 2, 4, 3, 5, 1)  # [B, 4, 4, h, w, C]
        frames = x.reshape(B, self.num_frames, h, w, C)
        frames = frames.reshape(B, self.num_frames, frame_len, C)  # [B, num_frames, frame_len, C]

        # (2) 插入独立 special token
        special_tokens = self.frame_tokens.unsqueeze(0).unsqueeze(2)  # [1, num_frames, 1, C]
        special_tokens = special_tokens.expand(B, -1, -1, -1)  # [B, num_frames, 1, C]
        frames = torch.cat([frames, special_tokens], dim=2)  # [B, num_frames, frame_len+1, C]

        # (3) 合并成序列
        seq = frames.reshape(B, seq_len, C)  # [B, L, C]

        # (4) 构造 mask
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool,device=torch.device('cuda'))

        # special token 索引
        special_idx = []

        for f in range(self.num_frames):
            start = f * (frame_len + 1)
            end = start + frame_len
            special = end

            special_idx.append(special)  # 保存特殊 token 的位置

            # 帧内 token 可见 + 特殊 token
            mask[start:end, start:end] = True
            mask[start:end, special] = True
            mask[special, start:end] = True

            # 特殊 token 可见所有特殊 token
            for f2 in range(self.num_frames):
                special2 = f2 * (frame_len + 1) + frame_len
                mask[special, special2] = True

        special_idx = torch.tensor(special_idx, dtype=torch.long)  # [num_frames]

        return seq, mask, special_idx

    def forward(self,sk,x):
        """
        Args:
            x: shape of [B,C,H,W]
            sk: shape of [B,C,T,N,P]
        Returns:
            output: shape of [B,num_class]
        """

        embedding2 = self.patch_embedding(x)

        # [B,C ,H ,W] -> [B,L,C]
        B,C,H,W = embedding2.shape
        # embedding2 = embedding2.reshape(B,C,-1).transpose(1,2)


        embedding2, mask,special_idx = self.build_sequence_and_mask(embedding2)

        for casual_transformer_block in self.casual_transformer_block_list:

            embedding2 = casual_transformer_block(embedding2,mask=mask)


        frames_tokens = embedding2[:,special_idx,:]

        output = self.head(frames_tokens.mean(dim=1))

        if self.use_meta_label:
            feature_adv = grad_reverse(frames_tokens.mean(dim=1))
            setup_logits = self.meta_setup_label(feature_adv)
            camera_logits = self.meta_camera_label(feature_adv)
            performer_logits = self.meta_performer_label(feature_adv)
            return output,(setup_logits,camera_logits,performer_logits)


        return output


if __name__ == '__main__':
    B = 2
    C = 3
    W = 4 * 56
    H = 4 * 56
    x = torch.rand((B,C,H,W)).cuda()
    sk = torch.randn((2,3,64,25,2)).cuda()

    model = Model(use_meta_label=True).cuda()
    y = model(sk ,x)
    print(y.shape)




