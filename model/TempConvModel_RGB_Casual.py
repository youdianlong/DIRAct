import torch
from torch import nn
from model.common import *
from model.STGCN import Model as ST_GCN

class Projection(nn.Module):
    def __init__(self, in_channel,out_channel):
        super(Projection, self).__init__()
        self.conv = nn.Conv3d(in_channel,out_channel,kernel_size=(1,3,3),stride=(1,1,1),padding=(0,1,1))
        self.norm = nn.GroupNorm(32,out_channel)
        self.relu = nn.ReLU()
    # x[ B,C , H ,W ]
    def forward(self ,x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        return x

class CBR(nn.Module):
    def __init__(self , in_channel , out_channel, kernel_size=(3,3) , stride=(1,1), padding=(1,0),dropout=0.5):
        super(CBR,self).__init__()
        self.conv = nn.Conv3d(in_channel , out_channel , kernel_size , stride , padding)
        self.norm = nn.GroupNorm(32,out_channel)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout3d(dropout)

    def forward(self, x ):
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class SpatialTimeExchangeFeatureConvSE(nn.Module):
    def __init__(self, in_channel, dropout=0.5):
        super(SpatialTimeExchangeFeatureConvSE, self).__init__()

        # 交叉注意力模块
        self.spatial_cross_attn = ConvSE3D(in_channel,in_channel,dropout=dropout)
        self.time_cross_attn =  ConvSE3D(in_channel,in_channel,dropout=dropout)

    def forward(self, spatial_feature, time_feature):
        """
        spatial_feature: [B, C, T1, H1, W1]
        time_feature:    [B, C, T2, H2, W2]
        例如:
            spatial_feature: [B, C, T/2, H,   W  ]
            time_feature:    [B, C, T,   H/2, W/2]
        要求:
            time_aligned.T = 2 × spatial_aligned.T
            spatial_aligned.H/W = 2 × time_aligned.H/W
        """

        spatial_feature, time_feature_ = self.time_cross_attn(spatial_feature, time_feature)
        time_feature, spatial_feature_ = self.spatial_cross_attn(time_feature, spatial_feature)

        return spatial_feature_, time_feature_



class SpatialTimeExchangeFeature(nn.Module):
    def __init__(self, in_channel, num_heads=4, dropout=0.5):
        super(SpatialTimeExchangeFeature, self).__init__()

        # 交叉注意力模块
        self.spatial_cross_attn = FlashCrossAttention(in_channel, num_heads, dropout=dropout)
        self.time_cross_attn = FlashCrossAttention(in_channel, num_heads, dropout=dropout)

    def forward(self, spatial_feature, time_feature):
        """
        spatial_feature: [B, C, T1, H1, W1]
        time_feature:    [B, C, T2, H2, W2]
        例如:
            spatial_feature: [B, C, T/2, H,   W  ]
            time_feature:    [B, C, T,   H/2, W/2]
        要求:
            time_aligned.T = 2 × spatial_aligned.T
            spatial_aligned.H/W = 2 × time_aligned.H/W
        """

        B, C, T1, H1, W1 = spatial_feature.shape
        _, _, T2, H2, W2 = time_feature.shape

        # === Step 1: 对齐时空分辨率 ===
        # 空间特征下采样 (H/2, W/2)
        spatial_aligned = F.interpolate(
            spatial_feature, size=(T1, H2 * 2, W2 * 2),
            mode='trilinear', align_corners=False
        )  # [B, C, T1, 2H2, 2W2]

        # 时间特征下采样时间维 (T/2)
        time_aligned = F.interpolate(
            time_feature, size=(T1 * 2, H2, W2),
            mode='trilinear', align_corners=False
        )  # [B, C, 2T1, H2, W2]

        # === Step 2: flatten for cross attention ===
        # Spatial作为Q: [B*(2H2)*(2W2), T1, C]
        spatial_Q = spatial_aligned.permute(0, 3, 4, 2, 1).reshape(B * (2 * H2) * (2 * W2), T1, C)
        # Time作为K,V: [B*H2*W2, 2T1, C]
        time_KV = time_aligned.permute(0, 3, 4, 2, 1).reshape(B * H2 * W2, 2 * T1, C)

        # === Step 3: 空间特征从时间特征中获取时序上下文 ===
        # ⚠ 注意：为了匹配维度，需对time_KV重复采样至空间Q数量
        if spatial_Q.shape[0] != time_KV.shape[0]:
            repeat_factor = spatial_Q.shape[0] // time_KV.shape[0]
            time_KV = time_KV.repeat_interleave(repeat_factor, dim=0)

        spatial_out_seq = self.spatial_cross_attn(spatial_Q, time_KV)
        spatial_out_down = spatial_out_seq.reshape(B, 2 * H2, 2 * W2, T1, C).permute(0, 4, 3, 1, 2)

        # === Step 4: 上采样回原空间形状 ===
        spatial_out = F.interpolate(spatial_out_down, size=(T1, H1, W1), mode='trilinear', align_corners=False)

        # === Step 5: 时间特征下采样时间维（T/2）后 flatten ===
        time_down = F.avg_pool3d(time_aligned, kernel_size=(2, 1, 1))  # [B, C, T1, H2, W2]

        # 时间Q: [B*T1, H2*W2, C]
        time_Q = time_down.permute(0, 2, 3, 4, 1).reshape(B * T1, H2 * W2, C)
        # 空间KV: [B*T1, (2H2)*(2W2), C]
        spatial_KV = spatial_aligned.permute(0, 2, 3, 4, 1).reshape(B * T1, (2 * H2) * (2 * W2), C)

        # === Step 6: 时间特征从空间特征中获取空间上下文 ===
        time_out_seq = self.time_cross_attn(time_Q, spatial_KV)
        time_out_down = time_out_seq.reshape(B, T1, H2, W2, C).permute(0, 4, 1, 2, 3)

        # === Step 7: 上采样时间维恢复 ===
        time_out = F.interpolate(time_out_down, size=(T2, H2, W2), mode='trilinear', align_corners=False)

        return spatial_out, time_out




class ConvSE3D(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1), ratio=4,
                 dropout=0.5):
        super(ConvSE3D, self).__init__()


        # 全局时空池化 [B,C,T,H,W] -> [B,C,1,1,1]
        self.squeeze = nn.AdaptiveAvgPool3d((1, 1, 1))

        # 通道注意力 (SE block)
        self.excitation = nn.Sequential(
            nn.Linear(out_channel, out_channel // ratio),
            nn.ReLU(inplace=True),
            nn.Linear(out_channel // ratio, out_channel),
            nn.Sigmoid()
        )



    def forward(self, x1,x2):
        """
        x1: 空间特征: [B,C,T,H,W]
        x2: 时空特征: [B,C,T,H,W]
        """

        # squeeze: [B,C,1,1,1] -> [B,C]
        x_ = self.squeeze(x1).view(x1.size(0), -1)

        # excitation: [B,C]
        x_ = self.excitation(x_).view(x_.size(0), x_.size(1), 1, 1, 1)

        # 通道加权
        x_ = x_ * x1

        x2 = x_ + x2



        return x1,x2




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
    def __init__(self,hidden_dim=128):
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


    def forward(self,x1,x2,x3,sk):
        """
        x: [B,C,H,W]
        """
        B,C,H,W = x1.shape
        x1 = x1.mean(dim=2).transpose(1,2)
        x2 = x2.mean(dim=2).transpose(1,2)
        x3 = x3.mean(dim=2).transpose(1,2)

        x1 = self.lstm1(x1)[0]
        x2 = self.lstm2(x2)[0]
        x3 = self.lstm3(x3)[0]

        x = torch.cat([x1,x2,x3],dim=1)

        x = self.fusion(x)

        sk_x = self.cross_fusion_1(sk,x)
        x_sk = self.cross_fusion_2(x,sk)
        x = torch.concat([sk_x,x_sk],dim=1)

        return x



class AttentionPooling(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.W = nn.Linear(d, d)
        self.v = nn.Linear(d, 1)  # 打分向量

    def forward(self, x):
        """
        x: (B, T, N, d)
        return: (B, d)
        """
        # 打分
        att = torch.tanh(self.W(x))  # (B,T,N,d)
        att = self.v(att).squeeze(-1)  # (B,T,N)

        # 归一化权重
        att = F.softmax(att.view(x.size(0), -1), dim=-1)  # (B, T*N)
        att = att.view(x.size(0), x.size(1), x.size(2))  # (B, T, N)

        # 加权求和
        weighted = x * att.unsqueeze(-1)  # (B,T,N,d)
        z_global = weighted.sum(dim=[1, 2])  # sum over T,N -> (B,d)

        return z_global, att  # 返回特征与注意力权重


class HierarchicalAttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.spatial_att = AttentionPooling(d)
        self.temporal_att = AttentionPooling(d)

    def forward(self, x):
        """
        x: (B, T, N, d)
        """
        # Step1: 对每帧做空间聚合
        spatial_feats = []
        for t in range(x.size(1)):
            z_t, _ = self.spatial_att(x[:, t:t + 1, :, :])  # 每帧空间加权
            spatial_feats.append(z_t)
        spatial_feats = torch.stack(spatial_feats, dim=1)  # (B, T, d)

        # Step2: 对时间聚合
        z_global, att_time = self.temporal_att(spatial_feats.unsqueeze(2))  # N=1
        return z_global, att_time


from einops import rearrange

class CasualLayer(nn.Module):
    def __init__(self,in_channel=256):
        super(CasualLayer, self).__init__()
        # 空间因果学习矩阵
        self.spatial_casual_matrix = torch.nn.Parameter(torch.randn(49, 49))  # 可学习邻接矩阵
        self.spatial_casual_matrix.data = torch.sigmoid(self.spatial_casual_matrix.data)

        # 时间因果学习矩阵
        self.time_casual_matrix = torch.nn.Parameter(torch.randn(16, 16))  # 可学习邻接矩阵
        self.time_casual_matrix.data = torch.sigmoid(self.time_casual_matrix.data)

        # 聚合
        self.attn_pooling = HierarchicalAttentionPooling(in_channel)

    def dag_constraint(self,A):
        A = A / (A.norm(p='fro') + 1e-6)
        return torch.trace(torch.matrix_exp(A * A)) - A.shape[0]

    def structural_constraints(self):
        # --- (1) 对因果矩阵重新映射到 [0,1] ---
        spatial_A = torch.sigmoid(self.spatial_casual_matrix)
        temporal_A = torch.sigmoid(self.time_casual_matrix)
        loss_sparse = 1e-3 * (spatial_A.abs().sum() + temporal_A.abs().sum())
        loss_dag = 1e-3 * (self.dag_constraint(temporal_A) ** 2 + self.dag_constraint(spatial_A) ** 2)
        return loss_sparse+loss_dag
    def forward(self,x):
        """
        x: [B,C,T,H,W]
        """
        spatial_A = torch.sigmoid(self.spatial_casual_matrix)
        temporal_A = torch.sigmoid(self.time_casual_matrix)
        # [B,T,N,C]
        Z = rearrange(x, 'b c t h w -> b t (h w) c')
        Z_causal = torch.einsum('btnd,nm->btmd', Z, spatial_A)

        # 在时间上传播
        Z_time = torch.einsum('btnd,tt->btnd', Z_causal, temporal_A)
        feature,_  = self.attn_pooling(Z_time)

        return feature

class Model(nn.Module):
    def __init__(self,
                 in_channel=3,
                 projection_dim = 64,
                 hidden_dim = [128,256,256],
                 num_layers = 2,
                 fusion_dim = 256,
                 num_convse_block=3,
                 dropout=0.5,
                 num_class=120,
                 get_feature=False,
                 use_meta_label = False
                 ):
        super(Model,self).__init__()
        self.get_feature = get_feature



        # -----------stem1 ------------#
        self.projection = Projection(in_channel,projection_dim)
        self.spatial_feature_extract_1_1 = CBR(projection_dim,projection_dim,kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_1_1 = CBR(projection_dim,projection_dim,kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)

        # self.feature_exchange_block_1_1 = SpatialTimeExchangeFeature(projection_dim)


        # -----------stem2 ------------#
        self.spatial_stem2_1 = CBR(projection_dim,hidden_dim[0],kernel_size=(3,3,3) , stride=(2,1,1), padding=(1,1,1),dropout=dropout)
        self.time_stem2_1 = CBR(projection_dim,hidden_dim[0],kernel_size=(3,3,3) , stride=(1,2,2), padding=(1,1,1),dropout=dropout)

        self.spatial_feature_extract_2_1 = CBR(hidden_dim[0],hidden_dim[0],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_2_1 = CBR(hidden_dim[0],hidden_dim[0],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)
        # self.feature_exchange_block_2_1 = SpatialTimeExchangeFeature(hidden_dim[0])

        self.spatial_feature_extract_2_2 = CBR(hidden_dim[0],hidden_dim[0],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_2_2 = CBR(hidden_dim[0],hidden_dim[0],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)
        # self.feature_exchange_block_2_2 = SpatialTimeExchangeFeature(hidden_dim[0])


        # -----------stem3 ------------#
        self.spatial_stem3_1 = CBR(hidden_dim[0],hidden_dim[1],kernel_size=(3,3,3) , stride=(2,1,1), padding=(1,1,1),dropout=dropout)
        self.time_stem3_1 = CBR(hidden_dim[0],hidden_dim[1],kernel_size=(3,3,3) , stride=(1,2,2), padding=(1,1,1),dropout=dropout)

        self.spatial_feature_extract_3_1 = CBR(hidden_dim[1],hidden_dim[1],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_3_1 = CBR(hidden_dim[1],hidden_dim[1],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)
        # self.feature_exchange_block_3_1 = ConvSE3D(hidden_dim[1],hidden_dim[1])

        self.spatial_feature_extract_3_2 = CBR(hidden_dim[1],hidden_dim[1],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_3_2 = CBR(hidden_dim[1],hidden_dim[1],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)
        self.feature_exchange_block_3_2 = SpatialTimeExchangeFeature(hidden_dim[1])

        # -----------stem4 ------------#
        self.spatial_stem4_1 = CBR(hidden_dim[1],hidden_dim[2],kernel_size=(3,3,3) , stride=(2,1,1), padding=(1,1,1),dropout=dropout)
        self.time_stem4_1 = CBR(hidden_dim[1],hidden_dim[2],kernel_size=(3,3,3) , stride=(1,2,2), padding=(1,1,1),dropout=dropout)

        self.spatial_feature_extract_4_1 = CBR(hidden_dim[2],hidden_dim[2],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1),dropout=dropout)
        self.time_feature_extract_4_1 = CBR(hidden_dim[2],hidden_dim[2],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1),dropout=dropout)
        self.feature_exchange_block_4_1 = SpatialTimeExchangeFeature(hidden_dim[2])
        #
        # self.spatial_feature_extract_4_2 = CBR(hidden_dim[2],hidden_dim[2],kernel_size=(1,3,3) , stride=(1,1,1), padding=(0,1,1))
        # self.time_feature_extract_4_2 = CBR(hidden_dim[2],hidden_dim[2],kernel_size=(3,3,3) , stride=(1,1,1), padding=(1,1,1))
        # self.feature_exchange_block_4_2 = ConvSE3D(hidden_dim[2],hidden_dim[2])


        # -----------casual layer ------------#
        self.casual_layer = CasualLayer(hidden_dim[2])


        # -----------class ------------#
        self.spatial_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # self.time_avg_pool =nn.AdaptiveAvgPool3d((1,1,1))

        self.spatial_class_head = nn.Linear(hidden_dim[2],num_class)
        self.time_class_head = nn.Linear(hidden_dim[2],num_class)

    def add_gaussian_noise(self, feat, mu=0.1, sigma_std=0.05):
        if not feat.requires_grad:
            feat = feat.detach()
        sigma = max(0.0, torch.normal(mean=mu, std=sigma_std, size=(1,)).item())

        noise = torch.randn_like(feat) * sigma
        return feat + noise

    # x[ B,C,T , H ,W ] - [B,3,56*4,56*4]
    def forward(self ,x ):

        x = self.projection(x) # [B,64,16,56,56]
        # -----------stem1 ------------#
        x1 = self.spatial_feature_extract_1_1(x)
        x2 = self.time_feature_extract_1_1(x)
        # x1,x2 = self.feature_exchange_block_1_1(x1,x2)  # [B,64,16,56,56]

        # x1 = self.spatial_feature_extract_1_2(x1_)
        # x2 = self.time_feature_extract_1_2(x2_)
        # x1,x2 = self.feature_exchange_block_1_1(x1,x2)  # [B,64,16,56,56]
        x1 = x1+x
        x2 = x2 + x
        # -----------stem2 ------------#
        x1 =self.spatial_stem2_1(x1)
        x2 =self.time_stem2_1(x2)

        x1_ = self.spatial_feature_extract_2_1(x1)
        x2_ = self.time_feature_extract_2_1(x2)
        # x1_,x2_ = self.feature_exchange_block_2_1(x1_,x2_)  # [B,128,8,28,28]

        x1_ = self.spatial_feature_extract_2_2(x1_)
        x2_ = self.time_feature_extract_2_2(x2_)
        # x1_,x2_ = self.feature_exchange_block_2_2(x1_,x2_)  # [B,128,8,28,28]
        x1 = x1+x1_
        x2 = x2 + x2_

        # -----------stem3 ------------#
        x1 =self.spatial_stem3_1(x1)
        x2 =self.time_stem3_1(x2)

        x1_ = self.spatial_feature_extract_3_1(x1)
        x2_ = self.time_feature_extract_3_1(x2)
        # x1_,x2_ = self.feature_exchange_block_3_1(x1_,x2_)  # [B,256,4,14,14]

        x1_ = self.spatial_feature_extract_3_2(x1_)
        x2_ = self.time_feature_extract_3_2(x2_)
        x1_,x2_ = self.feature_exchange_block_3_2(x1_,x2_)  # [B,256,4,14,14]
        x1 = x1+x1_
        x2 = x2 + x2_

        # -----------stem4 ------------#
        x1 =self.spatial_stem4_1(x1)
        x2 =self.time_stem4_1(x2)

        x1_ = self.spatial_feature_extract_4_1(x1)
        x2_ = self.time_feature_extract_4_1(x2)
        x1_,x2_ = self.feature_exchange_block_4_1(x1_,x2_)  # [B,256,2,7,7]
        #
        # x1_ = self.spatial_feature_extract_4_2(x1_)
        # x2_ = self.time_feature_extract_4_2(x2_)
        # x1_,x2_ = self.feature_exchange_block_4_2(x1_,x2_)  # [B,256,2,7,7]
        x1 = x1+x1_
        x2 = x2 + x2_

        # -----------class ------------#
        B,C ,T,H,W = x1.shape


        # time_feature = self.time_avg_pool(x2).view(B, C)
        time_feature = self.casual_layer(x2)

        spatial_feature = self.spatial_avg_pool(x1).view(B,C)

        output_1  = self.spatial_class_head(spatial_feature)
        output_2  = self.time_class_head(time_feature)
        output = 0.3 * output_1 + 0.7 * output_2
        kl_loss_1=0
        kl_loss_2=0
        if self.training:
            time_feature_aug = self.add_gaussian_noise(time_feature)
            spatial_feature_aug = self.add_gaussian_noise(spatial_feature)

            output_1_aug = self.spatial_class_head(spatial_feature_aug)
            output_2_aug = self.time_class_head(time_feature_aug)


            # 计算 KL 散度损失
            kl_loss_1 = F.kl_div(
                F.log_softmax(output_1, dim=1),
                torch.clamp(F.softmax(output_1_aug, dim=1), min=1e-10),
                reduction='batchmean'
            ) * 0.2
            kl_loss_2 = F.kl_div(
                F.log_softmax(output_2, dim=1),
                torch.clamp(F.softmax(output_2_aug, dim=1), min=1e-10),
                reduction='batchmean'
            ) * 0.2

        if self.get_feature:
            return output,time_feature,spatial_feature,kl_loss_1,kl_loss_2,self.casual_layer.structural_constraints()


        return output,kl_loss_1,kl_loss_2,self.casual_layer.structural_constraints()




if __name__ == '__main__':


    sk = torch.randn(8,3,64,25,2).cuda()
    frames = torch.randn(8,3,16,56,56).cuda()

    model=Model().cuda()
    y= model(sk,frames)
    print(y.shape)





