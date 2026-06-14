import torch
from torch import nn
from model.common import *
from model.STGCN import Model as ST_GCN

class Projection(nn.Module):
    def __init__(self, in_channel,out_channel):
        super(Projection, self).__init__()
        self.conv = nn.Conv3d(in_channel,out_channel,kernel_size=(1,3,3),stride=(1,1,1),padding=(0,1,1))
        self.norm = nn.BatchNorm3d(out_channel)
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
        self.norm = nn.BatchNorm3d(out_channel)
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
        self.spatial_cross_attn = CrossAttention(in_channel, num_heads, dropout=dropout)
        self.time_cross_attn = CrossAttention(in_channel, num_heads, dropout=dropout)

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
            mode='trilinear',align_corners=False
        )  # [B, C, T1, 2H2, 2W2]

        # 时间特征下采样时间维 (T/2)
        time_aligned = F.interpolate(
            time_feature, size=(T1 * 2, H2, W2),
            mode='trilinear',align_corners=False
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
        spatial_out = F.interpolate(spatial_out_down, size=(T1, H1, W1), mode='trilinear',align_corners=False)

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
        time_out = F.interpolate(time_out_down, size=(T2, H2, W2), mode='trilinear',align_corners=False)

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



class ClassAttention(nn.Module):
    def __init__(self, num_class, C,injection_path):
        super().__init__()
        self.num_class = num_class
        self.C = C

        # 类特征矩阵（由你加载的 injection_param 初始化）
        state = torch.load(injection_path)
        self.class_embed = torch.nn.Parameter(
            state["label_embeddings"],
            requires_grad=False
        )
        print(f"已读取到class_embed,shape of {self.class_embed.shape}")

        # 可选：线性投影，提升表达能力（不写也行）
        self.query_proj = nn.Linear(C, C)
        self.out_proj = nn.Linear(C, C)
    def forward(self, x):
        """
        time_feature:    [B, C]
        spatial_feature: [B, C]
        return:
            fused_feature: [B, C]
            class_weight:  [B, num_class]
        """

        # 可选投影 (让匹配更灵活)
        q = self.query_proj(x)                     # [B, C]

        # 2) 计算相似度 (Query 与 Class Embedding)
        # q: [B, C], class_embed: [num_class, C]
        sim = torch.matmul(q, self.class_embed.t())  # [B, num_class]

        # 3) Softmax 得到每个样本对应每个类的注意力权重
        class_weight = F.softmax(sim, dim=1)       # [B, num_class]

        # 4) 加权求和得到注入后的特征
        # class_embed: [num_class, C]
        # weight: [B, num_class]
        fused_feature = torch.matmul(class_weight, self.class_embed)+x # [B, C]
        fused_feature = self.out_proj(fused_feature)
        return fused_feature, class_weight





class Model(nn.Module):
    def __init__(self,
                 in_channel=3,
                 projection_dim = 64,
                 hidden_dim = [128,256,256],
                 mu1 = 0.3,
                 mu2 = 0.5,
                 spatial_ratio = 0.3,
                 time_ratio = 0.7,
                 dropout=0.5,
                 num_class=120,
                 use_injection = False,
                 injection_path = None,
                 get_feature=False,
                 ):
        super(Model,self).__init__()
        self.mu1 = mu1
        self.mu2 = mu2
        self.spatial_ratio = spatial_ratio
        self.time_ratio = time_ratio
        self.get_feature = get_feature
        self.use_injection = use_injection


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

        # -----------class ------------#
        self.spatial_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.time_avg_pool =nn.AdaptiveAvgPool3d((1,1,1))

        self.spatial_class_head = nn.Linear(hidden_dim[2],num_class)
        self.time_class_head = nn.Linear(hidden_dim[2],num_class)
                # -----------Injection ------------#
        if use_injection:
            #self.injection_fusion_spatial= ClassAttention(num_class,hidden_dim[2],injection_path)
            self.injection_fusion_time= ClassAttention(num_class,hidden_dim[2],injection_path)

        # self._init_weights()
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # -------------------------------
    # ✅ 新增函数：冻结除分类头外的部分
    # -------------------------------
    def freeze_backbone(self):
        for name, param in self.named_parameters():
            if 'injection_fusion_spatial'not in name and 'injection_fusion_time'not in name and 'spatial_class_head' not in name and 'time_class_head' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    # -------------------------------
    # ✅ 新增函数：更换分类头类别
    # -------------------------------
    def replace_class_head(self, new_num_class):
        """
        更换分类头类别数，并重新初始化权重。
        """
        in_features_spatial = self.spatial_class_head.in_features
        in_features_time = self.time_class_head.in_features

        self.spatial_class_head = nn.Linear(in_features_spatial, new_num_class)
        self.time_class_head = nn.Linear(in_features_time, new_num_class)

        # 按原有初始化方式重新初始化新头参数
        nn.init.xavier_uniform_(self.spatial_class_head.weight)
        nn.init.constant_(self.spatial_class_head.bias, 0)
        nn.init.xavier_uniform_(self.time_class_head.weight)
        nn.init.constant_(self.time_class_head.bias, 0)

        print(f"✅ 分类头已更新：num_class={new_num_class}")



    def add_gaussian_noise(self, feat, mu=0.1, sigma_std=0.05):
        if not self.training:
            return feat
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

        if self.training:
            x1 = self.add_gaussian_noise(x1,mu=self.mu1)
            x2 = self.add_gaussian_noise(x2,mu=self.mu1)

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

        if self.training:
            x1 = self.add_gaussian_noise(x1,mu=self.mu1)
            x2 = self.add_gaussian_noise(x2,mu=self.mu1)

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

        if self.training:
            x1 = self.add_gaussian_noise(x1,mu=self.mu1)
            x2 = self.add_gaussian_noise(x2,mu=self.mu1)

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

        time_feature = self.time_avg_pool(x2).view(B, C)
        spatial_feature = self.spatial_avg_pool(x1).view(B,C)
        if self.use_injection:
            time_feature , weight = self.injection_fusion_time(time_feature)
            #spatial_feature , _ = self.injection_fusion_spatial(spatial_feature)

        output_1  = self.spatial_class_head(spatial_feature)
        output_2  = self.time_class_head(time_feature)
        output = self.spatial_ratio * output_1 + self.time_ratio * output_2
        kl_loss_1=0
        kl_loss_2=0
        if self.training:
            time_feature_aug = self.add_gaussian_noise(time_feature,mu=self.mu2)
            spatial_feature_aug = self.add_gaussian_noise(spatial_feature,mu=self.mu2)

            output_1_aug = self.spatial_class_head(spatial_feature_aug)
            output_2_aug = self.time_class_head(time_feature_aug)


            # 计算 KL 散度损失
            kl_loss_1 = F.kl_div(
                F.log_softmax(output_1, dim=1),
                torch.clamp(F.softmax(output_1_aug, dim=1), min=1e-10),
                reduction='batchmean'
            )
            kl_loss_2 = F.kl_div(
                F.log_softmax(output_2, dim=1),
                torch.clamp(F.softmax(output_2_aug, dim=1), min=1e-10),
                reduction='batchmean'
            )

        if self.get_feature:
            return output,time_feature,spatial_feature,kl_loss_1,kl_loss_2


        return output,kl_loss_1,kl_loss_2




if __name__ == '__main__':


    sk = torch.randn(8,3,64,25,2).cuda()
    frames = torch.randn(8,3,16,56,56).cuda()

    model=Model().cuda()
    model.eval()
    y= model(frames)
    print(y.shape)


