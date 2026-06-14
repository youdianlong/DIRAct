import torch
import torch.nn as nn
import torch.nn.functional as F
import math



class AttentionAdjacencyGCNLayer(nn.Module):
    def __init__(self,in_channel , out_channel , num_joints, attn_dim = None):
        super(AttentionAdjacencyGCNLayer,self).__init__()
        self.num_joints = num_joints
        self.in_channel = in_channel
        self.out_channel = out_channel
        attn_dim = attn_dim or in_channel

        # QK映射
        self.query_proj = nn.Linear(in_channel , attn_dim)
        self.key_proj = nn.Linear(in_channel , attn_dim)

        self.feature_proj = nn.Linear(in_channel , out_channel)

        # 残差
        if in_channel != out_channel:
            self.residual_proj = nn.Linear(in_channel , out_channel)
        else:
            self.residual_proj = nn.Identity()

        self.norm = nn.LayerNorm(out_channel)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        x: [B,J,C]
        """
        B,J,C =x.shape
        assert J ==self.num_joints

        Q = self.query_proj(x) # [B,J,attn_dim]
        K = self.key_proj(x)# [B,J,attn_dim]

        attn_logits = torch.matmul(Q,K.transpose(1,2)) #[B,J,J]
        scale = math.sqrt(Q.shape[-1])
        A = F.softmax(attn_logits/scale , dim=-1)

        # 图卷积
        agg = torch.matmul(A, x) # [B,J,C]

        #
        out = self.feature_proj(agg)
        res = self.residual_proj(x)
        out = out + res

        out = self.norm(out)
        out = self.act(out)
        return out # [B, J , out_channels]


class TemporalConv1D(nn.Module):
    def __init__(self,channel , kernel_size =9 , dropout=0.0):
        super(TemporalConv1D,self).__init__()
        padding = (kernel_size - 1) //2
        self.conv = nn.Conv2d(channel,channel,kernel_size=(kernel_size,1),padding=(padding,0))
        self.bn = nn.BatchNorm2d(channel)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        """
        x:[B,C,T,J]
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class AttentionGCN_STModel(nn.Module):
    def __init__(self,in_channel=3 , num_joints=25, num_person=2, num_class=120,
                 spatial_hidden=64,temporal_kernel=9 , dropout=0.2):
        super(AttentionGCN_STModel,self).__init__()
        self.num_person = num_person
        self.num_joints = num_joints

        self.spatial_gcn = nn.ModuleList(
            [AttentionAdjacencyGCNLayer(in_channel , spatial_hidden , num_joints) for _ in range(num_person)]
        )

        self.temporal = TemporalConv1D(spatial_hidden , kernel_size=temporal_kernel , dropout=dropout)

        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.cls = nn.Linear(spatial_hidden * num_person , num_class)

    def forward(self,x):
        """
        x : [B，C，T，P，J]
        """
        B,C,T,P,J = x.shape
        assert P == self.num_person and J == self.num_joints

        person_feats = []
        for p in range(P):
            xp = x[:,:,:,p,:] # [B,C,T,J]

            xt =xp.permute(0,2,3,1).contiguous() # [B,T,J,C]
            xt = xt.view(B*T,J,C)
            spatial_out = self.spatial_gcn[p](xt) # [B*T,J,spatial_hidden]
            spatial_out = spatial_out.view(B,T,J,-1)
            spatial_out = spatial_out.permute(0,3,1,2).contiguous() # [B,hidden,T,J]

            t_out = self.temporal(spatial_out)

            pooled = self.pool(t_out)
            pooled = pooled.view(B,-1)
            person_feats.append(pooled)

        feat = torch.cat(person_feats,dim=1)
        output = self.cls(feat)
        return output




if __name__ == '__main__':
    model = AttentionGCN_STModel(3,25,2,120)
    x = torch.randn(8,3,64,2,25)
    output= model(x)
    print(output.shape)


