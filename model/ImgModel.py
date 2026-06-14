import torch
from torch import nn
from model.rgb_model import RGB_Model


class AttentionBlock(nn.Module):
    def __init__(self , in_channel , delta = 2):
        super(AttentionBlock,self).__init__()
        self.attention = nn.MultiheadAttention(in_channel , num_heads =8)
        self.MLP = nn.Sequential(
            nn.Linear(in_channel ,  int(in_channel * delta)) ,
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(int(in_channel * delta), in_channel),
        )

        self.norm1 = nn.LayerNorm(in_channel)
        self.norm2 = nn.LayerNorm(in_channel)



    def forward(self , x , key=None , value = None ):
        """
        输入 : x shape of [ T*P*J,B   , C ]
        输出 : shape of [ T*P*J ,B , C ]
        """
        key  = x if key is None else key
        value = x if value is None else value

        x = x + self.attention(x, key ,value)[0]

        x = self.norm1(x)

        x = x + self.MLP(x)

        return self.norm2(x)


class SKHead(nn.Module):
    def __init__(self , in_channel , num_class = 10 ):
        super(SKHead , self).__init__()

        self.cls = nn.Sequential(
            nn.Linear(in_channel, num_class),
        )

    # [L,B,C ]
    def forward(self , x):
        L,B , C = x.shape
        x = x.mean(dim = 0)
        output = self.cls(x)
        return output


class IMGModel(nn.Module):
    def __init__(self ,  hidden_channel=128, num_fusion_rgb_static = 3 , num_fusion_flow_static = 3, num_class=120 ):
        super(IMGModel, self).__init__()
        self.model_flow = RGB_Model(use_flow=True,use_static=False)
        self.model_rgb = RGB_Model(use_flow=False)

        self.fusion_rgb_static = nn.ModuleList(
            [ AttentionBlock(hidden_channel) for _ in range(num_fusion_rgb_static)]
        )

        self.fusion_flow_static = nn.ModuleList(
            [ AttentionBlock(hidden_channel) for _ in range(num_fusion_flow_static)]
        )

        self.head1 = SKHead(hidden_channel,num_class=num_class)
        self.head2 = SKHead(hidden_channel,num_class=num_class)




    # x: [B,C,T,H,W]
    def forward(self, x):

        feature_rgb,feature_static = self.model_rgb(x)
        feature_flow  =self.model_flow(x)

        # 融合rgb 和 static
        for block in self.fusion_rgb_static:
            feature_rgb = block(feature_rgb , feature_static , feature_static)

        for block in self.fusion_flow_static:
            feature_flow = block(feature_flow , feature_static , feature_static)

        output1 = self.head1(feature_rgb)
        output2 = self.head2(feature_flow)

        output = (output1+output2)/2

        return output


if __name__ == '__main__':
    img = torch.randn((2,3,16,224,224)).cuda()

    model = IMGModel().cuda()

    x = model(img)

    print(x.shape)




