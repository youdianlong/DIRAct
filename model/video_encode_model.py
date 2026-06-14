import torch
import torch.nn as nn
from .dall_encoder import Encoder
from . import common
from .sk_lstm_model import Model as LSTM


class Head(nn.Module):
    def __init__(self , hidden_dim , num_class):
        super(Head,self).__init__()
        self.linear = nn.Linear(hidden_dim , num_class)

    def forward(self , x):
        """
        x : [B , L , C]
        """
        x = self.linear(x)

        return x

class Model(nn.Module):

    def __init__(self  , hidden_dim = 512 ,
                 num_blocks = 12 ,
                 num_heads = 8 ,
                 num_class=120,
                 sk_input_dim = 3 ,
                 num_points = 25,
                 sk_num_layer = 6,
                 num_fuse_layer = 2
                 ):
        super(Model,self).__init__()

        self.hidden_dim = hidden_dim
        # 图像编码器 dall-e
        self.encoder = Encoder(vocab_size=hidden_dim)



        # Encoder块
        self.blocks = nn.ModuleList([
            common.TransformerBlock(hidden_dim, common.Attention(hidden_dim,num_heads,dropout=0.5),0.5) for  i in range(num_fuse_layer)
        ])

        # 分类头
        self.head = Head(hidden_dim , num_class)

    def forward(self, key_points , video):
        """
        video : [B , C , L , W , H]
        key_points :  [B , C , L , num_point]
        """
        B , C  ,L ,W , H = video.shape
        # [B , L  , vocab_size]
        encoder_video = torch.zeros(B , L , self.hidden_dim).cuda()
        for i in range(B):
            imgs = video[i].permute(1,0,2,3)

            encoder_video[i] = self.encoder(imgs)

        for block in self.blocks:
            encoder_video = block(encoder_video)

        feature = encoder_video.mean(dim=1)
        output =  self.head(feature)
        return output,feature


if __name__ == '__main__':
    B = 2
    C = 3
    W = 224
    H =224
    v_L = 16
    k_L = 16
    num_points = 25


    video = torch.randn(B,C,v_L,W,H).cuda()
    key_points = torch.randn(B,C,k_L , num_points).cuda()

    model = Model().cuda()


    print(model(key_points,video)[0].shape)
    print(model(key_points,video)[1].shape)


