import torch

import torch.nn as nn

import torch
from common import *
import torch.nn as nn

class Model(nn.Module):
    def __init__(self ,input_dim=3,num_points=25 ,hidden_dim=512,num_layers = 6,
                 num_class=120):
        super(Model, self).__init__()
        self.lstm = nn.LSTM(input_dim*num_points, hidden_dim, num_layers, batch_first=True)

    def forward(self , x):
        """
            x: [B, C(3), L , num_points]
        """
        B, C , L , N  = x.shape


        x  = x.permute(0,2,1,3).reshape(B, L , -1)
        # x:[B,L,C]
        feature_lstm = self.lstm(x)[0]
        return feature_lstm


if __name__ == '__main__':
    B = 2
    C = 3
    W = 224
    H =224
    v_L = 16
    k_L = 16
    num_points = 25
    text_feature = torch.load("../label_embedding/ntu120_text_embeddings.pt").cuda()

    key_points = torch.randn(B,C,k_L , num_points).cuda()

    model = Model().cuda()
    feature = model(key_points)[-1]
    loss = torch.nn.MSELoss()

    print(loss(text_feature[[2,4]],feature))


