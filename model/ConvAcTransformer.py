#!/usr/bin/env python
import torch
from torch import nn, Tensor
from torchvision import models
import math
from torchvision.models.vision_transformer import Encoder

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from torchvision.models.vision_transformer import Encoder
from torchvision.models.resnet import ResNet18_Weights

class PatchEmbedding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 16):
        super(PatchEmbedding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model), requires_grad=True)

        frames = max_len + 1
        position = torch.arange(frames).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, frames, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

        # self.pe = nn.Parameter(torch.randn((1, frames, d_model)))
        # self.temp = nn.Parameter(torch.randn(1,max_len,d_model), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, n_frames, embedding_dim]
        """

        b, _, _ = x.shape

        # temp = self.temp.expand(b, -1, -1)
        # x = x * temp

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        x = x + self.pe  # [:, :x.size(1), :]
        return self.dropout(x)


class FeatureExtractor(nn.Module):
    def __init__(self, d_model: int, model_name: str, model_weights: str = 'DEFAULT'):
        super(FeatureExtractor, self).__init__()
        # assert model_name in ['efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l', 'resnet18', 'resnet50', 'inception_v3', 'wide_resnet50_2', 'wide_resnet101_2']
        self.model = getattr(models, model_name)(weights=None)

        if model_name in ['efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l']:
            self.model.classifier = nn.Linear(in_features=self.model.classifier[1].in_features, out_features=d_model)
        else:
            self.model.fc = nn.Linear(in_features=self.model.fc.in_features, out_features=d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, n_frames, channels, height, width]
        """
        b, f, _, _, _ = x.shape
        x = x.view(b * f, *x.size()[2:])
        x = self.model(x)
        x = x.view(b, f, *x.size()[1:])

        return x


class ConvAcTransformer(nn.Module):
    def __init__(self, d_model: int,
                 attention_heads: int,
                 num_layers: int,
                 num_classes: int,
                 num_frames: int,
                 feature_extractor_name: str):
        super(ConvAcTransformer, self).__init__()
        self.d_model = d_model
        self.feature_extractor_name = feature_extractor_name
        self.attention_heads = attention_heads
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.num_frames = num_frames

        self.feature_extract = FeatureExtractor(self.d_model, self.feature_extractor_name, model_weights='DEFAULT')
        self.patch_embed = PatchEmbedding(self.d_model)

        self.transformer_encoder = Encoder(seq_length=self.num_frames + 1,
                                           num_layers=self.num_layers,
                                           num_heads=self.attention_heads,
                                           hidden_dim=self.d_model,
                                           mlp_dim=self.d_model,
                                           dropout=0.1, attention_dropout=0.1)

        self.classification_head = nn.Linear(self.d_model, self.num_classes)

    # -------------------------------------------------------
    # ✅ 冻结除分类头外的所有参数
    # -------------------------------------------------------
    def freeze_backbone(self):
        for name, param in self.named_parameters():
            if "classification_head" not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        print("🧊 Backbone 已冻结，仅 classification_head 可训练")

    # -------------------------------------------------------
    # ✅ 更换分类头类别数，并重新初始化
    # -------------------------------------------------------
    def replace_class_head(self, new_num_classes: int):
        in_features = self.classification_head.in_features

        # 替换分类层
        self.classification_head = nn.Linear(in_features, new_num_classes)

        # Xavier 初始化
        nn.init.xavier_uniform_(self.classification_head.weight)
        nn.init.constant_(self.classification_head.bias, 0)

        print(f"🔄 分类头已更新为 {new_num_classes} 类，并重新初始化权重")

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, n_frames, channels, height, width]
        """
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        # extract features from all frames
        x = self.feature_extract(x)

        # apply patch embedding from ViT
        x = self.patch_embed(x)

        # ViT encoder
        x = self.transformer_encoder(x)

        # select first token/classifier token
        x = x[:, 0, :]

        # classification head
        x = self.classification_head(x)

        return x


if __name__ == '__main__':
    # test
    test_tensor = torch.randn(2, 3, 16, 56, 56, dtype=torch.float32)
    model = ConvAcTransformer(d_model=256, attention_heads=4, num_frames=16, num_layers=4, num_classes=10,
                              feature_extractor_name='resnet18')
    model = model
    out = model(test_tensor)
    print(out.size())
    diff = out.mean().backward()
    print("done")

