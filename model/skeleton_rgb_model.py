import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from torchvision.models.video import r3d_18


def calculate_padding_for_dilation(kernel_size, dilation=1):
    """
    Calculate the padding required to maintain the input shape after convolution.

    Args:
        kernel_size (tuple or int): Size of the convolution kernel (e.g., (3, 3, 3) for 3D, or 3 for 1D).
        dilation (tuple or int): Dilation factor (e.g., (2, 2, 2) for 3D, or 1 for no dilation).

    Returns:
        tuple: Padding values for each dimension.
    """
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,)
    if isinstance(dilation, int):
        dilation = (dilation,)

    # Ensure both are tuples of the same length
    if len(kernel_size) != len(dilation):
        raise ValueError("kernel_size and dilation must have the same number of dimensions.")

    # Calculate padding for each dimension
    padding = []
    for k, d in zip(kernel_size, dilation):
        pad = d * (k - 1) // 2
        padding.append(pad)

    return tuple(padding)

def cal_padding(kernel_size , stride=1 , ):
    """
    计算需要填充的padding
    """
    if isinstance(kernel_size, tuple)  :
        k_len = len(kernel_size)
        if(not isinstance(stride, tuple)):
            stride = tuple([stride  for i in range(k_len)])
        padding = []
        for i in range(k_len):
            padding.append( (kernel_size[i] - stride[i]) // 2 )

        padding = tuple(padding)
    else:
        padding = (kernel_size - stride) // 2

    return padding


def make_auto_padding_conv(conv , in_channel , out_channel, kernel_size , stride=1 ,groups=1 ):
    """
    创建卷积，根据参数自动设置padding，使得卷积后的特征图WH不变
    :param kernel_size: int or tuple , 值为奇数， 偶数会有点小问题
    :param stride : int or tuple, 固定为1
    """
    padding = cal_padding(kernel_size , stride)
    return conv(in_channel , out_channel , kernel_size , stride , padding=padding,groups=groups)


class RGB_Model(nn.Module):
    """处理RGB模态的Model"""
    def __init__(self ,  out_channel=64 , return_layer_name=['layer4']):
        super(RGB_Model, self).__init__()
        self.model = r3d_18(pretrained=True)
        self.out_channel = out_channel
        del self.model.fc
        self.return_layers = return_layer_name if return_layer_name else ['layer1', 'layer2', 'layer3', 'layer4']
        self.intermediate_outputs = {}

        self.projection_conv_1 = nn.Sequential(
            nn.Conv3d(64 , out_channel , kernel_size=4, stride=4, padding=0)  ,
            nn.BatchNorm3d(out_channel),
            nn.GELU()
        )

        self.projection_conv_2 = nn.Sequential(
            nn.Conv3d(128 , out_channel , kernel_size=2, stride=2, padding=0)  ,
            nn.BatchNorm3d(out_channel),
            nn.GELU()
        )
        self.projection_conv_3 = nn.Sequential(
            nn.Conv3d(256 , out_channel , kernel_size=1, stride=1, padding=0)  ,
            nn.BatchNorm3d(out_channel),
            nn.GELU()
        )
        self.projection_conv_4 = nn.Sequential(
            nn.Conv3d(512 , out_channel , kernel_size=1, stride=1, padding=0)  ,
            nn.BatchNorm3d(out_channel),
            nn.GELU()
        )

        self.projection_conv = nn.ModuleList([self.projection_conv_1,self.projection_conv_2,self.projection_conv_3,self.projection_conv_4])


        # self.projection_ff = nn.Sequential(
        #     nn.Linear(128 , 64),
        #     nn.LayerNorm(64),
        #     nn.ReLU()
        # )


    def forward(self, x):
        x = x.to(torch.float32)
        """前向传播，返回最后输出和中间层特征。"""

        middle_output = []

        x1 = self.model.stem(x)

        x2 = self.model.layer1(x1) # [B(1) , channel(64), T(16) , W(112) , H(112)]
        middle_output.append(x2)

        x3 = self.model.layer2(x2) # [B(1) , channel(128), T(8) , W(56) , H(56)]
        middle_output.append(x3)

        x4 = self.model.layer3(x3) # [B(1) , channel(256), T(4) , W(28) , H(28)]
        middle_output.append(x4)

        x5 = self.model.layer4(x4) # [B(1) , channel(512), T(2) , W(14) , H(14)]
        middle_output.append(x5)

        B, C ,T , W , H = x4.shape

        output = []
        for i , projection in enumerate(self.projection_conv):
            output.append(
                projection(middle_output[i]).view(B , self.out_channel , -1).permute(2, 0,1)
                          )


        return output

        # # [B, C , T , W ,H]
        # last_output =  self.projection_conv(x5)
        # B, C ,T , W , H = last_output.shape
        # # [T * W *H,B ,  C]
        # last_output = last_output.view(B , C , -1).permute(2, 0,1).contiguous()
        # # [T * W *H,B ,  C]
        # last_output = self.projection_ff(last_output)
        #
        # return last_output



class SkeletonProjection(nn.Module):
    """
    将关键点特征投射到高维空
    """
    def __init__(self , in_channel=3, out_channel=64 , ratio =2 ):
        super(SkeletonProjection , self).__init__()
        hidden_dim = out_channel * int(ratio)

        self.projection = nn.ModuleList()
        self.projection.append( nn.Linear(in_channel , hidden_dim , bias=False)  )
        self.projection.append( nn.GELU()  )
        self.projection.append(  nn.Linear(hidden_dim , hidden_dim , bias=False)  )
        self.projection.append( nn.GELU()  )
        self.projection.append( nn.Linear(hidden_dim , out_channel)  )




    # x : [B , C , T , P , J ]
    def forward(self,x):
        B, C, T, P, J = x.shape
        x = x.permute(0,2,3,4,1).contiguous().view(B , -1 , C)
        for layer  in self.projection:
            x = layer(x)

        x = x.permute(0,2,1).contiguous().view(B,-1 , T , P , J)
        return x


class MergeBlock(nn.Module):
    def __init__(self , in_channel , out_channel ,
                 kernel_size = (5,1,5) ,):
        super(MergeBlock,self).__init__()
        self.merge = nn.Sequential(
            # DeformConvPack_d(in_channel , in_channel , time_spatial_kernel_size , stride=1,padding=cal_padding(time_spatial_kernel_size, stride=1 ) ,dimension="TW"),

            nn.Conv3d(in_channel*3, out_channel, kernel_size, stride=1,
                      padding=cal_padding(kernel_size, stride=1)),
            nn.BatchNorm3d(out_channel),
            nn.GELU()
        )




    # conv_input: [B , C , T , P , J]
    # mamba_iput : list of [B , T*P*J , C ]
    def forward(self,conv_input , mamba_input):
        B, C, T, P, J = conv_input.shape


        # [B , T*P*J , C ]
        # conv_input = conv_input.view(B, C, -1).permute(0, 2, 1)

        mamba_input = [ item.permute(0,2,1).contiguous().view(B,C,T,P,J) for item in mamba_input]

        mamba_input.append(conv_input)

        # [B, 3*C, T, P, J]
        merge_input = torch.concat(mamba_input, dim = 1)


        #  [T*P*J ,[B , C ]
        output = self.merge(merge_input).view(B, C , -1).permute(0,2,1)



        return output








class SKHead(nn.Module):
    def __init__(self , in_channel , num_class = 10 ):
        super(SKHead , self).__init__()

        self.cls = nn.Sequential(
            nn.Linear(in_channel, num_class),
        )

    # [B , C , T , P , J ]
    def forward(self , x):
        L,B , C = x.shape
        x = x.mean(dim = 0)
        output = self.cls(x)
        return output


class SKConvBlock_Four_P(nn.Module):
    def __init__(self, in_channel , out_channel ,
                 spatial_kernel_size=(1,1,5),
                 time_kernel_size=(5,1,1),
                 time_spatial_kernel_size=(5,1,5),
                 ):
        super(SKConvBlock_Four_P, self).__init__()

        # stage1
        self.norm1 = nn.BatchNorm3d(in_channel)
        self.dwConv1 = nn.Sequential(
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (3, 1, 3), groups=in_channel),
            nn.BatchNorm3d(in_channel),
            nn.GELU(),
        )
        # self.dwConv1 = make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel )
        # self.norm1_1 = nn.BatchNorm3d(in_channel)
        # self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(0.5)


        # stage2
        self.norm2 = nn.BatchNorm3d(in_channel)
        self.stage2_1 = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=cal_padding(time_kernel_size , stride=1 )) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=cal_padding(spatial_kernel_size, stride=1 )) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )

        self.stage2_2 = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=calculate_padding_for_dilation(time_kernel_size , (2,1,1)) , dilation=(2,1,1)) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=calculate_padding_for_dilation(spatial_kernel_size , (2,1,1)) ,dilation=(2,1,1)) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )



        self.stage2_3 = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=calculate_padding_for_dilation(time_kernel_size , (1,1,2)) , dilation=(1,1,2)) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=calculate_padding_for_dilation(spatial_kernel_size , (1,1,2)) ,dilation=(1,1,2)) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )

        self.stage2_4 = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=calculate_padding_for_dilation(time_kernel_size , (2,1,2)) , dilation=(2,1,2)) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=calculate_padding_for_dilation(spatial_kernel_size , (2,1,2)) ,dilation=(2,1,2)) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )


        # self.stage2_projection= nn.Sequential(
        #     nn.Conv3d(5 * in_channel, 3 * in_channel, (1, 1, 1), stride=1, ),
        #     nn.BatchNorm3d(3 * in_channel),
        #     nn.Dropout(0.2),
        #     nn.Conv3d(3*in_channel, in_channel, (1, 1, 1), stride=1, ),
        #     nn.BatchNorm3d(in_channel),
        #     nn.Dropout(0.3),
        # )

        self.stage2_projection = nn.Conv3d(4*in_channel,in_channel , (1,1,1) , stride=1,)
        self.stage2_dropout = nn.Dropout(0.5)


        # stage3
        self.norm3 = nn.BatchNorm3d(in_channel)
        self.stage3 = nn.Sequential(
            nn.Conv3d(in_channel , in_channel , time_spatial_kernel_size , stride=1,padding=cal_padding(time_spatial_kernel_size, stride=1 )),
            nn.BatchNorm3d(in_channel),
            nn.GELU()
        )

        self.drop3 = nn.Dropout(0.5)





    # x： [B , C , T , P , J ]
    def forward(self, x):
        # stage1
        x = self.norm1(x)
        x1 =self.dwConv1(x) + x   #  [B , C , T , P , J ]
        x1 = self.drop1(x1)

        # stage2
        x2 = self.norm2(x1) # [B , C , T , P , J ]



        # [B , C , T , P , J ]
        x2_1 = self.stage2_1(x2)
        x2_2 = self.stage2_2(x2)
        x2_3 = self.stage2_3(x2)
        x2_4 = self.stage2_4(x2)

        # [B , 2*C , T , P , J ]
        x2_ = torch.concat([ x2_1, x2_2,x2_3,x2_4], dim = 1)

        x2 = self.stage2_projection(x2_) + x2

        x2 = self.stage2_dropout(x2)

        # stage3
        x3 = self.norm3(x2)
        x3 = self.stage3(x3) + x3
        x3 = self.stage3(x3)

        #  [B , C , T , P , J ]
        return x3


class SKConvBlock(nn.Module):
    def __init__(self, in_channel , out_channel ,
                 spatial_kernel_size=(1,1,5),
                 time_kernel_size=(5,1,1),
                 time_spatial_kernel_size=(5,1,5),
                 ):
        super(SKConvBlock, self).__init__()

        # stage1
        self.norm1 = nn.BatchNorm3d(in_channel)
        self.dwConv1 = make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel )
        self.drop1 = nn.Dropout(0.5)


        # stage2
        self.norm2 = nn.BatchNorm3d(in_channel)
        self.stage2_local = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=cal_padding(time_kernel_size , stride=1 )) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=cal_padding(spatial_kernel_size, stride=1 )) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )


        self.stage2_global = nn.Sequential(
            # 时间维度

            nn.Conv3d(in_channel , in_channel , time_kernel_size , stride=1,
                             padding=(2,0,2) , dilation=(2,1,2)) ,



            make_auto_padding_conv(nn.Conv3d , in_channel , in_channel , (3,1,3) , groups=in_channel ),

            # 空间维度

            nn.Conv3d(in_channel, in_channel, spatial_kernel_size, stride=1,
                         padding=(2,0,2) ,dilation=(2,1,2)) ,
            nn.BatchNorm3d(in_channel),

            nn.GELU(),
            make_auto_padding_conv(nn.Conv3d, in_channel, in_channel, (1, 1, 1), groups=in_channel)
        )


        self.stage2_projection = nn.Conv3d(in_channel*2, in_channel , (1,1,1) , stride=1,)
        self.stage2_dropout = nn.Dropout(0.5)





        # stage3
        self.norm3 = nn.BatchNorm3d(in_channel)
        self.stage3 = nn.Sequential(
            nn.Conv3d(in_channel , in_channel , time_spatial_kernel_size , stride=1,padding=cal_padding(time_spatial_kernel_size, stride=1 )),
            nn.BatchNorm3d(in_channel),
            nn.GELU()
        )

        self.drop3 = nn.Dropout(0.5)





    # x： [B , C , T , P , J ]
    def forward(self, x):
        # stage1
        x = self.norm1(x)
        x1 =self.drop1(self.dwConv1(x)) + x   #  [B , C , T , P , J ]

        # stage2
        x2 = self.norm2(x1) # [B , C , T , P , J ]

        # [B , C , T , P , J ]
        x2_local = self.stage2_local(x2)
        x2_global = self.stage2_global(x2)

        # [B , 2*C , T , P , J ]
        x2_ = torch.concat([x2_local, x2_global], dim = 1)



        x2 = self.stage2_projection(x2_) + x2
        x2 = self.stage2_dropout(x2)

        # stage3
        x3 = self.norm3(x2)
        x3 = self.stage3(x3) + x3
        x3 = self.drop3(x3)

        #  [B , C , T , P , J ]
        return x3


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



    def forward(self , x):
        """
        输入 : x shape of [B , T*P*J  , C ]
        输出 : shape of [B , T*P*J  , C ]
        """

        x = x + self.attention(x, x ,x)[0]

        x = self.norm1(x)

        x = x + self.MLP(x)

        return self.norm2(x)



class AttnLayer(nn.Module):
    def __init__(self , in_channel , num_layer = [16,] , delta = 2):

        super(AttnLayer, self).__init__()


        self.attn_layer = nn.ModuleList(
            [AttentionBlock(in_channel) for _ in range(num_layer[0])]
        )


    # x : [B ,C , T , P , J]
    def forward(self , x):
        B ,C , T , P , J = x.shape
        # [T*P*J ,B ,  C ]
        x = x.view(B , C  , -1).permute(2,0,1)
        for attn in self.attn_layer:
            x = attn(x)

        # [T*P*J ,B ,  C ]
        return x



class MambaBlock(nn.Module):
    def __init__(self , d_model , d_conv=4 , d_state=16 , num_block=[8 ,8]):
        super(MambaBlock, self).__init__()

        self.num_block = num_block

        # 正向
        self.mambalayer = nn.ModuleList(
            [ Mamba(d_model , d_state , d_conv ) for _ in range(num_block[0])]
        )

        # 反向
        self.mambalayer_flip = nn.ModuleList(
            [ Mamba(d_model , d_state , d_conv ) for _ in range(num_block[1])]
        )

        self.norm1 = nn.LayerNorm(d_model)


    # x : [B ,C , T , P , J]

    def forward(self , x):

        output = []

        B ,C , T , P , J = x.shape
        # [B , T*P*J , C ]
        x = x.view(B , C  , -1).permute(0,2,1)

        x = self.norm1(x)

        input = x.clone()

        x_flip = x.flip([1])
        ori_x_flip = x_flip.clone()

        for mamba in self.mambalayer:
            x = mamba(x) + input
            # [B , T*P*J , C ]
            x = self.norm1(x)

        output.append(x)


        if self.num_block[1] !=0:
            for mamba in self.mambalayer_flip:
                x_flip = mamba(x_flip)+ori_x_flip
                # [B , T*P*J , C ]
                x_flip = self.norm1(x_flip)


        output.append(x_flip)




        return output



class SKmodel(nn.Module):


    def __init__(self , in_channel=3 , hidden_dim=64  , num_frames = 64 , num_joints=20 ,
                 num_block_skc_layers=[1,0], num_block_mamba_layer = [64,64],
                 num_block_attn_layer = [16 , ],
                 delta=2 , num_class=11):
        super(SKmodel , self).__init__()

        # ------ Keypoints 模态处理 ----------#
        self.projection = SkeletonProjection(in_channel, hidden_dim  , 2)


        self.spatial_embedding = nn.Parameter(torch.zeros(1 , hidden_dim, num_frames ,  1 , num_joints))
        trunc_normal_(self.spatial_embedding , std=0.02)


        self.skc_layer_1 = nn.ModuleList(
            [ SKConvBlock(hidden_dim , hidden_dim ) for _ in range(num_block_skc_layers[0])]
        )

        self.attn_layer = AttnLayer(hidden_dim, num_block_attn_layer)


        # ------RGB模态处理 ----------#
        self.RGB_Model = RGB_Model(out_channel=hidden_dim , return_layer_name=["layer4"])

        self.fuse = nn.ModuleList(
            [nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8),
             nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8),
             nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8),
             nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8),
             ]
        )

        self.head = SKHead(hidden_dim  , num_class)



    # x : [B , C , T , P , J ]
    def forward(self, x , imgs):
        x = x.to(torch.float32)
        x = self.projection(x)
        # [B , C , T , P , J ]
        x = x + self.spatial_embedding

        for block in self.skc_layer_1:
            x = block(x)


        # [ T*P*J ,B , C]
        x = self.attn_layer(x)

        # [L ,B , C]
        imgs_feature_list = self.RGB_Model(imgs)

        for i ,fuse in enumerate(self.fuse):
            x = fuse(x, imgs_feature_list[i],imgs_feature_list[i])[0]

        output =  self.head(x)

        return output


if __name__ == '__main__':
    from torchvision.models.video import mvit, MViT_V1_B_Weights

    x = torch.randn((1,3,64 ,1 ,20)).cuda()
    m = SKmodel().cuda()
    img = torch.randn((1,3,16 ,224 ,224)).cuda()
    r= RGB_Model().cuda()
    x=  m(x,img)

    print(x.shape)
