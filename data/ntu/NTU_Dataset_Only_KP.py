from PIL import Image
import torch
from torch.utils.data import Dataset
import json
import numpy as np
import os
import random


class NTUDataset(Dataset):

    def __init__(self , data_path  , split ="xsub_train" , time_steps = 64 , max_num_people = 2,
                 mask_ratio = 0
                 , is_detect=False , is_virtual = False ,
                 is_use_meta_label = False ):
        """
        split : 取值 xset_train , xset_val , xsub_train , xsub_val , xview_train , xview_val
        """
        self.mask_ratio = mask_ratio
        self.data_path_skeleton = os.path.join(data_path , "data")

        self.data_path_rgb = os.path.join(data_path , "frames_person" if is_detect else "frames")
        self.data_path_label = os.path.join(data_path , "split")

        self.split = split
        self.max_num_people = max_num_people
        self.file_names = self.load_file_name_list(os.path.join(self.data_path_label, split+".txt" ))
        self.time_steps = time_steps

        self.is_detect = is_detect
        # 使用虚拟节点
        self.is_virtual = is_virtual
        #使用元信息标签
        self.is_use_meta_label = is_use_meta_label








    def load_file_name_list(self , path):
        """
        读取划分数据集文件，返回文件名列表
        :param path: 文件路径
        """
        with open(path, 'r') as f:
            file_names = [name.split('\n')[0] for name in f.readlines()]

        return file_names



    def load_label(self , file_name):
        """
        读取数据集
        """

        with open(os.path.join(self.data_path_skeleton, file_name+'.json'), 'r') as f:
            json_data = json.load(f)

        data_label= json_data['label']

        return  data_label



    def load_data_skeleton(self , file_name):
        """
        读取数据集
        """

        with open(os.path.join(self.data_path_skeleton, file_name+".json"), 'r') as f:
            json_data = json.load(f)

        data_label= json_data['label']
        data_filename = json_data['frame_dir']
        # 统一数据格式 np.array
        data_skeletons = np.array(json_data['keypoint'])

        return data_filename , data_label , data_skeletons

    def split_mate_info(self, name):
        """
        | 元信息                 | 范围           | 类别数 |
        | ------------------- | ------------ | --- |
        | **Setup (S)**       | S001 \~ S017 | 17  |
        | **Camera (C)**      | C001 \~ C005 | 5   |
        | **Performer (P)**   | P001 \~ P106 | 106 |
        | **Replication (R)** | R001 \~ R003 | 3   |
        | **Action (A)**      | A001 \~ A120 | 120 |

        name: string, example 'S011C002P038R001A057'
        return: (setup_id, camera_id, performer_id)
        """
        # 提取数字部分
        setup_id = int(name[1:4])  # S011 -> 11
        camera_id = int(name[5:8])  # C002 -> 2
        performer_id = int(name[9:12])  # P038 -> 38
        return torch.tensor((setup_id, camera_id, performer_id))

    # [B , C  , T , P , J ]
    def __getitem__(self, index):
        # [N , T , J , C]
        file_name , label , skeleton = self.load_data_skeleton(self.file_names[index])

        # 对skeleton数据随机采样
        P, T , J , C = skeleton.shape[0] , skeleton.shape[1] , skeleton.shape[2] ,  skeleton.shape[3]
        random_idx = random.sample(list(np.arange(T)) * 100, self.time_steps)
        random_idx.sort()
        skeleton = skeleton[: ,random_idx]  # [P,64,J,C]

        #if self.split == "train":
            # 随机Mask一部分关键点
        num_mask = int(J * self.mask_ratio)
        mask_joints = np.random.choice(J, num_mask, replace=False)
        skeleton[:, :, mask_joints, :] = 0

        if self.is_virtual:
            # 生成虚拟节点
            virtual_node = np.mean(skeleton, axis=2, keepdims=True)  # [P, 64, 1, C]
            # 拼接
            skeleton = np.concatenate([skeleton, virtual_node], axis=2)  # [P, 64, J+1, C]


        if P<2:
            skeleton = np.concatenate([skeleton, skeleton], axis=0)
        skeleton = np.transpose(skeleton, [3, 1, 2,0 ])







        if self.is_use_meta_label:
            meta_label =  self.split_mate_info(file_name)

            return skeleton,label,meta_label

        return skeleton,label


    def __len__(self):
        return len(self.file_names)



if __name__ == '__main__':
    img_path = "/home/yang/data/datasets/ntu120_3d/frames_person_/S001C001P006R001A046/0000.jpg"
    with Image.open(img_path) as img:
        img = img.resize((14, 45))
        image_array = np.array(img, dtype=np.float32) / 255.0

    print(image_array.shape)








