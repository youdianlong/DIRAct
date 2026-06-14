from os.path import split
from PIL import Image
import torch
import random
from torch.utils.data import Dataset
import json
import numpy as np
import os
from torch.utils.data import DataLoader


class NTUDataset(Dataset):

    def __init__(self , data_path  , split ="xsub_train" , time_steps = 64 , max_num_people = 2 , is_detect=True):
        """
        split : 取值 xset_train , xset_val , xsub_train , xsub_val , xview_train , xview_val
        """

        self.data_path_skeleton = os.path.join(data_path , "data")

        self.data_path_rgb = os.path.join(data_path , "frames_person" if is_detect else "frames")
        self.data_path_label = os.path.join(data_path , "split")



        self.split = split
        self.max_num_people = max_num_people
        self.file_names = self.load_file_name_list(os.path.join(self.data_path_label, split+".txt" ))
        self.time_steps = time_steps

        self.is_detect = is_detect








    def load_file_name_list(self , path):
        """
        读取划分数据集文件，返回文件名列表
        :param path: 文件路径
        """
        with open(path, 'r') as f:
            file_names = [name.split('\n')[0] for name in f.readlines()]

        return file_names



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

    def load_data_rgb(self, subdir):
        """读取rgb数据"""
        subdir_path = os.path.join(self.data_path_rgb, subdir)

        # 确保只处理目录
        if not os.path.isdir(subdir_path):
            return

        images = []  # 存储当前子目录的图片数据
        img_files = sorted(os.listdir(subdir_path))  # 获取子目录下的图片文件并排序

        for img_file in img_files:
            img_path = os.path.join(subdir_path, img_file)

            # 确保只处理图片文件
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                with Image.open(img_path) as img:
                    img = img.resize((224, 224))
                    image_array = np.array(img, dtype=np.float32) / 255.0
                    images.append(image_array)  # 读取图片并保存数据
        while len(images) < 16:
            images.append(images[-1])

        images_array= np.array(images, dtype=np.float32)
        images_tensor = torch.from_numpy(images_array )
        return images_tensor


    # [B , C  , T , P , J ]
    def __getitem__(self, index):
        # [N , T , J , C]
        file_name , label , skeleton = self.load_data_skeleton(self.file_names[index])



        rgb = self.load_data_rgb(file_name).permute(3,0,1,2).contiguous()


        # 对skeleton数据随机采样
        P, T , J , C = skeleton.shape[0] , skeleton.shape[1] , skeleton.shape[2] ,  skeleton.shape[3]
        random_idx = random.sample(list(np.arange(T)) * 100, self.time_steps)
        random_idx.sort()
        skeleton = skeleton[: ,random_idx]



        # 转换skeleton为适合模型输入的格式 [C , T , P , J]
        skeleton = skeleton.reshape(C , -1 , P , J)

        # 统一每一帧的人数
        if (P > self.max_num_people):
            skeleton = skeleton[:,: ,  :self.max_num_people , :]
        if (P < self.max_num_people):
            # 创建填充数组
            padded_data = np.zeros((C , self.time_steps , self.max_num_people, J))
            padded_data[: , : ,:P , :] = skeleton
            skeleton = padded_data




        return file_name,skeleton,rgb,label


    def __len__(self):
        return len(self.file_names)



if __name__ == '__main__':
    data_path = r"/data1/lh/PyCharmProject/datasets/ntu120_3d"
    split = "train"

    dataset = NTUDataset(data_path, split,is_detect=True)

    dataloader = DataLoader(dataset, batch_size=1, shuffle=True , drop_last=True)


    for item in dataloader:
        print(item[2].shape)






