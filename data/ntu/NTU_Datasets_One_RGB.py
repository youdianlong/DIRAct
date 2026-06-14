from PIL import Image
import torch
from torch.utils.data import Dataset
import json
import numpy as np
import os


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



    def load_label(self , file_name):
        """
        读取数据集
        """

        with open(os.path.join(self.data_path_skeleton, file_name+".json"), 'r') as f:
            json_data = json.load(f)

        data_label= json_data['label']

        return  data_label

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
                    if self.is_detect:
                        img = img.resize((15, 45))
                    else:
                        img = img.resize((224, 224))
                    image_array = np.array(img, dtype=np.float32)
                    images.append(image_array)  # 读取图片并保存数据
        while len(images) < 16:
            mid_idx = len(images) // 2
            images.insert(mid_idx, images[mid_idx])

        images_array= np.array(images, dtype=np.float32)
        if self.is_detect:
            images_array = np.concatenate(images_array, axis=1)  # 按宽度方向拼接，结果 shape: [45, 240, 3]

        images_tensor = torch.from_numpy(images_array )
        return images_tensor


    # [B , C  , T , P , J ]
    def __getitem__(self, index):
        label = self.load_label(self.file_names[index])

        # [C,T , H , W]
        # [C,H,W]
        rgb = self.load_data_rgb(self.file_names[index])

        if self.is_detect:
            rgb = rgb.permute(2, 0, 1).contiguous()
        else:
            rgb = rgb.permute(3,0,1,2).contiguous()
            # [CT , H , W]
            rgb = rgb.reshape(-1,224,224)

        return rgb,label


    def __len__(self):
        return len(self.file_names)



if __name__ == '__main__':
    img_path = "/home/yang/data/datasets/ntu120_3d/frames_person_/S001C001P006R001A046/0000.jpg"
    with Image.open(img_path) as img:
        img = img.resize((14, 45))
        image_array = np.array(img, dtype=np.float32) / 255.0

    print(image_array.shape)




