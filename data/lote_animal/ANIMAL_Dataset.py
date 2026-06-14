from PIL import Image
import torch
from torch.utils.data import Dataset
import json
import numpy as np
import os


class ANIMALDataset(Dataset):

    def __init__(self , data_path  , split ="train" ,  is_detect=False, is_transformers_model=False):
        """
        split : 取值 train , val
        """


        self.data_path_rgb = os.path.join(data_path , "frames_person" if is_detect else "frames")
        self.data_path_label = os.path.join(data_path , "split")

        self.split = split

        self.file_names  , self.labels = self.load_filenames_and_label_list(os.path.join(self.data_path_label , self.split+".txt"))

        self.is_detect = is_detect
        self.is_transformers_model = is_transformers_model

    def load_filenames_and_label_list(self, path):
        """
        读取划分数据集文件，返回文件名列表和标签列表
        :param path: 文件路径
        :return: file_names, labels
        """
        file_names = []
        labels = []

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()  # 去掉换行符和多余空格
                if not line:
                    continue
                parts = line.split()  # 默认按空格分割
                if len(parts) >= 2:
                    file_names.append(parts[0])
                    labels.append(int(parts[1]))
                else:
                    print(f"⚠️ 警告：无法解析行 -> {line}")

        return file_names, labels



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
                        # img = img.resize((15, 45))
                        img = img.resize((56, 56))
                    else:
                        img = img.resize((56, 56))
                    image_array = np.array(img, dtype=np.float32)
                    images.append(image_array)  # 读取图片并保存数据
        while len(images) < 16:
            mid_idx = len(images) // 2
            images.insert(mid_idx, images[mid_idx])

        images_array= np.array(images, dtype=np.float32)
        # if self.is_detect:
        #     images_array = np.concatenate(images_array, axis=1)  # 按宽度方向拼接，结果 shape: [45, 240, 3]

        images_tensor = torch.from_numpy(images_array )
        return images_tensor



    # [B , C  , T , P , J ]
    def __getitem__(self, index):
        label = self.labels[index]
        file_name = self.file_names[index]

        # [C,T , H , W]
        # [C,H,W]
        rgb = self.load_data_rgb(self.file_names[index])
        try:

            if self.is_detect:
                    rgb = rgb.permute(3,0,1,2).contiguous()

            else: # T,H,W,C = rgb.shape
                if self.is_transformers_model:
                    rgb = rgb.permute(0,3,1,2).contiguous()  # [T,C,H,W]
                else:

                    rgb = rgb.permute(3, 0, 1, 2).contiguous() #[C,T,H,W]
        except AttributeError as e:
            print(f"警告：变量是 None，filename is {file_name}")
        # ✅ 确保 label 是 Tensor
        label = torch.tensor(label, dtype=torch.long)
        return rgb,label


    def __len__(self):
        return len(self.file_names)



if __name__ == '__main__':
    d= ANIMALDataset(r"D:\PyCharmProject\datasets\HMDB51","train" , is_transformers_model=True)
    r,l = d[300]
    r = r.cuda()
    l = l.cuda()
    print(r.shape)


