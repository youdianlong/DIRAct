import os
import sys
sys.path.append("..")

#from Skmamba.data.tools import split_list_by_ratio
from tools import *
"""获取RGB 和 KeyPoints 交集数据， 保存为split"""


def list_intersection(list1, list2):
    """
    获取两个列表的交集（唯一性）。

    参数：
    - list1: 第一个列表
    - list2: 第二个列表

    返回：
    - 返回交集列表，元素唯一，顺序与 list1 保持一致。
    """
    return [item for item in list1 if item in list2]


def split_dataset(all_file_names , ratio=[0.8, 0.1, 0.1] , save_path = None):

    train_val_test = split_list_by_ratio(all_file_names,ratio)
    save_file_names= ["train.txt" , "test.txt" , "val.txt"]

    for i , list in enumerate(train_val_test):
        save_file_name = os.path.join(save_path , save_file_names[i]) if save_path is not None else  save_file_names[i]
        with open(save_file_name , 'w') as f:
            for item in list:
                f.write(str(item)+'\n')
            print(f"{save_file_names[i]}划分完毕，总数:{len(list)}")



rgb_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/frames"
kp_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/data"



rgb =  os.listdir((rgb_path))
keypoints =  [ item.split(".")[0] for item in  os.listdir((kp_path))]

inter =  list_intersection(rgb, keypoints)


save_path = r"/data1/lh/PyCharmProject/datasets/ntu120_3d/split"
split_dataset(inter , save_path=save_path)


