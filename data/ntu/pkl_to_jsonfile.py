import pickle
import os
import json
import numpy as np
file_path = r"/data1/lh/PyCharmProject/datasets/hmdb/hmdb51_2d.pkl"
output_dir = r"/data1/lh/PyCharmProject/datasets/hmdb"



# 检查并创建主目录
if not os.path.exists(output_dir):
    os.mkdir(output_dir)

# 创建 "split" 子目录
split_dir = os.path.join(output_dir, "split")
if not os.path.exists(split_dir):
    os.mkdir(split_dir)

# 创建 "data" 子目录
data_dir = os.path.join(output_dir, "data")
if not os.path.exists(data_dir):
    os.mkdir(data_dir)

with open(file_path, "rb") as f:
    data = pickle.load(f)

    split = data["split"]
    annotations = data["annotations"]

for k, v in split.items():

    with open(os.path.join(output_dir,"split" , k+".txt"), "w" , encoding="utf-8") as f:
        for i in v:
            f.write(i+".json"+"\n")
    print("split file create done")

def numpy_encoder(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()  # 将 ndarray 转换为列表
    raise TypeError(f"Type {type(obj)} not serializable")


for item in annotations:
    file_name = item["frame_dir"] + ".json"
    with open(os.path.join(output_dir , "data" ,file_name), "w" , encoding="utf-8") as f:
        json.dump(item, f , ensure_ascii=False , indent=4 ,default=numpy_encoder)
    print(f"annotation file {file_name} create done")
