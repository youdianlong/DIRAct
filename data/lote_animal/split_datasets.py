import random
import os
split_path = r"/data1/lh/PyCharmProject/datasets/lote_animal/split"

# 读取所有行
with open( os.path.join(split_path,"all_updated.txt"), "r", encoding="utf-8") as f:
    lines = f.readlines()

# 打乱顺序
random.shuffle(lines)

# 划分比例 8:2
split_idx = int(len(lines) * 0.4)
train_lines = lines[:split_idx]
test_lines = lines[split_idx:]


# 写入训练集
with open(os.path.join(split_path,"train_40.txt"), "w", encoding="utf-8") as f:
    f.writelines(train_lines)

# 写入测试集
with open(os.path.join(split_path,"test_60.txt"), "w", encoding="utf-8") as f:
    f.writelines(test_lines)

print(f"训练集样本数: {len(train_lines)}")
print(f"测试集样本数: {len(test_lines)}")
