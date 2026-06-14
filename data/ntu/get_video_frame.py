import sys
sys.path.append("..")
from tools import *

import numpy as np
import os
from tools import *

"""将nw_ucla视频文件抽帧保存"""


video_subdir = "/data1/lh/PyCharmProject/datasets/ntu120_3d/videos"
all_video_subdir_name =  os.listdir((video_subdir))
all_video_subdir_name.remove("nturgb+d_rgb")
output_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/frames"

for video_dir_path in all_video_subdir_name:
    print(f"开始对 {video_dir_path} 抽帧")
    all_video_names=  os.listdir((os.path.join(video_subdir , video_dir_path , "nturgb+d_rgb")))
    for video_name in all_video_names:
        video_path = os.path.join(video_subdir,video_dir_path , "nturgb+d_rgb", video_name)
        video_output_path = os.path.join(output_path, video_name.split("_")[0])
        extract_frames(video_path , video_output_path , 18 , 1 )

