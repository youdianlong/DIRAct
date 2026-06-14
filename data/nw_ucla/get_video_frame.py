import sys
sys.path.append("..")

import numpy as np
import os
from tools import *

"""将ucf101视频文件抽帧保存"""


video_subdir = r"D:\PyCharmProject\datasets\multiview_action_videos"
all_video_subdir_name =  os.listdir((video_subdir))
frames_output_path = r"D:\PyCharmProject\datasets\nw_ucla\frames"
all_video_annotation_path = r"D:\PyCharmProject\datasets\nw_ucla\split\all.txt"


match_ucf101_class_data = []
with open(all_video_annotation_path, "w", encoding="utf-8") as f:
    for i,video_dir_path in enumerate(all_video_subdir_name):
        print(f"开始对 {video_dir_path} 抽帧")
        all_video_names=  os.listdir((os.path.join(video_subdir , video_dir_path )))
        for video_name in all_video_names:
            video_path = os.path.join(video_subdir,video_dir_path , video_name)
            video_name = f"a_{i}"+video_name.split(".")[0]
            video_output_path = os.path.join(frames_output_path, video_name)
            extract_frames(video_path , video_output_path , 18   , 1 )
            f.writelines(f"{video_name} {i}\n")

