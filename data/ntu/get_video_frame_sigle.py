import sys
sys.path.append("..")
from tools import *

import numpy as np
import os
from tools import *

"""将ntu视频文件抽帧保存"""


video_subdir = "/data1/lh/PyCharmProject/datasets/ntu120_3d/videos/nturgb+d_rgb_s025/nturgb+d_rgb/S025C001P055R002A072_rgb.avi"
# all_video_names =  os.listdir((video_subdir))
output_path = "/data1/lh/PyCharmProject/datasets/ntu120_3d/frames/S025C001P055R002A072"

print(f"开始对 {video_subdir} 抽帧")
# for video_name in all_video_names:
# video_path = os.path.join(video_subdir, video_name)
# video_output_path = os.path.join(output_path, video_name.split("_")[0])
extract_frames(video_subdir , output_path , 18 , 1 )

