import numpy as np
import cv2
import os

def split_list_by_ratio(filenames , ratios , is_random=True):
    """
    根据比例划分数据集
    :param filenames: 需要划分的列表
    :param ratios: 划分比例 [0.8,0.2]
    :param is_random: 是否随机划分
    :return: [[...] , [...] , ...] 划分后的列表
    """
    total_length = len(filenames)
    len_ratio = len(ratios)
    # 计算每个分割点
    split_points =[0]+  np.cumsum([np.round(r * total_length) for r in ratios] ,dtype=np.uint32).tolist() + [None]
    # 随机打乱列表
    shuffled_list = np.random.permutation(filenames).tolist() if is_random else filenames
    split_lists = []
    for i in range(len(split_points)-1):
        start_point = split_points[i]
        end_point = split_points[i+1]
        split_lists.append( shuffled_list[start_point: end_point] )



    return split_lists[:len_ratio]




def center_crop_with_cv2(image, crop_height, crop_width):
    """
    使用 cv2.getRectSubPix 对图像进行中心裁剪。

    参数：
    - image: 输入的图像（numpy array）。
    - crop_height: 裁剪后图像的高度。
    - crop_width: 裁剪后图像的宽度。

    返回：
    - 裁剪后的图像。
    """
    # 获取图像的高度和宽度
    height, width = image.shape[:2]

    # 计算图像的中心点
    center_x = width / 2
    center_y = height / 2

    # 使用 cv2.getRectSubPix 提取中心区域
    cropped_image = cv2.getRectSubPix(image, (crop_width, crop_height), (center_x, center_y))

    return cropped_image






def extract_frames(video_path, output_dir, num_segments, sample_per_segment , target_size=(480, 480)):
    """
    从视频中抽帧，分段后对中间段进行采样。

    参数：
    - video_path: 视频文件路径
    - output_dir: 保存抽取帧的文件夹
    - num_segments: 分段数量
    - sample_per_segment: 每段采样的帧数
    """


    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("无法打开视频文件")
        return

    # 获取视频属性
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    fps = cap.get(cv2.CAP_PROP_FPS)  # 帧率
    duration = frame_count / fps  # 视频时长

    print(f"视频总帧数: {frame_count}, 帧率: {fps}, 时长: {duration:.2f}秒")



    # 计算每段的帧数
    frames_per_segment = frame_count // num_segments

    # 对于帧数太少的视频拒绝采样
    if frames_per_segment == 0:
        print("视频帧数不足以完成采样！")
        return

    # 检查并创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 遍历中间段进行采样
    frame_idx = 0  # 当前帧索引
    saved_count = 0  # 已保存的帧数
    for segment in range(num_segments):
        # 跳过首尾段
        if segment == 0 or segment == num_segments - 1:
            frame_idx += frames_per_segment
            continue

        # 当前段的开始帧和结束帧
        start_frame = segment * frames_per_segment
        end_frame = start_frame + frames_per_segment

        # 计算采样间隔
        sample_interval = max(frames_per_segment // sample_per_segment, 1)

        # 采样当前段的帧
        for sample in range(sample_per_segment):
            target_frame = start_frame + sample * sample_interval
            if target_frame >= end_frame:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()


            """图像处理 """
            height, width = frame.shape[:2]
            crop_h_w = height if height < width else width
            frame = center_crop_with_cv2(frame, crop_h_w , crop_h_w)
            frame = cv2.resize(frame, target_size)

            """--------------"""

            if not ret:
                print(f"无法读取帧 {target_frame}")
                continue

            # 保存帧为图像文件
            output_path = os.path.join(output_dir, f"{saved_count:04d}.jpg")
            cv2.imwrite(output_path, frame)
            print(f"保存帧: {output_path}")
            saved_count += 1

    # 释放资源
    cap.release()
    print(f"完成！总共保存了 {saved_count} 帧。")


def load_file_name_list(path):
    """
    读取划分数据集文件，返回文件名列表
    :param path: 文件路径
    """
    with open(path, 'r') as f:
        file_names = [name.split('\n')[0] for name in f.readlines()]

    return file_names

if __name__ == '__main__':


    list = [1,2,34,45,123,345]
    ratio = [0.7 , 0.2]

    result = split_list_by_ratio(list, ratio)

    print(result)




