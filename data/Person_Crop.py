import os
import torch
from PIL import  Image

frame_save_path = r"/data1/lh/PyCharmProject/datasets/ntu120_3d/frames_person_"
frames_path = r"/data1/lh/PyCharmProject/datasets/ntu120_3d/frames"
human_class_id =0
imgs_dir_path = os.listdir(frames_path)



model = torch.hub.load('/data1/lh/PyCharmProject/Skmamba/detector/yolov5', "custom",path='/data1/lh/PyCharmProject/Skmamba/pretrained/yolov5x.pt', source="local")

for img_dir in imgs_dir_path:
    imgs = os.listdir(os.path.join(frames_path, img_dir))
    save_path = os.path.join(frame_save_path, img_dir)
    os.makedirs(save_path, exist_ok=True)
    for img_name in imgs:
        img_path = os.path.join(frames_path, img_dir, img_name)
        results = model(img_path)
        # 获取检测的详细信息
        for result in results.xyxy[0]:  # 结果格式为 [x_min, y_min, x_max, y_max, confidence, class]
            x_min, y_min, x_max, y_max, confidence, cls = result.tolist()
            # 检测人体（class id 为 0）
            if int(cls) == human_class_id and confidence > 0.7:
                # 裁剪人体区域
                with Image.open(img_path) as img:
                    cropped = img.crop((x_min, y_min, x_max, y_max))
                    img_save_path = os.path.join(save_path,  img_name)
                    cropped.save(img_save_path)
                    

            
    print(f"{img_dir} 检测裁剪完成")

