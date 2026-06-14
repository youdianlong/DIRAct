
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim import AdamW
import argparse
import time
from datetime import datetime
import os
from util.Loss import *
from util.SGP import *
import torchvision.models.video as video_models
# ✅ 新版 Accelerate 推荐的同步方式
from torch import distributed as dist
from data.nw_ucla.UCLA_Datasets import  UCLADataset
from data.ucf101.UCF_Datasets import UCFDataset
from data.ntu.NTU_Dataset import NTUDataset
from data.hmdb.HMDB_Dataset import HMDBDataset
from data.lote_animal.ANIMAL_Dataset import ANIMALDataset
from data.kinetics.Kinetics_Datasets import KineticsDataset
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm import tqdm


def get_parser():
    parser = argparse.ArgumentParser(description='SKMamba : YiHen Create')
    parser.add_argument('--work-dir', default='/data1/lh/PyCharmProject/datasets/skmamba_output', help='the work folder for storing results')
    parser.add_argument('--device', default='device:0', help='the work folder for storing results')

    """模型参数路径"""
    parser.add_argument("--model_config_path" , default=None , type=str)

    """对比模型训练设置"""
    parser.add_argument("--is_compared_model" ,  action="store_true", default=False,help="if enable other model for compare")
    parser.add_argument("--compared_model" ,  type=str, default="r3d_18")
    parser.add_argument("--is_transformers_model" ,  action="store_true", default=False)

    """数据集设置"""
    parser.add_argument("--dataset-type" , default="NTU"  ,help="select  NTU 、 NW-UCLA、HMDB")
    parser.add_argument("--data_path" , default=r"/data1/lh/PyCharmProject/datasets/ntu120_3d")
    parser.add_argument("--split" , default="xsub_train", )
    parser.add_argument("--mask_ratio", default=0, type=float)

    parser.add_argument("--is_detect", action="store_true", default=False, help="if use detect")
    parser.add_argument("--is_virtual", action="store_true", default=False, help="if use vitual node")
    parser.add_argument("--is_use_meta_label", action="store_true", default=False, help="")



    """训练设置"""
    parser.add_argument("--batch_size" , default=32, type=int)
    parser.add_argument("--lr" , default=0.001, type=float)
    parser.add_argument("--min_lr" , default=0.00001, type=float)
    parser.add_argument("--lr_period" , default=60, type=int)
    parser.add_argument("--epoch" , default=500, type=int)
    parser.add_argument("--is_resume" , action="store_true" , default=False , help = "if use resume")
    parser.add_argument("--resume_path" , default=r"D:\PycharmProject\Skmamba\output\2024-12-22_22-24-28_best.pth", help="resume model weight path , ")
    parser.add_argument("--is_sgp" , action="store_true" , default=False , help = "是否开启梯度随机扰动")
    parser.add_argument("--sgp_alpha" , default=0.001, type=float)
    parser.add_argument("--sgp_window" , default=100, type=int)
    parser.add_argument("--sgp_factor" , default=0.1, type=float)
    parser.add_argument("--sgp_decay" , action="store_true" , default=False )
    parser.add_argument("--is_generate" , action="store_true" , default=False )
    parser.add_argument("--generate_resume" , action="store_true" , default=False )
    parser.add_argument("--generate_num_class" , default=100, type=int)
    parser.add_argument("--generate_other_num_class" , default=100, type=int)


    """测试设置"""
    parser.add_argument("--test_split" , default="xsub_val")


    """验证设置"""
    parser.add_argument("--val_split" , default="xsub_val" ,help="no val dataset , set no")

    """DDP设置"""
    parser.add_argument("--is_ddp" ,action="store_true" , default=True , help = "if use DDP")
    parser.add_argument("--num_workers", default=2, type=int, )

    return parser



def create_dataloader(args , split):
    data_path = args.data_path
    batch_size = args.batch_size
    num_workers = args.num_workers
    if args.dataset_type == "UCLA":
        datasets = UCLADataset(data_path,split,is_transformers_model=args.is_transformers_model)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=False ,drop_last=True)
    elif args.dataset_type == "NTU":
        datasets = NTUDataset(data_path, split,is_detect = args.is_detect,is_transformers_model=args.is_transformers_model)
        dataloader = DataLoader(datasets, batch_size=batch_size, shuffle=True ,drop_last=False , num_workers=num_workers)
    elif args.dataset_type == "HMDB":
        datasets = HMDBDataset(data_path,split,is_transformers_model=args.is_transformers_model)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=False ,drop_last=True)
    elif args.dataset_type == "UCF101":
        datasets = UCFDataset(data_path,split,is_transformers_model=args.is_transformers_model)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=False ,drop_last=True)
    elif args.dataset_type == "Animal":
        datasets = ANIMALDataset(data_path,split,is_transformers_model=args.is_transformers_model)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=False)
    return dataloader


def val_model(args, model ,dataloader , log_file, current_time, local_rank, type="Test"  ,best_val_acc = 0.0 , accelerator=None):
    best_model_name = current_time + "_best.pth"
    best_model_path = os.path.join(args.work_dir, best_model_name)
    if type=="Test":
        pass
    model.eval()  # 切换到评估模式

    correct = torch.tensor(0.0, device=accelerator.device)
    total = torch.tensor(0.0, device=accelerator.device)

    with torch.no_grad():
        test_start = time.time()
        progressbar = tqdm(dataloader, desc=f"Val Starting", unit="batch")

        for i,  data  in enumerate(progressbar):
            if args.is_use_meta_label:
                imgs, labels, meta_labels = data
                imgs, labels, meta_labels =  imgs.cuda(), labels.cuda(), meta_labels.cuda()
            else:
                imgs, labels = data
                imgs, labels = imgs.cuda(), labels.cuda()
            if args.is_transformers_model:
                outputs = model(imgs)["logits"]
            else:
                outputs  = model(imgs)

            outputs = outputs[0] if isinstance(outputs, tuple) else outputs

            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum()

        # ======================================================================
        # gather data from multi-gpus (used when in ddp mode)
        if accelerator is not None:
            correct = accelerator.reduce(correct, reduction="sum")
            total = accelerator.reduce(total, reduction="sum")
        # ======================================================================
        test_end = time.time()

    test_accuracy = 100 * correct.item() / total.item()

    result = f"{type} Accuracy: {test_accuracy:.2f}% , Time: {test_end-test_start:.2f}s"
    accelerator.wait_for_everyone()
    if accelerator.is_local_main_process:

        # 记录日志
        with open(log_file, 'a') as f:
            f.write(result + "\n")
        print(result)

        # 保存当前最好的模型
        if type == "Val" and  test_accuracy > best_val_acc:
            best_val_acc = test_accuracy
            unwrapped = accelerator.unwrap_model(model)
            accelerator.save(unwrapped.state_dict(), best_model_path)
            # torch.save(model.state_dict(), best_model_path)
            print(f"已保存当前Val ACC {best_val_acc:.2f}%  最高模型")

        print()


    return result , best_val_acc,test_accuracy


def init_log_file(args):
    # 创建输入目录
    if not os.path.exists(args.work_dir):
        os.makedirs(args.work_dir)

    # 初始化日志文件
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(args.work_dir, f'training_log_{current_time}.txt')

    with open(log_file, 'w') as f:
        f.write("Training Log\n")
        f.write("===============\n")
        f.write("Train Arguments:\n")
        for key, value in vars(args).items():  # 使用 vars() 将 Namespace 转换为字典
            f.write(f"{key}: {value}\n")
        f.write("\n")

    return log_file ,current_time


def freeze_backbone_and_update_class_head(model, model_name, num_classes,generate_resume):
    # =========================
    # 1. 替换分类头
    # =========================
    if model_name == 'r3d_18':

        if not generate_resume:
            # resnet3d 系列的分类头是 model.fc
            model.fc = nn.Linear(model.fc.in_features, num_classes)

        # 分类头参数名
        head_params = ["fc"]

    elif model_name == 'swin3d_b':
        if not generate_resume:
            # Swin3D 系列分类头通常是 model.head
            model.head = nn.Linear(model.head.in_features, num_classes)
        head_params = ["head"]

    elif model_name == 'mc3_18':
        if not generate_resume:
            # mc3_18 也是 ResNet-like 结构
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_params = ["fc"]

    elif model_name == "slow_r50":
        if not generate_resume:
            # slow_r50 分类头通常是 blocks[5].proj
            model.blocks[5].proj = nn.Linear(2048, num_classes)
        head_params = ["blocks.5.proj"]

    elif model_name == "timesformer":
        if not generate_resume:
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        head_params = ["classifier"]
    elif model_name == "videomae":
        if not generate_resume:
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        head_params = ["classifier"]
    elif model_name == "vivit":
        if not generate_resume:
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        head_params = ["classifier"]
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    # =========================
    # 2. 冻结所有参数
    # =========================
    for param in model.parameters():
        param.requires_grad = False

    # =========================
    # 3. 只解冻分类头参数
    # =========================
    for name, param in model.named_parameters():
        for hp in head_params:
            if name.startswith(hp):
                param.requires_grad = True
                break

    print("Trainable parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print("  ✓", name)

    return model

def create_model(args,dataloader, dataloader_val,dataloader_test):
    # 创建模型
    if args.is_compared_model:
        num_class = args.generate_num_class if not args.generate_resume else args.generate_other_num_class
        model = load_model_from_other(args.compared_model,num_class).to("cuda")
    else:
        model = load_model_from_config(args.model_config_path).cuda()

    # 加载上次训练权重
    if args.is_resume:
        model = load_model(model,args.resume_path)


    if args.is_generate:
        if args.is_compared_model:
            model = freeze_backbone_and_update_class_head(model,args.compared_model,args.generate_other_num_class,args.generate_resume)
        else:
            model.replace_class_head(args.generate_other_num_class)
            model.freeze_backbone()


    criterions = {
        "LinearAdaptiveCrossEntropyLoss" : LinearAdaptiveCrossEntropyLoss(reduction='mean'),
        "CrossEntropyLoss" : nn.CrossEntropyLoss(reduction='mean'),
        "MSELoss": nn.MSELoss(),
        "FocalLoss": FocalLoss(),
        "LabelSmoothingCrossEntropyLoss": LabelSmoothingCrossEntropyLoss(num_classes=120,reduction='mean'),
        "SupConLoss": SupConLoss(),
    }


    if args.is_generate:
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, weight_decay=1e-2
        )
    else:
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)  # 1e-5 1e-4
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.lr_period, eta_min=args.min_lr)

    #scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, verbose=True,factor=0.5)

    # 余弦退火并支持周期性重启，适合循环性任务
    # scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=1, eta_min=args.min_lr)

    local_rank = 0
    accelerator = None
    if args.is_ddp:
        # ======================================================================
        # initialize accelerator and auto move data/model to accelerator.device
        # set_seed(42)
        accelerator = Accelerator(mixed_precision="no",
        )
        accelerator.print(f'device {str(accelerator.device)} is used!')
        # Send everything through `accelerator.prepare`
        dataloader, dataloader_val,dataloader_test, model, optimizer,scheduler = accelerator.prepare(
            dataloader, dataloader_val,dataloader_test, model, optimizer ,scheduler
        )
        local_rank = accelerator.process_index
        # ======================================================================


    return dataloader , dataloader_val,dataloader_test, model , optimizer , criterions ,scheduler , accelerator,local_rank

def count_model_params(model: nn.Module, verbose: bool = False ,local_rank: int = 0
                       , log_file: str = None):
    """
    统计 PyTorch 模型的参数量

    Args:
        model (nn.Module): PyTorch 模型
        verbose (bool): 是否打印每层参数量

    Returns:
        total_params (int): 总参数量
        trainable_params (int): 可训练参数量
    """
    total_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params
        if verbose:
            print(f"{name}: {num_params} 参数 ({'可训练' if param.requires_grad else '冻结'})")
    total_params_result = f"总参数量: {total_params:,}"
    trainable_params_result = f"可训练参数量: {trainable_params:,}"

    print(total_params_result)
    print(trainable_params_result)

    # 记录日志
    if local_rank == 0:
        with open(log_file, 'a') as f:
            f.write(total_params_result + "\n")
            f.write(trainable_params_result + "\n")

    return total_params, trainable_params


def load_model(model, weight_path):
    # 加载权重
    state_dict = torch.load(weight_path)
    print(f"state_dict 键值对数量：{len(state_dict.keys())}")

    model_dict = model.state_dict()
    print(f"模型键值对数量：{len(model_dict.keys())}")

    # 判断权重是否带 "module." 前缀
    has_module_prefix = list(state_dict.keys())[0].startswith("module.")
    new_state_dict = {}

    # 去掉或补上 "module."
    for k, v in state_dict.items():
        if has_module_prefix:
            new_key = k[7:] if k.startswith("module.") else k
        else:
            new_key = f"module.{k}" if f"module.{k}" in model_dict else k
        new_state_dict[new_key] = v

    # 匹配统计
    matched, missing = 0, []
    for key in model_dict.keys():
        if key in new_state_dict:
            matched += 1
        else:
            missing.append(key)

    print(f"✅ 匹配成功数量：{matched}")
    if missing:
        print(f"⚠️ 模型中未匹配的 key 数量：{len(missing)}，如：{missing[:5]}")

    # 加载权重
    model.load_state_dict(new_state_dict, strict=False)
    print("✅ 权重加载完成")

    return model



def train(args, dataloader, dataloader_val,dataloader_test, model, optimizer, criterions, scheduler, local_rank , log_file ,current_time,accelerator=None):
    # 开启SGP
    if args.is_sgp:
        sgp = SGPHook(alpha=args.sgp_alpha, window=args.sgp_window, factor=args.sgp_factor, decay=args.sgp_decay)
        # 统计模型参数
    count_model_params(model,False,local_rank, log_file)

    num_epochs = args.epoch
    # 当前最好的val 准确率
    best_val_acc = 0.0

    loss_weight =[1.0,0.2,0.4,0.5]

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0.0
        total = 0.0
        epoch_start = time.time()
        progressbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")

        for i,  data  in enumerate(progressbar):
            imgs ,labels = data
            imgs, labels =imgs.cuda(), labels.cuda()



            optimizer.zero_grad()


            if args.is_transformers_model:
                outputs = model(imgs)["logits"]
            else:
                outputs  = model(imgs)

            loss = cal_loss(args,outputs,labels,criterions,loss_weight)



            if accelerator is not None:
                # ======================================================================
                # attention here!
                accelerator.backward(loss)
                # ======================================================================
            else:
                loss.backward()
            #  添加梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

            optimizer.step()


            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']

            running_loss += loss.item()
            avg_loss =  running_loss / (i+1)

            outputs = outputs[0] if isinstance(outputs, (tuple,list)) else outputs

            # 计算准确率
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            acc = correct / total
            progressbar.set_postfix(loss = avg_loss,acc = acc*100 , lr = current_lr)


        # 更新学习率
        scheduler.step()
        epoch_end = time.time()
        train_accuracy = 100 * correct / total
        if local_rank == 0:
            result = f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(dataloader):.4f}, Accuracy: {train_accuracy:.2f}% ,LR:{current_lr} Time: {epoch_end-epoch_start:.2f}s"
            print(result)
            # 记录日志
            with open(log_file, 'a') as f:
                f.write(result + "\n")

        _ , best_val_acc,test_accuracy = val_model(args,model, dataloader_val, type="Val" , best_val_acc=best_val_acc,local_rank=local_rank,log_file=log_file,current_time=current_time,accelerator=accelerator)

#



        # 保存模型参数
        # torch.save(model.state_dict(), os.path.join(args.work_dir, f'{current_time}.pth'))
        # 测试

def cal_loss(args,outputs,labels,criterions,loss_weight):
    """
    criterions: 损失计算list
        0: nn.CrossEntropyLoss
        1: nn.MSELoss
    """
    loss = 0.0  # 初始化损失值为 0
    if args.is_use_meta_label:
        action_labels = labels[0]
        meta_labels = labels[1]
        # meta_labels: [B, 3]
        setup_labels = meta_labels[:, 0]
        camera_labels = meta_labels[:, 1]
        performer_labels = meta_labels[:, 2]
        output ,(setup_predict, camera_predict, performer_predict) = outputs
        loss= (criterions["LinearAdaptiveCrossEntropyLoss"](output, action_labels)
        + 0.1* criterions["CrossEntropyLoss"](setup_predict, setup_labels)
        + 0.1 * criterions["CrossEntropyLoss"](camera_predict, camera_labels)
        + 0.1 * criterions["CrossEntropyLoss"](performer_predict, performer_labels))

    elif isinstance(outputs, list):
        for j, output in enumerate(outputs):
            loss += criterions["LinearAdaptiveCrossEntropyLoss"](output, labels) * loss_weight[j]
    elif isinstance(outputs, tuple):
        # text_feature = torch.load("label_embedding/ntu120_text_embeddings.pt").cuda()
        for i,item in enumerate(outputs):
            if i==0 :
                loss+=(criterions["LinearAdaptiveCrossEntropyLoss"](item, labels) + 0.5 * criterions["LabelSmoothingCrossEntropyLoss"](item, labels))
            elif i==1:
                loss+=0.5*criterions["SupConLoss"](item,labels)
            elif i==2:
                loss+=0.5*criterions["SupConLoss"](item,labels)
            else:
                loss+=item
    elif isinstance(outputs, torch.Tensor):
        loss += (criterions["LinearAdaptiveCrossEntropyLoss"](outputs, labels) + 0.5 * criterions["LabelSmoothingCrossEntropyLoss"](outputs, labels))
    else:
        print("返回值是其他类型")

    return loss





import importlib
import yaml

def load_model_from_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]

    # 动态导入模块
    module = importlib.import_module(f"model.{model_cfg['module']}")

    # 获取类对象
    model_class = getattr(module, model_cfg["class"])

    # 实例化模型，传入参数
    model = model_class(**model_cfg.get("params", {}))

    return model

def load_model_from_other(model_name,num_classes ):
    if model_name == 'r3d_18':
        model = video_models.r3d_18()
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)  # 修改输出类别
    elif model_name == 'swin3d_b':
        model = video_models.swin3d_b()
        model.head = torch.nn.Linear(model.head.in_features, num_classes)
    elif model_name == 'mc3_18':
        model = video_models.mc3_18()
        model.fc = torch.nn.Linear(model.fc.in_features, 120)
    elif model_name =="slow_r50":
        import os
        # 加载预训练模型
        model = torch.hub.load('facebookresearch/pytorchvideo',
                               'slow_r50',
                               pretrained=False)

        model.blocks[5].pool = torch.nn.AdaptiveAvgPool3d((1, 1, 1))
        model.blocks[5].proj = torch.nn.Linear(in_features=2048, out_features=num_classes)


    elif model_name == 'videomae':
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification
        config = VideoMAEConfig(
            image_size=56,
            num_frames=16,
            num_labels=num_classes
        )
        model = VideoMAEForVideoClassification(config) # (1, 16,3, 56, 56)

    elif model_name == 'timesformer':
        from transformers import TimesformerConfig, TimesformerForVideoClassification
        config = TimesformerConfig(
            image_size=56,
            num_frames=16,
            num_labels=num_classes,
            attention_type='divided_space_time'
        )
        model = TimesformerForVideoClassification(config) # (1, 16,3, 56, 56)

    elif model_name == 'vivit':
        from transformers import VivitConfig, VivitForVideoClassification
        config = VivitConfig(
            image_size=56,
            num_frames=16,
            num_labels=num_classes,
        )
        model = VivitForVideoClassification(config)
    return model


if __name__ == '__main__':
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    config = VideoMAEConfig(
        image_size=56,
        num_frames=16,
        num_labels=11
    )
    model = VideoMAEForVideoClassification(config) # (1, 16,3, 56, 56)

    x = torch.randn(4,16,3,56,56)
    y = model(x)

    print(y)
