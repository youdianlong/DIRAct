import torch.optim as optim
import torch
from data.ntu.NTU_Dataset import NTUDataset
from data.hmdb.HMDB_Dataset import HMDBDataset
from model.skeleton_model import *
from torch.utils.data import DataLoader
from torch.optim import Adam
import argparse
import time
from datetime import datetime
import os
from data.nw_ucla.NW_UCLA_Dataset import  UCLADataset
from tqdm import tqdm

import torch
def get_parser():
    parser = argparse.ArgumentParser(description='SKMamba : YiHen Create')
    parser.add_argument('--work-dir', default='/data1/lh/PyCharmProject/datasets/skmamba_output/output', help='the work folder for storing results')
    parser.add_argument('--device', default='device:0', help='the work folder for storing results')

    """模型参数"""
    parser.add_argument("--num_joints" , default=17 , type=int)
    parser.add_argument("--num_class", default=51, type=int)
    parser.add_argument("--in_channel", default=2, type=int)
    parser.add_argument("--hidden_dim", default=128, type=int)
    parser.add_argument("--num_frames", default=64, type=int)
    parser.add_argument("--num_block_skc_layer", default=[6,0], type=list , nargs='+')
    parser.add_argument("--num_block_mamba_layer", default=[0 , 0], type=list , nargs='+')
    parser.add_argument("--num_block_attn_layer", default=[6], type=list , nargs='+')

    """数据集设置"""
    parser.add_argument("--dataset-type" , default="HMDB"  ,help="select  NTU 、 NW-UCLA、HMDB")
    parser.add_argument("--data_path" , default=r"/data1/lh/PyCharmProject/datasets/hmdb")
    parser.add_argument("--split" , default="train", )


    """训练设置"""
    parser.add_argument("--batch_size" , default=256, type=int)
    parser.add_argument("--lr" , default=0.001, type=float)
    parser.add_argument("--epoch" , default=500, type=int)
    parser.add_argument("--is_resume" , action="store_true" , default=False , help = "if use resume")
    parser.add_argument("--resume_path" , default=r"/data1/lh\PyCharmProject\Skmamba\output\2024-12-22_22-24-28_best.pth", help="resume model weight path , ")

    """测试设置"""
    parser.add_argument("--test_split" , default="test")


    """验证设置"""
    parser.add_argument("--val_split" , default="val" ,help="no val dataset , set no")

    return parser



def create_dataloader(args , is_train = True):
    data_path = args.data_path
    split = args.split if is_train else args.test_split
    if args.dataset_type == "NW-UCLA":
        datasets = UCLADataset(data_path, split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=True)

    elif args.dataset_type == "NTU":
        datasets = NTUDataset(data_path, split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=True)
    elif args.dataset_type == "HMDB":
        datasets = HMDBDataset(data_path,split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=True)

    return dataloader

def create_dataloader_for_val(args):
    data_path = args.data_path
    split = args.val_split
    if args.dataset_type == "NW-UCLA":
        datasets = UCLADataset(data_path,  split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=True)
    elif args.dataset_type == "NTU":
        datasets = NTUDataset(data_path, split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True ,drop_last=True)
    elif args.dataset_type == "HMDB":
        datasets = HMDBDataset(data_path, split)
        dataloader = DataLoader(datasets, batch_size=args.batch_size, shuffle=True, drop_last=True)

    return dataloader



def val_model(model ,dataloader , type="Val"  ,best_val_acc = 0.0):
    best_model_name = current_time + "_best.pth"
    best_model_path = os.path.join(args.work_dir, best_model_name)
    if type=="Test":
        model.load_state_dict(torch.load(best_model_path))



    model.eval()  # 切换到评估模式
    correct = 0
    total = 0
    with torch.no_grad():
        test_start = time.time()
        for i, data in enumerate(dataloader):
                _, inputs, labels = data
                inputs, labels = inputs.cuda(), labels.cuda()
                inputs = inputs.to(torch.float32)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        test_end = time.time()

    test_accuracy = 100 * correct / total

    result = f"{type} Accuracy: {test_accuracy:.2f}% , Time: {test_end-test_start:.2f}s"

    # 记录日志
    with open(log_file, 'a') as f:
        f.write(result + "\n")
    print(result)


    # 保存当前最好的模型
    if type == "Val" and  test_accuracy > best_val_acc:
        best_val_acc = test_accuracy
        torch.save(model.state_dict(), best_model_path)
        print(f"已保存当前Val ACC {best_val_acc:.2f}%  最高模型")

    print()
    return result , best_val_acc

if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()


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




    # 训练数据
    dataloader = create_dataloader(args)

    use_val = False

    # 验证数据
    if args.val_split != "no" :
        dataloader_val = create_dataloader_for_val(args)
        use_val = True

    # 创建模型
    model  = SKmodel( in_channel=args.in_channel,
                      hidden_dim=args.hidden_dim,
                      num_frames=args.num_frames,
                      num_joints=args.num_joints,
                      num_block_skc_layers=args.num_block_skc_layer,
                      num_block_mamba_layer=args.num_block_mamba_layer,
                      num_block_attn_layer=args.num_block_attn_layer,
                      num_class=args.num_class,
                      ).cuda()




    # 加载上次训练权重
    if args.is_resume:
        ressume_path = args.resume_path
        model.load_state_dict(torch.load(ressume_path))



    criterion = nn.CrossEntropyLoss()


    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5) # 1e-5 1e-4


    # 余弦退火并支持周期性重启，适合循环性任务
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    num_epochs = args.epoch

    # 当前最好的val 准确率
    best_val_acc = 0.0

    loss_weight = [0.3, 0.5 , 1]

    train_error_class_list = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0.0
        total = 0.0
        epoch_start = time.time()
        for i,  data  in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")):

            _ ,inputs, labels = data
            inputs , labels = inputs.cuda(), labels.cuda()

            inputs = inputs.to(torch.float32)

            optimizer.zero_grad()

            outputs  = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()


            torch.cuda.empty_cache()

        epoch_end = time.time()
        train_accuracy = 100 * correct / total
        result = f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(dataloader):.4f}, Accuracy: {train_accuracy:.2f}% , Time: {epoch_end-epoch_start:.2f}s"
        print(result)

        if use_val:
            _ , best_val_acc = val_model(model, dataloader_val, type="Val" , best_val_acc=best_val_acc)

        # 记录日志
        with open(log_file, 'a') as f:
            f.write(result+"\n")


    # 保存模型参数
    torch.save(model.state_dict(), os.path.join(args.work_dir, f'{current_time}.pth'))


    # 测试模型
    dataloader_test = create_dataloader(args , False)
    val_model(model , dataloader_test, "Test")
