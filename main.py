from common import *
import random
import numpy as np
from accelerate.utils import set_seed
import torch


def set_seed_everywhere(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果多GPU
    # 使用Accelerate的set_seed
    set_seed(seed)
    # 设置CuDNN确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # 固定随机性
    set_seed_everywhere(42)

    parser = get_parser()
    args = parser.parse_args()

    # 初始化日志文件
    log_file ,current_time= init_log_file(args)

    # 创建训练数据
    dataloader = create_dataloader(args,args.split)
    # 创建验证数据集
    dataloader_val = create_dataloader(args,args.val_split) if args.val_split != "no" else create_dataloader(args,args.test_split)
    # 创建测试数据集
    dataloader_test = create_dataloader(args,args.test_split)

    dataloader , dataloader_val,dataloader_test, model , optimizer , criterions ,scheduler , accelerator,local_rank = create_model(args,dataloader,dataloader_val,dataloader_test)

    # 训练+测试
    train(args,dataloader, dataloader_val,dataloader_test, model, optimizer, criterions, scheduler, local_rank,log_file,current_time,accelerator )



if __name__ == '__main__':

    main()


