from common import *

from accelerate.utils import set_seed
import numpy as np
import random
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


def val_model(args, model ,dataloader ,  type="Test"  , accelerator=None):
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

    print(result)




if __name__ == '__main__':
    set_seed_everywhere(42)

    parser = get_parser()
    args = parser.parse_args()



    accelerator = Accelerator(mixed_precision="no")
    # # 创建模型
    if args.is_compared_model:
        model = load_model_from_other(args.compared_model,args.generate_num_class).to("cuda")
    else:
        model = load_model_from_config(args.model_config_path).cuda()

    dataloader = create_dataloader(args,args.test_split)

    #
    # # 加载模型权重
    if args.is_resume:
        model=load_model(model,args.resume_path)
        # model.load_state_dict(torch.load(args.resume_path))
    # # 创建测试数据集
    model,dataloader = accelerator.prepare(model,dataloader)



    # 测试
    val_model(args,model,dataloader ,accelerator=accelerator)
