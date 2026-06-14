export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
        --main_process_port 29507 \
        --num_processes 4 \
        main.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 4 \
        --batch_size 16 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --compared_model swin3d_b \
        --generate_num_class 10 \
        --is_resume \
       --resume_path swin3d_ucla_acc.pth
