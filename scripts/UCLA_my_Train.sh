export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO
export CUBLAS_WORKSPACE_CONFIG=:4096:8

CUDA_VISIBLE_DEVICES=1,0  accelerate launch \
        --main_process_port 29507 \
        --num_processes 2 \
        main.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --model_config_path config/UCLA_TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 2 \
        --batch_size 2 \
	--lr_period 60 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 600 \
#        --is_resume \
        --resume_path my_ucla_acc.pth
