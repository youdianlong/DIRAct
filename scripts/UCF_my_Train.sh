export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
        --main_process_port 29500 \
        --num_processes 4 \
        main.py \
        --dataset UCF101 \
        --data_path /data1/lh/PyCharmProject/datasets/ucf101\
        --model_config_path config/UCF_TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 4 \
        --batch_size 32 \
	--lr_period 60 \
        --lr 0.0001 \
        --min_lr 0.00001 \
        --epoch 300 \
        --is_resume \
       --resume_path /data1/lh/PyCharmProject/datasets/skmamba_output/2025-11-22_13-08-00_best.pth 
