export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3  accelerate launch \
        --main_process_port 29500 \
        --num_processes 3 \
        main.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 3 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 600 \
        --is_compared_model \
        --is_transformers_model \
        --compared_model videomae \
        --generate_num_class 10 \
        --is_resume \
       --resume_path /data1/lh/PyCharmProject/datasets/skmamba_output/2025-11-14_14-46-29_best.pth
