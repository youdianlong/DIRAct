export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1  accelerate launch \
        --main_process_port 29504 \
        --num_processes 2 \
        main.py \
        --dataset HMDB \
        --data_path /data1/lh/PyCharmProject/datasets/HMDB51\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 2 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --is_transformers_model \
        --compared_model vivit \
        --generate_num_class 120 \
        --is_generate \
        --generate_other_num_class 51 \
        --is_resume \
       --resume_path vivit_ntu_xset_acc0400.pth
