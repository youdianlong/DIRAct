export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2  accelerate launch \
        --main_process_port 29501 \
        --num_processes 3 \
        main.py \
        --dataset NTU \
        --data_path /data1/lh/PyCharmProject/datasets/ntu120_3d\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split xset_train \
        --test_split xset_val \
        --val_split xset_val \
        --num_workers 3 \
        --batch_size 32 \
        --lr 0.003 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --compared_model r3d_18 \
        --generate_num_class 120 \
        --is_resume \
       --resume_path r3d_ntu_xset_acc_.pth
