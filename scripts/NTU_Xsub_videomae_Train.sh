export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1  accelerate launch \
        --main_process_port 29504 \
        --num_processes 2 \
        main.py \
        --dataset NTU \
        --data_path /data1/lh/PyCharmProject/datasets/ntu120_3d\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split xsub_train \
        --test_split xsub_val \
        --val_split xsub_val \
        --num_workers 2 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --is_transformers_model \
        --compared_model videomae \
        --generate_num_class 120 \
#        --is_resume \
#       --resume_path my_ntuxset_to_ucla_acc65_00.pth
