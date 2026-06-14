export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
        --main_process_port 29501 \
        --num_processes 4 \
        main.py \
        --dataset NTU \
        --data_path /data1/lh/PyCharmProject/datasets/ntu120_3d\
        --model_config_path config/NTU_ConvAcTransformerConfig.yaml \
        --split xsub_train \
        --test_split xsub_val \
        --val_split xsub_val \
        --num_workers 4 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        #--is_resume \
       --resume_path /data1/lh/PyCharmProject/datasets/skmamba_output/2025-11-11_15-42-47_best.pth 
