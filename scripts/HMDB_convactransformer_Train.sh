export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3,2  accelerate launch \
        --main_process_port 29509 \
        --num_processes 4 \
        main.py \
        --dataset HMDB \
        --data_path /data1/lh/PyCharmProject/datasets/HMDB51\
        --model_config_path config/HMDB_ConvAcTransformerConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 4 \
        --batch_size 16 \
	--lr_period 60\
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
#        --is_resume \
#       --resume_path my_ntuxset_to_ucla_acc65_00.pth
