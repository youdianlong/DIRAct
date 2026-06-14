export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1  accelerate launch \
        --main_process_port 29507 \
        --num_processes 2 \
        main.py \
        --dataset Animal \
        --data_path /data1/lh/PyCharmProject/datasets/lote_animal\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 3 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --compared_model r3d_18 \
        --generate_num_class 21 \
#        --is_resume \
#       --resume_path r3d_ucla_acc85_94.pth
