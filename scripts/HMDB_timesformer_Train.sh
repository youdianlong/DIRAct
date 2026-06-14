export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
        --main_process_port 29500 \
        --num_processes 4 \
        main.py \
        --dataset HMDB \
        --data_path /data1/lh/PyCharmProject/datasets/HMDB51\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 4 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
        --is_compared_model \
        --is_transformers_model \
        --compared_model timesformer \
        --generate_num_class 51 \
#        --is_resume \
#       --resume_path my_ntuxset_to_ucla_acc65_00.pth
