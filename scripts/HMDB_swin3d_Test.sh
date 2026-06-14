export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3  accelerate launch \
        --main_process_port 29503 \
        --num_processes 3 \
        test.py \
        --dataset HMDB \
        --data_path /data1/lh/PyCharmProject/datasets/HMDB51\
        --model_config_path config/TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 3 \
        --batch_size 32 \
        --is_compared_model \
        --compared_model swin3d_b \
        --generate_num_class 51 \
        --is_resume \
        --resume_path swin3d_hmdb_acc.pth
