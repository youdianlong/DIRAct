export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3  accelerate launch \
        --main_process_port 29503 \
        --num_processes 3 \
        test.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --test_split test \
        --num_workers 3 \
        --batch_size 32 \
        --is_compared_model \
        --compared_model swin3d_b \
        --generate_num_class 10 \
        --is_resume \
       --resume_path swin3d_ucla_acc.pth
