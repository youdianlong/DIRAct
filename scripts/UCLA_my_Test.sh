export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=1,2  accelerate launch \
        --main_process_port 29504 \
        --num_processes 2 \
        test.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --model_config_path config/UCLA_TempConvModelRGBConfig.yaml \
        --test_split test \
	--num_workers 2 \
        --is_resume \
	--batch_size 32 \
       --resume_path my_ucla_acc8633.pth

