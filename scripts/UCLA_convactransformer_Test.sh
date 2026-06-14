export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3  accelerate launch \
        --main_process_port 29506 \
        --num_processes 3 \
        test.py \
        --dataset UCLA \
        --data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
        --model_config_path config/UCLA_ConvAcTransformerConfig.yaml \
        --test_split test \
        --is_resume \
       --resume_path convactransformer_ucla_acc8889.pth
