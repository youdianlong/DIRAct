export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,3  accelerate launch \
        --main_process_port 29509 \
        --num_processes 3 \
        test.py \
        --dataset UCF101 \
        --data_path /data1/lh/PyCharmProject/datasets/ucf101\
        --model_config_path config/UCF_ConvAcTransformerConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
        --num_workers 3 \
        --batch_size 32 \
        --is_resume \
       --resume_path convactransformer_no_pretrained_ucf101_acc.pth
