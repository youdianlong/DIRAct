export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2  accelerate launch \
        --main_process_port 29508 \
        --num_processes 3 \
        test.py \
        --dataset NTU \
        --data_path /data1/lh/PyCharmProject/datasets/ntu120_3d\
        --model_config_path config/NTU_ConvAcTransformerConfig.yaml \
        --split xset_train \
        --test_split xset_val \
        --val_split xset_val \
        --num_workers 3 \
        --batch_size 32 \
     #   --is_resume \
       --resume_path convactransformer_no_pretrained_ntu_xset_acc.pth
