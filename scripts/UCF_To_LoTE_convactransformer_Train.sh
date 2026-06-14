export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=INFO

CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
        --main_process_port 29512 \
        --num_processes 4 \
        main.py \
        --dataset Animal \
        --data_path /data1/lh/PyCharmProject/datasets/lote_animal\
        --model_config_path config/UCF_To_LoTE_ConvAcTransformerConfig.yaml \
        --split train_40 \
        --test_split test_60 \
        --val_split test_60 \
        --num_workers 4 \
        --batch_size 32 \
        --lr 0.001 \
        --min_lr 0.000005 \
        --epoch 300 \
	--is_generate \
	--generate_other_num_class 21\
        --is_resume \
       --resume_path convactransformer_no_pretrained_ucf101_acc6535.pth
