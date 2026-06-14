export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=DETAIL



CUDA_VISIBLE_DEVICES=1,2,3  accelerate launch \
	--main_process_port 29511 \
	--num_processes 3 \
	main.py \
	--dataset Animal \
	--data_path /data1/lh/PyCharmProject/datasets/lote_animal\
	--model_config_path config/UCLA_To_LoTE_TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
	--num_workers 3 \
	--batch_size 32 \
	--lr 0.0005 \
	--lr_period 60 \
	--min_lr 0.000005\
	--epoch 500 \
  --is_generate \
  --generate_other_num_class 21 \
	--is_resume \
	--resume_path my_ucla_acc8633.pth
