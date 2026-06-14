export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=DETAIL



CUDA_VISIBLE_DEVICES=0  accelerate launch \
	--main_process_port 29503 \
	--num_processes 1 \
	main.py \
	--dataset HMDB \
	--data_path /data1/lh/PyCharmProject/datasets/HMDB51\
	--model_config_path config/UCF_To_HMDB_TempConvModelRGBConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
	--num_workers 1 \
	--batch_size 32 \
	--lr 0.001 \
	--lr_period 60 \
	--min_lr 0.000005\
	--epoch 250 \
  --is_generate \
  --generate_other_num_class 51 \
	--is_resume \
	--resume_path my_ucf101_acc7737.pth
