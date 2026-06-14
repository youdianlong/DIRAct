export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=DETAIL



CUDA_VISIBLE_DEVICES=0,1,2,3  accelerate launch \
	--main_process_port 29516 \
	--num_processes 4 \
	main.py \
	--dataset Animal \
	--data_path /data1/lh/PyCharmProject/datasets/lote_animal\
	--model_config_path config/HMDB_To_LoTE60_TempConvModelRGBConfig.yaml \
        --split train_60 \
        --test_split test_40 \
        --val_split test_40 \
	--num_workers 4 \
	--batch_size 32 \
	--lr 0.0005 \
	--lr_period 60 \
	--min_lr 0.000005\
	--epoch 500 \
  --is_generate \
  --generate_other_num_class 21 \
	--is_resume \
	--resume_path my_hmdb_acc4086.pth
