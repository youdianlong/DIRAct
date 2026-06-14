export NCCL_P2P_LEVEL=NVL
export TORCH_DISTRIBUTED_DEBUG=DETAIL



CUDA_VISIBLE_DEVICES=0,1  accelerate launch \
	--main_process_port 29511 \
	--num_processes 2 \
	main.py \
	--dataset UCLA \
	--data_path /data1/lh/PyCharmProject/datasets/nw_ucla\
	--model_config_path config/UCF_To_UCLA_TempConvModelInjectionConfig.yaml \
        --split train \
        --test_split test \
        --val_split test \
	--num_workers 2 \
	--batch_size 32 \
	--lr 0.001 \
	--lr_period 60 \
	--min_lr 0.000005\
	--epoch 5000 \
  --is_generate \
  --generate_other_num_class 10 \
	--is_resume \
	--resume_path my_ucf_acc8099.pth 
