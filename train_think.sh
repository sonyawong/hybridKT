#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export http_proxy="http://10.202.1.3:18000"


MODEL="model_path"
KT_MODEL="./kt_model/qikt_best_model"
SAVEDIR="./ckpts/"
OPTDIR="./outputs/"
LOGDIR="./logs/"

WORLD_SIZE=1
GPUS_PER_NODE=2

torchrun $DISTRIBUTED_ARGS main.py \
--mode train \
--batch_size 1 \
--accumulate_grad_batches 1 \
--num_workers 8 \
--num_nodes $WORLD_SIZE \
--num_gpus_per_node $GPUS_PER_NODE \
--eval_step 1 \
--dataset think_data \
--data_dir ./data/ref/think \
--fold 0 \
--rec_embed QIKT \
--llm_tuning lora \
--llm_path $MODEL \
--rec_model_path $KT_MODEL \
--ckpt_dir $SAVEDIR \
--output_dir $OPTDIR \
--log_dir $LOGDIR \
--lr_warmup_start_lr 1e-5 \
--lr 4e-4 \
--lr_decay_min_lr 1e-5 \
--gradient_clipping 1 \
--max_epochs 1