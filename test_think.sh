WORLD_SIZE=1
NUM_GPUS=2

MODEL="model_path"
KT_MODEL="./kt_model/xdkt_tiaocan_jiuzhang_grade3_en_qikt_iekt_0.5_256_2_216bdaca-3e20-4543-b705-13985a3ea349"
CKPT_PATH="./best_model/last.ckpt"
OPTDIR="./outputs/"

torchrun $DISTRIBUTED_ARGS main.py \
--mode test \
--batch_size 1 \
--accumulate_grad_batches 1 \
--num_workers 8 \
--num_nodes $WORLD_SIZE \
--num_gpus_per_node $NUM_GPUS \
--eval_step 1 \
--dataset think_data \
--data_dir ./data/ref/think \
--fold 0 \
--prompt_path ./prompt/llm4kt_en.txt \
--rec_embed QIKT \
--llm_tuning lora \
--llm_path $MODEL \
--ckpt_path $CKPT_PATH \
--rec_model_path $KT_MODEL \
--output_dir $OPTDIR \
--lr_warmup_start_lr 1e-5 \
--lr 4e-4 \
--lr_decay_min_lr 1e-5 \