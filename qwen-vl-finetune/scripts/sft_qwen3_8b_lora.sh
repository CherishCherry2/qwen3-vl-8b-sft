#!/bin/bash

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi --list-gpus | wc -l)}

# 8卡机配置
# MASTER_ADDR="127.0.0.1"
# MASTER_PORT=29500
# NPROC_PER_NODE=8


# DeepSpeed configuration
# zero2稳定性更强，但是显存消耗大；zero3更省显存；zero3-offload更省显存但不稳定，建议先用zero3测试，实在不行再换zero2
deepspeed=./scripts/zero3.json

# Model configuration
llm=Qwen/Qwen3-VL-8B-Instruct

# Dataset configuration
# Replace with the dataset name you register in qwenvl/data/__init__.py
datasets=my_gemini_distill

# Output configuration
run_name="qwen3vl-8b-lora"
output_dir=./output/qwen3vl_8b_lora

# Training hyperparameters
lr=1e-5
batch_size=1
# 先连续算 8 次梯度，把梯度累积起来，再做一次参数更新，这样就相当于 batch_size=8 的效果了
grad_accum_steps=8
epochs=1

# Training entry point
entry_file=qwenvl/train/train_qwen.py

args="
    --deepspeed ${deepspeed} \
    --model_name_or_path ${llm} \
    --dataset_use ${datasets} \
    --data_flatten False \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm False \
    --lora_enable True \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs ${epochs} \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size ${batch_size} \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate ${lr} \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to none"

torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
