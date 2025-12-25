```bash
# run bart inference
python3 BART/bart_inference.py
```

```bash
python finetune_baseline.py \
    --model_name google-t5/t5-base \
    --model_type encoder-decoder \
    --batch_size 16 \
    --gradient_accumulation_steps 2 \
    --num_epochs 3 \
    --use_lora \
    --lora_r 8 \
    --max_src_len 256 \
    --max_tgt_len 48 \
    --output_dir ./finetuned_models
```

```bash
python finetune_baseline.py \
    --model_name meta-llama/Llama-3.2-1B-Instruct \
    --model_type causal \
    --batch_size 4 \
    --gradient_accumulation_steps 4 \
    --num_epochs 3 \
    --use_lora \
    --lora_r 8 \
    --max_len 512 \
    --output_dir ./finetuned_models \
    --max_src_len 256 \
    --max_tgt_len 48
```

```bash
python LORA/main.py \
    --do_train \
    --model t5-small \
    --output_dir ./moe_checkpoints \
    --num_experts 4 \
    --top_k 2 \
    --epochs 1 \
    --per_device_train_batch_size 8
```

```bash
python LORA/main.py \
    --do_predict \
    --model t5-small \
    --checkpoint ./moe_checkpoints/checkpoint-last \
    --output predictions.json
```

```bash
# MOE
./MoE/run_pipeline.sh
```