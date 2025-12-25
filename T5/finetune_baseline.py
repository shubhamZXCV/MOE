import torch as th
from transformers import (
    AutoTokenizer as Tokenizer, 
    AutoModelForSeq2SeqLM as EncDecModel,
    AutoModelForCausalLM as GenModel,
    Seq2SeqTrainingArguments as Seq2SeqConfig,
    Seq2SeqTrainer as Seq2SeqTuner,
    TrainingArguments as StandardConfig,
    Trainer as StandardTuner,
    DataCollatorForSeq2Seq as EncDecBatcher,
    DataCollatorForLanguageModeling as CausalBatcher
)
from datasets import load_dataset as fetch_dataset
from peft import LoraConfig as PeftConfig, get_peft_model as integrate_peft, TaskType as PeftTask
import argparse as ap
import os
import numpy as np


def prepare_encoder_decoder_inputs(item_group, token_processor, max_input_len, max_label_len):
    """Maps documents and summaries to token IDs for Seq2Seq models."""
    source_texts = item_group['document']
    target_texts = item_group['summary']
    
    # Process source (document)
    input_features = token_processor(
        source_texts,
        max_length=max_input_len,
        truncation=True,
        padding='max_length'
    )
    
    # Process target (summary) to get label IDs
    label_features = token_processor(
        target_texts,
        max_length=max_label_len,
        truncation=True,
        padding='max_length'
    )
    
    # Assign target input IDs as the model labels
    input_features['labels'] = label_features['input_ids']
    return input_features


def prepare_causal_lm_inputs(item_group, token_processor, max_total_len):
    """Formats instruction prompts and tokenizes for Causal LMs."""
    formatted_prompts = []
    
    for article, output_summary in zip(item_group['document'], item_group['summary']):
        # Construct the structured prompt (Instruction Tuning format)
        instruction_prompt = (
            f"Please create a concise one-sentence summary for the provided article:\n\n"
            f"ARTICLE: {article}\n\n"
            f"SUMMARY_OUTPUT: {output_summary}"
        )
        formatted_prompts.append(instruction_prompt)
    
    # Tokenize the combined prompts
    input_features = token_processor(
        formatted_prompts,
        max_length=max_total_len,
        truncation=True,
        padding='max_length'
    )
    
    # For Causal LMs, the labels are a copy of the input IDs
    input_features['labels'] = input_features['input_ids'].copy()
    
    return input_features


def execute_tuning_job(job_config):
    """Main routine for model setup, data preparation, and training execution."""
    
    # Determine compute device
    compute_device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Active compute resource: {compute_device}")
    
    # Load Tokenizer and Model
    print(f"Loading artifact: {job_config.model_name}")
    
    if job_config.model_type == 'encoder-decoder':
        token_processor = Tokenizer.from_pretrained(job_config.model_name)
        current_model = EncDecModel.from_pretrained(job_config.model_name)
        
        # LoRA setup for Seq2Seq
        if job_config.use_lora:
            lora_settings = PeftConfig(
                task_type=PeftTask.SEQ_2_SEQ_LM,
                r=job_config.lora_r,
                lora_alpha=job_config.lora_alpha,
                lora_dropout=job_config.lora_dropout,
                target_modules=["q", "v"] # Common targets
            )
            current_model = integrate_peft(current_model, lora_settings)
            current_model.print_trainable_parameters()
    
    elif job_config.model_type == 'causal':
        token_processor = Tokenizer.from_pretrained(job_config.model_name)
        current_model = GenModel.from_pretrained(
            job_config.model_name,
            torch_dtype=th.float16 if job_config.use_fp16 else th.float32,
            device_map='auto' if job_config.use_device_map else None
        )
        
        # Ensure model has a pad token ID defined
        if token_processor.pad_token is None:
            token_processor.pad_token = token_processor.eos_token
            current_model.config.pad_token_id = token_processor.eos_token_id
        
        # LoRA setup for Causal LM
        if job_config.use_lora:
            lora_settings = PeftConfig(
                task_type=PeftTask.CAUSAL_LM,
                r=job_config.lora_r,
                lora_alpha=job_config.lora_alpha,
                lora_dropout=job_config.lora_dropout,
                target_modules=["q_proj", "v_proj"] # Common targets
            )
            current_model = integrate_peft(current_model, lora_settings)
            current_model.print_trainable_parameters()
    
    else:
        raise ValueError(f"Unknown model classification: {job_config.model_type}")
    
    # Load Dataset (XSum)
    print("Fetching XSum data corpus...")
    data_corpus = fetch_dataset('xsum', trust_remote_code=True)
    
    # Apply subsetting if specified
    if job_config.use_subset:
        train_source = data_corpus['train'].select(range(min(job_config.subset_size, len(data_corpus['train']))))
        val_source = data_corpus['validation'].select(range(min(job_config.subset_size // 10, len(data_corpus['validation']))))
    else:
        train_source = data_corpus['train']
        val_source = data_corpus['validation']
    
    print(f"Training documents: {len(train_source)}, Validation documents: {len(val_source)}")
    
    # Preprocess and Map Dataset
    print("Applying preprocessing steps...")
    
    if job_config.model_type == 'encoder-decoder':
        # Tokenize for Seq2Seq
        train_set_processed = train_source.map(
            lambda x: prepare_encoder_decoder_inputs(x, token_processor, job_config.max_src_len, job_config.max_tgt_len),
            batched=True,
            remove_columns=train_source.column_names
        )
        val_set_processed = val_source.map(
            lambda x: prepare_encoder_decoder_inputs(x, token_processor, job_config.max_src_len, job_config.max_tgt_len),
            batched=True,
            remove_columns=val_source.column_names
        )
        
        # Data collator for Seq2Seq
        batch_processor = EncDecBatcher(token_processor, model=current_model)
        
    else:  # causal
        # Tokenize for Causal LM
        train_set_processed = train_source.map(
            lambda x: prepare_causal_lm_inputs(x, token_processor, job_config.max_len),
            batched=True,
            remove_columns=train_source.column_names
        )
        val_set_processed = val_source.map(
            lambda x: prepare_causal_lm_inputs(x, token_processor, job_config.max_len),
            batched=True,
            remove_columns=val_source.column_names
        )
        
        # Data collator for Causal LM
        batch_processor = CausalBatcher(token_processor, mlm=False)
    
    # Training Configuration Arguments
    target_output_path = os.path.join(job_config.output_dir, job_config.model_name.replace('/', '-'))
    
    # Shared settings
    common_settings = {
        'output_dir': target_output_path,
        'evaluation_strategy': 'epoch',
        'save_strategy': 'epoch',
        'learning_rate': job_config.learning_rate,
        'per_device_train_batch_size': job_config.batch_size,
        'per_device_eval_batch_size': job_config.batch_size,
        'num_train_epochs': job_config.num_epochs,
        'weight_decay': job_config.weight_decay,
        'save_total_limit': 2,
        'load_best_model_at_end': True,
        'metric_for_best_model': 'loss',
        'fp16': job_config.use_fp16,
        'logging_steps': 100,
        'warmup_steps': job_config.warmup_steps,
        'gradient_accumulation_steps': job_config.gradient_accumulation_steps
    }
    
    if job_config.model_type == 'encoder-decoder':
        # Seq2Seq-specific arguments
        training_config = Seq2SeqConfig(**common_settings, predict_with_generate=True)
        
        # Seq2Seq Trainer
        tuning_engine = Seq2SeqTuner(
            model=current_model,
            args=training_config,
            train_dataset=train_set_processed,
            eval_dataset=val_set_processed,
            data_collator=batch_processor,
            tokenizer=token_processor
        )
    
    else:  # causal
        # Standard Trainer arguments
        training_config = StandardConfig(**common_settings)
        
        # Standard Trainer
        tuning_engine = StandardTuner(
            model=current_model,
            args=training_config,
            train_dataset=train_set_processed,
            eval_dataset=val_set_processed,
            data_collator=batch_processor,
            tokenizer=token_processor
        )
    
    # Execute Training
    print("Initiating training procedure...")
    tuning_engine.train()
    
    # Save Final Model and Tokenizer
    final_artifact_path = os.path.join(target_output_path, 'production_model_output')
    tuning_engine.save_model(final_artifact_path)
    token_processor.save_pretrained(final_artifact_path)
    
    print(f"\nTraining execution complete! Artifacts saved to {final_artifact_path}")


if __name__ == '__main__':
    parser = ap.ArgumentParser(description='Universal Baseline Model Fine-Tuning Utility')
    
    parser.add_argument('--model_name', type=str, required=True, help='Hugging Face repository ID')
    parser.add_argument('--model_type', type=str, required=True, choices=['encoder-decoder', 'causal'],
                       help='Model architecture type')
    parser.add_argument('--output_dir', type=str, default='./fine_tuned_artifacts', help='Root directory for saving model outputs')
    
    # Training Parameters
    parser.add_argument('--batch_size', type=int, default=4, help='Per-device batch size')
    parser.add_argument('--num_epochs', type=int, default=3, help='Total training cycles')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Peak learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='L2 regularization')
    parser.add_argument('--max_src_len', type=int, default=512, help='Max sequence length for source (encoder)')
    parser.add_argument('--max_tgt_len', type=int, default=64, help='Max sequence length for target (decoder)')
    parser.add_argument('--max_len', type=int, default=768, help='Max total sequence length (causal LM)')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Steps for LR warm-up')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation factor')
    
    # LoRA (PEFT) Parameters
    parser.add_argument('--use_lora', action='store_true', help='Enable LoRA adaptation')
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA attention rank')
    parser.add_argument('--lora_alpha', type=int, default=16, help='LoRA scaling factor')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='LoRA dropout rate')
    
    # Utility / Resource Parameters
    parser.add_argument('--use_subset', action='store_true', help='Process only a subset of the dataset')
    parser.add_argument('--subset_size', type=int, default=10000, help='Size of the subset (training examples)')
    parser.add_argument('--use_fp16', action='store_true', help='Enable mixed-precision (FP16) training')
    parser.add_argument('--use_device_map', action='store_true', help='Use device_map="auto" for distributed loading')
    
    job_config = parser.parse_args()
    
    execute_tuning_job(job_config)