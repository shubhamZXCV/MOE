import torch as th
from transformers import (
    AutoTokenizer as Tokenizer, 
    AutoModelForSeq2SeqLM as EncDecModel,
    AutoModelForCausalLM as GenModel,
    Seq2SeqTrainingArguments as Seq2SeqArgs,
    Seq2SeqTrainer as Seq2SeqLearner,
    TrainingArguments as StandardArgs,
    Trainer as StandardLearner,
    DataCollatorForSeq2Seq as EncDecDataCollator,
    DataCollatorForLanguageModeling as CausalDataCollator
)
from datasets import load_dataset as fetch_dataset
from peft import LoraConfig as PeftConfig, get_peft_model as integrate_peft, TaskType as PeftTask
import argparse as ap
import os
import numpy as np


def prepare_encoder_decoder_data(item_group, token_processor, max_input, max_output):
    """Data preparation function for encoder-decoder architectures (Seq2Seq)"""
    source_texts = item_group['document']
    target_texts = item_group['summary']
    
    # Process source (document)
    input_features = token_processor(
        source_texts,
        max_length=max_input,
        truncation=True,
        padding='max_length'
    )
    
    # Process target (summary/label)
    label_features = token_processor(
        target_texts,
        max_length=max_output,
        truncation=True,
        padding='max_length'
    )
    
    # Assign token IDs of the target texts as the labels
    input_features['labels'] = label_features['input_ids']
    return input_features


def prepare_causal_data(item_group, token_processor, max_total_len):
    """Data preparation function for causal Language Models (Causal)"""
    formatted_inputs = []
    
    # Construct the instruction-following prompt for each example
    for article, summary_text in zip(item_group['document'], item_group['summary']):
        instruction_prompt = (
            f"Please create a concise one-sentence summary for the provided article:\n"
            f"ARTICLE: {article}\n"
            f"SUMMARY_OUTPUT: {summary_text}"
        )
        formatted_inputs.append(instruction_prompt)
    
    # Tokenize the formatted prompts
    input_features = token_processor(
        formatted_inputs,
        max_length=max_total_len,
        truncation=True,
        padding='max_length'
    )
    
    # For Causal LMs, the input tokens themselves serve as the labels
    # We use a copy to ensure labels are not accidentally modified later
    input_features['labels'] = input_features['input_ids'].copy()
    
    return input_features


def run_fine_tuning(runtime_config):
    """Primary routine for configuring and executing the model fine-tuning process."""
    # Initialize hardware context
    compute_unit = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Hardware utilized: {compute_unit}")
    
    # Load Model and Tokenizer
    print(f"Loading artifact: {runtime_config.model_name}")
    
    current_tokenizer = Tokenizer.from_pretrained(runtime_config.model_name)
    
    if runtime_config.model_type == 'encoder-decoder':
        current_model = EncDecModel.from_pretrained(runtime_config.model_name)
        
        # LoRA setup
        if runtime_config.apply_peft:
            peft_settings = PeftConfig(
                task_type=PeftTask.SEQ_2_SEQ_LM,
                r=runtime_config.peft_rank,
                lora_alpha=runtime_config.peft_alpha,
                lora_dropout=runtime_config.peft_dropout,
                target_modules=["q", "v"]  # Common targets for T5/BART
            )
            current_model = integrate_peft(current_model, peft_settings)
            current_model.print_trainable_parameters()
            
    elif runtime_config.model_type == 'causal':
        current_model = GenModel.from_pretrained(
            runtime_config.model_name,
            torch_dtype=th.float16 if runtime_config.use_mixed_precision else th.float32,
            device_map='auto' if runtime_config.distribute_map else None
        )
        
        # Ensure pad token is configured for the model
        if current_tokenizer.pad_token is None:
            current_tokenizer.pad_token = current_tokenizer.eos_token
            current_model.config.pad_token_id = current_tokenizer.eos_token_id
        
        # LoRA setup
        if runtime_config.apply_peft:
            peft_settings = PeftConfig(
                task_type=PeftTask.CAUSAL_LM,
                r=runtime_config.peft_rank,
                lora_alpha=runtime_config.peft_alpha,
                lora_dropout=runtime_config.peft_dropout,
                target_modules=["q_proj", "v_proj"]  # Common targets for Causal LMs
            )
            current_model = integrate_peft(current_model, peft_settings)
            current_model.print_trainable_parameters()
            
    else:
        raise ValueError(f"Unsupported model classification: {runtime_config.model_type}")
    
    # Data Acquisition (XSum)
    print("Fetching XSum dataset...")
    xsum_data = fetch_dataset('xsum', trust_remote_code=True)
    
    # Apply subset selection if requested
    if runtime_config.limit_data:
        max_train_size = min(runtime_config.data_limit_size, len(xsum_data['train']))
        max_val_size = min(runtime_config.data_limit_size // 10, len(xsum_data['validation']))
        training_corpus = xsum_data['train'].select(range(max_train_size))
        validation_corpus = xsum_data['validation'].select(range(max_val_size))
    else:
        training_corpus = xsum_data['train']
        validation_corpus = xsum_data['validation']
    
    print(f"Training documents: {len(training_corpus)}, Validation documents: {len(validation_corpus)}")
    
    # Preprocessing the Corpus
    print("Tokenizing and mapping dataset...")
    
    if runtime_config.model_type == 'encoder-decoder':
        # Apply the Seq2Seq preprocessing function
        map_func = lambda x: prepare_encoder_decoder_data(
            x, current_tokenizer, runtime_config.max_source_length, runtime_config.max_target_length
        )
        
        train_processed = training_corpus.map(
            map_func, batched=True, remove_columns=training_corpus.column_names
        )
        val_processed = validation_corpus.map(
            map_func, batched=True, remove_columns=validation_corpus.column_names
        )
        
        # Instantiate the correct data collator
        data_collator_instance = EncDecDataCollator(current_tokenizer, model=current_model)
        
    else:  # causal
        # Apply the Causal LM preprocessing function
        map_func = lambda x: prepare_causal_data(
            x, current_tokenizer, runtime_config.max_full_length
        )
        
        train_processed = training_corpus.map(
            map_func, batched=True, remove_columns=training_corpus.column_names
        )
        val_processed = validation_corpus.map(
            map_func, batched=True, remove_columns=validation_corpus.column_names
        )
        
        # Instantiate the correct data collator
        data_collator_instance = CausalDataCollator(current_tokenizer, mlm=False)
        
    # Set up Learner Arguments
    output_location = os.path.join(runtime_config.artifact_path, runtime_config.model_name.replace('/', '-'))
    
    common_args = {
        'output_dir': output_location,
        'evaluation_strategy': 'epoch',
        'save_strategy': 'epoch',
        'learning_rate': runtime_config.base_learning_rate,
        'per_device_train_batch_size': runtime_config.per_device_batch_size,
        'per_device_eval_batch_size': runtime_config.per_device_batch_size,
        'num_train_epochs': runtime_config.train_iterations,
        'weight_decay': runtime_config.l2_penalty,
        'save_total_limit': 2,
        'load_best_model_at_end': True,
        'metric_for_best_model': 'loss',
        'fp16': runtime_config.use_mixed_precision,
        'logging_steps': 100,
        'warmup_steps': runtime_config.warmup_iterations,
        'gradient_accumulation_steps': runtime_config.grad_accumulation
    }
    
    if runtime_config.model_type == 'encoder-decoder':
        # Use Seq2Seq specific arguments
        learner_arguments = Seq2SeqArgs(**common_args, predict_with_generate=True)
        
        # Initialize the Seq2Seq Trainer/Learner
        model_learner = Seq2SeqLearner(
            model=current_model,
            args=learner_arguments,
            train_dataset=train_processed,
            eval_dataset=val_processed,
            data_collator=data_collator_instance,
            tokenizer=current_tokenizer
        )
    
    else:  # causal
        # Use Standard Trainer arguments
        learner_arguments = StandardArgs(**common_args)
        
        # Initialize the standard Trainer/Learner
        model_learner = StandardLearner(
            model=current_model,
            args=learner_arguments,
            train_dataset=train_processed,
            eval_dataset=val_processed,
            data_collator=data_collator_instance,
            tokenizer=current_tokenizer
        )
    
    # Training Execution
    print("Initiating model training run...")
    model_learner.train()
    
    # Save Final Artifacts
    final_output_path = os.path.join(output_location, 'production_ready_model')
    model_learner.save_model(final_output_path)
    current_tokenizer.save_pretrained(final_output_path)
    
    print(f"\nOptimization complete! Final model saved to: {final_output_path}")


if __name__ == '__main__':
    # Argument Parsing Setup
    arg_parser = ap.ArgumentParser(description='Universal Language Model Fine-Tuner')
    
    # Required/Core Arguments
    arg_parser.add_argument('--model_name', type=str, required=True, help='Identifier for the Hugging Face model')
    arg_parser.add_argument('--model_type', type=str, required=True, choices=['encoder-decoder', 'causal'],
                       help='Architecture class: "encoder-decoder" or "causal"')
    arg_parser.add_argument('--artifact_path', type=str, default='./finetuned_artifacts', help='Root directory for saving outputs')
    
    # Training Loop Parameters
    arg_parser.add_argument('--per_device_batch_size', type=int, default=4, help='Batch size per GPU/CPU')
    arg_parser.add_argument('--train_iterations', type=int, default=3, help='Number of full training passes (epochs)')
    arg_parser.add_argument('--base_learning_rate', type=float, default=2e-5, help='Initial learning rate')
    arg_parser.add_argument('--l2_penalty', type=float, default=0.01, help='Weight decay parameter (L2 regularization)')
    
    # Length Parameters
    arg_parser.add_argument('--max_source_length', type=int, default=512, help='Max tokens for source text (Enc-Dec)')
    arg_parser.add_argument('--max_target_length', type=int, default=64, help='Max tokens for target summary (Enc-Dec)')
    arg_parser.add_argument('--max_full_length', type=int, default=768, help='Max tokens for input sequence (Causal LM)')
    
    # Optimization Parameters
    arg_parser.add_argument('--warmup_iterations', type=int, default=500, help='Initial steps for learning rate warm-up')
    arg_parser.add_argument('--grad_accumulation', type=int, default=4, help='Steps to accumulate gradients before optimization step')
    
    # PEFT (LoRA) Parameters
    arg_parser.add_argument('--apply_peft', action='store_true', help='Flag to enable Parameter-Efficient Fine-Tuning (LoRA)')
    arg_parser.add_argument('--peft_rank', type=int, default=8, help='LoRA rank (r)')
    arg_parser.add_argument('--peft_alpha', type=int, default=16, help='LoRA scaling factor (alpha)')
    arg_parser.add_argument('--peft_dropout', type=float, default=0.1, help='LoRA dropout rate')
    
    # Resource and Data Management
    arg_parser.add_argument('--limit_data', action='store_true', help='Use a smaller subset of the training/validation data')
    arg_parser.add_argument('--data_limit_size', type=int, default=10000, help='Maximum number of training examples in subset')
    arg_parser.add_argument('--use_mixed_precision', action='store_true', help='Enable FP16 (mixed precision) training')
    arg_parser.add_argument('--distribute_map', action='store_true', help='Use device_map="auto" for model sharding (large models)')
    
    # Execute
    input_args = arg_parser.parse_args()
    run_fine_tuning(input_args)