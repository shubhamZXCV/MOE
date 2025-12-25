import torch as th
from transformers import AutoTokenizer as Tknzr, AutoModelForSeq2SeqLM as EncDecModel, AutoModelForCausalLM as GenModel
from datasets import load_dataset as fetch_data
from tqdm import tqdm as progress_bar
import argparse as ap
import json
import os

def execute_seq2seq_generation(artifact_model, token_processor, test_set, compute_device, max_tokens=64, batch_dimension=8):
    """Orchestrates summary generation using an Encoder-Decoder model (e.g., T5)."""
    artifact_model.eval()
    all_generated_summaries = []
    all_true_references = []
    
    with th.no_grad():
        # Iterate over test data in chunks
        for start_index in progress_bar(range(0, len(test_set), batch_dimension), desc="Executing Enc-Dec"):
            end_index = min(start_index + batch_dimension, len(test_set))
            data_chunk = test_set[start_index:end_index]
            
            # Tokenize source documents
            input_features = token_processor(
                data_chunk['document'],
                max_length=256,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(compute_device)
            
            # Initiate beam search generation
            output_tokens = artifact_model.generate(
                input_features['input_ids'],
                attention_mask=input_features['attention_mask'],
                max_length=max_tokens,
                num_beams=4,
                early_stopping=True
            )
            
            # Decode the generated tokens
            decoded_texts = token_processor.batch_decode(output_tokens, skip_special_tokens=True)
            all_generated_summaries.extend(decoded_texts)
            all_true_references.extend(data_chunk['summary'])
    
    return all_generated_summaries, all_true_references


def execute_causal_generation(artifact_model, token_processor, test_set, compute_device, max_tokens=64, batch_dimension=4):
    """Orchestrates summary generation using a Causal Language Model (e.g., Llama)."""
    artifact_model.eval()
    all_generated_summaries = []
    all_true_references = []
    
    with th.no_grad():
        # Iterate over test data in chunks
        for start_index in progress_bar(range(0, len(test_set), batch_dimension), desc="Executing Causal LM"):
            end_index = min(start_index + batch_dimension, len(test_set))
            data_chunk = test_set[start_index:end_index]
            
            # Construct instruction prompts
            instruction_prompts = [
                f"Please generate a concise summary for the following article:\n\n{doc}\n\nSummary:"
                for doc in data_chunk['document']
            ]
            
            # Tokenize prompts
            input_features = token_processor(
                instruction_prompts,
                max_length=512,
                padding=True,
                truncation=True,
                return_tensors='pt'
            ).to(compute_device)
            
            # Initiate beam search generation
            output_tokens = artifact_model.generate(
                input_features['input_ids'],
                attention_mask=input_features['attention_mask'],
                max_new_tokens=max_tokens, # Use max_new_tokens for causal models
                num_beams=4,
                early_stopping=True,
                pad_token_id=token_processor.pad_token_id
            )
            
            # Decode and remove the input prompt portion
            decoded_texts = []
            for j, full_output in enumerate(output_tokens):
                # Slice output to keep only the newly generated tokens
                generated_segment = full_output[input_features['input_ids'][j].shape[0]:]
                summary_text = token_processor.decode(generated_segment, skip_special_tokens=True)
                decoded_texts.append(summary_text.strip())
            
            all_generated_summaries.extend(decoded_texts)
            all_true_references.extend(data_chunk['summary'])
    
    return all_generated_summaries, all_true_references


def orchestrate_inference_run(run_config):
    """Main function to setup, execute inference, and save the evaluation results."""
    
    # Setup Device
    compute_device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Active compute unit: {compute_device}")
    
    # Load Model and Tokenizer
    print(f"Retrieving model from storage: {run_config.model_path}...")
    
    if run_config.model_type == 'seq2seq':
        token_processor = Tknzr.from_pretrained(run_config.model_path)
        artifact_model = EncDecModel.from_pretrained(run_config.model_path).to(compute_device)
    elif run_config.model_type == 'causal':
        # Use left padding for batched causal generation
        token_processor = Tknzr.from_pretrained(run_config.model_path, padding_side='left') 
        artifact_model = GenModel.from_pretrained(
            run_config.model_path,
            dtype=th.float16, # Use float16 for memory efficiency
            device_map='auto'
        )
        if token_processor.pad_token is None:
            token_processor.pad_token = token_processor.eos_token
            
        # Ensure the pad token ID is set on the model for generation
        artifact_model.config.pad_token_id = token_processor.pad_token_id
    else:
        raise ValueError(f"Unknown model classification: {run_config.model_type}")
    
    print("Model components successfully initialized.")
    
    # Load Dataset
    print("Fetching XSum test dataset...")
    data_corpus = fetch_data('xsum', trust_remote_code=True)
    evaluation_data = data_corpus['test']
    
    # Apply sample limit
    if run_config.num_samples > 0:
        evaluation_data = evaluation_data.select(range(min(run_config.num_samples, len(evaluation_data))))
    
    print(f"Evaluation size: {len(evaluation_data)} documents.")
    
    # Generate Summaries
    print("Starting generation process...")
    if run_config.model_type == 'seq2seq':
        generated_texts, true_references = execute_seq2seq_generation(
            artifact_model, token_processor, evaluation_data, compute_device, run_config.max_len, run_config.batch_size
        )
    else:
        generated_texts, true_references = execute_causal_generation(
            artifact_model, token_processor, evaluation_data, compute_device, run_config.max_len, run_config.batch_size
        )
    
    # Save Results
    os.makedirs(run_config.output_dir, exist_ok=True)
    
    evaluation_report = {
        'generated_texts': generated_texts,
        'reference_summaries': true_references
    }
    
    # Create unique output file path
    output_location = os.path.join(run_config.output_dir, f'inference_report_{run_config.model_name_tag}.json')
    with open(output_location, 'w') as file_handle:
        json.dump(evaluation_report, file_handle, indent=2)
    
    print(f"Evaluation results written to {output_location}")
    
    # Print Sample Outputs
    print("\n" + "==="*10 + " Sample Results " + "==="*10)
    for i in range(min(3, len(generated_texts))):
        print(f"\nRecord {i+1}:")
        print(f"Reference: {true_references[i]}")
        print(f"Prediction: {generated_texts[i]}")


if __name__ == '__main__':
    parser = ap.ArgumentParser(description='Transformer Model Inference Execution')
    
    parser.add_argument('--model_path', type=str, required=True, help='Local path to the fine-tuned model weights/config.')
    parser.add_argument('--model_type', type=str, required=True, choices=['seq2seq', 'causal'], help='Architecture: seq2seq or causal.')
    parser.add_argument('--model_name_tag', type=str, required=True, help='Identifier name for the output JSON file.')
    parser.add_argument('--output_dir', type=str, default='./inference_outputs', help='Directory to store the final JSON report.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for parallel generation.')
    parser.add_argument('--max_len', type=int, default=64, help='Maximum token length for generated summaries.')
    parser.add_argument('--num_samples', type=int, default=-1, help='Number of test samples to process (-1 for all).')
    
    config = parser.parse_args()
    
    orchestrate_inference_run(config)