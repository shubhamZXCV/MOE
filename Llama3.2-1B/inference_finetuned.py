import torch as th
from transformers import AutoTokenizer as Tknzr, AutoModelForSeq2SeqLM as EncDecModel, AutoModelForCausalLM as CausalModel
from datasets import load_dataset as fetch_data
from tqdm import tqdm as progress_bar
import argparse as ap
import json
import os

def infer_seq2seq_summaries(artifact_model, token_processor, test_set, compute_device, max_tokens=64, batch_dimension=8):
    """Executes summary generation using an encoder-decoder (seq2seq) model."""
    artifact_model.eval()
    all_gen_outputs = []
    all_true_summaries = []
    
    with th.no_grad():
        # Iterate over the dataset in batches
        for start_index in progress_bar(range(0, len(test_set), batch_dimension), desc="Executing Enc-Dec"):
            end_index = min(start_index + batch_dimension, len(test_set))
            data_batch = test_set[start_index:end_index]
            
            # Tokenize documents
            token_inputs = token_processor(
                data_batch['document'],
                max_length=256,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(compute_device)
            
            # Perform generation
            token_outputs = artifact_model.generate(
                token_inputs['input_ids'],
                attention_mask=token_inputs['attention_mask'],
                max_length=max_tokens,
                num_beams=4,
                early_stopping=True
            )
            
            # Decode predictions
            decoded_predictions = token_processor.batch_decode(token_outputs, skip_special_tokens=True)
            all_gen_outputs.extend(decoded_predictions)
            all_true_summaries.extend(data_batch['summary'])
    
    return all_gen_outputs, all_true_summaries


def infer_causal_summaries(artifact_model, token_processor, test_set, compute_device, max_tokens=64, batch_dimension=4):
    """Executes summary generation using a causal language model."""
    artifact_model.eval()
    all_gen_outputs = []
    all_true_summaries = []
    
    with th.no_grad():
        # Iterate over the dataset in batches
        for start_index in progress_bar(range(0, len(test_set), batch_dimension), desc="Executing Causal LM"):
            end_index = min(start_index + batch_dimension, len(test_set))
            data_batch = test_set[start_index:end_index]
            
            # Formulate instruction prompts
            instruction_prompts = [
                f"Generate a single-sentence summary for the article provided:\n\nArticle:\n{doc}\n\nSummary:"
                for doc in data_batch['document']
            ]
            
            # Tokenize prompts
            token_inputs = token_processor(
                instruction_prompts,
                max_length=512,
                padding=True,
                truncation=True,
                return_tensors='pt'
            ).to(compute_device)
            
            # Perform generation
            token_outputs = artifact_model.generate(
                token_inputs['input_ids'],
                attention_mask=token_inputs['attention_mask'],
                max_new_tokens=max_tokens,
                num_beams=4,
                early_stopping=True,
                pad_token_id=token_processor.pad_token_id
            )
            
            # Decode and trim prompt
            decoded_predictions = []
            for j, output_sequence in enumerate(token_outputs):
                # The prediction starts after the length of the original input prompt
                generated_segment = output_sequence[token_inputs['input_ids'][j].shape[0]:]
                summary_text = token_processor.decode(generated_segment, skip_special_tokens=True)
                decoded_predictions.append(summary_text.strip())
            
            all_gen_outputs.extend(decoded_predictions)
            all_true_summaries.extend(data_batch['summary'])
    
    return all_gen_outputs, all_true_summaries


def process_inference_run(exec_config):
    """Main function to orchestrate model loading, inference, and result saving."""
    
    # 1. Setup Device
    compute_device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Active processing unit: {compute_device}")
    
    # 2. Load Model Components
    print(f"Retrieving model from storage: {exec_config.model_path}...")
    
    if exec_config.model_type == 'seq2seq':
        token_processor = Tknzr.from_pretrained(exec_config.model_path)
        artifact_model = EncDecModel.from_pretrained(exec_config.model_path).to(compute_device)
    elif exec_config.model_type == 'causal':
        # Causal LMs often require left padding for batch generation
        token_processor = Tknzr.from_pretrained(exec_config.model_path, padding_side='left') 
        artifact_model = CausalModel.from_pretrained(
            exec_config.model_path,
            dtype=th.float16, 
            device_map='auto'
        )
        if token_processor.pad_token is None:
            token_processor.pad_token = token_processor.eos_token
    else:
        raise ValueError(f"Invalid model classification provided: {exec_config.model_type}")
    
    print("Model components ready.")
    
    # 3. Load Dataset
    print("Loading XSum test partition...")
    full_dataset = fetch_data('xsum', trust_remote_code=True)
    test_partition = full_dataset['test']
    
    if exec_config.num_samples > 0:
        test_partition = test_partition.select(range(min(exec_config.num_samples, len(test_partition))))
    
    print(f"Evaluation size: {len(test_partition)} documents.")
    
    # 4. Generate Predictions
    print("Beginning summary generation phase...")
    if exec_config.model_type == 'seq2seq':
        predictions_list, references_list = infer_seq2seq_summaries(
            artifact_model, token_processor, test_partition, compute_device, exec_config.max_len, exec_config.batch_size
        )
    else:
        predictions_list, references_list = infer_causal_summaries(
            artifact_model, token_processor, test_partition, compute_device, exec_config.max_len, exec_config.batch_size
        )
    
    # 5. Save and Report Results
    os.makedirs(exec_config.output_dir, exist_ok=True)
    
    final_data = {
        'predicted_summaries': predictions_list,
        'true_references': references_list
    }
    
    output_filename = os.path.join(exec_config.output_dir, f'inference_results_{exec_config.model_name_tag}.json')
    with open(output_filename, 'w') as file_handle:
        json.dump(final_data, file_handle, indent=2)
    
    print(f"Final data saved to: {output_filename}")
    
    # Sample Output Review
    print("\n=== Snapshot of Generated Output ===")
    for k in range(min(3, len(predictions_list))):
        print(f"\nExample #{k+1}:")
        print(f"Ref. Summary: {references_list[k]}")
        print(f"Pred. Summary: {predictions_list[k]}")


if __name__ == '__main__':
    script_parser = ap.ArgumentParser(description='Evaluation Runner for LLMs')
    
    script_parser.add_argument('--model_path', type=str, required=True, help='Local directory path to the saved model')
    script_parser.add_argument('--model_type', type=str, required=True, choices=['seq2seq', 'causal'], help='Model architecture type')
    script_parser.add_argument('--model_name_tag', type=str, required=True, help='Tag name for the output file')
    script_parser.add_argument('--output_dir', type=str, default='./inference_logs', help='Directory for saving results')
    script_parser.add_argument('--batch_size', type=int, default=8, help='Inference batch size')
    script_parser.add_argument('--max_len', type=int, default=64, help='Maximum token length for generated output')
    script_parser.add_argument('--num_samples', type=int, default=-1, help='Specific number of samples to process (use -1 for all)')
    
    execution_args = script_parser.parse_args()
    
    process_inference_run(execution_args)