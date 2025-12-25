import torch as th
from transformers import AutoTokenizer as Tokenizer
from datasets import load_dataset as fetch_data
from tqdm import tqdm as progress_bar
import argparse as ap
import json
import os
from moe_transformer import MixtureOfExpertsTransformer # Renamed import

def restore_model_state(artifact_path, compute_unit):
    """Loads model, tokenizer, and configuration from a saved checkpoint."""
    
    # Load checkpoint data
    checkpoint_data = th.load(artifact_path, map_location=compute_unit)
    
    # Extract configuration arguments
    # Use .get() and fallbacks for safety with older/different checkpoint formats
    config_args = checkpoint_data['args']
    if not isinstance(config_args, dict):
        config_args = vars(config_args)
    
    # Initialize tokenizer (same base as used for training)
    token_processor = Tokenizer.from_pretrained('facebook/bart-base')
    if token_processor.pad_token is None: 
        token_processor.pad_token = token_processor.eos_token
    
    # Reconstruct the model architecture
    restored_model = MixtureOfExpertsTransformer(
        vocabulary_size=token_processor.vocab_size,
        model_dim=config_args['d_model'],
        n_heads=config_args['nhead'],
        n_enc_layers=config_args['num_encoder_layers'],
        n_dec_layers=config_args['num_decoder_layers'],
        ffn_dim=config_args['d_ff'],
        num_experts=config_args['num_experts'],
        top_k=config_args['top_k'],
        router_type=config_args['router_type'],
        dropout=config_args['dropout'],
        max_seq_len=config_args['max_src_len'],
        use_load_balancing=config_args.get('use_load_balancing', True),
        pad_id=token_processor.pad_token_id,
        attention_type=config_args.get('attention_type', 'mha'),
        n_kv_groups=config_args.get('n_kv_heads')
    ).to(compute_unit)
    
    # Load saved weights
    restored_model.load_state_dict(checkpoint_data['model_state_dict'])
    restored_model.eval()
    
    return restored_model, token_processor, config_args

def execute_autoregression(model_nn, token_processor, eval_data, compute_unit, max_tokens=64, batch_dimension=8):
    """Performs token-by-token autoregressive decoding and tracks expert usage."""
    model_nn.eval()
    all_predicted_text, all_true_summaries = [], []
    
    # Reset usage counters before starting inference
    model_nn.clear_unit_counters()
    
    with th.no_grad():
        for i in progress_bar(range(0, len(eval_data), batch_dimension), desc="Autoregressing"):
            batch = eval_data[i:min(i + batch_dimension, len(eval_data))]
            
            # Tokenize source documents
            source_encoded = token_processor(
                batch['document'], max_length=256, padding='max_length', 
                truncation=True, return_tensors='pt'
            )
            src_ids = source_encoded['input_ids'].to(compute_unit)
            src_mask = source_encoded['attention_mask'].to(compute_unit)
            
            # Create padding mask for encoder
            src_padding_mask = (src_mask == 0)
            
            # 1. ENCODER PASS: Generate memory tensor
            memory_tensor, _ = model_nn.encode_stage(src_ids, src_padding_mask)
            
            # Initialize decoder input with BOS token
            start_token_id = token_processor.bos_token_id
            end_token_id = token_processor.eos_token_id
            
            # Start sequence: [Batch_Size, 1] tensor of BOS IDs
            target_sequence = th.ones(src_ids.size(0), 1).fill_(start_token_id).long().to(compute_unit)
            
            # 2. DECODER LOOP: Generate token by token
            for _ in range(max_tokens - 1):
                # Create look-ahead mask for decoder self-attention
                target_causal_mask = model_nn.create_causal_mask(target_sequence.size(1)).to(compute_unit)
                
                # Decode current sequence
                decoded_output, _ = model_nn.decode_stage(target_sequence, memory_tensor, target_causal_mask)
                
                # Project the last token's output to vocabulary size
                logits = model_nn.output_map(decoded_output[:, -1, :])
                
                # Select the next token (greedy decoding)
                next_token_id = logits.argmax(dim=-1, keepdim=True)
                
                # Append to sequence
                target_sequence = th.cat([target_sequence, next_token_id], dim=1)
                
                # Stop if all sequences have generated the EOS token
                if (next_token_id == end_token_id).all(): 
                    break
            
            # Decode the generated sequences
            decoded_text = token_processor.batch_decode(target_sequence, skip_special_tokens=True)
            all_predicted_text.extend(decoded_text)
            all_true_summaries.extend(batch['summary'])
    
    # Collect final expert usage statistics
    expert_metrics = model_nn.query_unit_utilization()
    return all_predicted_text, all_true_summaries, expert_metrics

def orchestrate_inference(config):
    compute_unit = th.device('cuda' if th.cuda.is_available() else 'cpu')
    print(f"Using compute unit: {compute_unit}")
    
    print("Restoring model components...")
    model_nn, token_processor, model_config_args = restore_model_state(config.checkpoint_path, compute_unit)
    
    # Determine configuration name from the checkpoint file name
    config_tag = os.path.basename(config.checkpoint_path).replace('optimal_model_', '').replace('.pt', '')
    print(f"Model config identified: {config_tag}")

    # Load evaluation dataset
    eval_data = fetch_data('xsum')['test']
    
    # Limit samples if requested (use -1 for all)
    if config.num_samples > 0:
        eval_data = eval_data.select(range(min(config.num_samples, len(eval_data))))
    
    print(f"Evaluation dataset size: {len(eval_data)}")
    
    # Execute generation
    predictions_list, references_list, expert_metrics = execute_autoregression(
        model_nn, token_processor, eval_data, compute_unit, config.max_len, config.batch_size)
    
    # Save results
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Convert numpy arrays in expert metrics to lists for JSON serialization
    processed_usage = {
        'encoder': [usage.tolist() for usage in expert_metrics['encoder_units']],
        'decoder': [usage.tolist() for usage in expert_metrics['decoder_units']]
    }
    
    final_report = {
        'config_name': config_tag,
        'predictions': predictions_list,
        'references': references_list,
        'documents': eval_data['document'],
        'expert_usage': processed_usage
    }
    
    output_filename = os.path.join(config.output_dir, f'predictions_{config_tag}.json')
    with open(output_filename, 'w') as f:
        json.dump(final_report, f, indent=2)
    
    print(f"Evaluation report saved to {output_filename}")
    
    # Display sample outputs
    print("\n" + "="*80)
    print("SAMPLE PREDICTIONS")
    print("="*80)
    for i in range(min(3, len(predictions_list))):
        print(f"\nSample {i+1}:")
        print(f"Ground Truth: {references_list[i]}")
        print(f"Model Output: {predictions_list[i]}")

if __name__ == '__main__':
    parser = ap.ArgumentParser(description='Inference and Evaluation for MoE Transformer')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to the model checkpoint file.')
    parser.add_argument('--output_dir', type=str, default='./evaluation_reports', help='Directory to save the final JSON results.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for generation.')
    parser.add_argument('--max_len', type=int, default=64, help='Maximum tokens to generate.')
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of test samples to process (-1 for all).')
    
    inference_config = parser.parse_args()
    orchestrate_inference(inference_config)