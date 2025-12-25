#!/usr/bin/env python
r"""
process_text_for_summarization.py

Executes document summarization using the 'facebook/bart-large-xsum' model on the XSum test set
or user-provided input. Outputs a JSON file containing the original text, the generated
summary, and the reference summary (if available).

Usage Examples:
python .\process_text_for_summarization.py            # Loads the XSum test dataset
python .\process_text_for_summarization.py --source-data-path custom_texts.txt --output-path results.json
python .\process_text_for_summarization.py --batch-size 16 --beam-count 4

Requirements:
pip install transformers datasets torch tqdm

Note: GPU acceleration is recommended for optimal performance on large datasets.
"""
import argparse
import json
import os
from tqdm import tqdm

def establish_configuration():
    """Sets up command-line arguments for the script."""
    cfg_parser = argparse.ArgumentParser(description='BART Summarization Runner')
    cfg_parser.add_argument('--source-data-path', type=str, default=None,
                   help='Input document source: a newline-separated text file, or a JSON/JSON-lines file with "document" fields. Defaults to XSum test data.')
    cfg_parser.add_argument('--output-path', type=str, default='bart_summary_results.json', help='File path for the resulting JSON array.')
    cfg_parser.add_argument('--batch-size', type=int, default=8, help='Number of examples to process per batch.')
    cfg_parser.add_argument('--max-summary-len', type=int, default=60, help='Maximum length for the generated summary.')
    cfg_parser.add_argument('--min-summary-len', type=int, default=10, help='Minimum length for the generated summary.')
    cfg_parser.add_argument('--beam-count', type=int, default=5, help='Number of beams for beam search.')
    cfg_parser.add_argument('--hardware-device', type=str, default=None, help='Explicit Torch device (e.g., "cuda", "cpu").')
    return cfg_parser.parse_args()

def acquire_document_corpus(source_path):
    """
    Loads documents from the specified file path.
    Handles plain text (line-by-line) and JSON formats (array or lines).
    Returns a list of dictionaries with 'document' and optional 'reference_summary'.
    """
    if source_path is None:
        return None
    
    document_set = []

    # 1. Attempt to load as JSON array
    try:
        with open(source_path, 'r', encoding='utf-8') as data_file:
            content = data_file.read().strip()
            if content.startswith('['):
                records = json.loads(content)
                for rec in records:
                    if isinstance(rec, dict) and 'document' in rec:
                        document_set.append({
                            'document': rec['document'], 
                            'reference_summary': rec.get('summary', None)
                        })
                if document_set:
                    return document_set
    except Exception:
        # Ignore errors if not a JSON array
        pass
    
    # 2. Attempt to load as JSON lines or plain text
    try:
        with open(source_path, 'r', encoding='utf-8') as data_file:
            for line_content in data_file:
                line_content = line_content.strip()
                if not line_content:
                    continue
                
                doc_text = None
                ref_summary = None
                
                try:
                    # Try to parse as JSON object
                    record_obj = json.loads(line_content)
                    if isinstance(record_obj, dict) and 'document' in record_obj:
                        doc_text = record_obj['document']
                        ref_summary = record_obj.get('summary', None)
                except Exception:
                    # Fallback: treat the entire line as a document
                    doc_text = line_content
                
                if doc_text:
                    document_set.append({'document': doc_text, 'reference_summary': ref_summary})

        return document_set
    except Exception as e:
        raise RuntimeError(f'Data ingestion failed for {source_path}: {e}')

def run_summarization():
    """Main execution function to load data, run the model, and save results."""
    config = establish_configuration()

    # Lazy imports for better startup time
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch

    # Determine processing device
    device = config.hardware_device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Active processing device: {device}')

    # Load input data
    input_data_list = None
    if config.source_data_path:
        input_data_list = acquire_document_corpus(config.source_data_path)
        if not input_data_list:
            raise RuntimeError('No valid documents were loaded from the source path.')
        print(f'Acquired {len(input_data_list)} documents from {config.source_data_path}')
    else:
        # Load XSum test set from Hugging Face Datasets
        try:
            from datasets import load_dataset
        except ImportError:
            raise RuntimeError('The "datasets" package is required for XSum loading. Please run: pip install datasets')
        
        print('Fetching XSum test split (downloading if not cached)...')
        try:
            # Use direct Parquet link for dataset stability
            dataset_split = load_dataset('parquet', data_files={
                'test': 'https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet'
            }, split='test')
        except Exception as err:
            raise RuntimeError(f'Could not load XSum data: {err}')
            
        # Standardize data structure
        input_data_list = [{'document': ex['document'], 'reference_summary': ex['summary']} for ex in dataset_split]
        print(f'Loaded {len(input_data_list)} documents from the XSum test dataset.')

    # Initialize model components
    MODEL_IDENTIFIER = 'facebook/bart-large-xsum'
    print(f'Loading model: {MODEL_IDENTIFIER}')
    tokenizer_obj = AutoTokenizer.from_pretrained(MODEL_IDENTIFIER)
    # Using safetensors for enhanced security
    seq2seq_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_IDENTIFIER, use_safetensors=True)
    seq2seq_model.to(device).eval()

    
    final_output_list = []
    batch_size_val = config.batch_size
    total_docs = len(input_data_list)
    batch_count = (total_docs + batch_size_val - 1) // batch_size_val
    
    # Process data in batches
    for idx in tqdm(range(batch_count), desc='Summarizing'):
        start_idx = idx * batch_size_val
        end_idx = (idx + 1) * batch_size_val
        current_batch_records = input_data_list[start_idx:end_idx]
        current_batch_texts = [item['document'] for item in current_batch_records]
        
        # Tokenize batch
        tokenized_inputs = tokenizer_obj(current_batch_texts, 
                                         return_tensors='pt', 
                                         truncation=True, 
                                         padding=True, 
                                         max_length=1024)
        
        input_tensor = tokenized_inputs.input_ids.to(device)
        mask_tensor = tokenized_inputs.attention_mask.to(device)
        
        with torch.no_grad():
            # Generate summaries
            generated_token_ids = seq2seq_model.generate(
                input_ids=input_tensor,
                attention_mask=mask_tensor,
                max_length=config.max_summary_len,
                min_length=config.min_summary_len,
                num_beams=config.beam_count,
                length_penalty=1.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
                use_cache=True,
            )
            
        # Decode generated tokens back to text
        summarized_texts = tokenizer_obj.batch_decode(generated_token_ids, 
                                                      skip_special_tokens=True, 
                                                      clean_up_tokenization_spaces=True)
        
        # Structure the results
        for j, summary_text in enumerate(summarized_texts):
            original_record = current_batch_records[j]
            final_output_list.append({
                'original_document': original_record['document'],
                'prediction_summary': summary_text,
                'reference_summary': original_record['reference_summary']
            })

    # Write the final JSON output
    destination_path = config.output_path
    with open(destination_path, 'w', encoding='utf-8') as writer:
        json.dump(final_output_list, writer, ensure_ascii=False, indent=2)

    print(f'Successfully wrote {len(final_output_list)} records to {destination_path}')

if __name__ == '__main__':
    run_summarization()