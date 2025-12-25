import json
import os
import numpy as np
import torch
from tqdm import tqdm

# Import SummaC components
try:
    from summac.model_conv import SummaCConv
except ImportError:
    print("FATAL ERROR: SummaC library not found. Please run 'pip install summac datasets'.")
    SummaCConv = None

# Detect CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print("="*80)
print("SYSTEM INFORMATION")
print("="*80)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Using device: {device}")
else:
    print(f"Using device: {device} (CPU)")
print("="*80)
print()

# --- Core Utility ---

def load_json_file(filepath):
    """Load JSON file and return predictions, references, and documents."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('predictions', []), data.get('references', []), data.get('documents', [])


# --- SummaC Factual Consistency Metric ---

def calculate_summac_score(predictions, documents, device=device):
    """
    Calculate Factual Consistency using the SummaC-Conv metric.
    Compares the generated summary (prediction) against the source document.
    """
    if SummaCConv is None:
        return {'mean': 0.0, 'std': 0.0, 'note': 'SummaC not installed'}
    
    if not documents:
        return {'mean': 0.0, 'std': 0.0, 'note': 'No documents available for factual checking'}

    print("Calculating SummaC (Factual Consistency) scores...")

    try:
        # Initialize SummaC-Conv model
        model = SummaCConv(
            models=['dac'], 
            granularity="sentence", 
            n_rows=1,
            device=device
        )
        
        # Calculate scores: source_texts=documents, generated_texts=predictions
        # SummaC returns scores between 0 and 1, where 1 is perfectly consistent.
        summac_scores = model.score(documents, predictions)['scores']
        
        return {
            'mean': np.mean(summac_scores),
            'std': np.std(summac_scores)
        }
    except Exception as e:
        print(f"SummaC calculation error: {e}")
        return {'mean': 0.0, 'std': 0.0, 'note': f'SummaC Error: {e}'}


# --- Analyze Model Function ---

def analyze_model(filepath, model_name):
    """Analyze a single model and return SummaC metric."""
    print(f"\n{'='*80}")
    print(f"ANALYZING: {model_name}")
    print(f"File: {filepath}")
    print(f"{'='*80}")
    
    predictions, references, documents = load_json_file(filepath)
    
    if not predictions:
        print(f"Warning: No predictions found in {filepath}")
        return None
    
    # We only care about consistency with the source document
    if not documents:
        print(f"Warning: No documents found in {filepath}. Cannot calculate SummaC.")
        return None

    print(f"Loaded {len(predictions)} predictions and {len(documents)} documents")
    
    results = {
        'model_name': model_name,
        'num_samples': len(predictions)
    }
    
    # Factual Consistency Metric
    results['SummaC'] = calculate_summac_score(predictions, documents, device=device)
    
    print(f"✓ Completed analysis for {model_name}")
    
    return results


# --- Main Function ---

def main():
    """Main function to analyze all models."""
    # Define model configurations (Update paths as needed)
    models = [
        {
            'name': 'BART',
            'path': 'BART/bart_summaries_out2.json'
        },
        {
            'name': 'Llama3.2-1B',
            'path': 'Llama3.2-1B/results/predictions_llama-3.2-1b-instruct-finetuned-xsum2.json'
        },
        {
            'name': 'T5-Base',
            'path': 'T5/results/predictions_t5-base-finetuned-xsum2.json'
        },
        {
            'name': 'MoE-Hash-NoLB-MHA',
            'path': 'MoE/results/predictions_hash_noLB_mha.json'
        },
        {
            'name': 'MoE-Hash-WithLB-MHA',
            'path': 'MoE/results/predictions_hash_withLB_mha.json'
        },
        {
            'name': 'MoE-TopK-NoLB-MHA',
            'path': 'MoE/results/predictions_topk_noLB_mha.json'
        },
        {
            'name': 'MoE-TopK-WithLB-GQA',
            'path': 'MoE/results/predictions_topk_withLB_gqa.json'
        },
        {
            'name': 'MoE-TopK-WithLB-MHA',
            'path': 'MoE/results/predictions_topk_withLB_mha.json'
        }
    ]
    
    all_results = []
    
    print("="*80)
    print("SUMMARIZATION MODELS FACTUAL CONSISTENCY EVALUATION (SummaC)")
    print("="*80)
    
    for model in models:
        filepath = model['path']
        model_name = model['name']
        
        if not os.path.exists(filepath):
            print(f"\nWarning: File not found - {filepath}")
            continue
        
        results = analyze_model(filepath, model_name)
        if results:
            all_results.append(results)
    
    # Save results to JSON
    output_file = 'summac_evaluation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*80}")
    print(f"Results saved to {output_file}")
    
    # Create a summary report
    print(f"\n{'='*80}")
    print("SUMMARY REPORT")
    print("="*80)
    
    for result in all_results:
        print(f"\n{result['model_name']}")
        print("-" * 60)
        print(f"Number of samples: {result['num_samples']}")
        
        # Print SummaC Score
        summac_data = result['SummaC']
        if 'note' in summac_data:
            print(f"\nSummaC Factual Consistency: {summac_data['note']}")
        else:
            print(f"\nSummaC Factual Consistency: {summac_data['mean']:.4f} ± {summac_data['std']:.4f}")
    
    print(f"\n{'='*80}")
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    main()