import torch as th
import json
import os
from pathlib import Path as FilePath
import numpy as np
from collections import Counter
import string
# from rouge_score import rouge_scorer as RougeCalculator
from rouge_score import rouge_scorer

# sacrebleu is imported within the function to avoid global dependency issues if possible
from nltk.tokenize import word_tokenize
from bert_score import score as calculate_bert_score
import nltk
from tqdm import tqdm

# --- System & Setup Information ---
compute_unit = "cuda" if th.cuda.is_available() else "cpu"
print("="*80)
print("COMPUTATION ENVIRONMENT DETAILS")
print("="*80)
print(f"PyTorch Framework Version: {th.__version__}")
print(f"CUDA Hardware Detected: {th.cuda.is_available()}")
if th.cuda.is_available():
    print(f"CUDA Device Name: {th.cuda.get_device_name(0)}")
    print(f"CUDA Driver Version: {th.version.cuda}")
    print(f"Using primary device: {compute_unit}")
else:
    print(f"Using primary device: {compute_unit} (CPU)")
print("="*80)
print()

# --- NLTK Data Pre-check and Download ---
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading 'punkt' data...")
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading 'stopwords' data...")
    nltk.download('stopwords')

from nltk.corpus import stopwords
# Global set of English function words
ENGLISH_STOP_SET = set(stopwords.words('english'))


def retrieve_evaluation_data(file_path):
    """Loads a JSON file containing model predictions and ground truth data."""
    with open(file_path, 'r', encoding='utf-8') as file:
        json_data = json.load(file)
    # Use .get() for safe key access, with empty lists as defaults
    return (
        json_data.get('predictions', []), 
        json_data.get('references', []), 
        json_data.get('documents', [])
    )


def compute_rouge_metrics(generated_text, true_references):
    """Calculates ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    # score_engine = RougeCalculator(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    score_engine = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    r1_results, r2_results, rL_results = [], [], []
    
    # Process pair-wise scores
    for pred, ref in tqdm(zip(generated_text, true_references), total=len(generated_text), desc="  ROUGE", leave=False):
        scores = score_engine.score(ref, pred)
        r1_results.append(scores['rouge1'].fmeasure)
        r2_results.append(scores['rouge2'].fmeasure)
        rL_results.append(scores['rougeL'].fmeasure)
    
    def get_summary_stats(data):
        return {'mean': np.mean(data), 'std': np.std(data)}
        
    return {
        'ROUGE-1': get_summary_stats(r1_results),
        'ROUGE-2': get_summary_stats(r2_results),
        'ROUGE-L': get_summary_stats(rL_results)
    }


def compute_bleu_metric(generated_text, true_references):
    """Calculates the BLEU score using sacrebleu."""
    try:
        from sacrebleu.metrics import BLEU
        bleu_calculator = BLEU(effective_order=True)
        
        bleu_scores = []
        
        for pred, ref in tqdm(zip(generated_text, true_references), total=len(generated_text), desc="  BLEU", leave=False):
            # sacrebleu requires the reference to be a list of possible references
            score_obj = bleu_calculator.sentence_score(pred, [ref])
            # Convert sacrebleu's percentage score to a 0-1 range
            bleu_scores.append(score_obj.score / 100.0)
        
        return {
            'mean': np.mean(bleu_scores),
            'std': np.std(bleu_scores)
        }
    except Exception as e:
        print(f"Warning: BLEU metric calculation failed: {e}")
        return {'mean': 0.0, 'std': 0.0}


def compute_bert_score_metrics(generated_text, true_references, chunk_size=64):
    """Calculates BERTScore (Precision, Recall, F1) using a contextual embedding model."""
    try:
        print("Calculating BERTScore (using DeBERTa-base-mnli for speed)...")
        # Using DeBERTa-base-mnli is a common fast choice for summary evaluation
        P, R, F1 = calculate_bert_score(
            generated_text, 
            true_references, 
            model_type='microsoft/deberta-base-mnli',
            lang='en', 
            verbose=True,
            device=compute_unit,
            batch_size=chunk_size
        )
        
        # Note: .item() converts 0-dim tensor to standard Python scalar
        def get_tensor_stats(tensor):
            return {'mean': tensor.mean().item(), 'std': tensor.std().item()}
        
        return {
            'Precision': get_tensor_stats(P),
            'Recall': get_tensor_stats(R),
            'F1': get_tensor_stats(F1)
        }
    except Exception as e:
        print(f"Warning: BERTScore metric calculation failed: {e}")
        return {
            'Precision': {'mean': 0.0, 'std': 0.0},
            'Recall': {'mean': 0.0, 'std': 0.0},
            'F1': {'mean': 0.0, 'std': 0.0}
        }


def compute_compression_factor(generated_text, source_documents):
    """Calculates the ratio of summary length to document length (word count)."""
    if not source_documents:
        return {'mean': 0.0, 'std': 0.0, 'note': 'Source documents not available for this metric'}
    
    ratio_list = []
    for pred, doc in tqdm(zip(generated_text, source_documents), total=len(generated_text), desc="  Compression", leave=False):
        pred_word_count = len(pred.split())
        doc_word_count = len(doc.split())
        if doc_word_count > 0:
            ratio_list.append(pred_word_count / doc_word_count)
    
    if ratio_list:
        return {
            'mean': np.mean(ratio_list),
            'std': np.std(ratio_list)
        }
    return {'mean': 0.0, 'std': 0.0}


def compute_source_overlap(generated_text, source_documents):
    """
    Calculates extractiveness: percentage of content words in the summary 
    that are present in the corresponding source document.
    """
    if not source_documents:
        return {'mean': 0.0, 'std': 0.0, 'note': 'Source documents not available for this metric'}
    
    overlap_percentages = []
    
    for pred, doc in tqdm(zip(generated_text, source_documents), total=len(generated_text), desc="  Extractiveness", leave=False):
        # Tokenize and normalize (lowercase)
        pred_tokens = word_tokenize(pred.lower())
        doc_tokens = word_tokenize(doc.lower())
        
        # Filter for content words (remove stopwords and punctuation/non-alphanumeric)
        pred_content_words = [w for w in pred_tokens 
                              if w not in ENGLISH_STOP_SET and w not in string.punctuation and w.isalnum()]
        doc_content_set = set([w for w in doc_tokens 
                               if w not in ENGLISH_STOP_SET and w not in string.punctuation and w.isalnum()])
        
        if pred_content_words:
            overlap_count = sum(1 for w in pred_content_words if w in doc_content_set)
            overlap_percentage = (overlap_count / len(pred_content_words)) * 100
            overlap_percentages.append(overlap_percentage)
    
    if overlap_percentages:
        return {
            'mean': np.mean(overlap_percentages),
            'std': np.std(overlap_percentages)
        }
    return {'mean': 0.0, 'std': 0.0}


def evaluate_single_model(file_path, model_label):
    """Executes all metric calculations for one model configuration."""
    print(f"\n{'='*80}")
    print(f"MODEL BENCHMARKING: {model_label}")
    print(f"Source File: {file_path}")
    print(f"{'='*80}")
    
    generated_text, true_references, source_documents = retrieve_evaluation_data(file_path)
    
    if not generated_text or not true_references:
        print(f"Warning: Data missing (predictions/references) in {file_path}. Skipping.")
        return None
    
    print(f"Data successfully loaded: {len(generated_text)} pairs.")
    
    results_map = {
        'model_name': model_label,
        'num_samples': len(generated_text)
    }
    
    # 1. Lexical Overlap Metrics
    print("\nExecuting ROUGE score computation...")
    results_map['ROUGE_Metrics'] = compute_rouge_metrics(generated_text, true_references)
    
    print("Executing BLEU score computation...")
    results_map['BLEU_Metric'] = compute_bleu_metric(generated_text, true_references)
    
    # 2. Semantic Metric
    results_map['BERTScore_Metrics'] = compute_bert_score_metrics(generated_text, true_references)
    
    # 3. Content Metrics (if source documents are available)
    if source_documents:
        print("Executing Compression Factor calculation...")
        results_map['Compression_Factor'] = compute_compression_factor(generated_text, source_documents)
        
        print("Executing Source Overlap (Extractiveness) calculation...")
        results_map['Source_Overlap_Pct'] = compute_source_overlap(generated_text, source_documents)
    else:
        print("Source documents not found. Skipping document-based metrics.")
        results_map['Compression_Factor'] = {'note': 'Documents not available'}
        results_map['Source_Overlap_Pct'] = {'note': 'Documents not available'}
    
    print(f"✓ Analysis complete for {model_label}")
    
    return results_map


def main_evaluation_workflow():
    """Defines model configurations, runs analysis, and generates the final report."""
    # List of models to benchmark
    benchmark_configs = [
        # {
        #     'label': 'BART (Baseline)',
        #     'path': 'BART/bart_summaries_out2.json'
        # },
        # {
        #     'label': 'Llama3.2-1B (Causal LM)',
        #     'path': 'Llama3.2-1B/results/predictions_llama-3.2-1b-instruct-finetuned-xsum2.json'
        # },
        # {
        #     'label': 'T5-Base (Seq2Seq)',
        #     'path': 'T5/results/predictions_t5-base-finetuned-xsum2.json'
        # },
        # {
        #     'label': 'MoE-Hash-NoLB',
        #     'path': 'MoE/results/predictions_hash_noLB_mha.json'
        # },
        # {
        #     'label': 'MoE-Hash-WithLB',
        #     'path': 'MoE/results/predictions_hash_withLB_mha.json'
        # },
        # {
        #     'label': 'MoE-TopK-NoLB',
        #     'path': 'MoE/results/predictions_topk_noLB_mha.json'
        # },
        # {
        #     'label': 'MoE-TopK-WithLB-GQA',
        #     'path': 'MoE/results/predictions_topk_withLB_gqa.json'
        # },
        # {
        #     'label': 'MoE-TopK-WithLB',
        #     'path': 'MoE/results/predictions_topk_withLB_mha.json'
        # }
        {
            'label': 'LORA',
            'path': 'LORA/output_converted.json'
        }
    ]
    
    aggregated_results = []
    
    print("="*80)
    print("INITIATING SUMMARIZATION MODEL BENCHMARKING")
    print("="*80)
    
    for config in benchmark_configs:
        file_path = config['path']
        model_label = config['label']
        
        if not os.path.exists(file_path):
            print(f"\nWarning: Model results file not found at path: {file_path}. Skipping.")
            continue
        
        model_results = evaluate_single_model(file_path, model_label)
        if model_results:
            aggregated_results.append(model_results)
    
    # Save final results to a fileevaluation
    output_filename = 'comprehensive_evaluation_report.json'
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(aggregated_results, f, indent=2)
    print(f"\n{'='*80}")
    print(f"All analysis data saved to {output_filename}")
    
    # Generate Console Summary Report
    print(f"\n{'='*80}")
    print("FINAL CONSOLE SUMMARY REPORT")
    print("="*80)
    
    for result in aggregated_results:
        print(f"\nModel: {result['model_name']} (N={result['num_samples']})")
        print("-" * 60)
        
        # ROUGE
        print(f"ROUGE (F1):")
        print(f"  R-1: {result['ROUGE_Metrics']['ROUGE-1']['mean']:.4f} ± {result['ROUGE_Metrics']['ROUGE-1']['std']:.4f}")
        print(f"  R-2: {result['ROUGE_Metrics']['ROUGE-2']['mean']:.4f} ± {result['ROUGE_Metrics']['ROUGE-2']['std']:.4f}")
        print(f"  R-L: {result['ROUGE_Metrics']['ROUGE-L']['mean']:.4f} ± {result['ROUGE_Metrics']['ROUGE-L']['std']:.4f}")
        
        # BLEU
        print(f"\nBLEU Score: {result['BLEU_Metric']['mean']:.4f} ± {result['BLEU_Metric']['std']:.4f}")
        
        # BERTScore
        print(f"\nBERTScore:")
        print(f"  P: {result['BERTScore_Metrics']['Precision']['mean']:.4f} ± {result['BERTScore_Metrics']['Precision']['std']:.4f}")
        print(f"  R: {result['BERTScore_Metrics']['Recall']['mean']:.4f} ± {result['BERTScore_Metrics']['Recall']['std']:.4f}")
        print(f"  F1: {result['BERTScore_Metrics']['F1']['mean']:.4f} ± {result['BERTScore_Metrics']['F1']['std']:.4f}")
        
        # Compression and Extractiveness
        comp_data = result['Compression_Factor']
        ext_data = result['Source_Overlap_Pct']
        
        if 'note' not in comp_data:
            print(f"\nCompression Factor (Summary/Source): {comp_data['mean']:.4f} ± {comp_data['std']:.4f}")
            print(f"Source Overlap (Extractiveness): {ext_data['mean']:.2f}% ± {ext_data['std']:.2f}%")
        else:
            print(f"\nCompression Factor: Not available ({comp_data['note'].lower()})")
            print(f"Source Overlap: Not available ({ext_data['note'].lower()})")
    
    print(f"\n{'='*80}")
    print("Benchmarking process successfully concluded!")
    print("="*80)


if __name__ == "__main__":
    main_evaluation_workflow()