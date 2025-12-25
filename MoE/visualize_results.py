import json
import os
import argparse as ap
import matplotlib.pyplot as plt
import numpy as np
import textwrap

def generate_utilization_charts(util_metrics, experiment_id, artifact_path):
    """Produces and saves bar charts illustrating expert utilization rates."""
    
    # Iterate through encoder and decoder layers
    for component_type in ['encoder', 'decoder']:
        for layer_index, utilization_data in enumerate(util_metrics[component_type]):
            
            unit_count = len(utilization_data)
            unit_indices = np.arange(unit_count)
            
            plt.figure(figsize=(10, 6))
            # Create bar plot
            plt.bar(unit_indices, utilization_data, color='teal')
            
            plt.xlabel('Expert Unit Identifier')
            plt.ylabel('Token Routing Frequency (%)')
            
            # Title construction
            title_text = f'Expert Routing Profile: {experiment_id.upper()} - {component_type.capitalize()} Layer {layer_index}'
            plt.title(title_text)
            
            plt.xticks(unit_indices)
            # Set y-axis limit slightly above max value for better label visibility
            y_limit = max(utilization_data) * 1.2 if max(utilization_data) > 0 else 0.1
            plt.ylim(0, y_limit)
            
            plt.grid(axis='y', linestyle=':', alpha=0.6)
            
            # Add percentage labels above each bar
            for idx, val in enumerate(utilization_data):
                plt.text(idx, val + 0.005, f'{val*100:.2f}%', ha='center')

            # Save the chart
            chart_filename = os.path.join(artifact_path, f"{experiment_id}_{component_type}_layer_{layer_index}_usage.png")
            plt.savefig(chart_filename)
            plt.close()

def present_summary_examples(evaluation_results, count_limit=5):
    """Outputs a selection of document, reference, and prediction triples to the console."""
    experiment_id = evaluation_results['config_name']
    print("\n" + "#"*80)
    print(f"Sample Generation Results for: {experiment_id.upper()}")
    print("#"*80)

    for i in range(min(count_limit, len(evaluation_results['predictions']))):
        print(f"\n--- Example Record {i+1} ---")
        
        # Original Document
        doc_content = evaluation_results['documents'][i]
        wrapped_doc = "\n".join(textwrap.wrap(f"SOURCE TEXT: {doc_content}", width=90))
        print(wrapped_doc)
        
        # Reference Summary
        ref_content = evaluation_results['references'][i]
        wrapped_ref = "\n".join(textwrap.wrap(f"GROUND TRUTH: {ref_content}", width=90))
        print(f"\n{wrapped_ref}")
        
        # Predicted Summary
        pred_content = evaluation_results['predictions'][i]
        wrapped_pred = "\n".join(textwrap.wrap(f"MODEL OUTPUT: {pred_content}", width=90))
        print(f"\n{wrapped_pred}")

def orchestrate_visualization(config):
    """Coordinates the loading of results and generation of plots/samples."""
    
    # Ensure the output directory exists
    os.makedirs(config.artifact_path, exist_ok=True)
    
    print(f"Accessing evaluation data from: {config.input_results_path}")
    with open(config.input_results_path, 'r') as data_file:
        evaluation_results = json.load(data_file)
    
    experiment_id = evaluation_results['config_name']
    
    # 1. Show summary samples
    present_summary_examples(evaluation_results, count_limit=config.sample_count)
    
    # 2. Plotting expert metrics
    print(f"\nStarting chart generation for expert metrics ({experiment_id})...")
    generate_utilization_charts(evaluation_results['expert_usage'], experiment_id, config.artifact_path)
    print(f"All utilization charts saved to {config.artifact_path}")

if __name__ == '__main__':
    parser = ap.ArgumentParser(description='Mixture of Experts Model Results Visualizer')
    parser.add_argument('--input_results_path', type=str, required=True, help='Full path to the JSON file containing predictions and expert usage data.')
    parser.add_argument('--artifact_path', type=str, default='./visualization_outputs', help='Destination directory for saving generated charts.')
    parser.add_argument('--sample_count', type=int, default=3, help='Maximum number of sample summaries to display in the console.')
    
    execution_config = parser.parse_args()
    orchestrate_visualization(execution_config)