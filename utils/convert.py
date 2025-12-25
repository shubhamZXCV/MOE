import json
import os
import sys

def convert_json_format_from_file(input_filepath, output_filepath):
    """
    Reads a JSON file (list of dicts), converts its structure 
    to a single dict of lists, and saves the result to a new file.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found at '{input_filepath}'")
        sys.exit(1)

    print(f"Loading data from: {input_filepath}...")
    
    # 1. Load the input data
    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON in '{input_filepath}': {e}")
        sys.exit(1)
        
    if not isinstance(data_list, list):
        print(f"Error: Input file expected a JSON array (list), but found {type(data_list).__name__}.")
        sys.exit(1)

    # 2. Initialize the desired output structure
    output_data = {
        "predictions": [],
        "references": [],
        "documents": []
    }

    # 3. Iterate through the input list and populate the output lists
    # Note: Keys are mapped as follows:
    # "predictions" <-> "prediction_summary"
    # "references" <-> "reference_summary"
    # "documents" <-> "original_document"
    for item in data_list:
        if isinstance(item, dict):
            # We use the keys from the first JSON structure provided in the last prompt
            output_data["predictions"].append(item.get("predictions", ""))
            output_data["references"].append(item.get("references", ""))
            output_data["documents"].append(item.get("documents", ""))
        else:
            print(f"Warning: Skipped a non-dictionary item: {item}")

    # 4. Save the new dictionary to the output file
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✅ Conversion complete. Total samples processed: {len(data_list)}")
    print(f"Output saved to: {output_filepath}")

# --- Main Execution ---
if __name__ == '__main__':
    # Define your input and output file paths here
    INPUT_FILE_PATH = 'MoE/results/predictions_hash_withLB_mha.json'
    OUTPUT_FILE_PATH = 'MoE/results/predictions_hash_withLB_mha_converted.json'

    # Run the conversion
    convert_json_format_from_file(INPUT_FILE_PATH, OUTPUT_FILE_PATH)