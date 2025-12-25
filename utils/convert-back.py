import json
import os
import sys

def convert_json_format_to_file(input_filepath, output_filepath):
    """
    Reads a JSON file (single dict of lists), converts its structure 
    back to a list of dicts, and saves the result to a new file.
    
    This is the inverse of the original conversion script.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found at '{input_filepath}'")
        sys.exit(1)

    print(f"Loading column-oriented data from: {input_filepath}...")
    
    # 1. Load the input data
    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            data_dict = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON in '{input_filepath}': {e}")
        sys.exit(1)
        
    if not isinstance(data_dict, dict):
        print(f"Error: Input file expected a JSON object (dict), but found {type(data_dict).__name__}.")
        sys.exit(1)

    # 2. Check for required keys and lengths
    keys = ["predictions", "references", "documents"]
    if not all(k in data_dict for k in keys):
        print(f"Error: Input dictionary is missing one or more required keys: {keys}")
        sys.exit(1)

    # Get the lengths of all lists
    lengths = [len(data_dict[k]) for k in keys]
    if not all(l == lengths[0] for l in lengths):
        print("Error: The lists for 'predictions', 'references', and 'documents' must all have the same length.")
        sys.exit(1)

    num_samples = lengths[0]
    
    # 3. Initialize the desired output structure (list of dicts)
    output_data_list = []

    # 4. Iterate by index and construct the output dictionaries
    # Keys are mapped as follows (inverse of original script):
    # "prediction_summary" <-> "predictions"
    # "reference_summary" <-> "references"
    # "original_document" <-> "documents"
    for i in range(num_samples):
        item = {
            "prediction_summary": data_dict["predictions"][i],
            "reference_summary": data_dict["references"][i],
            "original_document": data_dict["documents"][i]
        }
        output_data_list.append(item)

    # 5. Save the new list to the output file
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(output_data_list, f, indent=2)

    print(f"\n✅ Inverse conversion complete. Total samples reconstructed: {num_samples}")
    print(f"Output saved to: {output_filepath}")

# --- Main Execution ---
if __name__ == '__main__':
    # Define your input and output file paths here
    # INPUT_FILE_PATH should be the output file from your original script
    INPUT_FILE_PATH = 'MoE/results/predictions_topk_withLB_mha.json'
    # OUTPUT_FILE_PATH is the file that will contain the original, row-oriented structure
    OUTPUT_FILE_PATH = 'MoE/results/predictions_topk_withLB_mha_reconstructed.json'

    # Run the conversion
    convert_json_format_to_file(INPUT_FILE_PATH, OUTPUT_FILE_PATH)