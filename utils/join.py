import json
import os

def load_json_file(filepath):
    """Loads and returns the content of a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file '{filepath}' was not found.")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def merge_json_documents_from_files(file_path_1, file_path_2, output_file_path):
    """
    Loads data from two JSON files, merges the documents from the first 
    with predictions/references from the second, and saves the result.
    """
    print(f"Loading data from: {file_path_1} and {file_path_2}...")
    
    # 1. Load Data
    try:
        data_list_1 = load_json_file(file_path_1)
        data_dict_2 = load_json_file(file_path_2)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Extract Documents from the first file (List of Dicts)
    # Ensure data_list_1 is actually a list before proceeding
    if not isinstance(data_list_1, list):
        print(f"Error: The first file '{file_path_1}' is expected to contain a JSON array (list), but found a {type(data_list_1).__name__}.")
        return

    documents = [item.get("original_document", "") for item in data_list_1]

    # 3. Construct the Merged Data (keeping pred/refs from second file)
    merged_data = {
        "predictions": data_dict_2.get("predictions", []),
        "references": data_dict_2.get("references", []),
        "documents": documents
    }

    # 4. Alignment Check
    pred_len = len(merged_data["predictions"])
    doc_len = len(merged_data["documents"])
    
    if pred_len != doc_len:
        print(f"\n⚠️ WARNING: Sample mismatch detected!")
        print(f"Predictions count: {pred_len}, Documents count: {doc_len}")
        print("This may cause incorrect evaluation results if samples are misaligned.")

    # 5. Save the Merged Data
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2)

    print(f"\n✅ Merge complete. Combined data saved to: {output_file_path}")
    print(f"This file contains {pred_len} samples and is ready for the evaluation script.")


# --- Configuration ---

# Path to the JSON file with the list structure (where documents are)
FILE_PATH_1 = 'BART/bart_summaries_out.json' 

# Path to the JSON file with the dictionary structure (where predictions/references are)
FILE_PATH_2 = 'Llama3.2-1B/results/predictions_llama-3.2-1b-instruct-finetuned-xsum.json'

# Path for the combined output file
OUTPUT_FILE = 'Llama3.2-1B/results/predictions_llama-3.2-1b-instruct-finetuned-xsum2.json'


if __name__ == "__main__":
    # NOTE: You must create the input files (FILE_PATH_1 and FILE_PATH_2) 
    # with your actual data before running this script.
    
    merge_json_documents_from_files(FILE_PATH_1, FILE_PATH_2, OUTPUT_FILE)