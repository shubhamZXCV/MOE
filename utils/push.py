from huggingface_hub import HfApi, create_repo
import os # Import the os module to help with path manipulation

# --- Model & Repository Configuration ---
repo_id = "shubhamZXCV/moe" # Your target repository on the Hugging Face Hub
base_dir = "MoE/outputs" # Directory containing your local .pt files
model_files = [
    "best_model_hash_noLB_mha.pt",
    "best_model_hash_withLB_mha.pt",
    "best_model_topk_noLB_mha.pt",
    "best_model_topk_withLB_gqa.pt",
    "best_model_topk_withLB_mha.pt"
]

# 1. Initialize the API client
api = HfApi()

# IMPORTANT: You must be logged in! Run 'huggingface-cli login' in your terminal first.

# 2. Create the repository (if it doesn't exist)
print(f"Creating or ensuring existence of repository: {repo_id}...")
create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
print("Repository check complete.")

# 3. Loop and Upload each file
print("\nStarting file uploads...")
for filename in model_files:
    # Construct the full local path
    local_file_path = os.path.join(base_dir, filename)

    # The path in the repo is just the filename for simplicity
    path_in_repo = filename

    # Check if the local file actually exists before trying to upload
    if not os.path.exists(local_file_path):
        print(f"⚠️ ERROR: Local file not found at {local_file_path}. Skipping.")
        continue

    # Upload the file
    commit_msg = f"Upload PyTorch checkpoint: {path_in_repo}"
    print(f"Uploading {local_file_path} to {path_in_repo}...")

    api.upload_file(
        path_or_fileobj=local_file_path,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_msg
    )

    print(f"✅ Successfully uploaded {path_in_repo}!")

print("\n---")
print(f"🎉 All files successfully uploaded to: https://huggingface.co/{repo_id}/tree/main")