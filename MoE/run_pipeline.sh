#!/bin/bash

# ==============================================================================
# INTEGRATED EXECUTION WORKFLOW
# This script manages the sequential execution of five distinct MoE configurations:
# 1. Model optimization (training).
# 2. Evaluation/Prediction (inference).
# 3. Artifact generation (visualization).
# Execution for each config relies on the success of the previous step.
# ==============================================================================

# --- Start of Workflow ---
echo "Initiating the Comprehensive MoE Model Workflow..."
echo "A total of 5 different model configurations will be processed."
echo "CAUTION: This end-to-end execution may require significant time (hours)."

# --- Environment Setup ---
ARTIFACTS_ROOT="./experiment_artifacts"
EVAL_LOGS="./evaluation_reports"
PLOT_OUTPUTS="./analysis_visuals"

# Ensure all necessary directories exist
mkdir -p $ARTIFACTS_ROOT
mkdir -p $EVAL_LOGS
mkdir -p $PLOT_OUTPUTS

# Define the base names for Python scripts
TRAIN_SCRIPT="train_moe_model.py"
INFER_SCRIPT="run_evaluation.py"
VISUAL_SCRIPT="analyze_results.py"

# --- Helper Function for Execution ---
run_config() {
    local ID=$1
    local NAME=$2
    local TRAIN_CMD=$3
    local CHECKPOINT_TAG=$4
    local RESULTS_TAG=$5

    echo -e "\n\n"
    echo "################################################################################"
    echo "PROCESSING CONFIG $ID: $NAME"
    echo "################################################################################"

    # 1. Optimization (Training)
    echo "--- Phase 1: Model Optimization ---"
    python $TRAIN_SCRIPT $TRAIN_CMD

    # Checkpoint path and inference file name
    local CHECKPOINT_FILE="$ARTIFACTS_ROOT/optimal_model_$CHECKPOINT_TAG.pt"
    local INFERENCE_FILE="$EVAL_LOGS/predictions_$RESULTS_TAG.json"

    # 2. Evaluation (Inference)
    if [ -f "$CHECKPOINT_FILE" ]; then
        echo "--- Phase 2: Starting Evaluation ---"
        python $INFER_SCRIPT --model_checkpoint "$CHECKPOINT_FILE" --output_folder "$EVAL_LOGS" --process_all_samples

        # 3. Artifact Generation (Visualization)
        if [ -f "$INFERENCE_FILE" ]; then
            echo "--- Phase 3: Generating Visuals ---"
            python $VISUAL_SCRIPT --input_data_json "$INFERENCE_FILE" --artifact_path "$PLOT_OUTPUTS"
        else
            echo "::FAILURE:: Evaluation for Config $ID failed ($INFERENCE_FILE missing). Skipping visualization."
        fi
    else
        echo "::FAILURE:: Optimization for Config $ID failed ($CHECKPOINT_FILE missing). Skipping subsequent steps."
    fi
}
# ------------------------------------

# ==============================================================================
# EXECUTION SEQUENCE
# ==============================================================================

# Config 1: TopK + LB + MHA
run_config 1 "Top-K Learned Router with Load Balancing (MHA)" \
    "--router_type topk --output_dir $ARTIFACTS_ROOT" \
    "topk_LB_Active_mha" \
    "topk_LB_Active_mha"

# Config 2: TopK - LB + MHA
run_config 2 "Top-K Learned Router without Load Balancing (MHA)" \
    "--router_type topk --disable_load_balancing --output_dir $ARTIFACTS_ROOT" \
    "topk_LB_Inactive_mha" \
    "topk_LB_Inactive_mha"

# Config 3: Hash + LB + MHA
run_config 3 "Hash-based Static Router with Load Balancing (MHA)" \
    "--router_type hash --output_dir $ARTIFACTS_ROOT" \
    "hash_LB_Active_mha" \
    "hash_LB_Active_mha"

# Config 4: Hash - LB + MHA
run_config 4 "Hash-based Static Router without Load Balancing (MHA)" \
    "--router_type hash --disable_load_balancing --output_dir $ARTIFACTS_ROOT" \
    "hash_LB_Inactive_mha" \
    "hash_LB_Inactive_mha"

# Config 5: GQA + TopK + LB
run_config 5 "Grouped Query Attention (GQA) with Top-K & Load Balancing" \
    "--router_type topk --attention_type gqa --n_kv_heads 2 --output_dir $ARTIFACTS_ROOT" \
    "topk_LB_Active_gqa" \
    "topk_LB_Active_gqa"


# --- End of Workflow ---
echo -e "\n\n"
echo "################################################################################"
echo "COMPLETE WORKFLOW FINISHED."
echo "Review the '$ARTIFACTS_ROOT', '$EVAL_LOGS', and '$PLOT_OUTPUTS' directories."
echo "################################################################################"