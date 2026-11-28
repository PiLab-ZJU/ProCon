#!/bin/bash
while ! curl -s http://localhost:8000/health > /dev/null; do
    sleep 10
    echo "Waiting for vllm serve to be ready..."
done
echo "vllm serve is ready"


python ./lecode_main.py --lawyer_model /mnt/workspace/ProCon_src/LLaMA-Factory-main/output/Llama-3.1-8B-Instruct_mediq_maintask/ --output_file ./outputs/output_file_base_model_exploration_trajectory/ --input_data ./data/iMedQA/mediqMeCoDe_trainset.jsonl

python evaluator_automate.py --input_data ./data/iMedQA/mediqMeCoDe_trainset.jsonl --evaluation_data ./outputs/output_file_base_model_exploration_trajectory/

python evaluator_clarification.py --evaluation_data output_file_base_model_exploration_trajectory

python SPAO_datapreparation.py \
  --expert_csv outputs/evaluation_output/imedqa_output_file_expert_trajectory.csv \
  --explore_csv outputs/evaluation_output/output_file_base_model_exploration_trajectory.csv \
  --out_json ./LLaMA-Factory-main/data/dpo1.json \
  --sample_k 500
