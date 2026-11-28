#!/bin/bash
while ! curl -s http://localhost:8000/health > /dev/null; do
    sleep 10
    echo "Waiting for vllm serve to be ready..."
done
echo "vllm serve is ready"


python ./lecode_main.py --lawyer_model /mnt/workspace/ProCon_src/LLaMA-Factory-main/output/Llama-3.1-8B-Instruct_dpo2/ --output_file ./outputs/output_file_dpo2_evaluation/ --input_data ./data/iMedQA/mediqMeCoDe_testset.jsonl

python evaluator_automate.py --input_data ./data/iMedQA/mediqMeCoDe_testset.jsonl --evaluation_data ./outputs/output_file_dpo2_evaluation/

python evaluator_clarification.py --evaluation_data output_file_dpo1_exploration_trajectory
python run_llm_judge.py --evaluation_data output_file_dpo1_exploration_trajectory --data_name mediq_test_set


