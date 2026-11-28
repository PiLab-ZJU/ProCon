#!/bin/bash

# model_name
# model_name="gpt-4-turbo-2024-04-09"
model_name="deepseek-r1"
python ./lecode_main.py --lawyer_model $model_name --output_file ./outputs/output_file_${model_name}/ 
python evaluator_automate.py --evaluation_data ./outputs/output_file_${model_name}/
python evaluator_clarification.py --evaluation_data output_file_${model_name}
python run_llm_judge.py --evaluation_data output_file_${model_name} --data_name mediq_test_set