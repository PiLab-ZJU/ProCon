python DESG_fact2label.py
python DESG_labelfact2gold_question.py
python DESG_expert_trajectory_generation_schema.py --output_file ./outputs/imedqa_output_file_expert_trajectory/ --input_data ./data/iMedQA/mediqMeCoDe_trainset.jsonl

python evaluator_automate.py --input_data ./data/iMedQA/mediqMeCoDe_trainset.jsonl --evaluation_data ./outputs/imedqa_output_file_expert_trajectory/
# EXPERT DATA: outputs/evaluation_output/imedqa_output_file_expert_trajectory_eval.csv
python evaluator_clarification.py --evaluation_data imedqa_output_file_expert_trajectory
# SFT DATA CONSTRUCTION
python DESG_main_aux_task_data_preparation.py