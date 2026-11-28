
llamafactory-cli train DESG_BC_sft_script/sft_BC_aux_task.yaml 
llamafactory-cli export DESG_BC_sft_script/merge_sft_BC_aux_task.yaml

llamafactory-cli train DESG_BC_sft_script/sft_BC_main_task.yaml 
llamafactory-cli export DESG_BC_sft_script/merge_sft_BC_main_task.yaml


# absolute path
vllm serve /mnt/workspace/ProCon_src/LLaMA-Factory-main/output/Llama-3.1-8B-Instruct_mediq_maintask/ --tensor-parallel-size 4 --max-model-len 2048 --enforce-eager

