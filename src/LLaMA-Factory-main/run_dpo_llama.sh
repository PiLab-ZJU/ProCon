llamafactory-cli SPAO_lora_script/dpo1.yaml 
llamafactory-cli export SPAO_lora_script/merge_dpo1.yaml

vllm serve /mnt/workspace/ProCon_src/LLaMA-Factory-main/output/llama3.1-8b-Instruct_dpo1/ --tensor-parallel-size 4 --max-model-len 2048 --enforce-eager


