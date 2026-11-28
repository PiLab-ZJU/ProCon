llamafactory-cli SPAO_lora_script/dpo2.yaml 
llamafactory-cli export SPAO_lora_script/merge_dpo2.yaml

vllm serve /mnt/workspace/ProCon_src/LLaMA-Factory-main/output/llama3.1-8b-Instruct_dpo2/ --tensor-parallel-size 4 --max-model-len 2048 --enforce-eager


