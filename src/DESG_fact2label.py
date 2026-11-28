import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from lecode_util.call_llm import ask_llm
from data.domain_event_schema_label.schema_label import medical_event_schema, legal_event_schema_cn, legal_event_schema_us

# ψ: key fact  →  event schema label set
def psi_map_key_fact_to_label(key_fact_dict, example_prompt, schema_label_set):
    """
    Maps each atomic key fact (`k`) to a high-level domain event schema label (`ψ(k)`).
    Uses LLM for mapping, as in DESG expert trajectory construction described in the paper.
    """
    # prompt
    prompt = f"""Assign a high-level tag to each atomic fact; possible tags (including domain-specific ones) are:

{schema_label_set}

Instruction:
- Choose the closest label(s), or use "other:xxx" for new.
- Output as Python dict in <key:index,label_list> JSON format.
- Use reference below for formatting.

<demo>
<demo key fact>
{example_prompt['demo_facts']}
<demo res>
{example_prompt['demo_labels']}

<Your Turn>
<key fact>
{key_fact_dict}
<res>
    """
    llm_output, _ = ask_llm(prompt, model="qwen-max")
    match = re.search(r'```python\n(.*?)\n```', llm_output, re.DOTALL)
    if match:
        label_dict = eval(match.group(1))
        return label_dict
    else:
        try:
            return eval(llm_output)
        except Exception as e:
            return None

def load_jsonl(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip()) for line in f]

def save_schema_mapping(key_id, schema_mapping, output_dir):
    outpath = os.path.join(output_dir, f"{key_id}.json")
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(schema_mapping, f, ensure_ascii=False, indent=4)

def process_and_save_item(item, example_prompt, schema_label_set, output_dir):
    key_id = item['id']
    key_fact_dict = item['key_fact_dict_hard_version']['原子事实']
    mapping = psi_map_key_fact_to_label(key_fact_dict, example_prompt, schema_label_set)
    if mapping:
        save_schema_mapping(key_id, mapping, output_dir)
    return key_id, mapping

if __name__ == "__main__":
    # --- Step 1: SETUP
    dataset_type = "iMedQA" # ["LeCoDe", "iMedQA", "US-CVG"]
    event_schema_label_dict = {
        "LeCoDe": legal_event_schema_cn,
        "iMedQA": medical_event_schema,
        "US-CVG": legal_event_schema_us
    }
    base_dir = f"./data/{dataset_type}"
    output_dir = f"{base_dir}/trainset_key_fact_label_include_topic2"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Step 2: LOAD DATA
    train_filepath = f"{base_dir}/mediqMeCoDe_trainset.jsonl"
    train_data = load_jsonl(train_filepath)
    schema_label_set = event_schema_label_dict[dataset_type]
    
    # --- Step 3: CONSTRUCT prompt
    example_prompt = {
        "demo_facts": """{'0': 'A 55-year-old man comes to the emergency department because of a dry cough.',
 '1': 'Two months ago, he was diagnosed with infarction.',
 '2': 'He has a history of hypertension.'}""",
        "demo_labels": """```python
{'0': ['chief_complaint'],
 '1': ['diagnosis'],
 '2': ['medical_history']}
```"""
    }

    # --- Step 4: CONCURRENT CALL
    exist_ids = {x.replace(".json", "") for x in os.listdir(output_dir) if x.endswith(".json")}
    job_items = [item for item in train_data if item['id'] not in exist_ids]
    error_items = []
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = {
            executor.submit(
                process_and_save_item, item, example_prompt, schema_label_set, output_dir): item
            for item in job_items
        }
        for future in tqdm(as_completed(futures), total=len(job_items)):
            item = futures[future]
            try:
                key_id, mapping = future.result()
                if mapping is None:
                    error_items.append(item)
            except Exception:
                error_items.append(item)
    
    # IF ERROR, CALL AGAIN

    print(f"Finished. {len(job_items) - len(error_items)} processed successfully, {len(error_items)} failed.")

