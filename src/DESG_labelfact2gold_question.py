import json
import os
import re
from tqdm import tqdm
from lecode_util.call_llm import ask_llm
from data.domain_event_schema_label.schema_label import medical_event_schema, legal_event_schema_cn, legal_event_schema_us
from concurrent.futures import ThreadPoolExecutor, as_completed

def extract_python(text):
    pattern = r'```python\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return True, eval(match.group(1))
    else:
        try: #
            return True, eval(text)
        except Exception as e:
            return False, None

def load_data(filepath):
    """LOAD jsonl"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip()) for line in f]

def load_schema_labels(label_dir):
    """LOAD EVENT SCHEMA WITH FACT dict"""
    out = {}
    for fname in os.listdir(label_dir):
        if fname.endswith('.json'):
            with open(os.path.join(label_dir, fname), encoding='utf-8') as f:
                out[fname.replace('.json', '')] = json.load(f)
    return out

def save_question_dict(case_id, q_dict, output_dir):
    with open(os.path.join(output_dir, f"{case_id}.json"), 'w', encoding='utf-8') as f:
        json.dump(q_dict, f, ensure_ascii=False, indent=4)

def generate_clarify_questions(item, key_fact_labels, prompt_template, output_dir):
    """
    CONSTRUCT prompt，CALL LLM GENERATE clarifying questions
    """
    case_id = item['id']
    key_fact_dict = item['key_fact_dict_hard_version']['原子事实']
    num_labels = len(key_fact_labels)
    num_facts = len(key_fact_dict)
    if num_labels != num_facts:
        print(f"Warning: key_fact_labels != key facts for case {case_id}, skip")
        return None

    prompt = (prompt_template.replace("{initial_query}", item["initial_query"]).replace("{key_factor}", str({int(k): v for k, v in key_fact_dict.items()})).replace("{key_label}", str({int(k): v for k, v in key_fact_labels.items()})).replace("{criminal_charge}", ",".join([item['department']]*2)))
    try:
        llm_output, _ = ask_llm(prompt)
        flag, q_dict = extract_python(llm_output)
    except Exception as e:
        print(f"Exception in LLM or parsing for case {case_id}: {e}")
        return None

    if flag and isinstance(q_dict, dict):
        save_question_dict(case_id, q_dict, output_dir)
        return case_id, True
    else:
        print(f"Invalid LLM output for {case_id}")
        return None

if __name__ == "__main__":
    # -------- SETUP -------------
    dataset_type = "iMedQA" # one of: "LeCoDe", "iMedQA", "US-CVG"
    input_dir = f"./data/{dataset_type}"
    label_dir = f"{input_dir}/trainset_key_fact_label_include_topic2"
    output_dir = f"{input_dir}/trainset_question_using_label"
    os.makedirs(output_dir, exist_ok=True)

    train_path = f"{input_dir}/mediqMeCoDe_trainset.jsonl"
    train_data = load_data(train_path)
    schema_labels_map = load_schema_labels(label_dir)

    # --------------- PROMPT----------------
    clarify_q_gen_prompt = """You are an experienced doctor responsible for medical consultations.
Your background is that clients seeking medical assistance come to you with questions, but they do not have medical expertise, so their initial questions may be unclear. You need to ask the user relevant clarifying questions.

I will provide you with a [Key Information List] and [Key Information Corresponding Labels]. The [Key Information List] consists of information that the client knows but has not yet expressed to you, and the [Key Information Corresponding Labels] are high-level tags corresponding to each key information item.
Based on the information points in [Key Information List] and [Key Information Corresponding Labels], where the [Key Information Corresponding Labels] can help organize logic between elements and determine when to probe deeper into a topic or switch topics, you need to design a series of professional and guiding questions to help obtain this information.

[User Initial Query]
{initial_query}

[Key Information List]
{key_factor}

[Key Information Corresponding Labels]
{key_label}

[User Consultation Type]
{criminal_charge}

Requirements:

1. Return a dictionary where each key is a question and the value is a list representing which key information items are covered by this question.
2. For each question:
    - Each question should cover no more than 3 information points.
    - No overlap of information points between different questions.
    - Each question should be concise, neutral, and professional.
    - Avoid suggestive or leading language.
    - Use language that is easy to understand.
    - The question should be generalized, not just targeted to the key information.
3. The key is to think step-by-step about whether there is overlap between the labels of the different key information items, and whether there is depth—or whether you should switch topics. Generate questions based on the relationships between key information and their labels.
4. Return format example:
```python
{'Specific question 1':[0,1,2],
 'Specific question 2':[3], ...}
```
Let's think step by step
"""

    # ------------- CONCURRENT -----------------
    exist_cases = set(fname.replace('.json', '') for fname in os.listdir(output_dir) if fname.endswith('.json'))
    todo_items = [item for item in train_data if item['id'] in schema_labels_map and item['id'] not in exist_cases]

    print(f"Found {len(todo_items)} cases to process...")
    error_items = []

    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = {
            executor.submit(
                generate_clarify_questions,
                item,
                schema_labels_map[item['id']],
                clarify_q_gen_prompt,
                output_dir,
            ): item['id'] for item in todo_items
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                result = future.result()
                if not result: # SAVE FAILED
                    error_items.append(futures[future])
            except Exception as e:
                error_items.append(futures[future])
                print(f"Exception for {futures[future]}: {e}")

    print(f"All done! {len(todo_items) - len(error_items)} succeeded, {len(error_items)} failed.")
