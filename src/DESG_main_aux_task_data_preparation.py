import os
import json
import pandas as pd
from tqdm import tqdm
import random

def load_jsonl(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def format_dialogue(dialogue_list):
    """Format [(role, content), ...] into 'role:content\n' blocks."""
    return ''.join([f"{role}:{content.strip()}\n" for role, content in dialogue_list])


def build_main_task_data(meta_jsonl, qa_dir, outfile):
    """
    meta_jsonl: e.g. "./data/iMedQA/mediqMeCoDe_trainset.jsonl"
    qa_dir: folder,  id.json, ->key fact id list
    
    OUTPUT SFT LIST，DATA：instruction, input, output, history
    """
    MAIN_PROMPT = """You are a professional and patient doctor. A patient will consult you about their health condition. You need to:
(1) Do not make an early diagnosis when information is insufficient.
(2) Proactively ask the patient multiple questions to obtain sufficient information.
(3) Finally, based on the patient’s information, give advice—that is, answer the patient’s question and give only the correct option.

Below is the user’s query, as well as your interaction with the user:
{current_dialogue}

Note:
a. You have two actions: 1. Ask a question, 2. Give advice. For each round of conversation, select one of these two actions.
b. If the information provided by the user is not detailed enough, choose action 1.
    - Each round, ask only one most critical question.
    - Questions should be concise and contain nothing but the question itself.
    - Do not ask repeated questions!!
    - A maximum of 10 rounds of questions is allowed; after 10 rounds, you must give advice.
c. When you are confident you can meet the user’s needs, choose action 2 and give only the correct option as the answer to the patient’s question.
d. Reply template:
For example: "Ask:xxxxxxx"; "Advice:xxxxxxx"
Do not generate any other reasoning or analytical content!"""

    ADVICE_PROMPT = """You are a professional and patient doctor. A patient will consult you about their condition. Your task is to provide advice based on the patient's information—that is, to answer the patient's question and give only the correct option.

Below is the user's query, as well as your interaction with the user:
{current_dialogue}

Note:
a. Your task is to provide advice based on the interaction, answering the patient's question by giving only the correct option.
b. Keep professional advice as short and concise as possible.
c. Reply template:
For example: "Advice:xxxxxxx"
Do not generate any other reasoning or analytical content!"""

    meta = load_jsonl(meta_jsonl)
    sft_data = []

    for item in tqdm(meta, desc="Building main SFT"):
        case_id = str(item['id'])
        qa_path = os.path.join(qa_dir, f"{case_id}.json")
        if not os.path.exists(qa_path):
            continue
        try:
            q_li = load_json(qa_path)
            initial_q = item['initial_query']
            suggestion = item['suggestion']
            key_facts = item['key_fact_dict_hard_version']['原子事实']

            diag = [['User', initial_q]]
            for q, key_ids in q_li.items():
                diag.append(['Doctor', q])
                reply = '\n'.join([key_facts[str(kid)] for kid in key_ids])
                diag.append(['User', reply])
            diag.append(['Doctor', suggestion])

            for idx in range(0, len(diag)-1, 2):
                partial = diag[:idx+1]
                nxt = diag[idx+1][1]
                output = "Advice:"+nxt if idx == len(diag) - 2 else "Ask:"+nxt
                example = {
                    "instruction": "",
                    "input": MAIN_PROMPT.replace("{current_dialogue}", format_dialogue(partial)),
                    "output": output,
                    "history": []
                }
                sft_data.append(example)

            advice_example = {
                "instruction": "",
                "input": ADVICE_PROMPT.replace("{current_dialogue}", format_dialogue(diag[:-1])),
                "output": "Advice:" + diag[-1][1],
                "history": []
            }
            sft_data.append(advice_example)
        except Exception as e:
            print(f"Skip {case_id}: {e}")
    random.seed(42)
    random.shuffle(sft_data)
    save_json(sft_data, outfile)
    print(f"[MainTask] Saved {len(sft_data)} to {outfile}")

def build_aux1_subtask(csv_file, keyfact_label_file, outfile):
    PROMPT = "You are an experienced doctor. Your task is to predict which high-level information labels the clarifying question intends to inquire about.\nLawyer question: {current_dialogue}"
    df = pd.read_csv(csv_file)
    df['pred_dialogue'] = df['pred_dialogue'].apply(eval)
    df['id'] = df['id'].apply(str)
    keyfact_label = load_json(keyfact_label_file)

    sft_data = []
    for case_id in tqdm(df['id'], desc="AuxTask1"):
        dial = df[df['id']==case_id]['pred_dialogue'].values[0]
        qidx2factid = eval(df[df['id']==case_id]['llm_evaluate_keyfact'].values[0])
        label_map = keyfact_label[case_id]
        for idx in qidx2factid:
            q_text = dial[int(idx)*2+1][1]
            label_list = []
            for fid in qidx2factid[idx]:
                label_list += label_map.get(str(fid), [])
            labels = ",".join([f"<{l}>" for l in set(label_list)])
            if labels:
                sft_data.append({
                    "instruction": "",
                    "input": PROMPT.replace("{current_dialogue}", q_text),
                    "output": labels,
                    "history": []
                })
    save_json(sft_data, outfile)
    print(f"[Aux1] Saved {len(sft_data)} to {outfile}")
    
def build_aux1_subtask(csv_file, keyfact_label_file, outfile):
    PROMPT = "You are an experienced doctor. The following is a user's response. Please label which high-level schema concepts (as <label>, comma separated) are covered:\n{current_dialogue}"
    df = pd.read_csv(csv_file)
    df['pred_dialogue'] = df['pred_dialogue'].apply(eval)
    df['id'] = df['id'].apply(str)
    keyfact_label = load_json(keyfact_label_file)

    sft_data = []
    for case_id in tqdm(df['id'], desc="AuxTask1"):
        dial = df[df['id']==case_id]['pred_dialogue'].values[0]
        label_map = keyfact_label[case_id]
        for idx in range(0, len(dial), 2):  # USER REPLY index
            key_idx = str(idx // 2)
            if key_idx not in label_map: continue
            label_list = list(set(label_map[key_idx]))
            labels = ",".join([f"<{l}>" for l in label_list])
            reply_text = dial[idx][1].replace('User:', '').strip()
            if labels:
                sft_data.append({
                    "instruction": "",
                    "input": PROMPT.replace("{current_dialogue}", reply_text),
                    "output": labels,
                    "history": []
                })
    save_json(sft_data, outfile)
    print(f"[Aux1] Saved {len(sft_data)} to {outfile}")

    
def build_aux2_subtask(csv_file, keyfact_label_file, outfile):
    PROMPT = "You are an experienced doctor. Your task is to predict which high-level information labels the clarifying question intends to inquire about.\nLawyer question: {current_dialogue}"
    df = pd.read_csv(csv_file)
    df['pred_dialogue'] = df['pred_dialogue'].apply(eval)
    df['id'] = df['id'].apply(str)
    keyfact_label = load_json(keyfact_label_file)

    sft_data = []
    for case_id in tqdm(df['id'], desc="AuxTask2"):
        dial = df[df['id']==case_id]['pred_dialogue'].values[0]
        qidx2factid = eval(df[df['id']==case_id]['llm_evaluate_keyfact'].values[0])
        label_map = keyfact_label[case_id]
        for idx in qidx2factid:
            q_text = dial[int(idx)*2+1][1]
            label_list = []
            for fid in qidx2factid[idx]:
                label_list += label_map.get(str(fid), [])
            labels = ",".join([f"<{l}>" for l in set(label_list)])
            if labels:
                sft_data.append({
                    "instruction": "",
                    "input": PROMPT.replace("{current_dialogue}", q_text),
                    "output": labels,
                    "history": []
                })
    save_json(sft_data, outfile)
    print(f"[Aux2] Saved {len(sft_data)} to {outfile}")

    
if __name__ == "__main__":
    # Main task
    build_main_task_data(
        meta_jsonl="./data/iMedQA/mediqMeCoDe_trainset.jsonl",
        qa_dir="./data/trainset_question_using_label",
        outfile="./LLaMA-Factory-main/data/mediq_maintask.json"
    )
    # Auxiliary 1
    build_aux1_subtask(
        csv_file="outputs/evaluation_output/imedqa_output_file_expert_trajectory_eval.csv",
        keyfact_label_file="./data/trainset_key_fact_label.json",
        outfile="./LLaMA-Factory-main/data/subtask1.json"
    )
    # Auxiliary 2
    build_aux2_subtask(
        csv_file="outputs/evaluation_output/imedqa_output_file_expert_trajectory_eval.csv",
        keyfact_label_file="./data/trainset_key_fact_label.json",
        outfile="./LLaMA-Factory-main/data/subtask2.json"
    )

