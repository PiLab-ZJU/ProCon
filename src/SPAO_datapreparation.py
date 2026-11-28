import pandas as pd
from tqdm import tqdm
import json
import random

def load_dialogue_row(df, key):
    row = df[df['id'] == key]
    if len(row) != 1:
        return None
    return row.iloc[0]

def dialogue_to_str(dialogue_list):
    """role:content"""
    return ''.join([f"{role}:{content}\n" for role, content in dialogue_list])

def keyfact_dict_to_set(keyfact_dict):
    """key: question_idx, value: [fact_id1, fact_id2,...]"""
    all_facts = []
    for qid, fact_list in keyfact_dict.items():
        all_facts.extend(fact_list)
    return set(all_facts)

def stepwise_attribution(expert_pred_fact, explore_pred_fact):
    """step-level uniquely elicited facts (step attribution)"""
    # 轨迹各自所有fact
    exp_set = keyfact_dict_to_set(expert_pred_fact)
    explore_set = keyfact_dict_to_set(explore_pred_fact)
    # expert独有
    exp_only = exp_set - explore_set
    explore_only = explore_set - exp_set
    return exp_only, explore_only

def question_index_for_fact(elicit_dict, fact):
    """
    elicit_dict: {q_idx: [f1, f2, ...]}
    fact: target fact_id
    """
    idx_list = []
    for qid, fact_list in elicit_dict.items():
        if fact in fact_list:
            idx_list.append(int(qid))
    return idx_list

def find_invalid_questions(pred_dialogue, elicit_dict):
    """Rejected actions per Eq. (9): Elicits(a, s) returns the empty set.
    elicit_dict maps question index -> elicited key fact ids (from the Elicits function)."""
    elicit_dict = {int(k): v for k, v in elicit_dict.items()}
    bad_questions, bad_indices = [], []
    num_questions = (len(pred_dialogue) - 2) // 2
    for qidx in range(num_questions):
        if not elicit_dict.get(qidx):
            idx = 2 * qidx + 1
            bad_questions.append(pred_dialogue[idx][1])
            bad_indices.append(idx)
    return bad_questions, bad_indices

def dpo_pair(state_hist, ans_win, ans_lose, prompt):
    """DPOitem"""
    input_content = prompt.replace("{current_dialogue}", dialogue_to_str(state_hist))
    return {
        "conversations": [{"from": "human", "value": input_content}],
        "chosen": {"from": "gpt", "value": str(ans_win)},
        "rejected": {"from": "gpt", "value": str(ans_lose)}
    }

def get_good_bad_pairs(one_row_expert, one_row_explore, prompt):
    """
    unique fact attribution
    list of DPO item
    """
    data_pairs = []

    pred_dialogue_expert = eval(one_row_expert['pred_dialogue'])
    pred_dialogue_explore = eval(one_row_explore['pred_dialogue'])
    elicit_expert = eval(one_row_expert['llm_evaluate_keyfact'])
    elicit_explore = eval(one_row_explore['llm_evaluate_keyfact'])

    #  step attribution
    exp_only_facts, explore_only_facts = stepwise_attribution(elicit_expert, elicit_explore)

    # 1. expert unique positive actions
    for fact in exp_only_facts:
        # expert 
        qidxs = question_index_for_fact(elicit_expert, fact)
        for qidx in qidxs:
            # a_w: expert  ; a_l: explore clarify 
            good_question = pred_dialogue_expert[2*qidx+1][1]  
            state_history = pred_dialogue_expert[:2*qidx+1]
            # explore bad
            exp_bad_questions, exp_bad_indices = find_invalid_questions(pred_dialogue_explore, elicit_explore)
            # (s_w, a_w, a_l): preferred action's original state
            for badq in exp_bad_questions:
                data_pairs.append(
                    dpo_pair(state_history, good_question, badq, prompt)
                )
            # (s_l, a_w, a_l): rejected action's original state
            for bad_idx in exp_bad_indices:
                data_pairs.append(
                    dpo_pair(pred_dialogue_explore[:bad_idx], good_question, pred_dialogue_explore[bad_idx][1], prompt)
                )
    # 2. explore unique positive actions
    for fact in explore_only_facts:
        qidxs = question_index_for_fact(elicit_explore, fact)
        for qidx in qidxs:
            good_question = pred_dialogue_explore[2*qidx+1][1]
            state_history = pred_dialogue_explore[:2*qidx+1]
            exp_bad_questions, exp_bad_indices = find_invalid_questions(pred_dialogue_expert, elicit_expert)
            # (s_w, a_w, a_l): preferred action's original state
            for badq in exp_bad_questions:
                data_pairs.append(
                    dpo_pair(state_history, good_question, badq, prompt)
                )
            # (s_l, a_w, a_l): rejected action's original state
            for bad_idx in exp_bad_indices:
                data_pairs.append(
                    dpo_pair(pred_dialogue_expert[:bad_idx], good_question, pred_dialogue_expert[bad_idx][1], prompt)
                )
    return data_pairs

def generate_spao_dpo_dataset(expert_csv, explore_csv, out_json, sample_k=500, seed=42):
    df_expert = pd.read_csv(expert_csv)
    df_explore = pd.read_csv(explore_csv)
    ids = list(set(df_expert['id']).intersection(set(df_explore['id'])))
    random.seed(seed)
    random.shuffle(ids)
    if sample_k and len(ids) > sample_k:
        ids = ids[:sample_k]
    
    # Prompt from your paper
    PROMPT = """You are a professional and patient doctor. A patient will consult you about their health condition. You need to:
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
Do not generate any other reasoning or analytical content!
""".strip()

    all_pairs = []
    for key in tqdm(ids, desc="Building SPAO-DPO pairs"):
        row_expert = load_dialogue_row(df_expert, key)
        row_explore = load_dialogue_row(df_explore, key)
        if (row_expert is None) or (row_explore is None):
            continue
        try:
            pairs = get_good_bad_pairs(row_expert, row_explore, PROMPT)
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"Error for id={key}: {e}")
            continue

    random.shuffle(all_pairs)
    print(f"Total SPAO preference pairs: {len(all_pairs)}")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_pairs, f, indent=2, ensure_ascii=False)

# ========== Example usage ==========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--expert_csv', type=str, required=True)
    parser.add_argument('--explore_csv', type=str, required=True)
    parser.add_argument('--out_json', type=str, required=True)
    parser.add_argument('--sample_k', type=int, default=500)
    args = parser.parse_args()

    generate_spao_dpo_dataset(
        expert_csv=args.expert_csv,
        explore_csv=args.explore_csv,
        out_json=args.out_json,
        sample_k=args.sample_k,
    )
