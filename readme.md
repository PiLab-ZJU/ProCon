
# ProCon: Proactive Clarification for Knowledge-Intensive Consultation via Domain Event Schema-Guided Planning and Stepwise Preference Attribution Optimization

**ProCon** is an advanced framework for training large language model (LLM) consultation agents using event schema-guided behavioral cloning and stepwise preference attribution optimization (SPAO). Our modular pipeline leverages expert trajectories, iterative exploration, and preference optimization to achieve state-of-the-art performance in complex LLM-based interactive consultation tasks.

## 0Introduction to Datasets:
### 01Datasets
We use 3 knowledge-intensive consultation datasets:

**LeCoDe**: a Chinese legal consultation dataset containing expert-annotated multi-turn dialogues. 
Each dialogue consists of an initial user query, a list of key facts to be clarified, and the final legal answer provided by experts after all facts are obtained. 
The importance scores are categorized as: 3.0 (Critical), 2.0 (Secondary), and 1.0 (Non-critical).
In our experiments, we directly utilize LeCoDe's Atomic Key Facts List to simulate the user's interaction, adopt the suggestion field as the ground-truth legal answer, and use the annotated importance scores to compute NDCG.

**US-CVG**: a dataset based on the IRAC framework, focusing on U.S. caselaw documents.
Data Transformation for US-CVG:
The original data contains case identifiers, factual elements, known and missing facts, and structured legal reasoning.
For legal QA dialogue modeling, we use gpt‑4o to transform the content:
1. Initial Query: Convert the unmasked facts into a realistic first‑person user inquiry, including jurisdiction, statutes, and main charges, with corresponding fact labels.
2. Key Facts: From the masked field, extract and rephrase essential missing facts as complete sentences, distinguishing procedural and substantive elements.
3. Suggestions: From the legal reasoning (IRA and C), generate concise analysis citing relevant statutes and linked, actionable advice.

**iMedQA**: an interactive medical QA benchmark, requiring the agent to proactively elicit additional relevant information before answering a multiple-choice diagnostic question.
The original iMedQA dataset consists of multiple key fields, including id (question identifier), context (a list of background sentences related to the medical scenario), question (the primary query posed by the user), options(candidate answers in a multiple-choice format), answeridx (the index of the correct answer), and information about the patient's medical specialties and subspecialties. 
To convert iMedQA into a format suitable for our downstream tasks, we construct, for each example, an initial query by concatenating the first context statement, the main question, and all candidate options in a unified textual form. 
The answer field is directly obtained from answeridx, indicating the model's target answer. 
Furthermore, all elements in the context list are included in the atomic key fact list. Medical department and diseases information are extracted from the patient metadata. 
This systematic transformation enables alignment with our dialogue-based QA data format, ensuring consistency and facilitating unified evaluation across domains.

### 02Domain-specific event schema
The full schema is provided in ./data/domain_event_schema_label/schema_label.py



---

## Prerequisites

- **Python**: Version 3.9–3.12 supported.
- **CUDA-compatible GPU**: Strongly recommended for optimal inference and training performance.

---

## Installation

We recommend using a dedicated Python environment and installing vLLM for efficient LLM deployment.

### 1. Environment Setup

<details>
<summary><strong>Option A: Using conda</strong></summary>

```bash
conda create -n procon_env python=3.10 -y
conda activate procon_env
conda install vllm
```
</details>

<details>
<summary><strong>Option B: Using uv (Recommended)</strong></summary>

```bash
uv conda create -n procon_env python=3.10 -y
uv conda activate procon_env
uv conda install vllm
```
</details>

### 2. LLaMA-Factory Installation

To enable LLM fine-tuning and benchmarking, install LLaMA-Factory:

```bash
cd LLaMA-Factory-main
pip install -e ".[torch,metrics]" --no-build-isolation
```

### 3. Dependencies

Install all required dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## Data Preparation

- **Important:** Move all dataset files to the `./src/data/` directory, preserving any necessary subfolder structure.
- Register all training datasets in `LLaMA-Factory-main/data/dataset_info.json` following the provided format.

## Setup
### Configure Your Setup
Tailor the evaluation configuration in `args.py` to suit your needs:
```python
--input_data: Path to evaluation data
--output_file: Path for generated interaction data
--MAX_TURNS: Maximum interaction turns (default: 10), set 5 when evaluate US-CVG dataset
--lawyer_mode: ["direct_ask"],for iMedQA; for others, adjust prompt template in ./src/lecode_util/PROMPT_TEMPLATE
--lawyer_model: LLM choice (API model version or absolute path for vLLM)
--user_mode: Default "direct_answer",for iMedQA; for others, adjust prompt template in ./src/lecode_util/PROMPT_TEMPLATE
--user_model: Default "qwen-max"
```

1. **LLM Setup**
   - If you're utilizing API-based LLMs (like GPT-series, qwen-max), ensure your API keys are adjusted in `src/lecode_util/call_llm.py`.
   
   - To deploy locally LLM with vLLM:
     ```bash
     vllm serve <model-path> --tensor-parallel-size <gpu-count> --max-model-len 2048 --enforce-eager
     ```
        where:
     - `<model-path>`: Absolute path to the model (strongly recommended)
     - `<gpu-count>`: Number of GPUs to utilize

---

## Training and Evaluation Pipeline

A typical training and evaluation workflow consists of the following staged commands:

### 1. DESG-based Trajectory Construction

Run the Domain Event Schema-Guided (DESG) construction module:

```bash
sh run_DESG.sh
```

### 2. Stage 1: Behavioral Cloning (Base Model Training)

Register the three main SFT datasets in `LLaMA-Factory-main/data/dataset_info.json`, then train the initial base agent:

```bash
cd LLaMA-Factory-main
sh run_sft_llama.sh
```

### 3. Stage 2: Exploration and SPAO

#### a. First Exploration

```bash
sh exploration_base_model.sh
```
- Register the generated `DPO_1.json` in `LLaMA-Factory-main/data/dataset_info.json`.

#### b. First SPAO lora Fine-tuning

```bash
cd LLaMA-Factory-main
sh run_dpo_llama.sh
```

#### c. Second Iteration and DPO Finetuning

```bash
sh exploration_iter_1.sh
```
- Register `DPO_2.json` in `LLaMA-Factory-main/data/dataset_info.json`.

```bash
cd LLaMA-Factory-main
sh run_dpo2_llama.sh
```

### 4. Final Evaluation

Run automatic model statistics and evaluation:

```bash
sh evaluator_testset.sh
```

---
### [option] API-based evaluation
To evaluate alternative baselines, simply modify model_name and run:

```bash
sh run_model_api.sh
```

---

## Notes

- All scripts should be executed from the project root or the specified locations.
- Adjust your resource allocation (e.g., GPU/CPU) according to task requirements for best performance.

---
##  Licenses
This work is licensed under a Creative Commons Attribution- NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0). **All resources are for scientific research only**.

### Usage Restrictions and License Information for Each Dataset

**LeCoDe**: The LeCoDe dataset is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0). All resources are intended exclusively for scientific research purposes. As we use this dataset directly without any secondary modifications, we only provide a subset of LeCoDe in our (`data/LeCoDe/`). 

**US-CVG**: The original publication does not specify a particular license for the US-CVG dataset. To mitigate any potential legal or ethical risks, we release only our processed version of the dataset under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0), and **explicitly state that all resources are solely for scientific research use**. We provide the data we have processed in our (`data/US-CVG/`).

**iMedQA**: The iMedQA dataset is released under the Creative Commons Attribution 4.0 International License (CC BY 4.0). Since we did not fundamentally alter the content but only consolidated key fields, our usage strictly complies with the original iMedQA license terms. We provide the data we have processed in our (`data/iMedQA/`).

**Domain Event Schema label**: All domain event schema labels are provided in (`data/domain_event_schema_label/`).
