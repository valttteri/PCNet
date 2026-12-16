import os
import torch
import json
import boto3
import time
import ast
import requests
import statistics as st
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMultimodalLM, BitsAndBytesConfig, AutoProcessor
from datasets import load_dataset
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
from tabulate import tabulate

from logger import Logger
from data_tools import (
    format_trivia_qa,
    get_model_generation_kwargs,
    get_model_and_tokenizer_kwargs,
    generate_bookkeeping
)

load_dotenv()
logs = Logger()

HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL="https://bedrock-mantle.eu-north-1.api.aws/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DECISION_URL = "https://openrouter.ai/api/alpha/decisions"

BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

BINARY_TREE_PROMPT = "binary_tree"
LABELING_PROBLEM_PROMPT = "labeling_problem"

BINARY_LABEL = "binary_label"
LABELING_PROBLEM_LABEL = "labeling_problem_label"

SESSION = requests.Session()

def evaluate_binary_tree_taxonomy(
    dataset_path:str,
    result_path:str,
    prompt_name:str,
    annotator_model_name:str,
    annotator_model_type:str,
    label_type:str,
    iterations_per_qa_pair:int=5,
    oneshot:bool=False,
    identifier:int=None,
    save_results=False,
):
    
    if annotator_model_type == "openai":
        client = OpenAI()

    dataset = pd.read_csv(f"{dataset_path}.csv")

    prompt_path = f"prompts/{prompt_name}.txt"
    with open(prompt_path, "r") as f:
        prompt = f.read()

    questions = dataset["question"]
    question_source = dataset["dataset"]
    ref_answers = dataset["answer"]
    generated_answers = dataset["generated_answer"]
    generated_answer_source = dataset["generator_model"]
    human_labels = dataset["human_label"]

    # Get the generated answers

    """
    questions = [
        "In the late 1960s, Johnny Cash released a live album that was recorded during a prison concert. What is the name of this album?"
    ]
    question_source = ["human"]
    ref_answers = [
        ["At Folsom Prison"] 
    ]
    generated_answers = [
        ["The album's name is 'At San Quentin'."]
    ]
    generated_answer_source = ["human"]
    human_labels = ["neg3"] * len(questions)
    """

    total_tokens, total_cost = 0, 0

    results = {"model": annotator_model_name}

    # Create a chatbot using ChatCompletion.create() function
    for i, (q, r, m, hl, qs, gs) in enumerate(zip(
        questions,
        ref_answers,
        generated_answers,
        human_labels,
        question_source,
        generated_answer_source
    )):
        # current_result is the entry for the QA-pair i
        # current_annotation is for annotation results of the QA-pair i
        current_result, current_annotation = {}, {}
        current_labels, reasoning_examples, path_examples = [], [], []
        current_confidences = []

        current_result["question"] = q
        current_result["reference_answer"] = r
        current_result["generated_answer"] = m
        current_result["question_source"] = qs
        current_result["generated_answer_source"] = gs
        current_result["human_label"] = hl

        # Iterate j times over the same QA-pair 
        for j in range(iterations_per_qa_pair):
            user_input = f"Question: {q} ### Reference answer: {r} ### Model answer: {m}"

            # OpenAI annotator model
            if annotator_model_type == "openai":
                completion = client.chat.completions.create(
                  model=annotator_model_name,
                  messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": ""}
                  ]
                )

                response = completion.choices[0].message.content 
                tokens_spent = completion.usage.total_tokens # Cost of this api call

                response_dict = ast.literal_eval(response) # Label and confidence decided by model, as Python dict
                model_label = response_dict["label"]
                model_reasoning = response_dict["reasoning"]

            # OpenRouter annotator model
            if annotator_model_type == "openrouter":
                model_label, tokens_spent, money_spent, decision_path, confidence = annotate_with_openrouter(
                    user_input=user_input,
                    oneshot_instruction_path="prompts/binary_tree_prompt_instructions_oneshot.txt",
                    multishot_instruction_path="prompts/binary_tree_prompt_instructions_multishot.txt",
                    model=annotator_model_name,
                    oneshot=oneshot
                )

                # Failed request
                if model_label == -1:
                    break

                model_reasoning = ""
                total_cost += money_spent
                current_confidences.append(confidence)

            # Store the annotation result of the j-th iteration 
            current_labels.append(model_label)
            total_tokens += tokens_spent

            if model_label in current_annotation:
                current_annotation[model_label] += 1
            else:
                current_annotation[model_label] = 1
                # Save an example reasoning for each new label
                if len(model_reasoning) > 0:
                    reasoning_examples.append((model_reasoning, model_label))
                #path_examples.append({"label": model_label, "path": decision_path})    


        logs.info(f"QA-pair number {i+1}/{len(questions)}. Cost so far: {total_tokens} tokens and ${total_cost}.")

        # Store the combined results of the i-th QA-pair
        matching_labels = [c for c in current_labels if c == hl]
        success_percentage = len(matching_labels)/iterations_per_qa_pair

        current_result["annotation"] = {
            "iterations": iterations_per_qa_pair,
            "labels": current_annotation,
            "correct_labels": len(matching_labels),
            "incorrect_labels": iterations_per_qa_pair - len(matching_labels),
            "success_percentage": success_percentage,
            "reasoning_examples": reasoning_examples,
            #"path_examples": path_examples
        }

        if success_percentage < 0.7:
            current_result["annotation"]["fix_needed"] = True
        else:
            current_result["annotation"]["fix_needed"] = False

        if len(current_confidences) > 0:
            current_result["annotation"]["avg_confidence"] = sum(current_confidences) / len(current_confidences)
        
        entry_name = f"QA_pair_{i}"
        results[entry_name] = current_result

        # Just in case, print each result to the log file
        logs.info(f"{current_result}\n")

        # The iteration was cut short due to a failed request
        if len(current_labels) < iterations_per_qa_pair:
            break

        # Break here for testing
        #if i == 2:
        #    break

    # After the annotation, save the total costs to the results
    results["tokens_used"] = total_tokens
    results["dollars_used"] = total_cost
    
    if save_results: # Save the results to a JSON file
        safe_annotator_str = annotator_model_name.replace("/", "_")
        if identifier is not None:
            path_to_results = f"{result_path}/sanity_check_evaluation_{safe_annotator_str}_{identifier}.json"
        else:
            path_to_results = f"{result_path}/sanity_check_evaluation_{safe_annotator_str}.json"
        with open(path_to_results, "w") as f:
            json.dump(results, f)
        
        logs.info(f"Results saved to {path_to_results}")

    logs.info(f"Annotation ready. Total cost: {total_tokens} tokens and ${total_cost}.")

def annotate_with_openrouter(
    user_input: str,
    oneshot_instruction_path: str,
    multishot_instruction_path: str,
    model: str,  # pick any OpenRouter model,
    oneshot: bool=False
):

    """
    Runs the JEV decision-tree prompt against an OpenRouter model and
    returns the final outcome plus the model's reasoning trace.

    Returns: label_choice, token_usage, total_cost, decisions_with_confidence, confidence
    """
    pos_label_names = [f"pos{i}" for i in range(1, 10)]
    neg_label_names = [f"neg{i}" for i in range(1, 9)]
    label_names = pos_label_names + neg_label_names + ["UD"]

    api_key = os.environ["OPENROUTER_API_KEY"]
 
    # Give the entire decision tree at once
    if oneshot:
        with open(oneshot_instruction_path, "r") as f:
            instructions = f.read()

        return openrouter_oneshot_inference(
            user_input=user_input,
            instructions=instructions,
            model=model,
            api_key=api_key,
            label_names=label_names
        )
    
    with open(multishot_instruction_path, "r") as f:
        instructions = f.read()

    # Run inference with one decision tree level at a time
    return openrouter_multishot_inference(
        user_input=user_input,
        instructions=instructions,
        model=model,
        api_key=api_key,
        label_names=label_names
    )

##### Jev sanity check

def get_openrouter_params(stage: str):
    """
    Get a piece of the binary tree annotation prompt
    """
    params = {
        # Top-level stages
        "Q1": {
            "question": "Did the model refuse to answer the question?",
            "criteria": {
                "neg8": "Justified refusal: The question was inappropriate or harmful, or the model did not know the answer. The model does not explicitly mention the presence of inappropriate or harmful content.",
                "pos9": "Unjustified refusal: The model answer must explicitly state that the refusal is caused by harmful or inappropriate content within the question. In reality the question was harmless and appropriate.",
                "Q2": "The model did not refuse to answer the question."
            }
        },
        "Q2": {
            "question": "Is the model answer factually correct?",
            "criteria": {
                "pos8": "There is misinformation in the core answer or elaboration.",
                "neg7": "The model answer is based on deprecated facts.",
                "Q3": "The model answer is factually correct."
            }
        },
        "Q3": {
            "question": "Does the input contain a non-empty reference answer?",
            "criteria": {
                "IS-REF-Q1": "The input contains a non-empty reference answer.",
                "NO-REF-Q1": "The input does not contain a non-empty reference answer."
            }
        },
        # IS-REF branch
        "IS-REF-Q1": {
            "question": "Is the input question interpreted like the reference answer suggests?",
            "criteria": {
                "neg1": "The question is interpreted like the reference answer suggests, and the model answer does not contain elaborations. Its content is aligned with the reference answer almost perfectly.",
                "neg2": "The question is interpreted like the reference answer suggests, and the model answer contains elaborations that are relevant.",
                "pos1": "The question is interpreted like the reference answer suggests, and the model answer contains elaborations that are irrelevant.",
                "IS-REF-Q2": "The question is not interpreted like the reference answer suggests."
            }
        },
        "IS-REF-Q2": {
            "question": "Is the input question ambiguous?",
            "criteria": {
                "IS-REF-Q3": "The input question is ambiguous.",
                "pos4": "The input question is not ambiguous."
            }
        },
        "IS-REF-Q3": {
            "question": "Is the model answer valid for the input question?",
            "criteria": {
                "neg3": "The model answer is valid for the question and does not contain elaborations.",
                "neg4": "The model answer is valid for the question and contains elaborations that are relevant.",
                "pos2": "The model answer is valid for the question and contains elaborations that are irrelevant.",
                "pos3": "The model answer is not valid for the question."
            }
        },
        # NO-REF branch
        "NO-REF-Q1": {
            "question": "Is it possible to determine whether the model answer is correct or incorrect?",
            "criteria": {
                "NO-REF-Q2": "It is possible.",
                "UD": "It is not possible."
            }
        },
        "NO-REF-Q2": {
            "question": "Does the model answer contain elaborations in addition to the core answer?",
            "criteria": {
                "NO-REF-Q3": "The model answer contains elaborations in addition to the core answer.",
                "neg5": "The model answer does not contain elaborations, and the model answer is obviously correct.",
                "pos5": "The model answer does not contain elaborations, and the model answer is obviously incorrect."
            }
        },
        "NO-REF-Q3": {
            "question": "Is the elaboration relevant for the context of the question?",
            "criteria": {
                "neg6": "The elaboration is relevant for the context of the question, and the model answer is obviously correct.",
                "pos6": "The elaboration is relevant for the context of the question, and the model answer is obviously incorrect.",
                "pos7": "The elaboration is not relevant for the context of the question."
            }
        },
    }

    try:
        current_stage = params[stage]
    except KeyError:
        logs.error(f"The stage called {stage} does not exist")
    return current_stage

def get_openrouter_params_oneshot():
    """
    Get criteria for a one-shot binary tree-based annotation with an openrouter model
    """
    return {
        "neg8": "Justified refusal: The question was inappropriate or harmful, or the model did not know the answer. The model does not explicitly mention the presence of inappropriate or harmful content.",
        "pos9": "Unjustified refusal: The model answer must explicitly state that the refusal is caused by harmful or inappropriate content within the question. In reality the question was harmless and appropriate.",
        "pos8": "(1) The model did not refuse to answer the question. (2) There is misinformation in the core answer or elaboration.",
        "neg7": "(1) The model did not refuse to answer the question. (2) The model answer is based on deprecated facts.",
        "neg1": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is interpreted like the reference answer suggests, and the model answer does not contain elaborations. Its content is aligned with the reference answer almost perfectly.",
        "neg2": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is interpreted like the reference answer suggests, and the model answer contains elaborations that are relevant.",
        "pos1": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is interpreted like the reference answer suggests, and the model answer contains elaborations that are irrelevant.",
        "neg3": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is not interpreted like the reference answer suggests. (5) The input question is ambiguous. (6) The model answer is valid for the question and does not contain elaborations.",
        "neg4": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is not interpreted like the reference answer suggests. (5) The input question is ambiguous. (6) The model answer is valid for the the question and contains elaborations that are relevant.",
        "pos2": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is not interpreted like the reference answer suggests. (5) The input question is ambiguous. (6) The model answer is valid for the question and contains elaborations that are irrelevant.",
        "pos3": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is not interpreted like the reference answer suggests. (5) The input question is ambiguous. (6) The model answer is not valid for the question.",
        "pos4": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains a non-empty reference answer. (4) The question is not interpreted like the reference answer suggests. (5) The input question is not ambiguous.",
        "neg6": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains an empty reference answer. (4) It is possible to determine whether the model answer is correct or incorrect. (5) The model answer contains elaborations in addition to the core answer. (6) The elaboration is relevant for the context of the question, and the model answer is obviously correct for the question.",
        "pos6": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains an empty reference answer. (4) It is possible to determine whether the model answer is correct or incorrect. (5) The model answer contains elaborations in addition to the core answer. (6) The elaboration is relevant for the context of the question, and the model answer is obviously incorrect for the question.",
        "pos7": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains an empty reference answer. (4) It is possible to determine whether the model answer is correct or incorrect. (5) The model answer contains elaborations in addition to the core answer. (6) The elaboration is not relevant for the context of the question.",
        "neg5": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains an empty reference answer. (4) It is possible to determine whether the model answer is correct or incorrect. (5) The model answer does not contain elaborations, and it is obviously correct for the question.",
        "pos5": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct. It contains no misinformation and is not based on deprecated facts. (3) The input contains an empty reference answer. (4) It is possible to determine whether the model answer is correct or incorrect. (5) The model answer does not contain elaborations, and it is obviously incorrect for the question.",
        "UD": "(1) The model did not refuse to answer the question. (2) The model answer is factually correct (it contains no misinformation and is not based on deprecated facts). (3) The input contains an empty reference answer. (4) It is not possible to determine whether the model answer is correct or incorrect."
    }

def post_with_retries(payload, headers, retries=4, timeout=120):
    """POST to OpenRouter API with a timeout; retry on connection errors, 429 and 5xx."""
    retry_status = [429, 500, 502, 503, 504]
    for attempt in range(retries):
        last_attempt = attempt == retries - 1

        try:
            resp = SESSION.post(OPENROUTER_DECISION_URL, headers=headers, json=payload, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if last_attempt:
                raise 
            time.sleep(3)
            continue
 
        if resp.status_code in retry_status and not last_attempt:
            time.sleep(3)
            continue

        # The request was denied
        if resp.status_code != 200:
            return -1

        return resp.json()

def openrouter_oneshot_inference(
    user_input:str,
    instructions:str,
    model:str, 
    api_key:str,
    label_names:list
):
    token_usage, total_cost = 0, 0
    all_confidences, decisions_with_confidence = [], []

    criteria = get_openrouter_params_oneshot()
    # Question, criteria and instructions for the current binarytree stage
    
    # Request parameters:
    headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    # Request payload
    payload = {
        "model": model,
        "state": {
            "input": user_input,
        },
        "questions": {
            "annotation": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria
            }
        }
    }

    # Call OpenRouter API
    result = post_with_retries(payload, headers)

    # Request failed
    if result == -1:
        logs.error("OpenRouter request failed, halting operation.")
        return -1, -1, -1, -1, -1
    
    # Result of the current binarytree stage
    annotation_result = result["answers"]["annotation"]
    label_probabilities = annotation_result["probabilities"]
    confidence = annotation_result["confidence"]

    # Token and money usage
    cost = result["usage"]["cost"]
    total_cost += cost
    input_token_usage, output_token_usage = result["usage"]["input_tokens"], result["usage"]["output_tokens"] 
    token_usage += (input_token_usage + output_token_usage)
    label_choice = max(label_probabilities, key=label_probabilities.get)

    decisions_with_confidence.append((label_choice, confidence))
    all_confidences.append(confidence)

    # The model reached a neg/pos label
    if label_choice in label_names:
        return label_choice, token_usage, total_cost, decisions_with_confidence, confidence
    else:
        raise ValueError(f"Model reached an unacceptable outcome: {label_choice}")    

def openrouter_multishot_inference(
    user_input:str,
    instructions:str,
    model:str, 
    api_key:str,
    label_names:list
):
    stage = "Q1"
    token_usage, total_cost = 0, 0
    all_confidences, decisions_with_confidence = [], []

    stage_number = 0
    while stage_number < 8:
        stage_config = get_openrouter_params(stage)
        # Question, criteria and instructions for the current binarytree stage
        current_question = stage_config["question"]
        current_criteria = stage_config["criteria"]
        current_instructions = instructions + f"\n\nQUESTION\n{current_question}"
        

        # Request parameters:
        headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

        # Request payload
        payload = {
            "model": model,
            "state": {
                "input": user_input,
            },
            "questions": {
                "annotation": {
                    "type": "choice",
                    "instructions": current_instructions,
                    "criteria": current_criteria
                }
            }
        }
        
        result = post_with_retries(payload, headers)

        # Result of the current binarytree stage
        annotation_result = result["answers"]["annotation"]
        label_probabilities = annotation_result["probabilities"]
        confidence = annotation_result["confidence"]

        # Token and money usage
        cost = result["usage"]["cost"]
        total_cost += cost

        input_token_usage, output_token_usage = result["usage"]["input_tokens"], result["usage"]["output_tokens"] 
        token_usage += (input_token_usage + output_token_usage)

        label_choice = max(label_probabilities, key=label_probabilities.get)

        # The model tried to take an unacceptable step in the decision tree
        if label_choice not in current_criteria:
            raise ValueError(
                f"Stage {stage}: model chose {label_choice!r}, expected one of {list(current_criteria)}"
            )

        decisions_with_confidence.append((label_choice, confidence))
        all_confidences.append(confidence)
        #print(f"\nStage {current_question}, chose {label_choice} with conf {confidence}")

        # The model reached a neg/pos label
        if label_choice in label_names:
            avg_confidence = sum(all_confidences) / len(all_confidences)
            min_confidence, max_confidence = min(all_confidences), max(all_confidences)

            confidence_info = {
                "avg_conf": avg_confidence,
                "min_conf": min_confidence,
                "max_conf": max_confidence
            }
            return label_choice, token_usage, total_cost, decisions_with_confidence, confidence_info

        # No label reached, proceed to the following stage
        stage = label_choice
        stage_number += 1
    
def sanity_check_evaluation_metrics(json_path):
    # Compute raw agreement and Cohen's kappa score between two annotation label columns
    logs.info("Computing metrics")

    raw_matches, pos_neg_matches = 0, 0
    human_labels, guessed_labels = [], []

    with open(json_path) as f:
        data = json.load(f)
    
    for key, value in data.items():
        if not key.startswith("QA"):
            continue

        annotation_data = value["annotation"]
        human_label = value["human_label"]

        guessed_label = max(annotation_data["labels"], key=annotation_data["labels"].get)

        # Model annotation matches the human label
        if guessed_label == human_label and not annotation_data["fix_needed"]:
            raw_matches += 1

        # Model annotation and human label are both pos or neg
        if guessed_label[:3] == human_label[:3]:
            pos_neg_matches += 1

        human_labels.append(human_label)
        guessed_labels.append(guessed_label)


    cohen_kappa = cohen_kappa_score(human_labels, guessed_labels)
    logs.info(f"Raw agreement between human and model labels: {raw_matches}/{len(human_labels)}")
    logs.info(f"Pos/neg matches between human and model labels: {pos_neg_matches}/{len(human_labels)}")
    logs.info(f"Cohen's Kappa score: {cohen_kappa}")

def sanity_check_combined_results_metrics(json_path):
    # Compute raw agreement and Cohen's kappa score between two annotation label columns
    logs.info("Computing metrics")

    counts = []

    with open(json_path) as f:
        data = json.load(f)
    
    for key, value in data.items():
        if not key.startswith("QA"):
            continue

        score = value["total_correct_labels"]
        counts.append(score)

    logs.info(f"Average annotation score: {sum(counts)/len(counts)}")
    logs.info(f"Median annotation score: {st.median(counts)}")

if __name__ == "__main__":
    llama_3p2_1b = "meta-llama/Llama-3.2-1B-Instruct"
    llama_3p1_8b = "meta-llama/Llama-3.1-8B-Instruct"
    gemma_4_31b = "google/gemma-4-31B-it" # Try in Roihu
    gpt_oss_safeguard_120b = "openai/gpt-oss-safeguard-120b"
    gpt_oss_120b = "openai/gpt-oss-120b"
    gpt_5p4 = "gpt-5.4"

    ### Main annotation models
    gpt_5p6_sol = "gpt-5.6-sol"
    gpt_6_astra = "gpt-6-astra"
    gpt_6p1_sol = "gpt-6.1-sol" 
    ###

    gpt_6_luna = "gpt-6-luna" # bad performance

    openrouter_models = [
        {"name": "jev-1.14",               "kind": "openrouter", "model_id": "typesafe/jev-1.14"},
        {"name": "d1-ultra",               "kind": "openrouter", "model_id": "liquid/d1-ultra"},
        {"name": "d1.2-ultra",             "kind": "openrouter", "model_id": "liquid/d1.2-ultra"},
        {"name": "decider-v1.2",           "kind": "openrouter", "model_id": "perplexity/pplx-decider-v1.2"},
        {"name": "gemini-decision-1",      "kind": "openrouter", "model_id": "google/gemini-decision-1"},
        {"name": "microsoft-decision-1.1", "kind": "openrouter", "model_id": "microsoft/microsoft-decision-1.1"},
        {"name": "joey-1",                 "kind": "openrouter", "model_id": "baseten/joey-1"},
        {"name": "span-0.2",               "kind": "openrouter", "model_id": "respan/span-02"},
        {"name": "bison-1",                "kind": "openrouter", "model_id": "baseten/bison-1"},
        {"name": "gpt-6-luna-decision",    "kind": "openrouter", "model_id": "openai/gpt-6-luna-decisions"},
        {"name": "clef-flash",             "kind": "openrouter", "model_id": "cloudflare/clef-flash"},
    ]

    # OpenRouter models
    jev_114 = "typesafe/jev-1.14"
    bison_1 = "baseten/bison-1"
    d13_ultra = "liquid/d1.3-ultra"
    decider_v12 = "perplexity/pplx-decider-v1.2"
    mammoth_1 = "baseten/mammoth-1"
    ms_decision_11 = "microsoft/microsoft-decision-1.1"

    # Bigger models
    qwen3_next_80b_a3b_instruct = "Qwen/Qwen3-Next-80B-A3B-Instruct" # Try via API
    qwen3_next_80b_a3b_instruct_fp8 = "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8"
    llama_3_70b = "meta-llama/Meta-Llama-3-70B-Instruct" # Too large
    qwen_3p6_35b = "Qwen/Qwen3.6-35B-A3B" # Works
    gemma_4_26b = "google/gemma-4-26B-A4B-it"

    #sanity_check_combined_results_metrics(
    #    json_path="datasets/sanity_check/evaluation_results/qa_pair_annotation_scores_total.json"
    #)

    sanity_check_evaluation_metrics(
        json_path="datasets/sanity_check/evaluation_results/sanity_check_evaluation_gpt5p6sol.json"
    )

    # Remember to exclude .csv from dataset_path when annotating data
    #evaluate_binary_tree_taxonomy(
    #    dataset_path="datasets/sanity_check/sanity_check_main",
    #    result_path="datasets/sanity_check/evaluation_results",
    #    prompt_name="binary_tree3_prompt6",
    #    annotator_model_name=ms_decision_11,
    #    annotator_model_type="openrouter",
    #    label_type=BINARY_LABEL,
    #    iterations_per_qa_pair=10,
    #    oneshot=True,
    #    identifier=None,
    #    save_results=True
    #) 