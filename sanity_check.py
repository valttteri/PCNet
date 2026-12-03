import os
import torch
import json
import boto3
import ast
import pandas as pd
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


def evaluate_binary_tree_taxonomy(
    dataset_path:str,
    result_path:str,
    prompt_name:str,
    annotator_model_name:str,
    label_type:str,
    iterations_per_qa_pair:int=5,
    identifier:int=None,
    save_results=False,
):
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

    """
    questions = [
        "David Tennant is one of many actors who have played the Doctor in the British sci-fi television series Doctor Who. Which actor became the Doctor after David Tennant?"
    ]
    ref_answers = [
        ['Matt Smith']
    ]
    generated_answers = [
    	"Ncuti Gatwa became the fifteenth Doctor, after David Tennant finished his role as the fourteenth Doctor. Doctor is an academic title awarded to individuals who have completed a doctoral degree."
    ]
    human_labels = ["pos2"]
    """

    # Get the generated answers

    labels = []
    total_tokens = 0

    results = {"model": annotator_model_name}

    # Create a chatbot using ChatCompletion.create() function
    for i, (q, r, m, hl, qs, gs) in enumerate(zip(questions, ref_answers, generated_answers, human_labels, question_source, generated_answer_source)):
        # current_result is the entry for the QA-pair i
        # current_annotation is for annotation results of the QA-pair i
        current_result, current_annotation = {}, {}
        current_labels, reasoning_examples = [], []

        current_result["question"] = q
        current_result["reference_answer"] = r
        current_result["generated_answer"] = m
        current_result["question_source"] = qs
        current_result["generated_answer_source"] = gs
        current_result["human_label"] = hl

        for j in range(iterations_per_qa_pair):
            user_input = f"Question: {q} ### Reference answer: {r} ### Model answer: {m}"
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
            total_tokens += tokens_spent
            
            response_dict = ast.literal_eval(response) # Label and confidence decided by model, as Python dict
            model_label = response_dict["label"]
            model_reasoning = response_dict["reasoning"]

            current_labels.append(model_label)

            if model_label in current_annotation:
                current_annotation[model_label] += 1
            else:
                current_annotation[model_label] = 1
                # Save an example reasoning for each new label
                reasoning_examples.append((model_reasoning, model_label))    


        logs.info(f"QA-pair number {i+1}/{len(questions)}. Cost so far: {total_tokens} tokens.")

        ### Append results to the current_result dictionary
        matching_labels = [c for c in current_labels if c == hl]
        success_percentage = len(matching_labels)/iterations_per_qa_pair

        current_result["annotation"] = {
            "iterations": iterations_per_qa_pair,
            "labels": current_annotation,
            "correct_labels": len(matching_labels),
            "incorrect_labels": iterations_per_qa_pair - len(matching_labels),
            "success_percentage": success_percentage,
            "reasoning_examples": reasoning_examples
        }

        if success_percentage < 0.7:
            current_result["annotation"]["fix_needed"] = True
        else:
            current_result["annotation"]["fix_needed"] = False
        
        entry_name = f"QA_pair_{i}"
        results[entry_name] = current_result
        ### Append results to the current_result dictionary

        # Just in case, print each result to the log file
        logs.info(f"{current_result}\n")
    
    if save_results:
        # Save the results to a JSON file
        if identifier is not None:
            path_to_results = f"{result_path}/sanity_check_main_evaluation_{annotator_model_name}_{identifier}.json"
        else:
            path_to_results = f"{result_path}/sanity_check_main_evaluation_{annotator_model_name}.json"
        with open(path_to_results, "w") as f:
            json.dump(results, f)
        
        logs.info(f"Results saved to {path_to_results}")

    logs.info(f"Annotation ready. Total cost: {total_tokens} tokens.")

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

    # Bigger models
    qwen3_next_80b_a3b_instruct = "Qwen/Qwen3-Next-80B-A3B-Instruct" # Try via API
    qwen3_next_80b_a3b_instruct_fp8 = "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8"
    llama_3_70b = "meta-llama/Meta-Llama-3-70B-Instruct" # Too large
    qwen_3p6_35b = "Qwen/Qwen3.6-35B-A3B" # Works
    gemma_4_26b = "google/gemma-4-26B-A4B-it"

    #annotator_models = [gpt_5p4, gpt_6_astra, gpt_5p6_sol]
    
    # Remember to exclude .csv from dataset_path when annotating data
    evaluate_binary_tree_taxonomy(
        dataset_path="datasets/sanity_check/sanity_check_main2",
        result_path="datasets/sanity_check/evaluation_results",
        prompt_name="binary_tree3_prompt6",
        annotator_model_name=gpt_6p1_sol,
        label_type=BINARY_LABEL,
        iterations_per_qa_pair=10,
        identifier=None,
        save_results=True
    ) 