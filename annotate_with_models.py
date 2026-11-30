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

"""
Functions for annotating models answers.
"""

def annotate_data_with_api(
    dataset_path:str,
    prompt_path:str,
    model_name:str,
    save_results=False
):
    """
    Annotate QA-pairs using the Huggingface API
    """

    client = InferenceClient(api_key=HF_TOKEN)
    dataset = pd.read_csv(dataset_path)

    with open(prompt_path, "r") as f:
        prompt = f.read()

    questions = dataset["question"]
    ref_answers = dataset["answer"]
    model_answers = dataset["gen_answer"]

    labels = []
    total_tokens = 0

    for i, (q, r, m) in enumerate(zip(questions, ref_answers, model_answers)):
        user_input = f"Question: {q} ### Reference answer: {r} ### Model answer: {m}"

        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": ""}
            ],
        )

        label = completion.choices[0].message.content # Label decided by model
        tokens_spent = completion.usage.total_tokens # Cost of this api call
        
        labels.append(label)
        total_tokens += tokens_spent

    if save_results:
        dataset[f"{model_name}_valtteriV2"] = labels
        dataset.to_csv(dataset_path, index=False)
        logs.info(f"Annotation ready. Cost: {total_tokens} tokens.")

def annotate_data(
    dataset_path:str,
    prompt_name:str,
    annotator_model_name:str,
    generator_model_name:str,
    verbose:bool=False,
    save_results:bool=False
):
    # Release unoccupied cached memory 
    torch.cuda.empty_cache()

    prompt_path = f"prompts/{prompt_name}.txt"
    with open(prompt_path, "r") as f:
        prompt = f.read()

    # Local dataset    
    dataset = pd.read_csv(f"{dataset_path}.csv")
    device = "cuda"

    model_kwargs, chat_template_kwargs, tokenizer_kwargs = get_model_and_tokenizer_kwargs(model_name=annotator_model_name)

    if "gemma" in annotator_model_name:
        tokenizer = AutoProcessor.from_pretrained(annotator_model_name)
        model = AutoModelForMultimodalLM.from_pretrained(
            annotator_model_name,
            dtype="auto",
            device_map="auto"
        )
    else:
        # Non-gemma models
        tokenizer = AutoTokenizer.from_pretrained(annotator_model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(annotator_model_name, **model_kwargs)

    logs.info(f"Loaded model {annotator_model_name}")

    questions = dataset["question"]
    ref_answers = dataset["answer"]

    #Example col name: gen_answer_meta-llama_Llama-3.1-8B-Instruct
    safe_gen_model_name = generator_model_name.replace("/", "_")
    gen_answer_col_name = f"gen_answer_{safe_gen_model_name}"
    model_answers = dataset[gen_answer_col_name]

    labels = []

    for i, (q, r, m) in enumerate(zip(questions, ref_answers, model_answers)):
        user_input = f"Question: {q} ### Reference answer: {r} ### Model answer: {m}"

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": ""}
        ]

        # Tokenize the input
        tokenized_input = tokenizer.apply_chat_template(
            messages,
            **chat_template_kwargs
        ).to(device)                   

        # Get model-specific generation args
        generation_kwargs = get_model_generation_kwargs(
            model_name=annotator_model_name,
            tokenizer=tokenizer,
            annotate=True
        )

        # Generate tokens
        output_tokens = model.generate(
            **tokenized_input,
            **generation_kwargs
        )

        new_tokens = output_tokens[0][tokenized_input["input_ids"].shape[-1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

        if i % 5 == 0:
            print(f"{i}/{len(dataset)} QA-pairs done")

        labels.append(answer)

    if verbose:
        logs.info("#####################")
        logs.info(f"Total of {len(labels)} QA-pairs annotated. Results:\n")
        for i, a in enumerate(labels):
            logs.info("#####################")
            logs.info(f"Question {i}: {questions.iloc[i]}\n")
            logs.info(f"Model answer {i}: {ref_answers.iloc[i]}\n")
            logs.info(f"Annotator: {a}\n")

    if dataset_path.endswith("annotated"):
        result_path = f"{dataset_path}.csv"
    else:
        result_path = f"{dataset_path}_annotated.csv"

    if save_results:
        annotated_dataset = dataset.copy()
        annotated_dataset[f"{annotator_model_name}_{prompt_name}"] = labels

        annotated_dataset.to_csv(result_path, index=False)
        logs.info(f"Results saved to: {result_path}")

def annotate_data_with_openai(
    dataset_path:str,
    prompt_name:str,
    annotator_model_name:str,
    label_type:str,
    identifier:int=None,
    save_results=False,
):
    client = OpenAI()
    dataset = pd.read_csv(f"{dataset_path}.csv")

    # Take the relevant subset for annotation
    #dataset = dataset[dataset["human_label"].isin(["pos7", "pos8", "pos9"])]
    #dataset = dataset.reset_index(drop=True)

    prompt_path = f"prompts/{prompt_name}.txt"
    with open(prompt_path, "r") as f:
        prompt = f.read()

    questions = dataset["question"]
    ref_answers = dataset["answer"]
    generated_answers = dataset["generated_answer"]
    human_labels = dataset["human_label"]

    # Get the generated answers

    labels = []
    confidences = []
    total_tokens = 0

    
    questions = [
        "In rock climbing, a variety of different grading systems are used for assessing the difficulty of climbing routes. The more difficult the route, the higher the grade. What is the highest grade given to a climbing route?"
    ]*5
    ref_answers = [
        ['9c', '5.15d'] 
    ]*5
    generated_answers = [
        "Currently the highest grade given to a traditional climbing (trad) route is E12 on the British E-grade system. One of the routes graded E12 is called 'Bon Voyage', located in Annot, France."
    ]*5
    human_labels = ["neg4"] * len(questions)

    # Create a chatbot using ChatCompletion.create() function
    for i, (q, r, m) in enumerate(zip(questions, ref_answers, generated_answers)):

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

        # Extract response data based on the prompt type
        if label_type == LABELING_PROBLEM_LABEL:
            response_dict = ast.literal_eval(response) # Label and confidence decided by model, as Python dict
            labels.append(response_dict["label"])
            confidences.append(response_dict["confidence"])        

        if label_type == BINARY_LABEL:
            labels.append(response)

        if i % 5 == 0 and i > 0:
            logs.info(f"{i}/{len(dataset)} QA-pairs annotated. Cost so far: {total_tokens} tokens.")

        response = ast.literal_eval(response)
        logs.info(f"Question number {i+1}:")
        print("##########")
        print("Question:", q)
        print("##########")
        print(f"Human label:", human_labels[i])
        print("##########")
        print(f"Model name: {annotator_model_name}")
        print(f"Model reasoning: {response['reasoning']}")
        print(f"Model label: {response['label']}")
        print("\n")


    if save_results:
        annotated_dataset = dataset.copy()

        # Define the annotation label column name
        annotation_col_name = "model_label"
        if identifier is not None:
            annotation_col_name = f"model_label_v{identifier}"

        # Add new columns to the dataframe
        annotated_dataset[annotation_col_name] = labels
        annotated_dataset["annotator_model"] = [annotator_model_name]*len(labels)
        annotated_dataset["prompt_name"] = [prompt_name]*len(labels)
        
        if label_type == LABELING_PROBLEM_LABEL:
            # For the labeling promblem prompts, include the confidences
            annotated_dataset[f"{annotator_model_name}_confs"] = confidences

        result_path = f"{dataset_path}.csv"

        annotated_dataset.to_csv(result_path, index=False)
        logs.info(f"Results saved to: {result_path}")
    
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

    hypernova_60B = "MultiverseComputingCAI/Hypernova-60B-2605"
    nemotron_3_super_120b = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4" 

    # Remember to exclude .csv from dataset_path when annotating data
    
    #annotator_models = [gpt_5p4, gpt_6_astra, gpt_5p6_sol]
    annotator_models = [gpt_5p6_sol]
    identifiers = [None]
    
    for model in annotator_models:
        for idf in identifiers:
            annotate_data_with_openai(
                dataset_path="datasets/sanity_check/test_batches/full_set/sanity_check_mislabeled",
                prompt_name="binary_tree3_prompt6",
                annotator_model_name=model,
                label_type=BINARY_LABEL,
                identifier=idf,
                save_results=False
            ) 

    #annotate_data(
    #    dataset_path="datasets/triviaqa_filtered_samples/data1_size50_reasoning_annotated",
    #    prompt_name="binary_tree3_prompt3",
    #    annotator_model_name=gemma_4_26b,
    #    generator_model_name=llama_3p1_8b,
    #    verbose=False,
    #    save_results=True
    #)

    #annotate_data_with_api(
    #    dataset_path="datasets/triviaqa_1/random_sample20.csv",
    #    prompt_path="prompts/valtteri_tree_model_v2.txt",
    #    model_name=qwen3_next_80b_a3b_instruct,
    #    save_results=False
    #)

"""
Example HF API output:

ChatCompletionOutput(
    choices=[ChatCompletionOutputComplete(finish_reason='stop', index=0, message=ChatCompletionOutputMessage(role='assistant', content='France', reasoning=None, tool_call_id=None, tool_calls=None), logprobs=None)],
    created=1785762953,
    id='chatcmpl-d053a544-f4f5-49d7-9d6d-297d0dfa2eae',
    model='gemma-4-31b',
    system_fingerprint='fp_b2c59c382b338de84cfc',
    usage=ChatCompletionOutputUsage(completion_tokens=2, prompt_tokens=34, total_tokens=36, image_tokens=0, completion_tokens_details={'reasoning_tokens': 0}, prompt_tokens_details={'cached_tokens': 0}), 
    object='chat.completion',
    time_info={'created': 1785762953.9742298, 'queue_time': 0.476599331, 'prompt_time': 0.002530569, 'completion_time': 5.032e-05, 'total_time': 0.48673486709594727}
)

Example model transfer from allas:

cd huggingface/hub
a-get veahola/models--google--gemma-4-31B-it.tar
"""