# evaluate.py
# ROUGE + Perplexity evaluation for LoRA fine-tuned GPT-2

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from evaluate import load
import torch
import json
import math

MODEL_NAME = "gpt2"
LORA_PATH  = "./outputs/lora-gpt2"
MAX_LENGTH = 128

# test questions — model should complete these
test_samples = [
    {"prompt": "What is RAG?",           "reference": "RAG stands for Retrieval Augmented Generation. It combines a retrieval system with a language model to ground responses in real documents."},
    {"prompt": "What is LoRA?",          "reference": "LoRA stands for Low-Rank Adaptation. It fine-tunes large language models efficiently by updating only a small number of parameters."},
    {"prompt": "What is LangChain?",     "reference": "LangChain is a framework for building applications powered by language models, including chains, agents, and RAG pipelines."},
    {"prompt": "What is a vector database?", "reference": "A vector database stores embeddings and enables semantic similarity search, used in RAG systems like ChromaDB and FAISS."},
    {"prompt": "What is prompt engineering?", "reference": "Prompt engineering is the practice of designing inputs to language models to get better, more accurate, and reliable outputs."},
]


def generate(model, tokenizer, prompt):
    """Generate text from prompt"""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # return only the generated part after the prompt
    return generated[len(prompt):].strip()


def compute_perplexity(model, tokenizer, text):
    """Compute perplexity for a given text"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss.item()
    return round(math.exp(loss), 2)


def main():
    print("="*55)
    print("  LoRA Model Evaluation — ROUGE + Perplexity")
    print("="*55)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # load base model for comparison
    print("\nLoading base GPT-2 model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )
    base_model.eval()

    # load fine-tuned LoRA model
    print("Loading LoRA fine-tuned model...")
    lora_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )
    lora_model = PeftModel.from_pretrained(lora_model, LORA_PATH)
    lora_model.eval()

    # load ROUGE metric
    rouge = load("rouge")

    print("\nGenerating and evaluating outputs...")
    print("-"*55)

    base_predictions  = []
    lora_predictions  = []
    references        = []
    base_perplexities = []
    lora_perplexities = []

    for sample in test_samples:
        prompt    = sample["prompt"]
        reference = sample["reference"]

        base_output = generate(base_model, tokenizer, prompt)
        lora_output = generate(lora_model, tokenizer, prompt)

        base_ppl = compute_perplexity(base_model, tokenizer, reference)
        lora_ppl = compute_perplexity(lora_model, tokenizer, reference)

        base_predictions.append(base_output)
        lora_predictions.append(lora_output)
        references.append(reference)
        base_perplexities.append(base_ppl)
        lora_perplexities.append(lora_ppl)

        print(f"\nQ: {prompt}")
        print(f"Base : {base_output[:80]}...")
        print(f"LoRA : {lora_output[:80]}...")

    # ROUGE scores
    base_rouge = rouge.compute(predictions=base_predictions, references=references)
    lora_rouge = rouge.compute(predictions=lora_predictions, references=references)

    avg_base_ppl = round(sum(base_perplexities) / len(base_perplexities), 2)
    avg_lora_ppl = round(sum(lora_perplexities) / len(lora_perplexities), 2)

    print("\n" + "="*55)
    print("  EVALUATION RESULTS")
    print("="*55)
    print(f"\n  {'Metric':<25} {'Base GPT-2':>12} {'LoRA GPT-2':>12}")
    print(f"  {'-'*50}")
    print(f"  {'ROUGE-1':<25} {round(base_rouge['rouge1'],4):>12} {round(lora_rouge['rouge1'],4):>12}")
    print(f"  {'ROUGE-2':<25} {round(base_rouge['rouge2'],4):>12} {round(lora_rouge['rouge2'],4):>12}")
    print(f"  {'ROUGE-L':<25} {round(base_rouge['rougeL'],4):>12} {round(lora_rouge['rougeL'],4):>12}")
    print(f"  {'Avg Perplexity':<25} {avg_base_ppl:>12} {avg_lora_ppl:>12}")
    print("="*55)

    # save results
    results = {
        "base_model": {
            "rouge1": round(base_rouge["rouge1"], 4),
            "rouge2": round(base_rouge["rouge2"], 4),
            "rougeL": round(base_rouge["rougeL"], 4),
            "avg_perplexity": avg_base_ppl
        },
        "lora_model": {
            "rouge1": round(lora_rouge["rouge1"], 4),
            "rouge2": round(lora_rouge["rouge2"], 4),
            "rougeL": round(lora_rouge["rougeL"], 4),
            "avg_perplexity": avg_lora_ppl
        }
    }

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n  Results saved to evaluation_results.json")


if __name__ == "__main__":
    main()
