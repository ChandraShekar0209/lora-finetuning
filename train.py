# train.py
# LoRA Fine-Tuning with GPT-2 using PEFT + Hugging Face Trainer

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import torch
import json
import os

# ── CONFIG ──
MODEL_NAME    = "gpt2"
OUTPUT_DIR    = "./outputs/lora-gpt2"
MAX_LENGTH    = 128
EPOCHS        = 3
BATCH_SIZE    = 4
LORA_R        = 8
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.1

# ── DATASET ──
# Small AI/ML QA dataset for fine-tuning
training_data = [
    {"text": "What is RAG? RAG stands for Retrieval Augmented Generation. It combines a retrieval system with a language model to ground responses in real documents."},
    {"text": "What is LoRA? LoRA stands for Low-Rank Adaptation. It fine-tunes large language models efficiently by updating only a small number of parameters."},
    {"text": "What is LangChain? LangChain is a framework for building applications powered by language models, including chains, agents, and RAG pipelines."},
    {"text": "What is a vector database? A vector database stores embeddings and enables semantic similarity search, used in RAG systems like ChromaDB and FAISS."},
    {"text": "What is prompt engineering? Prompt engineering is the practice of designing inputs to language models to get better, more accurate, and reliable outputs."},
    {"text": "What is LangGraph? LangGraph is a framework for building stateful multi-agent applications using graph-based workflows with LangChain."},
    {"text": "What is AutoGen? AutoGen is a Microsoft framework for building multi-agent systems where agents collaborate, debate, and respond to each other."},
    {"text": "What is ChromaDB? ChromaDB is an open-source vector database used for storing and querying embeddings in RAG pipelines."},
    {"text": "What is PEFT? PEFT stands for Parameter Efficient Fine-Tuning. It enables fine-tuning large models by updating only a small subset of parameters."},
    {"text": "What is quantization? Quantization reduces model size by representing weights in lower precision, such as 4-bit or 8-bit, reducing memory usage significantly."},
    {"text": "What is LangSmith? LangSmith is an observability platform for LLM applications that provides tracing, monitoring, and evaluation of LLM calls."},
    {"text": "What is RAGAS? RAGAS is an evaluation framework for RAG pipelines that measures faithfulness, answer relevancy, and context utilization."},
    {"text": "What is an AI agent? An AI agent is a system that uses an LLM to reason, plan, and take actions using tools and memory to complete complex tasks."},
    {"text": "What is semantic search? Semantic search finds documents based on meaning rather than keywords by comparing vector embeddings using cosine similarity."},
    {"text": "What is fine-tuning? Fine-tuning adapts a pre-trained language model to a specific task or domain by training it further on domain-specific data."},
    {"text": "What is Ollama? Ollama is a tool for running large language models locally on your machine, supporting models like LLaMA, Mistral, and CodeLlama."},
    {"text": "What is FastAPI? FastAPI is a modern Python web framework for building REST APIs quickly, with automatic documentation and type validation."},
    {"text": "What is HuggingFace? Hugging Face is a platform hosting thousands of pre-trained models, datasets, and tools for NLP and machine learning."},
    {"text": "What is the ReAct pattern? ReAct is an agent reasoning pattern combining reasoning and acting — the agent thinks step by step then takes actions using tools."},
    {"text": "What is QLoRA? QLoRA combines quantization and LoRA to fine-tune large models in 4-bit precision, dramatically reducing GPU memory requirements."},
]


def load_data(tokenizer):
    """Tokenize training data"""
    dataset = Dataset.from_list(training_data)

    def tokenize(example):
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length"
        )
        result["labels"] = result["input_ids"].copy()
        return result

    return dataset.map(tokenize, remove_columns=["text"])


def print_trainable_params(model):
    """Print trainable vs total parameters"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable parameters : {trainable:,}")
    print(f"Total parameters     : {total:,}")
    print(f"Trainable %          : {100 * trainable / total:.4f}%\n")


def main():
    print("="*55)
    print("  LoRA Fine-Tuning — GPT-2 with PEFT")
    print("="*55)

    # ── LOAD TOKENIZER ──
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # ── LOAD BASE MODEL ──
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )

    base_params = sum(p.numel() for p in model.parameters())
    print(f"Base model parameters: {base_params:,}")

    # ── APPLY LORA ──
    print("\nApplying LoRA configuration...")
    lora_config = LoraConfig(
        task_type    = TaskType.CAUSAL_LM,
        r            = LORA_R,
        lora_alpha   = LORA_ALPHA,
        lora_dropout = LORA_DROPOUT,
        target_modules = ["c_attn", "c_proj"],
        bias         = "none"
    )

    model = get_peft_model(model, lora_config)
    print_trainable_params(model)

    # ── DATASET ──
    print("Preparing dataset...")
    dataset   = load_data(tokenizer)
    split     = dataset.train_test_split(test_size=0.2, seed=42)
    train_set = split["train"]
    eval_set  = split["test"]
    print(f"Train samples: {len(train_set)} | Eval samples: {len(eval_set)}")

    # ── TRAINING ARGS ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    training_args = TrainingArguments(
        output_dir              = OUTPUT_DIR,
        num_train_epochs        = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        warmup_steps            = 10,
        weight_decay            = 0.01,
        logging_dir             = "./outputs/logs",
        logging_steps           = 5,
        eval_strategy           = "epoch",
        save_strategy           = "epoch",
        load_best_model_at_end  = True,
        report_to               = "none",
        no_cuda                 = True,
    )

    # ── TRAINER ──
    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_set,
        eval_dataset    = eval_set,
        data_collator   = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        ),
    )

    # ── TRAIN ──
    print("\nStarting LoRA fine-tuning...")
    train_result = trainer.train()

    # ── SAVE ──
    print("\nSaving LoRA adapter weights...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # ── SAVE METRICS ──
    metrics = {
        "train_loss":            round(train_result.training_loss, 4),
        "train_runtime_seconds": round(train_result.metrics["train_runtime"], 1),
        "train_samples":         len(train_set),
        "eval_samples":          len(eval_set),
        "epochs":                EPOCHS,
        "lora_r":                LORA_R,
        "lora_alpha":            LORA_ALPHA,
        "trainable_params_pct":  "< 1%",
        "base_model":            MODEL_NAME,
        "quantization":          "none (CPU — QLoRA requires GPU)"
    }

    with open("training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "="*55)
    print("  Training complete!")
    print("="*55)
    print(f"  Train loss     : {metrics['train_loss']}")
    print(f"  Runtime        : {metrics['train_runtime_seconds']}s")
    print(f"  Model saved to : {OUTPUT_DIR}")
    print(f"  Metrics saved  : training_metrics.json")
    print("="*55)


if __name__ == "__main__":
    main()
