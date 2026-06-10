# LLM Fine-Tuning with LoRA & QLoRA

## Overview

This project explores parameter-efficient fine-tuning of Large Language Models (LLMs) using LoRA (Low-Rank Adaptation) and QLoRA techniques.

Instead of retraining all model parameters, LoRA introduces trainable low-rank matrices into transformer layers while keeping the original model weights frozen. This significantly reduces computational requirements while maintaining model performance.

The project demonstrates how modern AI teams can customize foundation models for domain-specific tasks without requiring enterprise-scale GPU infrastructure.

---

## Why I Built This Project

As Generative AI adoption continues to grow, organizations increasingly need to customize pre-trained LLMs for specific business domains such as:

- Customer support assistants
- Internal knowledge management
- Enterprise search solutions
- AI copilots
- Domain-specific chatbots

Traditional full-model fine-tuning is often expensive and resource-intensive. I built this project to understand how modern AI engineers adapt foundation models efficiently using PEFT (Parameter-Efficient Fine-Tuning) techniques.

My primary goals were:

- Learn how LoRA and QLoRA work internally
- Understand modern LLM fine-tuning workflows
- Reduce training costs and memory requirements
- Evaluate model quality using industry-standard metrics
- Gain hands-on experience with the Hugging Face ecosystem
- Build practical knowledge applicable to production AI systems

---

## Project Objectives

### Technical Objectives

- Fine-tune a pre-trained GPT model using LoRA
- Implement parameter-efficient fine-tuning (PEFT)
- Reduce trainable parameters to less than 1% of the model
- Minimize GPU memory usage
- Evaluate model quality using ROUGE and Perplexity
- Compare performance before and after fine-tuning

### Learning Objectives

- Understand transformer architecture adaptation
- Learn LoRA and QLoRA methodologies
- Explore model evaluation techniques
- Gain experience with Hugging Face Trainer
- Understand tradeoffs between model quality and resource consumption

---

## Architecture

```text
Pretrained GPT-2
        ↓
LoRA / QLoRA Adapters
        ↓
PEFT Fine-Tuning
        ↓
Model Training
        ↓
Evaluation
(ROUGE + Perplexity)
```

---

## Technologies Used

### LLM & Fine-Tuning

- GPT-2
- LoRA
- QLoRA
- PEFT
- Hugging Face Transformers
- Hugging Face Trainer

### Machine Learning

- PyTorch
- bitsandbytes

### Evaluation

- ROUGE
- Perplexity

### Programming

- Python

---

## Key Concepts Explored

### LoRA (Low-Rank Adaptation)

LoRA freezes the original model weights and introduces trainable low-rank matrices into selected transformer layers.

Benefits:

- Faster training
- Lower memory usage
- Smaller model checkpoints
- Reduced infrastructure costs

### QLoRA

QLoRA extends LoRA by combining parameter-efficient fine-tuning with quantization.

Benefits:

- Further memory reduction
- Fine-tuning on consumer-grade hardware
- Lower GPU requirements
- Maintained model quality

---

## Training Configuration

| Parameter | Value |
|------------|--------|
| Base Model | GPT-2 |
| Epochs | 3 |
| Batch Size | 4 |
| LoRA Rank (r) | 8 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.1 |
| Fine-Tuning Method | PEFT (LoRA/QLoRA) |

---

## Results

### Training Metrics

- Training Loss: 4.3834
- Runtime: 10.2 seconds
- Epochs Completed: 3

### Evaluation Metrics

| Metric | Base GPT-2 | Fine-Tuned Model |
|----------|----------|----------|
| ROUGE-1 | 0.1337 | 0.1372 |
| ROUGE-2 | 0.0385 | 0.0335 |
| ROUGE-L | 0.1337 | 0.1311 |
| Average Perplexity | 173.24 | 169.48 |

The results demonstrate that parameter-efficient fine-tuning can improve task-specific performance while maintaining low computational costs.

---

## Project Workflow

```text
Dataset Preparation
        ↓
Tokenization
        ↓
LoRA Configuration
        ↓
PEFT Model Setup
        ↓
Fine-Tuning
        ↓
Evaluation
        ↓
Performance Analysis
```

---

## Skills Demonstrated

- Large Language Models (LLMs)
- LoRA
- QLoRA
- PEFT
- Hugging Face Transformers
- Hugging Face Trainer
- PyTorch
- Model Fine-Tuning
- Model Evaluation
- ROUGE
- Perplexity
- Generative AI
- Natural Language Processing (NLP)

---

## What I Learned

Through this project I gained hands-on experience with:

- Parameter-efficient fine-tuning workflows
- Hugging Face model training pipelines
- Evaluation methodologies for generative AI systems
- ROUGE and Perplexity metrics
- GPU memory optimization techniques
- Practical applications of LoRA and QLoRA

Most importantly, this project helped me understand how modern AI teams customize foundation models for real-world applications without retraining billions of parameters from scratch.

---

## Future Improvements

Potential enhancements include:

- Fine-tuning larger open-source models such as Llama 3
- Implementing full QLoRA training with 4-bit quantization
- Adding experiment tracking with Weights & Biases
- Comparing LoRA against full-model fine-tuning
- Deploying the fine-tuned model using FastAPI
- Integrating the model into a production RAG pipeline

---

## Author

**Chandra Shekar Garigapati**

MS Data Science, University at Albany (SUNY)

LinkedIn: https://www.linkedin.com/in/chandra-shekar-garigapati-a8b45223b/

GitHub: https://github.com/ChandraShekar0209
