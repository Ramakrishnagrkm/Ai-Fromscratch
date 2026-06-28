---
name: llm-data-pipeline
description: Use this skill to help build an end-to-end LLM project pipeline starting from web scraping, raw text collection, cleaning, tokenization, vocabulary building, training sequence creation, transformer pretraining, fine-tuning with LoRA/QLoRA, and deployment.
---

# LLM Data Pipeline Skill

## Purpose
This skill helps create and organize an end-to-end language model project with the following stages:

1. Web scraping
2. Raw text dataset creation
3. Data cleaning
4. Tokenization
5. Vocabulary/tokenizer building
6. Training sequence generation
7. Transformer model initialization
8. Pretraining from scratch
9. Base foundation model creation
10. Full fine-tuning or parameter-efficient fine-tuning
11. QLoRA / quantization
12. Deployment

## When to use this skill
Use this skill when the user wants to:

- Build an LLM pipeline from scratch
- Start with web scraping for dataset collection
- Create a training-ready text corpus
- Prepare data for tokenizer/model training
- Pretrain a GPT-like transformer
- Fine-tune using LoRA or QLoRA
- Export or deploy a trained model

## Core behavior
When this skill is used, you should:

- First understand the current stage of the pipeline
- If the project is starting fresh, begin with web scraping setup
- Keep the project modular so each stage has its own folder, scripts, and outputs
- Prefer reusable pipeline code over one-off scripts
- Ensure raw data, cleaned data, tokenized data, and model artifacts are stored separately
- Document assumptions clearly
- Avoid running scraping against sites that disallow it
- Prefer official APIs over scraping when available

## Project structure to suggest
Recommend a structure like this:

```text
project/
  data/
    raw/
    cleaned/
    processed/
  scrapers/
  tokenizer/
  training/
  finetuning/
  deployment/
  configs/
  notebooks/
  outputs/
  README.md