# Uncensored 12.2B LLM QLoRA Fine-Tuning (Max Size for Free Colab T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vinay3254/uncensored-llm-qlora/blob/main/notebooks/finetune_uncensored_8b_colab.ipynb)

Fine-tune the **largest reliable open-weight, abliterated/uncensored model (12.2B)** that fits on a **free Google Colab T4 GPU (15 GB VRAM)** using 4-bit QLoRA ([Unsloth](https://github.com/unslothai/unsloth) + `SFTTrainer`).

## Supported Non-Gated Base Models (No HF Token Required)
- `natong19/Mistral-Nemo-Instruct-2407-abliterated` *(12.2B, 24.51 GB HF download — max reliable size on free 15 GB T4)*
- `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` *(8B, 16.07 GB HF download)*
- `cognitivecomputations/Dolphin3.0-Llama3.1-8B` *(8B, 16.08 GB HF download)*

## Project Structure
- `notebooks/finetune_uncensored_8b_colab.ipynb` — 1-click Colab notebook (4-bit load, LoRA `r=16`, dataset formatting, `SFTTrainer`, inference test, GGUF/Drive export)
- `data/sample_dataset.jsonl` — ChatML JSONL example dataset
- `scripts/validate_dataset.py` — Validates custom JSONL datasets before training

## Validate Your Own Dataset Locally
```bash
python3 scripts/validate_dataset.py data/sample_dataset.jsonl
```
