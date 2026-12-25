# Uncensored 8B LLM QLoRA Fine-Tuning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vinay3254/uncensored-llm-qlora/blob/main/notebooks/finetune_uncensored_8b_colab.ipynb)

Fine-tune an **open-weight, abliterated/uncensored 8B model** on a **free Google Colab T4 GPU (15 GB VRAM)** using 4-bit QLoRA ([Unsloth](https://github.com/unslothai/unsloth) + `SFTTrainer`).

## Why 8B?
On a free Google Colab **T4 (15 GB VRAM)**, **8B** in 4-bit NF4 (`load_in_4bit=True`) with gradient checkpointing is the largest model size that trains reliably without OOM (~7–9 GB peak VRAM). Larger 14B+ models typically exceed 15 GB VRAM or 12.7 GB Colab system RAM during weight loading unless using an A100/L4.

## Supported Non-Gated Base Models (No HF Token Required)
- `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` *(default)*
- `cognitivecomputations/Dolphin3.0-Llama3.1-8B`

## Project Structure
- `notebooks/finetune_uncensored_8b_colab.ipynb` — 1-click Colab notebook (4-bit load, LoRA `r=16`, dataset formatting, `SFTTrainer`, inference test, GGUF/Drive export)
- `data/sample_dataset.jsonl` — ChatML JSONL example dataset
- `scripts/validate_dataset.py` — Validates custom JSONL datasets before training

## Validate Your Own Dataset Locally
```bash
python3 scripts/validate_dataset.py data/sample_dataset.jsonl
```
