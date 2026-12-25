# Uncensored + Tool-Calling LLM QLoRA Fine-Tuning (Google Colab T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vinay3254/uncensored-llm-qlora/blob/main/notebooks/finetune_uncensored_8b_colab.ipynb)

Fine-tune an **uncensored, tool-calling, agentic open-weight LLM** on a **free Google Colab T4 GPU (15 GB VRAM)** using 4-bit QLoRA ([Unsloth](https://github.com/unslothai/unsloth) + `SFTTrainer`).

## Supported Non-Gated Base Models (No HF Token Required)
- `NousResearch/Hermes-3-Llama-3.1-8B` *(default — strongest native `<tool_call>` function calling, agentic reasoning, and uncensored/neutral responses)*
- `natong19/Mistral-Nemo-Instruct-2407-abliterated` *(12.2B — largest abliterated model that fits on a free 15 GB T4)*
- `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` *(8B abliterated)*
- `cognitivecomputations/Dolphin3.0-Llama3.1-8B` *(8B Dolphin uncensored)*

## Training Datasets Built Into the Notebook
- **`hermes_tool_calling_mix`** *(default)*: Combines `NousResearch/hermes-function-calling-v1` (structured tool calling + multi-step reasoning) with `cognitivecomputations/dolphin` (uncensored instruction following).
- **`github_sample`**: Loads `data/sample_dataset.jsonl` (multi-turn `tool_calls` + `tool` responses).
- **`upload_local`**: Upload your own custom `.jsonl` from your machine.

## Validate Your Own Dataset Locally
```bash
python3 scripts/validate_dataset.py data/sample_dataset.jsonl
```
