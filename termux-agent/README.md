# Termux Local Agent (`< 3 GB` GGUF on 8 GB RAM Phone)

A zero-dependency Python CLI agent for **Termux** that connects to `llama.cpp`'s `llama-server` and executes real multi-step tool calls (`run_shell`, `read_file`, `write_file`, `list_files`).

## 1. Install in Termux
```bash
git clone https://github.com/vinay3254/uncensored-llm-qlora.git
cd uncensored-llm-qlora/termux-agent
bash setup_termux.sh
export PATH="$HOME/.local/bin:$PATH"
```

## 2. Start the Model Server (Termux Session 1)
Place your `< 3 GB` `.gguf` file (exported from `notebooks/finetune_mobile_under3gb_colab.ipynb`) in `/sdcard/Download/` and run:
```bash
~/llama.cpp/build/bin/llama-server \
  -m /sdcard/Download/your-model.gguf \
  --jinja \
  --ctx-size 4096 \
  --threads 4 \
  --port 8080
```

## 3. Run the Agent (Termux Session 2)
Interactive mode:
```bash
agent
```
One-shot mode:
```bash
agent "list all pdfs in /sdcard/Download and check free disk space"
```
Auto-approve mode (skip confirmation prompts):
```bash
agent -y "check python version and current directory"
```
