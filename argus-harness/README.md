# Argus — OpenHands-Style Agent Harness

**Argus** is a terminal agent harness built on the **OpenHands Action/Observation loop** (`think`, `cmd_run`, `file_read`, `file_edit`, `file_write`, `finish`) with a bounded context condenser for 4k-context mobile GGUF models, plus optional `--sdk` delegation to `openhands-sdk`.

## Install (`argus` command)
Works in both **Termux (Android)** and **Linux/macOS**:
```bash
git clone https://github.com/vinay3254/uncensored-llm-qlora.git
cd uncensored-llm-qlora/argus-harness
bash install_argus.sh
export PATH="$HOME/.local/bin:$PATH"
```

## Run with Your Local GGUF (`llama-server`)
1. Start `llama-server`:
   ```bash
   ~/llama.cpp/build/bin/llama-server -m /sdcard/Download/your-model.gguf --jinja --ctx-size 4096 --port 8080
   ```
2. Call `argus` from any directory:
   ```bash
   argus "inspect this repo and fix any syntax errors"
   argus -y "check disk space and list python files"
   argus   # interactive REPL
   ```

## Environment Variables
- `ARGUS_API_URL` (default: `http://127.0.0.1:8080/v1/chat/completions`)
- `ARGUS_MODEL` (default: `local-model`)
- `ARGUS_MAX_STEPS` (default: `15`)
- `ARGUS_MAX_HISTORY` (default: `16`)
