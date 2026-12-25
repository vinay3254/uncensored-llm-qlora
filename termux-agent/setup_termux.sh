#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

pkg update -y && pkg install -y python git cmake clang

if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggerganov/llama.cpp "$HOME/llama.cpp"
fi

cmake -B "$HOME/llama.cpp/build" -S "$HOME/llama.cpp" -DGGML_OPENMP=ON
cmake --build "$HOME/llama.cpp/build" --config Release -j"$(nproc)" --target llama-server

mkdir -p "$HOME/.local/bin"
cp "$(dirname "$0")/agent.py" "$HOME/.local/bin/agent"
chmod +x "$HOME/.local/bin/agent"

echo ""
echo "Setup complete! Add ~/.local/bin to PATH if needed:"
echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
echo ""
echo "1) Start your model server in Termux:"
echo "   ~/llama.cpp/build/bin/llama-server -m /sdcard/Download/your-model.gguf --jinja --ctx-size 4096 --port 8080"
echo "2) In another Termux session, run:"
echo "   agent \"check battery and free storage\""
