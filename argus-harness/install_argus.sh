#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$HOME/.local/bin"
rm -f "$HOME/.local/bin/argus"
cp "$(dirname "$0")/argus.py" "$HOME/.local/bin/argus"
chmod +x "$HOME/.local/bin/argus"

echo "Installed argus to $HOME/.local/bin/argus"
echo "Ensure ~/.local/bin is on your PATH:"
echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
echo "Test with:"
echo "  argus --help"
