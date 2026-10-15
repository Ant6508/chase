#!/usr/bin/env bash
# Prépare la pile bf16 d'A4 (jalon 3) sur le pod, à côté de LM Studio (setup.sh) :
# venv /workspace/venv-a4 (torch CUDA, transformers épinglé) et poids de
# google/gemma-4-12B-it (~24 Go, sans autorisation d'accès) sur /workspace.
#
# Idempotent : le venv et les poids vivent sur le volume ; `hf download` reprend un
# téléchargement interrompu et ne retélécharge pas un fichier complet.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=/workspace/venv-a4
MODEL_DIR=/workspace/models/gemma-4-12B-it
# roues CUDA 12.8 : pilote 570 ou plus récent ; le garde-fou plus bas le vérifie
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# torch absent, ou sans GPU (roue CPU, installation interrompue) : on le (ré)installe, hors du
# cache pip, qui remplirait le disque du conteneur (~5 Go de roues CUDA)
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null \
    || "$VENV/bin/pip" install -q --no-cache-dir --force-reinstall torch --index-url "$TORCH_INDEX"
"$VENV/bin/pip" install -q -r "$REPO/requirements.txt" -r "$REPO/requirements-a4.txt"
"$VENV/bin/hf" download google/gemma-4-12B-it --local-dir "$MODEL_DIR" --exclude "*.gguf" > /dev/null
# garde-fou : une roue CUDA trop récente pour le pilote laisse torch sans GPU
"$VENV/bin/python" -c "
import torch, transformers
assert torch.cuda.is_available(), 'torch ne voit pas le GPU : roue CUDA trop récente pour le pilote ?'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, '| transformers', transformers.__version__,
      '|', torch.cuda.get_device_name(0))
" | tee "$VENV/VERSIONS.txt"
# tokenizer de gemma-4 préchargé (comptage des tokens de pensée)
"$VENV/bin/python" -c "import sys; sys.path.insert(0, '$REPO'); from chase.llm.message import load_tokenizer; load_tokenizer()"
echo "pile bf16 prête : $VENV, poids dans $MODEL_DIR"
