#!/usr/bin/env bash
# La chaîne hors ligne d'A4 (jalon 3, sous-projet 2), sur le pod, après les données maîtres :
# exemples, cache des états de l'émetteur, lien interne, lien externe, entropie croisée,
# rejeu de la porte. À lancer détachée : bash scripts/pod/job.sh start a4hors bash
# scripts/pod/a4_offline.sh. Chaque étape reprend ou se saute si elle est faite : relancer
# la même commande après une coupure ne refait que ce qui manque.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=/workspace/venv-a4/bin/python
R=/workspace/results
MASTER=$R/a4maitre        # campaign.sh start a4maitre … --trace $R/a4maitre/trace
OUT=$R/a4                 # tout ce que produit la chaîne
LINKS=$OUT/links
cd "$REPO"
mkdir -p "$OUT"
step() { echo "=== $(date -u +%FT%TZ) $*"; }

# le GPU est à la pile bf16 : LM Studio libère sa mémoire (sans effet s'il ne tourne pas)
/root/.lmstudio/bin/lms unload --all 2>/dev/null || true

step "exemples"
"$PY" -u -m scripts.a4_data examples --trace "$MASTER/trace" --out "$OUT/examples.jsonl"

step "cache des états de l'émetteur"
"$PY" -u -m scripts.a4_data cache --examples "$OUT/examples.jsonl" --trace "$MASTER/trace" \
    --out "$OUT/cache"

if [ ! -f "$LINKS/inner/adapter.pt" ]; then
    step "lien interne"
    "$PY" -u -m scripts.train_links inner --trace "$MASTER/trace" --out "$LINKS"
fi

if ! grep -q '"outer"' "$LINKS/links.json" 2>/dev/null; then
    step "lien externe"
    "$PY" -u -m scripts.train_links outer --examples "$OUT/examples.jsonl" --trace "$MASTER/trace" \
        --cache "$OUT/cache" --links "$LINKS"
fi

step "entropie croisée"
"$PY" -u -m scripts.a4_gate ce --examples "$OUT/examples.jsonl" --trace "$MASTER/trace" \
    --cache "$OUT/cache" --links "$LINKS" --out "$OUT/ce.jsonl"

step "rejeu de la porte"
# une décision perdue sur une panne de la pile fait sortir le rejeu en erreur : on le relance,
# il ne rejoue que ce qui manque ; au troisième échec, on s'arrête
for attempt in 1 2 3; do
    if "$PY" -u -m scripts.a4_gate replay --situations results/jalon3_a4_porte/situations.jsonl \
        --links "$LINKS" --out "$OUT/porte.jsonl" --concurrency 16; then
        step "chaîne terminée"
        exit 0
    fi
    step "rejeu incomplet (essai $attempt)"
done
exit 1
