# Jalon 3 (A4), sous-projet 2 : données maîtres, liens et porte hors ligne — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Générer les données maîtres d'A2 sur les seeds 200 à 229, entraîner les liens interne et externe de RecursiveMAS qui distillent le canal JSON d'A2, et décider par la porte hors ligne (règle fixée d'avance par la spec) si la campagne A4 à `m = 32` est lancée.

**Architecture:** Les données maîtres sont une campagne A2 ordinaire sur LM Studio. Les tours y sont reconstruits à partir de la pensée et des arguments décodés (`gemma_format.completion_text`), car le débit de la pile bf16 est sous le seuil fixé par la spec. `scripts/a4_data.py` en tire les paires émetteur et récepteur, et met en cache les états de l'émetteur. `scripts/train_links.py` entraîne les liens (`chase/llm/links.py`) avec les calculs de `chase/llm/latent.py`. `scripts/a4_gate.py` mesure l'entropie croisée et rejoue 203 situations d'A2 sous T, N et L(32). Pour cela, le moteur et le client injectent un message latent à la place du JSON. Sur le pod, une chaîne détachée (`scripts/pod/a4_offline.sh`) enchaîne toutes les étapes après les données maîtres.

**Tech Stack:** Python 3.12, torch, `transformers` 5.19.0, safetensors, tokenizers, pytest ; RunPod A40 48 Go ; LM Studio headless pour les données maîtres.

**Spec :** `docs/superpowers/specs/2026-10-15-jalon3-a4-design.md` (§ Sous-projet 2, § Architecture du code, § Tests). **Plan précédent :** `docs/superpowers/plans/2026-10-15-jalon3-a4-pile-bf16.md`. **Rapport du sous-projet 1 :** `results/jalon3_a4_equivalence.md`.

---

## Ce que la préparation du plan a établi

Le code de ce plan a été écrit et passé une première fois dans une copie de travail, le 2026-10-22 (torch 2.14.1 CPU, `transformers` 5.19.0). Résultat : 433 tests verts dans `.venv-a4`, dont 69 nouveaux, et 390 dans `.venv` (9 sautés sans torch). La chaîne hors ligne passe de bout en bout sur le modèle miniature, par ses lignes de commande. Voici ce que la préparation a établi.

1. **La reconstruction des tours de LM Studio est fiable.**
   - Le tour est `<|channel>thought\n` + pensée + `<channel|><|tool_call>call:move{…}<tool_call|>`. Les arguments sont dans la syntaxe native, dans l'ordre où le modèle les a écrits (celui de `raw_arguments`), avec `null`, `true` et `false` en minuscules : c'est ce que le modèle génère, pas le `None` du gabarit du GGUF.
   - Sur les 198 réponses bf16 du test d'équivalence, le texte reconstruit est celui des tokens générés dans 194 cas. Les 4 autres répètent une clé de `candidates`, que le décodage JSON fusionne. La suite de tokens est identique dans 190 cas.
   - Sur les 2 664 tours sans repli de la trace d'A2, le tour reconstruit fait exactement le nombre de tokens compté par LM Studio dans 2 596 cas (97,4 %). Les écarts sont petits : −1 dans 36 cas, −6 ou −7 dans 20 cas.
2. **La coupure tombe sur un token qui réunit les deux-points et l'accolade.**
   - Le tokenizer de gemma-4 écrit `:{` en un seul token. La valeur de `message` commence donc par `:{`, et le préfixe gardé finit sur le token `message` (2 430 tours d'émetteur sur 2 536 dans A2).
   - Dans les 106 autres, le modèle a écrit le message comme une chaîne JSON. La valeur commence par le guillemet natif `<|"|>`, et le préfixe finit sur `:`.
3. **Les positions des états de l'émetteur : une précision de la spec.**
   - La spec dit « les états sur les 128 premiers tokens de la valeur de `message` ». On prend les états des positions `cut − 1` à `cut + 126`, où `cut` est le premier token de la valeur.
   - Au déroulé, le premier état est celui de la dernière position du préfixe : c'est le même ici, exactement. Le k-ième état est celui que le déroulé approche.
   - Le dépôt RecursiveMAS est décalé d'une position entre son entraînement (les états des tokens de la réponse) et son déroulé.
4. **Les données d'A2 confirment les ordres de grandeur.**
   - La trace d'A2 donne 2 536 paires émetteur et récepteur, avec des messages tous concordants : 2 104 sur les 24 premières seeds, 432 sur les 6 dernières.
   - Elle redonne exactement les 203 situations de la porte, et les 186 coups qui rapprochent (91,6 %) du rapport d'A2.
5. **Gemma-4 plafonne ses logits** (`final_logit_softcapping` = 30). La perte par morceaux (`latent.head_logits`) applique ce plafonnement : sans lui, l'entropie croisée ne serait pas celle du modèle.
6. **Le moteur à lots continus reste au plan 3**, par décision de l'utilisateur du 2026-10-22. La porte tourne donc sur le moteur actuel, par lots de 16 (37 tokens/s mesurés) : environ 12 h pour 3 × 203 décisions, au lieu des 2 à 3 h de la spec.

## Exécution des tâches 1 à 12 (2026-10-22 et 23) : ce qui a changé

Les tâches 1 à 11 ont été exécutées par sous-agents, avec une relecture de conformité et une relecture de qualité par tâche. Les relectures ont conduit à quatre commits de corrections (`acbb5c3`, `5e3687c`, `7c1a3f1`, `9e1a555`). **Pour les tâches 1 à 11, le code du dépôt fait foi** : les blocs ci-dessous sont ceux de départ. Résultat final : 471 tests verts dans `.venv-a4`, 406 dans `.venv` (13 sautés sans torch).

**Deux décisions de conception, prises en cours d'exécution :**
1. **La plage des états de l'émetteur s'arrête à la fin de la valeur de `message`** (décision du 2026-10-22, lecture littérale de la spec, « les 128 premiers tokens de la valeur »).
   - Les états vont des positions `cut − 1` au dernier token de la valeur, et sont au plus 128. Avant, ils débordaient sur `,reasoning:…` dans 34 % des exemples.
   - Sur A2, la longueur utile va de 34 à 128 (médiane 128). 66 % des exemples ont 128 états.
   - À `m = 32`, rien ne change. À 64 et 128, L(m) a parfois moins de m vecteurs (`n_states` dans la mesure 1).
2. **La porte construit le message L(32) par le déroulé latent avec cache KV** (`latent.latent_rollout`), comme en campagne (décision de l'utilisateur du 2026-10-22). Les états lus en teacher forcing restent la cible de l'entraînement du lien externe.
   - La mesure 1 donne les deux variantes, pour mesurer l'écart entre entraînement et inférence sans génération supplémentaire : `L{m}` (les états lus, bornés à la valeur) et `D{m}` (le déroulé, toujours m vecteurs).
   - Il n'y a qu'un déroulé de 128 pas par exemple : les k premiers états d'un déroulé de 128 pas sont ceux d'un déroulé de k pas.

**Corrections de robustesse** (le détail est dans les messages des commits) :
- **Le moteur et le client.** Le moteur vérifie la forme des vecteurs et leur emplacement : des `pad_id` seulement. Il copie les vecteurs. `decide_latent` vérifie la forme du latent avant les tentatives, et refuse un marqueur sans vecteurs.
- **Le canal latent.** Gardes sur les entrées vides et hors bornes. Le checkpointing est obligatoire pour la perte du récepteur (docstring).
- **Les écritures atomiques.** Elles couvrent les liens, `links.json` et le point de reprise du lien externe.
- **Les reprises vérifiées.**
  - Le cache compare les identifiants et la règle de la plage.
  - Le point de reprise du lien externe compare sa configuration (identifiants, passes, graine, longueurs, empreinte du lien interne).
  - Le rejeu et l'entropie croisée notent l'empreinte des liens dans leur méta avant de commencer.
  - `report` refuse un rejeu ou une mesure faits avec d'autres liens.
- **L'entraînement.**
  - AdamW prend `betas=(0.9, 0.95)`, comme le dépôt.
  - Les gradients sont remis à l'échelle sur une frontière impaire.
  - Une mesure périodique trop proche d'une fin de passe est sautée.
  - Réentraîner le lien interne efface l'ancien lien externe.
  - `val_cosine` devient `val_cos_distance` (c'est 1 − cos).
- **La chaîne sur le pod.**
  - `a4_offline.sh` s'arrête si la campagne `a4maitre` tourne encore, si son journal n'a pas 30 épisodes, ou si le GPU est occupé (2 000 MiB ou plus).
  - Elle saute le lien interne sur sa clé de `links.json`.
  - Elle attend 60 s entre deux essais du rejeu.
  - `job.sh` note le PID avec son heure de démarrage : un vieux fichier `pid` ne trompe plus après un redémarrage du pod.

## Ce qui reste fixé par la spec, et les précisions de ce plan

- **Réglages des liens** : ceux du dépôt (AdamW, taux 5e-4, montée sur 10 pas puis cosinus, sans décroissance des poids, gradient écrêté à 1). Lien interne : une passe, cosinus plus 0,1 de MSE. Lien externe : deux passes, deux exemples par pas d'optimisation, `m` tiré parmi 8, 16, 32, 64 et 128.
- **Arrêt anticipé** : l'entropie croisée de validation à `m = 32` est mesurée tous les 1 000 exemples et à la fin de chaque passe. On garde le meilleur lien, et on s'arrête après deux mesures sans progrès.
- **La validation dans la porte** est celle d'A4, dans les trois conditions : un appel lisible, une direction valide et un argument `message`, sans schéma. Les trois conditions sont ainsi comparables, et la porte prédit le comportement d'A4.
- **Le critère 3 de la porte** tolère un repli isolé quand T n'en a aucun, comme le test d'équivalence. Sans cela, « le double de zéro » interdirait tout repli.
- **Les issues mortes** (spec : « pour information seulement ») ne sont pas mesurées par la porte. Dans les 203 situations, le coéquipier voyait la cible : l'information négative n'y est pas en jeu, et la mesurer demanderait d'autres situations, donc d'autres générations. Elle sera mesurée sur la campagne (plan 3), par `msg_usage.py`.
- **La pénalité de répétition et le message.** La fenêtre de 64 tokens de la pénalité couvre la fin du prompt. Sous T, elle contient des tokens du JSON reçu. Sous L, elle contient les tokens de remplissage, que le modèle ne génère jamais. C'est inhérent à l'injection, et l'effet ne dure que le temps des 64 premiers tokens générés.

## Hors de ce plan

- **Plan 3 :** le déroulé latent avec cache KV, le bras `A4` dans `prompts.ARMS` et `policy.py`, `run_llm --arm A4`, le moteur à lots continus, le pilote et la campagne.
- **Le lien dédié à `m = 32`**, entraîné seulement si la porte échoue (spec, § Si la porte échoue) : `train_links outer` le permet en ajoutant un argument `--lengths 32`, à ajouter à ce moment-là.

## Fichiers

| Fichier | Rôle |
|---|---|
| `chase/llm/gemma_format.py` | `format_value`, `completion_text` (tour reconstruit, position de la valeur de `message`), `encode_with_slot` |
| `chase/llm/prompts.py` | `LATENT_SLOT`, `message_block(…, latent=True)`, `with_message` |
| `chase/llm/hf_engine.py` | Génération avec un message latent injecté (`slot`) |
| `chase/llm/hf_client.py` | `decide_latent` : prompt et outil d'A2, validation d'A4, vecteurs injectés |
| `chase/llm/links.py` (nouveau) | Liens interne et externe, noms de poids du dépôt, fichiers, empreinte |
| `chase/llm/latent.py` (nouveau) | États de l'émetteur, vecteurs d'entrée, perte du récepteur, perte du lien interne |
| `scripts/a4_data.py` (nouveau) | `check-reconstruction`, `examples`, `cache`, `compare` |
| `scripts/train_links.py` (nouveau) | `inner`, `outer` |
| `scripts/a4_gate.py` (nouveau) | `select`, `ce`, `replay`, `report` |
| `scripts/equivalence.py` | `_played_keys` accepte une autre clé |
| `scripts/pod/job.sh`, `scripts/pod/a4_offline.sh` (nouveaux) | Tâche détachée, chaîne hors ligne |
| `results/jalon3_a4_porte/situations.jsonl` (nouveau) | Les 203 situations de la porte |
| `tests/conftest.py` | Fixture `tiny_gemma_dir` partagée (gemma-4 miniature) |
| `tests/test_links.py`, `tests/test_latent.py`, `tests/test_a4_data.py`, `tests/test_train_links.py`, `tests/test_a4_gate.py`, `tests/test_a4_pipeline.py` (nouveaux) ; `tests/test_gemma_format.py`, `tests/test_llm_prompts.py`, `tests/test_hf_engine.py`, `tests/test_hf_client.py` | Tests |

Conventions du dépôt : prose et commentaires en français ; messages de commit « Jalon 3 (A4) : … », terminés par la ligne d'attribution. Le travail se fait sur la branche `jalon3-a4`.

**Les deux venvs.** `.venv` n'a pas torch : les tests qui en dépendent y sont sautés. `.venv-a4` a torch CPU et `transformers` 5.19.0. Les tests sur le modèle miniature demandent `GEMMA4_HF_DIR` (`config.json` et `tokenizer.json` de gemma-4-12B-it, téléchargés au plan 1, Task 1, Step 5, dans `$HOME/gemma4-hf`). Le test de chargement croisé avec le dépôt demande `RECURSIVEMAS_REPO` (le clone local `D:/Projets_Info/RecurciveMas/exemple/RecursiveMAS`). Toutes les commandes se lancent depuis la racine du dépôt, sous Git Bash.

---

### Task 1: Le gemma-4 miniature, en fixture partagée

Les tests du moteur construisent un gemma-4 miniature (la vraie config rétrécie, poids aléatoires). Ceux du canal latent, des liens et de la porte en ont aussi besoin : la fixture passe dans `tests/conftest.py`.

**Files:**
- Modify: `tests/conftest.py`
- Modify: `tests/test_hf_engine.py:37-52`

- [ ] **Step 1: Vérifier l'état de départ**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m pytest -q
```

Expected: `364 passed` dans `.venv-a4`, et `346 passed, 1 skipped` dans `.venv` (sans torch, `tests/test_hf_engine.py` est sauté en entier).

- [ ] **Step 2: Ajouter la fixture à `tests/conftest.py`**

Remplacer l'en-tête des imports :

```python
from __future__ import annotations

import pytest
```

par :

```python
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
```

puis ajouter à la fin du fichier :

```python
@pytest.fixture(scope="session")
def tiny_gemma_dir(tmp_path_factory) -> Path:
    """Un gemma-4 miniature à poids aléatoires, pour les tests sur CPU : la vraie config de
    gemma-4-12B-it rétrécie (6 couches, largeur 64) et son vrai tokenizer. Sauté sans torch
    et transformers (requirements-a4.txt), ou sans GEMMA4_HF_DIR : un dossier qui contient
    config.json et tokenizer.json de google/gemma-4-12B-it."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    hf_dir = os.environ.get("GEMMA4_HF_DIR")
    if not hf_dir or not (Path(hf_dir) / "config.json").exists():
        pytest.skip("GEMMA4_HF_DIR (config.json, tokenizer.json de gemma-4-12B-it) absent")
    cfg = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
    text = cfg["text_config"]
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                layer_types=text["layer_types"][:6], num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, global_head_dim=64)
    cfg["vision_config"].update(mm_embed_dim=64, output_proj_dims=64)
    cfg["audio_config"].update(hidden_size=32, audio_embed_dim=32, output_proj_dims=64)
    out = tmp_path_factory.mktemp("tiny_gemma4")
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(transformers.AutoConfig.from_pretrained(out))
    model.save_pretrained(out)
    shutil.copy(Path(hf_dir) / "tokenizer.json", out)
    return out
```

- [ ] **Step 3: Faire utiliser la fixture par `tests/test_hf_engine.py`**

Remplacer toute la fixture `tiny_dir` (de `@pytest.fixture(scope="module")` / `def tiny_dir(tmp_path_factory) -> Path:` jusqu'à son `return out`) par :

```python
@pytest.fixture(scope="module")
def tiny_dir(tiny_gemma_dir) -> Path:
    return tiny_gemma_dir
```

Les imports `json`, `shutil` et `transformers` restent utilisés ailleurs dans le fichier.

- [ ] **Step 4: Vérifier que rien ne change**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_hf_engine.py
```

Expected: `18 passed`.

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/test_hf_engine.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : gemma-4 miniature en fixture partagée des tests

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: Reconstruire un tour de LM Studio (`gemma_format`)

**Files:**
- Modify: `chase/llm/gemma_format.py`
- Test: `tests/test_gemma_format.py`

- [ ] **Step 1: Écrire les tests**

Ajouter à la fin de `tests/test_gemma_format.py` :

```python
# --- reconstruction d'un tour (sous-projet 2) ------------------------------------

@pytest.mark.parametrize("value, text", [
    (None, "null"), (True, "true"), (False, "false"), (3, "3"), (2.5, "2.5"),
    ("C2a.3", '<|"|>C2a.3<|"|>'), ([], "[]"), ({}, "{}"),
    ({"C12b": 4, "C7a": 1}, "{C12b:4,C7a:1}"),  # l'ordre des clés est gardé, pas trié
])
def test_values_are_written_like_the_model_writes_them(value, text):
    assert gf.format_value(value) == text


def test_a_rebuilt_turn_reads_back_as_its_thinking_and_arguments():
    text, start = gf.completion_text("Je pense.\nEncore.", ARGS)
    # le modèle écrit null, là où CALL a le None du gabarit du GGUF
    assert text == gf.THINK_OPEN + "Je pense.\nEncore." + gf.THINK_CLOSE + CALL.replace("None", "null")
    assert gf.parse_completion(text) == gf.ParsedTurn("Je pense.\nEncore.", "move", ARGS)
    assert text[:start].endswith(",message:") and text[start:].startswith("{candidates:")


@pytest.mark.parametrize("order", [("message", "direction", "reasoning"),
                                   ("reasoning", "direction", "message")])
def test_the_message_value_is_found_whatever_the_order_of_the_arguments(order):
    args = {k: ARGS[k] for k in order}
    text, start = gf.completion_text("", args)
    assert list(gf.parse_completion(text).arguments) == list(order)
    assert text[start:].startswith(gf.format_value(ARGS["message"]))


def test_a_turn_without_message_has_no_message_position():
    assert gf.completion_text("x", {"direction": "STAY", "reasoning": "r"})[1] is None


def test_slot_prompt_puts_the_fillers_between_the_two_halves():
    ids, start = gf.encode_with_slot(lambda t: [ord(c) for c in t], "ab<S>cd", "<S>", 3, 0)
    assert (ids, start) == ([97, 98, 0, 0, 0, 99, 100], 2)


@pytest.mark.parametrize("text", ["abcd", "a<S>b<S>c"])
def test_slot_prompt_needs_exactly_one_marker(text):
    with pytest.raises(ValueError, match="marqueur"):
        gf.encode_with_slot(lambda t: list(t), text, "<S>", 3, 0)
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_gemma_format.py`
Expected: FAIL, `AttributeError: module 'chase.llm.gemma_format' has no attribute 'format_value'`.

- [ ] **Step 3: Implémenter**

Dans `chase/llm/gemma_format.py`, ajouter `import json` après `import hashlib`, puis ajouter à la fin du fichier :

```python
# --- reconstruction d'un tour (jalon 3, A4, sous-projet 2) ----------------------

def format_value(value) -> str:
    """Une valeur dans la syntaxe native, telle que le modèle l'écrit : clés nues, chaînes
    entre <|"|>, null, true et false en minuscules (le gabarit du GGUF, lui, écrirait None)."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{format_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(format_value(v) for v in value) + "]"
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def completion_text(thinking: str, arguments: dict, name: str = "move") -> tuple[str, int | None]:
    """Le tour d'une décision de LM Studio, reconstruit à partir de sa pensée et de ses
    arguments décodés (`raw_arguments`, dont l'ordre des clés est celui qu'a écrit le
    modèle), sans le token d'arrêt. Rend aussi la position, dans ce texte, du premier
    caractère de la valeur de `message` (None sans `message`).

    Sur les 198 réponses bf16 du test d'équivalence, le texte reconstruit est celui des
    tokens générés dans 194 cas : les 4 autres répètent une clé de `candidates`, que le
    décodage JSON fusionne."""
    head = THINK_OPEN + thinking + THINK_CLOSE + CALL_OPEN + f"call:{name}" + "{"
    parts, start, pos = [], None, len(head)
    for k, v in arguments.items():
        key = ("," if parts else "") + f"{k}:"
        if k == "message":
            start = pos + len(key)
        value = format_value(v)
        parts.append(key + value)
        pos += len(key) + len(value)
    return head + "".join(parts) + "}" + CALL_CLOSE, start


def encode_with_slot(encode, text: str, slot: str, m: int, filler: int) -> tuple[list[int], int]:
    """Les tokens d'un prompt dont le marqueur `slot` reçoit m vecteurs : le texte d'avant
    le marqueur, m tokens de remplissage que le moteur remplace par les vecteurs, puis le
    texte d'après. Rend aussi l'indice du premier vecteur. Le marqueur doit figurer une
    fois exactement."""
    before, found, after = text.partition(slot)
    if not found or slot in after:
        raise ValueError("le prompt doit contenir le marqueur d'emplacement une fois")
    head = encode(before)
    return head + [filler] * m + encode(after), len(head)
```

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_gemma_format.py`
Expected: tous verts (16 tests de plus qu'avant).

- [ ] **Step 5: Commit**

```bash
git add chase/llm/gemma_format.py tests/test_gemma_format.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : tour reconstruit à partir de la pensée et des arguments, emplacement d'un message latent

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: Le marqueur du message latent (`prompts`)

**Files:**
- Modify: `chase/llm/prompts.py`
- Test: `tests/test_llm_prompts.py`

- [ ] **Step 1: Écrire les tests**

Ajouter à la fin de `tests/test_llm_prompts.py` :

```python
def test_the_latent_block_puts_the_slot_where_the_json_was():
    from chase.llm.prompts import LATENT_SLOT
    assert message_block(None, latent=True) == f"{MESSAGE_HEADER}\n{LATENT_SLOT}"


def test_with_message_swaps_the_message_block_and_keeps_the_perception():
    from chase.llm.prompts import LATENT_SLOT, with_message
    user = "Tu es en C2a.3.\n\nDirections :\n- NORD : mur\n\n" + message_block('{"moi":"K1"}')
    assert with_message(user, None) == user.replace('{"moi":"K1"}', NO_MESSAGE)
    assert with_message(user, None, latent=True) == user.replace('{"moi":"K1"}', LATENT_SLOT)
    assert with_message(with_message(user, None), '{"moi":"K1"}') == user


def test_with_message_refuses_a_prompt_without_message_block():
    from chase.llm.prompts import with_message
    with pytest.raises(ValueError, match="bloc de message"):
        with_message("Tu es en C2a.3.", None)
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_llm_prompts.py`
Expected: FAIL, `ImportError: cannot import name 'LATENT_SLOT'`.

- [ ] **Step 3: Implémenter**

Dans `chase/llm/prompts.py`, juste après `NO_MESSAGE = "Aucun message reçu."`, ajouter :

```python
# A4 : marqueur que le harnais remplace par les m vecteurs du message latent. Il ne passe
# jamais par le tokenizer : le prompt est coupé autour de lui (gemma_format.encode_with_slot).
LATENT_SLOT = "<<message latent>>"
```

Puis remplacer toute la fonction `message_block` par :

```python
def message_block(rendered: str | None, latent: bool = False) -> str:
    """Fin du prompt utilisateur en A2 : l'en-tête fixe, puis le message reçu tel que
    réécrit par `message.render`, ou son absence (premier pas, repli du coéquipier).
    Avec `latent` (A4), le marqueur d'emplacement des vecteurs prend la place du JSON."""
    if latent:
        return f"{MESSAGE_HEADER}\n{LATENT_SLOT}"
    return f"{MESSAGE_HEADER}\n{NO_MESSAGE if rendered is None else rendered}"


def with_message(user_prompt: str, rendered: str | None, latent: bool = False) -> str:
    """Le prompt utilisateur d'un bras à canal, dont le bloc du message est remplacé par un
    autre message, par son absence, ou par le marqueur d'A4. La perception ne change pas."""
    perception, found, _ = user_prompt.rpartition(f"\n\n{MESSAGE_HEADER}\n")
    if not found:
        raise ValueError("ce prompt n'a pas de bloc de message")
    return f"{perception}\n\n{message_block(rendered, latent)}"
```

Les empreintes des prompts d'A1 à A3 ne changent pas : `message_block(rendered)` rend le même texte qu'avant.

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_llm_prompts.py tests/test_run_llm.py`
Expected: tous verts.

- [ ] **Step 5: Commit**

```bash
git add chase/llm/prompts.py tests/test_llm_prompts.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : marqueur d'emplacement du message latent, bloc du message remplaçable

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Injecter un message latent dans une génération (`HFEngine`)

Le prompt porte `m` tokens de remplissage à la place du message (`encode_with_slot`). Le moteur remplace leurs plongements par les vecteurs, après le remplissage à gauche du lot. Le moteur garde sa coupure en deux en cas de manque de mémoire GPU : les emplacements suivent leurs requêtes.

**Files:**
- Modify: `chase/llm/hf_engine.py`
- Test: `tests/test_hf_engine.py`

- [ ] **Step 1: Écrire les tests**

Ajouter à la fin de `tests/test_hf_engine.py` :

```python
# --- message latent (sous-projet 2) --------------------------------------------

def test_injected_vectors_take_the_place_of_the_filler_tokens(engine, prompts):
    """Injecter les plongements des vrais tokens à leur place redonne la génération du
    prompt d'origine, seul et dans un lot remplissage à gauche."""
    p = prompts[0]
    start, m = 1000, 32  # hors de la fenêtre de la pénalité (64 derniers tokens du prompt)
    vectors = engine.model.get_input_embeddings()(torch.tensor(p[start:start + m])).detach()
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    alone = engine.generate_batch([p], 6)[0]
    assert engine.generate_batch([holed], 6, [(start, vectors)])[0] == alone
    outs = engine.generate_batch([prompts[2], holed], 6, [None, (start, vectors)])
    assert outs[1] == alone


def test_the_injected_vectors_change_the_generation(engine, prompts):
    p = prompts[0]
    start, m = len(p) - 40, 32
    noise = torch.randn(m, engine.model.config.hidden_size) * 50
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    assert engine.generate_batch([holed], 6, [(start, noise)])[0] != engine.generate_batch([p], 6)[0]


def test_a_slot_outside_the_prompt_is_refused(engine, prompts):
    with pytest.raises(ValueError, match="emplacement"):
        engine.generate(prompts[0][:10], 2, slot=(5, torch.zeros(8, engine.model.config.hidden_size)))


def test_slots_follow_their_requests_when_a_batch_is_split(engine, prompts, monkeypatch):
    p = prompts[0]
    start, m = 1000, 32  # hors de la fenêtre de la pénalité (64 derniers tokens du prompt)
    vectors = engine.model.get_input_embeddings()(torch.tensor(p[start:start + m])).detach()
    holed = p[:start] + [engine.pad_id] * m + p[start + m:]
    alone = [engine.generate_batch([q], 4)[0] for q in (prompts[1], p)]
    run = engine._run

    def tight(ps, n, slots=None):
        if len(ps) > 1:
            raise torch.OutOfMemoryError("plus de place")
        return run(ps, n, slots)

    monkeypatch.setattr(engine, "_run", tight)
    assert engine.generate_batch([prompts[1], holed], 4, [None, (start, vectors)]) == alone
```

Les tests existants remplacent `engine._run` ou `generate_batch` par des fonctions à deux arguments (`ps, n`). Le moteur leur passera désormais les emplacements : dans tout le fichier, remplacer
- `lambda ps, n: sizes.append(len(ps)) or run(ps, n)` par `lambda ps, n, slots=None: sizes.append(len(ps)) or run(ps, n, slots)` (2 occurrences) ;
- `def tight(ps, n):` par `def tight(ps, n, slots=None):` et, dans ces fonctions, `return run(ps, n)` par `return run(ps, n, slots)` (2 occurrences de chaque) ;
- `lambda ps, n: (_ for _ in ()).throw(` par `lambda ps, n, slots=None: (_ for _ in ()).throw(` (3 occurrences).

- [ ] **Step 2: Vérifier qu'ils échouent**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_hf_engine.py
```

Expected: les 4 nouveaux tests échouent (`TypeError: HFEngine.generate_batch() takes 3 positional arguments but 4 were given`, ou `unexpected keyword argument 'slot'`) ; les autres passent.

- [ ] **Step 3: Implémenter**

Dans `chase/llm/hf_engine.py` :

1. Remplacer la classe `_Request` par :

```python
# m vecteurs d'entrée qui remplacent, à partir de l'indice donné, les plongements des
# tokens de remplissage du prompt (gemma_format.encode_with_slot) : le message latent d'A4
Slot = tuple[int, torch.Tensor]


@dataclass
class _Request:
    prompt_ids: list[int]
    max_new_tokens: int
    future: Future
    slot: Slot | None = None
```

2. Remplacer `generate` et `generate_batch`, et la signature de `_run`, par :

```python
    def generate(self, prompt_ids: list[int], max_new_tokens: int,
                 slot: Slot | None = None) -> Generation:
        """Bloquant, sûr entre threads : la requête rejoint le prochain lot. Si le fil du
        moteur est mort (erreur CUDA persistante), lève au lieu d'attendre sans fin.
        `slot` injecte un message latent dans le prompt."""
        if slot is not None:
            start, vectors = slot
            if start < 0 or start + len(vectors) > len(prompt_ids):
                raise ValueError("l'emplacement du message sort du prompt")
        future: Future = Future()
        self._queue.put(_Request(list(prompt_ids), max_new_tokens, future, slot))
        while True:
            try:
                return future.result(timeout=self.poll_s)
            except FutureTimeout:
                if not self._worker.is_alive():
                    raise RuntimeError("le fil du moteur est mort : relancer le processus")

    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int,
                       slots: list[Slot | None] | None = None) -> list[Generation]:
        """Un lot ; en cas de manque de mémoire GPU, coupé en deux et rejoué."""
        slots = slots or [None] * len(prompts)
        try:
            return self._run(prompts, max_new_tokens, slots)
        except torch.OutOfMemoryError as exc:
            if len(prompts) == 1:
                raise
            # le traceback garde vivants le cache et les activations de la tentative
            # ratée : on les libère, et on rejoue hors du bloc except
            traceback.clear_frames(exc.__traceback__)
        torch.cuda.empty_cache()
        half = len(prompts) // 2
        return (self.generate_batch(prompts[:half], max_new_tokens, slots[:half])
                + self.generate_batch(prompts[half:], max_new_tokens, slots[half:]))

    def _run(self, prompts: list[list[int]], max_new_tokens: int,
             slots: list[Slot | None] | None = None) -> list[Generation]:
        slots = slots or [None] * len(prompts)
```

3. Dans `_run`, juste après `embeds = self.model.get_input_embeddings()(ids.to(device))`, ajouter :

```python
            for row, (p, slot) in enumerate(zip(prompts, slots)):
                if slot is not None:  # remplissage à gauche : le prompt commence à width - len(p)
                    start = width - len(p) + slot[0]
                    embeds[row, start:start + len(slot[1])] = slot[1].to(device, embeds.dtype)
```

4. Dans `_loop`, l'appel à `generate_batch` passe les emplacements :

```python
                outs = self.generate_batch([r.prompt_ids for r in batch],
                                           max(r.max_new_tokens for r in batch),
                                           [r.slot for r in batch])
```

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv-a4/Scripts/python.exe -m pytest -q tests/test_hf_engine.py`
Expected: `22 passed`.

- [ ] **Step 5: Commit**

```bash
git add chase/llm/hf_engine.py tests/test_hf_engine.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : le moteur injecte un message latent à l'emplacement prévu

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: `decide_latent`, la décision d'A4 (`TransformersClient`)

Une seule méthode sert aux trois conditions de la porte : avec un message texte (T), sans message (N), ou avec des vecteurs (L). Elle a le prompt et l'outil d'A2, et la validation d'A4.

**Files:**
- Modify: `chase/llm/hf_client.py`
- Test: `tests/test_hf_client.py`

- [ ] **Step 1: Écrire les tests**

Dans `tests/test_hf_client.py`, le faux moteur accepte un emplacement. Dans `FakeEngine.__init__`, après `self.budgets: list[int] = []`, ajouter `self.slots: list = []`. Remplacer sa méthode `generate` par :

```python
    pad_id = 0

    def generate(self, prompt_ids, max_new_tokens, slot=None):
        self.prompts.append(prompt_ids)
        self.slots.append(slot)
        self.budgets.append(max_new_tokens)
        text, finish = self.answers.pop(0)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(ids=self.encode(text), finish_reason=finish)
```

Puis ajouter à la fin du fichier :

```python
# --- A4 : decide_latent (sous-projet 2) -----------------------------------------

def test_latent_decision_injects_the_vectors_in_place_of_the_slot():
    from chase.llm.prompts import LATENT_SLOT
    engine = FakeEngine((_call(), "stop"))
    latent = [[0.5] * 4] * 3  # trois vecteurs : le faux moteur ne les lit pas
    user = f"perception\n\nMessage :\n{LATENT_SLOT}"
    result = TransformersClient(CFG, engine).decide_latent("sys", user, latent)
    text = render_prompt("sys", user, [move_tool(A2_SPEC)])
    before, _, after = text.partition(LATENT_SLOT)
    assert engine.prompts == [engine.encode(before) + [0] * 3 + engine.encode(after)]
    assert engine.slots == [(len(before), latent)]
    assert result.move == Move.NORTH and result.message is None and not result.fallback


def test_latent_decision_without_latent_is_a_plain_a2_prompt():
    engine = FakeEngine((_call(), "stop"))
    TransformersClient(CFG, engine).decide_latent("sys", "user")
    assert engine.prompts == [engine.encode(render_prompt("sys", "user", [move_tool(A2_SPEC)]))]
    assert engine.slots == [None]


def test_latent_decision_accepts_any_message_but_requires_one():
    """Validation d'A4 : un message hors schéma passe, un appel sans message est relancé."""
    engine = FakeEngine((_call(message=None), "stop"), (_call(message='<|"|>libre<|"|>'), "stop"))
    result = TransformersClient(CFG, engine).decide_latent("sys", "user")
    assert result.retries == 1 and not result.fallback
    assert result.attempt_errors == ["message invalide : pas d'argument `message`"]
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_hf_client.py`
Expected: FAIL, `AttributeError: 'TransformersClient' object has no attribute 'decide_latent'`.

- [ ] **Step 3: Implémenter**

Dans `chase/llm/hf_client.py`, remplacer les imports de `gemma_format` et de `message` par :

```python
from .gemma_format import encode_with_slot, parse_completion, render_prompt
from .message import A2_SPEC, MessageSpec
from .prompts import LATENT_SLOT
```

Remplacer le début de `decide`, jusqu'à `errors: list[str] = []` compris, par :

```python
    def decide(self, system_prompt: str, user_prompt: str,
               message_spec: MessageSpec | None = None) -> LLMCallResult:
        prompt_ids = self.engine.encode(render_prompt(system_prompt, user_prompt,
                                                      [move_tool(message_spec)]))
        return self._decide(prompt_ids, None, lambda args: accept_message(args, message_spec))

    def decide_latent(self, system_prompt: str, user_prompt: str, latent=None) -> LLMCallResult:
        """Un tour d'A4 : le prompt et l'outil d'A2, et la validation d'A4 (spec A4, § La
        validation) : l'appel doit avoir un argument `message`, sans schéma à respecter.
        Avec `latent` (m vecteurs), le prompt utilisateur porte LATENT_SLOT, que les
        vecteurs remplacent ; sans, il porte un message texte ou son absence."""
        text = render_prompt(system_prompt, user_prompt, [move_tool(A2_SPEC)])
        if latent is None:
            return self._decide(self.engine.encode(text), None, _has_message)
        prompt_ids, start = encode_with_slot(self.engine.encode, text, LATENT_SLOT, len(latent),
                                             self.engine.pad_id)
        return self._decide(prompt_ids, (start, latent), _has_message)

    def _decide(self, prompt_ids: list[int], slot, accept) -> LLMCallResult:
        """Tentatives, relances et repli communs ; `accept(arguments)` rend (message
        validé, None) ou (None, motif du rejet)."""
        errors: list[str] = []
```

Dans la boucle de `_decide` (l'ancien corps de `decide`), remplacer
- `gen = self.engine.generate(prompt_ids, self.cfg.max_tokens)` par `gen = self.engine.generate(prompt_ids, self.cfg.max_tokens, slot=slot)` ;
- `message, problem = accept_message(turn.arguments, message_spec)` par `message, problem = accept(turn.arguments)`.

Ajouter à la fin du fichier :

```python
def _has_message(arguments: dict) -> tuple[None, str | None]:
    """Validation d'A4 : le déroulé latent part de la valeur de `message`, qui doit exister.
    Le message texte n'est jamais transmis : il n'est pas rendu."""
    return (None, None) if "message" in arguments else (None, "pas d'argument `message`")
```

`decide` passe par une fonction qui lit `accept_message` à l'appel : le test qui remplace `hf.accept_message` continue de fonctionner. Le motif « message invalide : … » est rangé parmi les échecs du modèle par `scripts.equivalence.model_error` : un repli de cette sorte ne passera pas pour une panne de la pile.

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_hf_client.py`
Expected: tous verts (3 de plus).

- [ ] **Step 5: Commit**

```bash
git add chase/llm/hf_client.py tests/test_hf_client.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : decide_latent : prompt d'A2, validation d'A4, message latent injecté

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: Les liens (`chase/llm/links.py`)

**Files:**
- Create: `chase/llm/links.py`
- Test: `tests/test_links.py`

- [ ] **Step 1: Écrire les tests**

Créer `tests/test_links.py` :

```python
"""Tests des liens de RecursiveMAS (chase/llm/links.py), sur CPU, à petite largeur.

Sautés sans torch. Le test de chargement croisé avec les classes du dépôt RecursiveMAS est
sauté sans RECURSIVEMAS_REPO (un clone du dépôt, commit 38f7da4).
"""

from __future__ import annotations

import os
import sys

import pytest

torch = pytest.importorskip("torch")

from chase.llm import links  # noqa: E402

INNER_KEYS = {f"{m}.{p}" for m in ("proj1", "proj2", "pre_ln", "post_ln") for p in ("weight", "bias")}
OUTER_KEYS = {f"{m}.{p}" for m in ("proj1", "proj2", "ln_source", "ln_target", "residual_proj")
              for p in ("weight", "bias")}


def test_weight_names_are_those_of_the_recursivemas_repo():
    assert set(links.Adapter(8).state_dict()) == INNER_KEYS
    assert set(links.CrossModelAdapter(8, 8).state_dict()) == OUTER_KEYS


def test_the_outer_link_of_gemma4_has_about_74m_parameters():
    """3 840 → 7 680 → 3 840, plus le résiduel (spec A4, § Le lien externe)."""
    with torch.device("meta"):
        n = sum(p.numel() for p in links.CrossModelAdapter(3840, 3840).parameters())
    assert 73_000_000 < n < 75_000_000


def test_inner_link_is_a_residual_mlp_between_two_layer_norms():
    torch.manual_seed(0)
    a = links.Adapter(8).eval()
    x = torch.randn(3, 8)
    expected = a.post_ln(x + a.proj2(torch.nn.functional.gelu(a.proj1(a.pre_ln(x)))))
    assert torch.equal(a(x), expected)


def test_message_keeps_the_first_m_states_and_casts_to_the_embedding_type():
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    states = torch.randn(10, 8, dtype=torch.bfloat16)
    out = links.message(inner, outer, states, 4, torch.bfloat16)
    assert out.shape == (4, 8) and out.dtype == torch.bfloat16
    assert torch.equal(out, outer(inner(states.float()))[:4].to(torch.bfloat16))


def test_links_round_trip_and_fingerprint(tmp_path):
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    links.save_inner(inner, str(tmp_path))
    links.save_outer(outer, str(tmp_path))
    x = torch.randn(2, 8)
    assert torch.equal(links.load_inner(str(tmp_path), 8)(x), inner(x))
    assert torch.equal(links.load_outer(str(tmp_path), 8)(x), outer(x))
    assert not any(p.requires_grad for p in links.load_outer(str(tmp_path), 8).parameters())
    first = links.fingerprint(str(tmp_path))
    with torch.no_grad():
        outer.proj1.bias[0] += 1
    links.save_outer(outer, str(tmp_path))
    assert links.fingerprint(str(tmp_path)) != first


REPO = os.environ.get("RECURSIVEMAS_REPO")


@pytest.mark.skipif(not REPO, reason="RECURSIVEMAS_REPO (clone de RecursiveMAS) absent")
def test_the_repo_classes_load_our_weights_and_compute_the_same(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "train"))
    try:
        from model import Adapter, CrossModelAdapter
    finally:
        sys.path.pop(0)
    torch.manual_seed(0)
    inner, outer = links.Adapter(8), links.CrossModelAdapter(8, 8)
    theirs_in, theirs_out = Adapter(8, "2layer_ln_res"), CrossModelAdapter(8, 8, "2layer_ln_res")
    theirs_in.load_state_dict(inner.state_dict(), strict=True)
    theirs_out.load_state_dict(outer.state_dict(), strict=True)
    x = torch.randn(3, 8)
    assert torch.equal(theirs_in(x), inner(x)) and torch.equal(theirs_out(x), outer(x))
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv-a4/Scripts/python.exe -m pytest -q tests/test_links.py`
Expected: FAIL, `ImportError: cannot import name 'links' from 'chase.llm'`.

- [ ] **Step 3: Implémenter**

Créer `chase/llm/links.py` :

```python
"""Liens de RecursiveMAS (jalon 3, A4) : le lien interne et le lien externe.

Classes réécrites d'après `train/model.py` du dépôt RecursiveMAS (commit 38f7da4), pour
les seuls types du papier, avec les mêmes noms de poids : un fichier écrit ici se charge
dans `Adapter` et `CrossModelAdapter` du dépôt, et réciproquement. On ne dépend ni de son
`transformers` épinglé à 5.3.0, ni de ses schémas à trois agents.

- Le lien interne (« ln_res_adapter ») transforme l'état caché de dernière couche d'une
  position en plongement du token suivant : c'est lui qui fait le déroulé latent.
- Le lien externe (« outer_ln_res_adapter », 3 840 → 7 680 → 3 840 plus le résiduel,
  environ 74 M de paramètres) porte le message de l'émetteur dans l'espace d'entrée du
  récepteur.

Les liens restent en fp32 ; le message sort au type des plongements du modèle.

Un dossier de liens contient `inner/adapter.pt` et `inner/adapter_config.json` (le format
du dépôt), puis `outer.pt` une fois le lien externe entraîné, et `links.json` (réglages et
historique de l'entraînement).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

INNER_TYPE = "ln_res_adapter"
OUTER_TYPE = "outer_ln_res_adapter"


class Adapter(nn.Module):
    """Lien interne : x + MLP(LN(x)), puis LN."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.adapter_type = INNER_TYPE
        self.proj1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(hidden_size, hidden_size)
        self.pre_ln = nn.LayerNorm(hidden_size)
        self.post_ln = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post_ln(x + self.proj2(self.act(self.proj1(self.pre_ln(x)))))


class CrossModelAdapter(nn.Module):
    """Lien externe : LN(MLP(LN(x)) + Wx), la couche cachée deux fois plus large que la sortie."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.adapter_type = OUTER_TYPE
        self.in_dim, self.out_dim = in_dim, out_dim
        self.proj1 = nn.Linear(in_dim, 2 * out_dim)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(2 * out_dim, out_dim)
        self.ln_source = nn.LayerNorm(in_dim)
        self.ln_target = nn.LayerNorm(out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.proj2(self.act(self.proj1(self.ln_source(x)))) + self.residual_proj(x)
        return self.ln_target(out)


def message(inner: Adapter, outer: CrossModelAdapter, states: torch.Tensor, m: int,
            dtype: torch.dtype) -> torch.Tensor:
    """Les m premiers états de l'émetteur (comme `trim_latent` du dépôt), passés par le lien
    interne puis par le lien externe : le message, au type des plongements du récepteur.
    Couper avant les liens ou après donne le même résultat : ils agissent position par
    position."""
    return outer(inner(states[:m].float())).to(dtype)


# --- fichiers -------------------------------------------------------------------

def save_inner(adapter: Adapter, links_dir: str) -> None:
    out = Path(links_dir) / "inner"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), out / "adapter.pt")
    (out / "adapter_config.json").write_text(json.dumps({"adapter_type": INNER_TYPE}, indent=2),
                                             encoding="utf-8")


def save_outer(adapter: CrossModelAdapter, links_dir: str) -> None:
    Path(links_dir).mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), Path(links_dir) / "outer.pt")


def load_inner(links_dir: str, hidden_size: int, device="cpu") -> Adapter:
    """Le lien interne, gelé."""
    config = json.loads((Path(links_dir) / "inner" / "adapter_config.json").read_text(encoding="utf-8"))
    if config["adapter_type"] != INNER_TYPE:
        raise ValueError(f"lien interne de type {config['adapter_type']}, {INNER_TYPE} attendu")
    adapter = Adapter(hidden_size)
    adapter.load_state_dict(torch.load(Path(links_dir) / "inner" / "adapter.pt", map_location="cpu"),
                            strict=True)
    return adapter.to(device).eval().requires_grad_(False)


def load_outer(links_dir: str, hidden_size: int, device="cpu") -> CrossModelAdapter:
    """Le lien externe, gelé."""
    adapter = CrossModelAdapter(hidden_size, hidden_size)
    adapter.load_state_dict(torch.load(Path(links_dir) / "outer.pt", map_location="cpu"), strict=True)
    return adapter.to(device).eval().requires_grad_(False)


def fingerprint(links_dir: str) -> str:
    """Empreinte des poids des deux liens : la porte et la campagne la notent, et une
    reprise avec d'autres liens est refusée."""
    h = hashlib.sha256()
    for name in ("inner/adapter.pt", "outer.pt"):
        h.update((Path(links_dir) / name).read_bytes())
    return h.hexdigest()[:16]
```

- [ ] **Step 4: Vérifier qu'ils passent, avec le dépôt RecursiveMAS**

```bash
RECURSIVEMAS_REPO=D:/Projets_Info/RecurciveMas/exemple/RecursiveMAS .venv-a4/Scripts/python.exe -m pytest -q tests/test_links.py
```

Expected: `6 passed`. Sans `RECURSIVEMAS_REPO`, le test de chargement croisé est sauté. Dans `.venv`, sans torch, tout le module est sauté.

- [ ] **Step 5: Commit**

```bash
git add chase/llm/links.py tests/test_links.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : liens interne et externe de RecursiveMAS, noms de poids du dépôt

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: Les calculs du canal latent (`chase/llm/latent.py`)

**Files:**
- Create: `chase/llm/latent.py`
- Test: `tests/test_latent.py`

- [ ] **Step 1: Écrire les tests**

Créer `tests/test_latent.py` :

```python
"""Tests des calculs du canal latent (chase/llm/latent.py) sur le gemma-4 miniature, en fp32
sur CPU. Sautés sans torch, transformers ou GEMMA4_HF_DIR (fixture tiny_gemma_dir)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from chase.llm import latent  # noqa: E402
from chase.llm.links import Adapter  # noqa: E402

IDS = list(range(100, 160))  # 60 tokens quelconques


@pytest.fixture(scope="module")
def model(tiny_gemma_dir):
    return latent.load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)


def _reference_logits(model, embeds):
    return model(inputs_embeds=embeds).logits  # plafonnement compris


def test_last_hidden_is_the_last_layer_after_the_final_norm(model):
    e = latent.embed(model, IDS)
    with torch.no_grad():
        ref = model(inputs_embeds=e, output_hidden_states=True).hidden_states[-1]
        assert torch.equal(latent.last_hidden(model, e), ref)


def test_head_logits_apply_the_final_softcapping(model):
    assert model.config.final_logit_softcapping == 30.0
    e = latent.embed(model, IDS)
    with torch.no_grad():
        ours = latent.head_logits(model, latent.last_hidden(model, e))
        assert torch.allclose(ours, _reference_logits(model, e), atol=1e-5)


def test_sender_states_start_at_the_last_position_before_the_cut(model):
    e = latent.embed(model, IDS)
    with torch.no_grad():
        full = latent.last_hidden(model, e)[0]
    states = latent.sender_states(model, IDS, cut=40, n=8)
    assert states.shape == (8, model.config.hidden_size)
    assert torch.allclose(states, full[39:47], atol=1e-5)
    assert latent.sender_states(model, IDS, cut=40, n=128).shape[0] == 21  # tout ce qui reste


def test_prompt_embeds_put_the_vectors_in_place_and_carry_their_gradient(model):
    true = latent.embed(model, IDS[10:14])[0].detach().clone().requires_grad_(True)
    holed = IDS[:10] + [0] * 4 + IDS[14:]
    e = latent.prompt_embeds(model, holed, (10, true))
    assert torch.equal(e, latent.embed(model, IDS))
    e.sum().backward()
    assert true.grad is not None and torch.equal(true.grad, torch.ones_like(true))


def test_completion_loss_is_the_mean_cross_entropy_of_the_target_tokens(model):
    prompt, target = IDS[:40], IDS[40:]
    full = latent.embed(model, IDS)
    with torch.no_grad():
        logits = _reference_logits(model, full)[0, 39:-1]
        ref = F.cross_entropy(logits, torch.tensor(target))
        for chunk in (3, 512):
            ours = latent.completion_loss(model, latent.embed(model, prompt), target, chunk=chunk)
            assert torch.allclose(ours, ref, atol=1e-5)


def test_the_receiver_loss_reaches_the_injected_vectors_not_the_model(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    try:
        v = torch.randn(4, model.config.hidden_size, requires_grad=True)
        prompt = latent.prompt_embeds(model, IDS[:10] + [0] * 4 + IDS[14:40], (10, v))
        latent.completion_loss(model, prompt, IDS[40:], chunk=7).backward()
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
    assert v.grad is not None and v.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_inner_loss_pairs_each_state_with_the_next_embedding(model):
    torch.manual_seed(0)
    adapter = Adapter(model.config.hidden_size)
    loss, cos, mse = latent.inner_loss(model, adapter, IDS, start=40)
    e = latent.embed(model, IDS)
    with torch.no_grad():
        h = latent.last_hidden(model, e)[0]
        pred, tgt = adapter(h[39:-1]), e[0, 40:]
    ref_cos = (1 - F.cosine_similarity(pred, tgt, dim=-1)).mean().item()
    ref_mse = (pred - tgt).pow(2).mean(dim=-1).mean().item()
    assert cos == pytest.approx(ref_cos, rel=1e-5) and mse == pytest.approx(ref_mse, rel=1e-5)
    assert loss.item() == pytest.approx(ref_cos + 0.1 * ref_mse, rel=1e-5)
    loss.backward()
    assert all(p.grad is not None for p in adapter.parameters())
    assert all(p.grad is None for p in model.parameters())
```

- [ ] **Step 2: Vérifier qu'ils échouent**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_latent.py
```

Expected: FAIL, `ImportError: cannot import name 'latent' from 'chase.llm'`.

- [ ] **Step 3: Implémenter**

Créer `chase/llm/latent.py` :

```python
"""Calculs du canal latent d'A4 sur le modèle gelé (jalon 3, sous-projet 2) : états de
l'émetteur, vecteurs d'entrée du récepteur, perte du récepteur, perte du lien interne.
Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § Sous-projet 2.

`model` est la partie texte de gemma-4-12B-it (`hf_engine.load_text_model`). Les états
sont ceux de dernière couche, après la normalisation finale : `model.model(...)
.last_hidden_state`, égal à `hidden_states[-1]`, sans calculer les logits.

**Les positions des états de l'émetteur.** Le tour de l'émetteur est coupé juste avant le
premier token de la valeur de `message` (indice `cut`). Ce token est `:{` : le tokenizer de
gemma-4 réunit les deux-points de la clé et l'accolade de la valeur, et le préfixe finit sur
`message`. Quand le modèle écrit le message comme une chaîne JSON (106 tours sur 2 536 dans
A2), la valeur commence par le guillemet natif `<|"|>`, et le préfixe finit sur `:`. Au
déroulé (plan 3), le premier état est celui de la dernière position du préfixe (`cut - 1`),
et chaque état suivant vient d'une entrée que le lien interne a faite à partir
du précédent. En teacher forcing, on prend donc les états des positions `cut - 1` à
`cut + n - 2` : le premier est exactement celui du déroulé, et le k-ième est celui que le
déroulé approche. Le dépôt RecursiveMAS prend, lui, les états des tokens de la réponse,
décalés d'une position par rapport à son propre déroulé.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

INNER_MSE_WEIGHT = 0.1  # perte du lien interne : cosinus, plus 0,1 de MSE (spec A4)


def load_frozen(model_dir: str, device: str = "cuda", dtype=torch.bfloat16):
    """La partie texte du modèle, gelée : aucun gradient ne s'accumule dans ses poids."""
    from .hf_engine import load_text_model
    return load_text_model(model_dir, device, dtype).requires_grad_(False)


def last_hidden(model, embeds: torch.Tensor) -> torch.Tensor:
    """États de dernière couche (1, L, H), sans les logits."""
    return model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state


def head_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    """La tête du modèle, plafonnement final des logits compris (30 pour gemma-4)."""
    logits = model.lm_head(hidden)
    cap = model.config.final_logit_softcapping
    return logits if cap is None else torch.tanh(logits / cap) * cap


def embed(model, ids: list[int]) -> torch.Tensor:
    """Plongements (1, L, H) : ceux de la couche d'entrée, facteur d'échelle compris."""
    return model.get_input_embeddings()(torch.tensor([ids], device=model.device))


def sender_states(model, ids: list[int], cut: int, n: int) -> torch.Tensor:
    """Les n états de l'émetteur, des positions cut - 1 à cut + n - 2 (moins s'il n'y a pas
    assez de tokens), en (k, H). Le calcul s'arrête à la dernière position gardée : par
    l'attention causale, la suite du tour n'y change rien."""
    if not 0 < cut < len(ids):
        raise ValueError("la coupure doit tomber dans le tour")
    with torch.no_grad():
        return last_hidden(model, embed(model, ids[:cut - 1 + n]))[0, cut - 1:]


def prompt_embeds(model, ids: list[int], slot: tuple[int, torch.Tensor] | None = None) -> torch.Tensor:
    """Plongements (1, L, H) d'un prompt ; avec `slot` (indice, m vecteurs), les vecteurs
    remplacent ceux des tokens de remplissage. Le résultat reste dérivable par rapport aux
    vecteurs : c'est par là que le gradient atteint le lien externe."""
    with torch.no_grad():
        e = embed(model, ids)
    if slot is None:
        return e
    start, vectors = slot
    vectors = vectors.to(e.device, e.dtype)[None]
    return torch.cat([e[:, :start], vectors, e[:, start + vectors.shape[1]:]], dim=1)


def completion_loss(model, prompt: torch.Tensor, target_ids: list[int], chunk: int = 512) -> torch.Tensor:
    """Entropie croisée moyenne, par token, de la complétion `target_ids` après le prompt
    (1, P, H), en teacher forcing. Les logits sont calculés par morceaux de `chunk`
    positions et recalculés à la rétropropagation : ceux de 2 500 tokens sur 262 144 entrées
    de vocabulaire ne tiendraient pas tous en mémoire."""
    with torch.no_grad():
        rest = embed(model, target_ids[:-1])  # le dernier token n'est l'entrée de personne
    h = last_hidden(model, torch.cat([prompt, rest], dim=1))[0, prompt.shape[1] - 1:]
    target = torch.tensor(target_ids, device=h.device)

    def ce_sum(hidden, labels):
        return F.cross_entropy(head_logits(model, hidden).float(), labels, reduction="sum")

    total = sum(checkpoint(ce_sum, h[i:i + chunk], target[i:i + chunk], use_reentrant=False)
                for i in range(0, len(target_ids), chunk))
    return total / len(target_ids)


def inner_loss(model, adapter, ids: list[int], start: int) -> tuple[torch.Tensor, float, float]:
    """Perte du lien interne sur un tour : pour chaque token de la complétion (à partir de
    l'indice `start`), entre le lien appliqué à l'état de la position qui le précède et son
    plongement. Rend (perte, cosinus, MSE)."""
    with torch.no_grad():
        e = embed(model, ids)
        h = last_hidden(model, e)[0, start - 1:-1]
    pred, target = adapter(h.float()), e[0, start:].float()
    cos = (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    mse = (pred - target).pow(2).mean(dim=-1).mean()
    return cos + INNER_MSE_WEIGHT * mse, cos.item(), mse.item()
```

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv-a4/Scripts/python.exe -m pytest -q tests/test_latent.py`
Expected: `7 passed`.

- [ ] **Step 5: Commit**

```bash
git add chase/llm/latent.py tests/test_latent.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : états de l'émetteur, vecteurs du récepteur, pertes du canal latent

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 8: Les données maîtres (`scripts/a4_data.py`)

**Files:**
- Create: `scripts/a4_data.py`
- Test: `tests/test_a4_data.py`

- [ ] **Step 1: Écrire les tests**

Créer `tests/test_a4_data.py` :

```python
"""Tests des données maîtres d'A4 (scripts/a4_data.py) sur la trace d'A2 versionnée.

Les tests de tokens utilisent le vrai tokenizer de gemma-4 (GEMMA4_HF_DIR), et ceux du
cache le gemma-4 miniature : sautés sans eux."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from chase.llm.prompts import LATENT_SLOT, NO_MESSAGE, with_message
from scripts import a4_data
from scripts.equivalence import read_trace

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"
EQUIVALENCE = ROOT / "results" / "jalon3_a4_equivalence"
HF_DIR = os.environ.get("GEMMA4_HF_DIR")
needs_tokenizer = pytest.mark.skipif(not HF_DIR or not (Path(HF_DIR) / "tokenizer.json").exists(),
                                     reason="GEMMA4_HF_DIR (tokenizer.json de gemma-4-12B-it) absent")


@pytest.fixture(scope="module")
def a2():
    return read_trace(str(A2_TRACE))


@pytest.fixture(scope="module")
def examples(a2):
    return a4_data.pairs(a2[2])


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(HF_DIR) / "tokenizer.json"))


def test_a2_gives_2536_pairs_split_by_seed(examples):
    assert len(examples) == 2536
    val = {e["seed"] for e in examples if e["split"] == "val"}
    assert val == set(range(24, 30))
    assert sum(e["split"] == "train" for e in examples) == 2104
    assert len({e["id"] for e in examples}) == len(examples)


def test_a_pair_is_the_sender_turn_and_the_receiver_answer_one_step_later(a2, examples):
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in a2[2]}
    e = examples[100]
    sender = by[(e["seed"], e["step"] - 1, 1 - e["receiver"])]
    receiver = by[(e["seed"], e["step"], e["receiver"])]
    assert e["sender"]["thinking"] == sender["thinking"]
    assert e["receiver_turn"]["raw_arguments"] == receiver["raw_arguments"]
    assert e["message"] == sender["message_out"] == receiver["message_in"]
    assert e["receiver_turn"]["user_prompt"].endswith(e["message"])


def test_pairs_skip_fallbacks_and_missing_messages():
    def rec(step, pursuer, fallback=False, out='{"moi":"K1"}', inbox=None):
        return {"seed": 0, "step": step, "pursuer": pursuer, "fallback": fallback,
                "message_out": out, "message_in": inbox, "user_prompt": "", "thinking": "",
                "raw_arguments": "{}", "move": "STAY"}
    records = [rec(0, 0), rec(0, 1, fallback=True, out=None),
               rec(1, 0, inbox=None), rec(1, 1, inbox='{"moi":"K1"}'),
               rec(2, 0, fallback=True, inbox='{"moi":"K1"}'), rec(2, 1, inbox='{"moi":"K1"}')]
    assert [e["id"] for e in a4_data.pairs(records, val_seeds=0)] == ["0-1-1", "0-2-1"]


def test_a_message_that_does_not_match_the_sender_is_refused():
    base = {"seed": 0, "pursuer": 0, "fallback": False, "user_prompt": "", "thinking": "",
            "raw_arguments": "{}", "move": "STAY", "message_in": None}
    records = [{**base, "step": 0, "message_out": '{"moi":"K1"}'},
               {**base, "step": 1, "pursuer": 1, "message_out": None, "message_in": '{"moi":"K2"}'}]
    with pytest.raises(ValueError, match="message reçu"):
        a4_data.pairs(records)


def test_receiver_prompt_with_the_latent_slot_keeps_fillers_in_place(a2, examples):
    system, tools, _ = a2
    e = examples[0]
    encode = lambda t: [ord(c) for c in t]  # noqa: E731
    user = with_message(e["receiver_turn"]["user_prompt"], None, latent=True)
    ids, start, target = a4_data.receiver_tokens(encode, system, tools, user, e["receiver_turn"], 32, 0)
    assert ids[start:start + 32] == [0] * 32 and 0 not in ids[:start]
    assert "".join(map(chr, target)) == a4_data.turn(e["receiver_turn"])[0]
    none = with_message(e["receiver_turn"]["user_prompt"], None)
    ids_n, start_n, _ = a4_data.receiver_tokens(encode, system, tools, none, e["receiver_turn"])
    assert start_n is None and NO_MESSAGE in "".join(map(chr, ids_n)) and LATENT_SLOT not in none


def test_turns_are_the_played_decisions_of_the_given_seeds(a2):
    got = a4_data.turns(a2[2], {0, 1})
    assert {r["seed"] for r in got} == {0, 1}
    assert not any(r["fallback"] for r in got)


def test_the_summary_of_a2_is_the_one_of_its_report():
    s = a4_data.arm_summary(str(ROOT / "results" / "jalon2_a2"))
    assert (s["captures"], s["episodes"], round(s["thinking"]), round(s["message_tokens"])) == (18, 30, 2455, 138)


@needs_tokenizer
def test_the_cut_falls_right_after_the_message_key(a2, examples, tokenizer):
    """Le tokenizer réunit les deux-points et l'accolade : une valeur objet commence par
    « :{ », et le préfixe finit sur « message ». Quand le modèle a écrit le message comme une
    chaîne JSON (106 exemples sur 2 536 dans A2), la valeur commence par le guillemet natif,
    et le préfixe finit sur les deux-points."""
    system, tools, _ = a2
    seen = set()
    for e in examples[:300]:
        ids, cut = a4_data.sender_tokens(tokenizer, system, tools, e["sender"])
        pair = tuple(tokenizer.decode([i], skip_special_tokens=False) for i in ids[cut - 1:cut + 1])
        is_text = isinstance(json.loads(e["sender"]["raw_arguments"])["message"], str)
        assert pair == ((":", '<|"|>') if is_text else ("message", ":{"))
        seen.add(is_text)
    assert seen == {True, False}


@needs_tokenizer
def test_rebuilt_turns_are_the_tokens_the_bf16_stack_generated(tokenizer):
    """Sur les 198 réponses bf16 du test d'équivalence : 194 textes identiques (les 4
    autres répètent une clé de `candidates`), 190 suites de tokens identiques."""
    rows = [json.loads(l) for l in (EQUIVALENCE / "bf16.jsonl").read_text(encoding="utf-8").splitlines()]
    played = [r for r in rows if not r["fallback"]]
    same_text = sum(a4_data.turn(r)[0] == tokenizer.decode(r["completion_ids"], skip_special_tokens=False)
                    for r in played)
    same_ids = sum(tokenizer.encode(a4_data.turn(r)[0], add_special_tokens=False).ids == r["completion_ids"]
                   for r in played)
    assert (len(played), same_text, same_ids) == (198, 194, 190)


def test_cache_round_trip_and_resume(a2, examples, tiny_gemma_dir, tmp_path):
    import torch
    from tokenizers import Tokenizer

    from chase.llm.latent import load_frozen, sender_states
    system, tools, _ = a2
    tok = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    few = [e for e in examples if e["seed"] == 0][:2] + [e for e in examples if e["seed"] == 1][:1]
    assert a4_data.cache(few, system, tools, tok, model, str(tmp_path)) == 2
    assert a4_data.cache(few, system, tools, tok, model, str(tmp_path)) == 0  # reprise : rien à refaire
    loaded = a4_data.load_cache(str(tmp_path))
    assert set(loaded) == {e["id"] for e in few}
    ids, cut = a4_data.sender_tokens(tok, system, tools, few[2]["sender"])
    ref = sender_states(model, ids, cut, a4_data.STATES).to(torch.bfloat16)
    assert torch.equal(loaded[few[2]["id"]], ref)
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_a4_data.py`
Expected: FAIL, `ImportError: cannot import name 'a4_data' from 'scripts'`.

- [ ] **Step 3: Implémenter**

Créer `scripts/a4_data.py` :

```python
"""Données maîtres d'A4 (jalon 3, sous-projet 2) : les paires émetteur et récepteur tirées
des traces d'A2, et le cache des états de l'émetteur. Spec :
docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § Les données maîtres, § Le lien externe.

    python -m scripts.a4_data check-reconstruction [--trace results/jalon2_a2/trace]
    python -m scripts.a4_data examples --trace T --out E
    python -m scripts.a4_data cache --examples E --trace T --out DIR [--hf-model M]
    python -m scripts.a4_data compare --a2 results/jalon2_a2 --master results/jalon3_a4_maitre

Les données maîtres ont été générées sur LM Studio (débit de la pile bf16 sous le seuil,
results/jalon3_a4_equivalence.md) : les tours sont reconstruits à partir de la pensée et des
arguments décodés de la trace (`gemma_format.completion_text`). `check-reconstruction`
mesure, avec le vrai tokenizer, la part des tours reconstruits qui font exactement le nombre
de tokens que LM Studio a compté.

Un exemple est une paire : le tour de l'émetteur au pas t, et la réponse complète du
récepteur au pas t + 1, qui avait reçu le message texte de ce tour. Le découpage se fait par
seed : les 6 dernières seeds servent à la validation.

`cache` calcule, sur la pile bf16, les 128 états de l'émetteur de chaque exemple
(`latent.sender_states`) : un fichier safetensors par seed, écrit d'un coup ; une reprise
saute les seeds déjà écrites.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from chase.llm.gemma_format import completion_text, encode_with_slot, render_prompt
from chase.llm.prompts import LATENT_SLOT
from scripts.equivalence import read_trace

VAL_SEEDS = 6
STATES = 128     # états de l'émetteur gardés par exemple : la plus grande longueur du balayage
HF_MODEL_DIR = "/workspace/models/gemma-4-12B-it"


# --- tours ----------------------------------------------------------------------

def turn(record: dict) -> tuple[str, int | None]:
    """Le tour reconstruit d'une décision de la trace, et la position de la valeur de
    `message` dans ce texte."""
    return completion_text(record["thinking"], json.loads(record["raw_arguments"]))


def check_reconstruction(records: list[dict], tokenizer) -> tuple[int, Counter]:
    """(décisions comparées, écarts) : écart = tokens du tour reconstruit, token d'arrêt
    compris, moins les tokens comptés par LM Studio."""
    gaps: Counter = Counter()
    for r in records:
        if r["fallback"] or not r["completion_tokens"]:
            continue
        n = len(tokenizer.encode(turn(r)[0], add_special_tokens=False).ids) + 1
        gaps[n - r["completion_tokens"]] += 1
    return sum(gaps.values()), gaps


# --- paires ---------------------------------------------------------------------

def split_seeds(records: list[dict], val_seeds: int = VAL_SEEDS) -> tuple[set[int], set[int]]:
    """(seeds d'entraînement, seeds de validation) : les `val_seeds` dernières valident."""
    seeds = sorted({r["seed"] for r in records})
    cut = len(seeds) - val_seeds
    return set(seeds[:cut]), set(seeds[cut:])


def pairs(records: list[dict], val_seeds: int = VAL_SEEDS) -> list[dict]:
    """Les paires (émetteur au pas t, récepteur au pas t + 1) d'une trace d'A2, dans l'ordre
    des seeds. On écarte un récepteur en repli (pas de réponse à imiter) et un émetteur en
    repli ou sans message (rien à transmettre)."""
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in records}
    _, val = split_seeds(records, val_seeds)
    out = []
    for r in sorted(records, key=lambda r: (r["seed"], r["step"], r["pursuer"])):
        if r["step"] == 0 or r["fallback"]:
            continue
        s = by.get((r["seed"], r["step"] - 1, 1 - r["pursuer"]))
        if s is None or s["fallback"] or s["message_out"] is None:
            continue
        if r["message_in"] != s["message_out"]:
            raise ValueError(f"seed {r['seed']}, pas {r['step']} : le message reçu n'est pas celui émis")
        out.append({
            "id": f"{r['seed']}-{r['step']}-{r['pursuer']}", "seed": r["seed"], "step": r["step"],
            "receiver": r["pursuer"], "split": "val" if r["seed"] in val else "train",
            "message": r["message_in"],
            "sender": {k: s[k] for k in ("user_prompt", "thinking", "raw_arguments")},
            "receiver_turn": {k: r[k] for k in ("user_prompt", "thinking", "raw_arguments", "move")},
        })
    return out


def turns(records: list[dict], seeds: set[int]) -> list[dict]:
    """Les décisions sans repli des seeds données : les données du lien interne."""
    return [r for r in records if r["seed"] in seeds and not r["fallback"] and r["raw_arguments"]]


# --- tokens ---------------------------------------------------------------------

def sender_tokens(tokenizer, system: str, tools: list[dict], sender: dict) -> tuple[list[int], int]:
    """Les tokens du tour complet de l'émetteur (prompt et réponse reconstruite), et
    l'indice du premier token de la valeur de `message` : la coupure."""
    prompt = render_prompt(system, sender["user_prompt"], tools)
    completion, start = turn(sender)
    if start is None:
        raise ValueError("ce tour n'a pas d'argument `message`")
    encoding = tokenizer.encode(prompt + completion, add_special_tokens=False)
    return encoding.ids, encoding.char_to_token(len(prompt) + start)


def receiver_tokens(encode, system: str, tools: list[dict], user: str, receiver: dict,
                    m: int = 0, filler: int = 0) -> tuple[list[int], int | None, list[int]]:
    """(prompt, indice du premier vecteur ou None, réponse du maître) du récepteur.
    `user` porte le message texte, son absence, ou LATENT_SLOT ; dans ce dernier cas, le
    prompt garde m tokens de remplissage à la place des vecteurs."""
    text = render_prompt(system, user, tools)
    target = encode(turn(receiver)[0])
    if LATENT_SLOT not in user:
        return encode(text), None, target
    ids, start = encode_with_slot(encode, text, LATENT_SLOT, m, filler)
    return ids, start, target


# --- cache des états de l'émetteur ----------------------------------------------

def cache(examples: list[dict], system: str, tools: list[dict], tokenizer, model, out_dir: str) -> int:
    """Écrit `states_<seed>.safetensors` pour chaque seed absente de `out_dir` : les états
    (k, 128, H) en bf16, complétés de zéros, et la longueur utile de chacun. Rend le nombre
    de seeds écrites."""
    import torch
    from safetensors.torch import save_file

    from chase.llm.latent import sender_states

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for seed in sorted({e["seed"] for e in examples}):
        path = out / f"states_{seed}.safetensors"
        if path.exists():
            continue
        group = [e for e in examples if e["seed"] == seed]
        states = torch.zeros(len(group), STATES, model.config.hidden_size, dtype=torch.bfloat16)
        lengths = torch.zeros(len(group), dtype=torch.int64)
        for k, e in enumerate(group):
            ids, cut = sender_tokens(tokenizer, system, tools, e["sender"])
            h = sender_states(model, ids, cut, STATES)
            states[k, :len(h)] = h.to("cpu", torch.bfloat16)
            lengths[k] = len(h)
        tmp = path.with_suffix(".tmp")
        save_file({"states": states, "lengths": lengths}, str(tmp),
                  metadata={"ids": json.dumps([e["id"] for e in group])})
        os.replace(tmp, path)  # un fichier présent est complet
        written += 1
        print(f"seed {seed} : {len(group)} exemples", flush=True)
    return written


def load_cache(cache_dir: str) -> dict:
    """id d'exemple -> états utiles (longueur, H), en bf16 sur CPU."""
    from safetensors import safe_open

    out = {}
    for path in sorted(Path(cache_dir).glob("states_*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            ids = json.loads(f.metadata()["ids"])
            states, lengths = f.get_tensor("states"), f.get_tensor("lengths")
        for k, i in enumerate(ids):
            out[i] = states[k, :int(lengths[k])]
    return out


# --- comparaison non appariée avec A2 (le bonus de la spec) ----------------------

def arm_summary(run_dir: str) -> dict:
    """Agrégats d'un run d'A2 : journal (captures) et trace (pensée, replis, relances)."""
    d = Path(run_dir)
    journal = [json.loads(l) for l in (d / "journal.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    _, _, records = read_trace(str(d / "trace"))
    played = [r for r in records if not r["fallback"]]
    return {
        "episodes": len(journal), "captures": sum(r["captured"] for r in journal),
        "decisions": len(records), "fallbacks": len(records) - len(played),
        "retried": sum(r["retries"] > 0 for r in records),
        "thinking": sum(r["thinking_tokens"] for r in played) / len(played),
        "message_tokens": (sum(r["message_tokens"] for r in played if r["message_out"])
                           / max(1, sum(1 for r in played if r["message_out"]))),
    }


def compare_table(a2: dict, master: dict) -> str:
    rows = [("Captures", lambda s: f"{s['captures']} / {s['episodes']}"),
            ("Décisions", lambda s: str(s["decisions"])),
            ("Replis", lambda s: f"{s['fallbacks']} ({100 * s['fallbacks'] / s['decisions']:.1f} %)"),
            ("Décisions relancées", lambda s: f"{s['retried']} ({100 * s['retried'] / s['decisions']:.1f} %)"),
            ("Pensée moyenne (tokens)", lambda s: f"{s['thinking']:.0f}"),
            ("Positions par message", lambda s: f"{s['message_tokens']:.0f}")]
    lines = ["| | A2, seeds 0 à 29 | Données maîtres, seeds 200 à 229 |", "|---|---|---|"]
    lines += [f"| {name} | {f(a2)} | {f(master)} |".replace(".", ",") for name, f in rows]
    return "\n".join(lines)


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-reconstruction")
    p.add_argument("--trace", default="results/jalon2_a2/trace")
    p = sub.add_parser("examples")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--examples", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p = sub.add_parser("compare")
    p.add_argument("--a2", default="results/jalon2_a2")
    p.add_argument("--master", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "check-reconstruction":
        from chase.llm.message import load_tokenizer
        _, _, records = read_trace(args.trace)
        compared, gaps = check_reconstruction(records, load_tokenizer())
        print(f"{compared} tours, {gaps[0]} au compte exact de LM Studio "
              f"({100 * gaps[0] / compared:.1f} %) ; écarts les plus fréquents : {gaps.most_common(6)}")
        return 0
    if args.cmd == "examples":
        _, _, records = read_trace(args.trace)
        examples = pairs(records)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                                  encoding="utf-8")
        n_val = sum(e["split"] == "val" for e in examples)
        print(f"{len(examples)} exemples : {len(examples) - n_val} d'entraînement, {n_val} de validation")
        return 0
    if args.cmd == "cache":
        from tokenizers import Tokenizer

        from chase.llm.latent import load_frozen
        system, tools, _ = read_trace(args.trace)
        tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
        written = cache(_jsonl(args.examples), system, tools, tokenizer, load_frozen(args.hf_model),
                        args.out)
        print(f"{written} seeds écrites dans {args.out}")
        return 0
    print(compare_table(arm_summary(args.a2), arm_summary(args.master)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Vérifier qu'ils passent, dans les deux venvs**

```bash
.venv/Scripts/python.exe -m pytest -q tests/test_a4_data.py
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_a4_data.py
```

Expected: `.venv` : 7 passés, 3 sautés (le vrai tokenizer et le modèle miniature demandent `GEMMA4_HF_DIR` ou torch). `.venv-a4` : `10 passed`.

- [ ] **Step 5: Mesurer la reconstruction sur toute la trace d'A2**

```bash
.venv/Scripts/python.exe -m scripts.a4_data check-reconstruction
.venv/Scripts/python.exe -m scripts.a4_data examples --trace results/jalon2_a2/trace --out /tmp/a2_examples.jsonl
.venv/Scripts/python.exe -m scripts.a4_data compare --master results/jalon2_a2
```

Expected :
- `2664 tours, 2596 au compte exact de LM Studio (97.4 %)` ;
- `2536 exemples : 2104 d'entraînement, 432 de validation` ;
- un tableau dont les deux colonnes donnent 18 / 30 captures, 2 455 tokens de pensée et 138 positions par message. Ce sont les chiffres du rapport d'A2.

Le premier appel télécharge le tokenizer (32 Mo) s'il n'est pas en cache.

- [ ] **Step 6: Commit**

```bash
git add scripts/a4_data.py tests/test_a4_data.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : paires émetteur et récepteur, tours reconstruits, cache des états de l'émetteur

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: L'entraînement des liens (`scripts/train_links.py`)

**Files:**
- Create: `scripts/train_links.py`
- Test: `tests/test_train_links.py`

- [ ] **Step 1: Écrire les tests**

Créer `tests/test_train_links.py` :

```python
"""Tests de l'entraînement des liens (scripts/train_links.py) sur le gemma-4 miniature, en
fp32 sur CPU, avec de vraies décisions d'A2. Le test ne dit rien de la qualité : il vérifie
que les pertes baissent sur ce qu'on apprend par cœur, et les fichiers, le choix du
meilleur lien et la reprise. Sautés sans torch, transformers ou GEMMA4_HF_DIR."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from chase.llm import links as lk  # noqa: E402
from chase.llm.gemma_format import render_prompt  # noqa: E402
from chase.llm.latent import inner_loss  # noqa: E402
from scripts import a4_data, train_links  # noqa: E402
from scripts.equivalence import read_trace  # noqa: E402

A2_TRACE = Path(__file__).resolve().parents[1] / "results" / "jalon2_a2" / "trace"


@pytest.fixture(scope="module")
def setup(tiny_gemma_dir):
    from tokenizers import Tokenizer

    from chase.llm.latent import load_frozen
    system, tools, records = read_trace(str(A2_TRACE))
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    tokenizer = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    # les deux exemples aux réponses les plus courtes de la seed 0 : des tests rapides
    examples = sorted((e for e in a4_data.pairs(records) if e["seed"] == 0),
                      key=lambda e: len(e["receiver_turn"]["thinking"]))[:2]
    return model, tokenizer, system, tools, records, examples


def test_the_plan_is_fixed_by_the_seed_and_draws_every_length():
    train = [{"id": str(k)} for k in range(400)]
    a, b = train_links.plan(train, 2, seed=0), train_links.plan(train, 2, seed=0)
    assert [(e["id"], m) for e, m in a] == [(e["id"], m) for e, m in b]
    assert len(a) == 800 and Counter(e["id"] for e, _ in a) == Counter({str(k): 2 for k in range(400)})
    assert set(Counter(m for _, m in a)) == set(train_links.LENGTHS)


def test_inner_link_learns_and_is_saved(setup, tmp_path):
    model, tokenizer, system, tools, records, _ = setup
    one = [r for r in records if not r["fallback"]][:1]
    encode = train_links._encoder(tokenizer)
    prompt = encode(render_prompt(system, one[0]["user_prompt"], tools))
    ids = prompt + encode(a4_data.turn(one[0])[0])
    torch.manual_seed(0)
    before = inner_loss(model, lk.Adapter(model.config.hidden_size), ids, len(prompt))[1]
    meta = train_links.train_inner(model, tokenizer, system, tools, one * 30, one, str(tmp_path))
    assert meta["val_cosine"] < before
    assert (tmp_path / "inner" / "adapter.pt").exists()
    assert json.loads((tmp_path / "links.json").read_text(encoding="utf-8"))["inner"]["steps"] == 30


def test_outer_link_learns_keeps_the_best_and_resumes(setup, tmp_path, capsys):
    model, tokenizer, system, tools, _, examples = setup
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(model.config.hidden_size), str(tmp_path))
    with torch.no_grad():
        cache = {e["id"]: torch.randn(a4_data.STATES, model.config.hidden_size).to(torch.bfloat16)
                 for e in examples}
    encode = train_links._encoder(tokenizer)
    inner = lk.load_inner(str(tmp_path), model.config.hidden_size)
    fresh = lk.CrossModelAdapter(model.config.hidden_size, model.config.hidden_size)
    filler = tokenizer.token_to_id("<pad>")
    before = train_links.evaluate(model, encode, system, tools, examples, cache, inner, fresh, 32, filler)
    meta = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                   str(tmp_path), epochs=6, eval_every=4, lengths=(32,))
    assert meta["best"]["val_ce"] < before
    assert meta["best"]["val_ce"] == min(h["val_ce"] for h in meta["history"])
    assert meta["fingerprint"] == lk.fingerprint(str(tmp_path))
    best = lk.load_outer(str(tmp_path), model.config.hidden_size)
    got = train_links.evaluate(model, encode, system, tools, examples, cache, inner, best, 32, filler)
    assert got == pytest.approx(meta["best"]["val_ce"], rel=1e-5)
    capsys.readouterr()
    again = train_links.train_outer(model, tokenizer, system, tools, examples, examples, cache,
                                    str(tmp_path), epochs=6, eval_every=4, lengths=(32,))
    assert "reprise après" in capsys.readouterr().out
    assert again["history"] == meta["history"]
```

- [ ] **Step 2: Vérifier qu'ils échouent**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_train_links.py
```

Expected: FAIL, `ImportError: cannot import name 'train_links' from 'scripts'`.

- [ ] **Step 3: Implémenter**

Créer `scripts/train_links.py` :

```python
"""Entraînement des liens d'A4 (jalon 3, sous-projet 2) sur la pile bf16 : le lien interne,
puis le lien externe. Spec : docs/superpowers/specs/2026-10-15-jalon3-a4-design.md,
§ Le lien interne, § Le lien externe.

    python -m scripts.train_links inner --trace T --out LINKS [--limit N]
    python -m scripts.train_links outer --examples E --trace T --cache C --links LINKS [--limit N]

**Le lien interne.** Sur les tours complets (pensée et appel d'outil) des décisions sans
repli des seeds d'entraînement : cosinus, plus 0,1 de MSE, entre le lien appliqué à l'état
de chaque position et le plongement du token suivant. Une passe, une décision par pas.

**Le lien externe.** Le lien interne est gelé. Pour chaque exemple, `m` est tiré parmi 8,
16, 32, 64 et 128 ; les m premiers états de l'émetteur (cache de `a4_data cache`) passent
par les deux liens, et les vecteurs prennent la place du JSON dans le prompt du récepteur.
La perte est l'entropie croisée de la réponse du maître, pensée et appel d'outil compris,
en teacher forcing ; le gradient traverse le modèle gelé (checkpointing) jusqu'au lien.
Deux passes, deux exemples par pas d'optimisation.

**Le choix du lien.** L'entropie croisée de validation (6 seeds, m = 32) est mesurée tous les
`--eval-every` exemples et à la fin de chaque passe. Le meilleur lien est gardé dans
`outer.pt` ; on s'arrête si deux mesures de suite ne l'améliorent pas.

**Réglages** : ceux du dépôt RecursiveMAS (AdamW, taux 5e-4, montée sur 10 pas puis
décroissance en cosinus, sans décroissance des poids, gradient écrêté à 1), sauf la MSE du
lien interne (0,1, comme le papier) et le nombre de passes du lien externe (2, spec A4).

Le lien externe garde un point de reprise (`outer_checkpoint.pt`) à chaque mesure : la même
commande reprend après une coupure. Le lien interne (1 à 2 h) se relance depuis le début.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup

from chase.llm import links as lk
from chase.llm.gemma_format import render_prompt
from chase.llm.latent import completion_loss, inner_loss, load_frozen, prompt_embeds
from chase.llm.prompts import with_message
from scripts.a4_data import HF_MODEL_DIR, load_cache, receiver_tokens, split_seeds, turn, turns
from scripts.equivalence import read_trace

LENGTHS = (8, 16, 32, 64, 128)
EVAL_LENGTH = 32
LR, WARMUP, CLIP = 5e-4, 10, 1.0
OUTER_EPOCHS, OUTER_ACCUM, PATIENCE = 2, 2, 2
LOG_EVERY = 50


def _encoder(tokenizer):
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def _optimizer(params, total_steps: int):
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    return opt, get_cosine_schedule_with_warmup(opt, WARMUP, max(total_steps, WARMUP + 1))


def _write_meta(links_dir: str, key: str, value: dict) -> None:
    path = Path(links_dir) / "links.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    meta[key] = value
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


# --- lien interne ---------------------------------------------------------------

def train_inner(model, tokenizer, system: str, tools: list[dict], train: list[dict], val: list[dict],
                links_dir: str, seed: int = 0) -> dict:
    encode = _encoder(tokenizer)

    def ids_of(r):
        prompt = encode(render_prompt(system, r["user_prompt"], tools))
        return prompt + encode(turn(r)[0]), len(prompt)

    adapter = lk.Adapter(model.config.hidden_size).to(model.device)
    opt, sched = _optimizer(adapter.parameters(), len(train))
    order = random.Random(seed).sample(train, len(train))
    t0, window = time.monotonic(), []
    for step, r in enumerate(order, 1):
        loss, cos, _ = inner_loss(model, adapter, *ids_of(r))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        window.append(cos)
        if step % LOG_EVERY == 0 or step == len(order):
            print(f"interne {step}/{len(order)} cosinus {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
    adapter.eval()
    with torch.no_grad():
        scores = [inner_loss(model, adapter, *ids_of(r))[1:] for r in val]
    meta = {"steps": len(order), "lr": LR, "mse_weight": 0.1, "seed": seed,
            "val_decisions": len(val), "val_cosine": sum(c for c, _ in scores) / max(1, len(scores)),
            "val_mse": sum(m for _, m in scores) / max(1, len(scores)),
            "wall_s": time.monotonic() - t0}
    lk.save_inner(adapter, links_dir)
    _write_meta(links_dir, "inner", meta)
    return meta


# --- lien externe ---------------------------------------------------------------

def example_loss(model, encode, system: str, tools: list[dict], example: dict, states: torch.Tensor,
                 inner, outer, m: int, filler: int) -> tuple[torch.Tensor, int]:
    """(entropie croisée moyenne de la réponse du maître, nombre de tokens), le message
    latent de m positions à la place du JSON."""
    vectors = lk.message(inner, outer, states.to(model.device), m, model.dtype)
    user = with_message(example["receiver_turn"]["user_prompt"], None, latent=True)
    ids, start, target = receiver_tokens(encode, system, tools, user, example["receiver_turn"],
                                         len(vectors), filler)
    return completion_loss(model, prompt_embeds(model, ids, (start, vectors)), target), len(target)


def evaluate(model, encode, system, tools, examples, cache, inner, outer, m: int, filler: int) -> float:
    """Entropie croisée par token, sur tous les tokens des réponses de `examples`."""
    total, tokens = 0.0, 0
    with torch.no_grad():
        for e in examples:
            loss, n = example_loss(model, encode, system, tools, e, cache[e["id"]], inner, outer, m, filler)
            total += loss.item() * n
            tokens += n
    return total / tokens


def plan(train: list[dict], epochs: int, seed: int, lengths=LENGTHS) -> list[tuple[dict, int]]:
    """L'ordre des exemples et la longueur tirée pour chacun, passe par passe : fixés par la
    graine, pour qu'une reprise retrouve exactement la même suite."""
    out = []
    for epoch in range(epochs):
        rng = random.Random(seed * 1000 + epoch)
        out += [(e, rng.choice(lengths)) for e in rng.sample(train, len(train))]
    return out


def train_outer(model, tokenizer, system: str, tools: list[dict], train: list[dict], val: list[dict],
                cache: dict, links_dir: str, epochs: int = OUTER_EPOCHS, eval_every: int = 1000,
                seed: int = 0, lengths=LENGTHS) -> dict:
    encode, filler = _encoder(tokenizer), tokenizer.token_to_id("<pad>")
    inner = lk.load_inner(links_dir, model.config.hidden_size, model.device)
    outer = lk.CrossModelAdapter(model.config.hidden_size, model.config.hidden_size).to(model.device)
    schedule = plan(train, epochs, seed, lengths)
    opt, sched = _optimizer(outer.parameters(), -(-len(schedule) // OUTER_ACCUM))
    state = {"done": 0, "best": None, "history": [], "stale": 0}
    ckpt = Path(links_dir) / "outer_checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        outer.load_state_dict(saved["outer"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        state = saved["state"]
        print(f"reprise après {state['done']} exemples", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t0, window = time.monotonic(), []
    ends = {len(train) * (k + 1) for k in range(epochs)}
    for k in range(state["done"], len(schedule)):
        if state["stale"] >= PATIENCE:
            break
        example, m = schedule[k]
        model.train()  # le checkpointing ne joue qu'en mode entraînement ; aucun dropout
        loss, _ = example_loss(model, encode, system, tools, example, cache[example["id"]], inner,
                               outer, m, filler)
        (loss / OUTER_ACCUM).backward()
        window.append(loss.item())
        done = k + 1
        # une mesure tombe toujours sur un pas d'optimisation : le point de reprise n'a
        # aucun gradient en attente
        boundary = done % eval_every == 0 or done in ends or done == len(schedule)
        if done % OUTER_ACCUM == 0 or boundary:
            torch.nn.utils.clip_grad_norm_(outer.parameters(), CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if done % LOG_EVERY == 0:
            print(f"externe {done}/{len(schedule)} entropie croisée {sum(window) / len(window):.4f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)
            window = []
        if boundary:
            model.eval()
            ce = evaluate(model, encode, system, tools, val, cache, inner, outer, EVAL_LENGTH, filler)
            state["history"].append({"examples": done, "val_ce": ce})
            if state["best"] is None or ce < state["best"]["val_ce"]:
                state["best"], state["stale"] = {"examples": done, "val_ce": ce}, 0
                lk.save_outer(outer, links_dir)
            else:
                state["stale"] += 1
            state["done"] = done
            torch.save({"outer": outer.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "state": state}, ckpt)
            print(f"validation à {done} exemples : entropie croisée {ce:.4f} (m = {EVAL_LENGTH}), "
                  f"meilleure {state['best']['val_ce']:.4f}", flush=True)
    model.gradient_checkpointing_disable()
    meta = {"examples_seen": state["done"], "epochs": epochs, "lengths": list(lengths),
            "eval_length": EVAL_LENGTH, "accum": OUTER_ACCUM, "lr": LR, "seed": seed,
            "train_examples": len(train), "val_examples": len(val),
            "history": state["history"], "best": state["best"],
            "stopped_early": state["stale"] >= PATIENCE, "fingerprint": lk.fingerprint(links_dir)}
    _write_meta(links_dir, "outer", meta)
    return meta


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inner")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True, help="dossier des liens")
    p = sub.add_parser("outer")
    p.add_argument("--examples", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--links", required=True)
    p.add_argument("--epochs", type=int, default=OUTER_EPOCHS)
    p.add_argument("--eval-every", type=int, default=1000)
    for q in sub.choices.values():
        q.add_argument("--hf-model", default=HF_MODEL_DIR)
        q.add_argument("--limit", type=int, help="essai : N exemples d'entraînement et de validation")
    args = parser.parse_args(argv)

    from tokenizers import Tokenizer
    system, tools, records = read_trace(args.trace)
    tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
    model = load_frozen(args.hf_model)
    if args.cmd == "inner":
        train_seeds, val_seeds = split_seeds(records)
        train, val = turns(records, train_seeds), turns(records, val_seeds)[:200]
        if args.limit:
            train, val = train[:args.limit], val[:args.limit]
        print(json.dumps(train_inner(model, tokenizer, system, tools, train, val, args.out), indent=2))
        return 0
    examples = _jsonl(args.examples)
    train = [e for e in examples if e["split"] == "train"]
    val = [e for e in examples if e["split"] == "val"]
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    meta = train_outer(model, tokenizer, system, tools, train, val, load_cache(args.cache), args.links,
                       epochs=args.epochs, eval_every=args.eval_every)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Vérifier qu'ils passent**

Run: `.venv-a4/Scripts/python.exe -m pytest -q tests/test_train_links.py`
Expected: `3 passed`, en 30 s environ.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_links.py tests/test_train_links.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : entraînement des liens interne et externe, meilleur lien, reprise

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 10: La porte hors ligne (`scripts/a4_gate.py`)

**Files:**
- Modify: `scripts/equivalence.py` (`_played_keys`)
- Create: `scripts/a4_gate.py`
- Create: `results/jalon3_a4_porte/situations.jsonl`
- Test: `tests/test_a4_gate.py`

- [ ] **Step 1: Écrire les tests**

Créer `tests/test_a4_gate.py` :

```python
"""Tests de la porte hors ligne d'A4 (scripts/a4_gate.py) : situations tirées de la trace
d'A2 versionnée, rejeu sur un faux client, règle et rapport. Le calcul des messages latents
et de l'entropie croisée tourne sur le gemma-4 miniature (sauté sans lui)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from chase.llm.client import LLMCallResult
from chase.llm.prompts import LATENT_SLOT, NO_MESSAGE
from chase.moves import Move
from scripts import a4_gate
from scripts.equivalence import read_trace

ROOT = Path(__file__).resolve().parents[1]
A2_TRACE = ROOT / "results" / "jalon2_a2" / "trace"


@pytest.fixture(scope="module")
def situations():
    return a4_gate.select(read_trace(str(A2_TRACE))[2])


def test_the_situations_are_the_203_of_the_a2_report(situations):
    """results/jalon2_a2.md, mesure (b) : 91,6 % (186 / 203)."""
    assert len(situations) == 203
    assert sum(s["a2_move"] in s["closer"] for s in situations) == 186


def test_in_each_situation_only_the_teammate_saw_the_target(situations):
    for s in situations:
        assert s["user_prompt"].split("\n")[1].startswith("Cible non visible")
        assert json.loads(s["message"])["cible"] is not None
        assert s["closer"] and "STAY" not in s["closer"]
        assert s["user_prompt"].endswith(s["message"])


def test_the_three_conditions_change_only_the_message_block(situations):
    s = situations[0]
    t, n, l = (a4_gate.user_prompt(s, c) for c in a4_gate.CONDITIONS)
    assert t == s["user_prompt"]
    assert n == t.replace(s["message"], NO_MESSAGE) and l == t.replace(s["message"], LATENT_SLOT)


def test_mismatched_pairs_each_example_with_another_one():
    ids = [str(k) for k in range(50)]
    other = a4_gate.mismatched(ids)
    assert set(other) == set(ids) and set(other.values()) == set(ids)
    assert all(a != b for a, b in other.items())


def test_ce_summary_weights_by_tokens_and_gives_the_recovered_share():
    records = [{"id": "a", "tokens": 100, "T": 1.0, "N": 2.0, "L32": 1.5, "M32": 2.0},
               {"id": "b", "tokens": 300, "T": 1.0, "N": 2.0, "L32": 1.0, "M32": 2.0}]
    s = a4_gate.ce_summary(records)
    assert s["ce"]["L32"] == pytest.approx(1.125)
    assert s["recovered"] == pytest.approx({"L32": 0.875, "M32": 0.0})


# --- rejeu ----------------------------------------------------------------------

class FakeClient:
    """Rapproche sous T et L, pas sous N ; une panne de la pile sur une décision donnée."""

    def __init__(self, broken=None):
        self.calls, self.broken, self.lock = [], broken, threading.Lock()

    def decide_latent(self, system, user, latent=None):
        with self.lock:
            self.calls.append((user, latent))
        if self.broken and self.broken in user and latent is None and NO_MESSAGE in user:
            return LLMCallResult(Move.STAY, "", 0, 0, 0.0, 2, True,
                                 attempt_errors=["Connection error."] * 3)
        move = Move.STAY if NO_MESSAGE in user else Move.NORTH
        return LLMCallResult(move, "r", 100, 50, 1.0, 0, False, thinking="je pense")


def _two(situations):
    out = []
    for s in situations[:2]:
        out.append({**s, "closer": ["NORTH"]})
    return out


def test_replay_interleaves_the_conditions_and_resumes(situations, tmp_path):
    few = _two(situations)
    latents = {(s["seed"], s["step"], s["pursuer"]): f"latent {k}" for k, s in enumerate(few)}
    out = str(tmp_path / "rejeu.jsonl")
    client = FakeClient()
    run = a4_gate.replay(few, latents, client, "sys", out, concurrency=1)
    assert (run["played"], run["lost"]) == (6, 0)
    assert [lat for _, lat in client.calls] == [None, None, "latent 0", None, None, "latent 1"]
    records = [json.loads(l) for l in Path(out).read_text(encoding="utf-8").splitlines()]
    assert [(r["condition"], r["closer"]) for r in records[:3]] == [("T", True), ("N", False), ("L", True)]
    again = FakeClient()
    assert a4_gate.replay(few, latents, again, "sys", out, concurrency=1)["played"] == 0
    assert again.calls == []


def test_a_decision_lost_on_a_stack_failure_is_not_written(situations, tmp_path):
    few = _two(situations)
    latents = {(s["seed"], s["step"], s["pursuer"]): "v" for s in few}
    out = str(tmp_path / "rejeu.jsonl")
    perception = few[0]["user_prompt"].split("\n")[0]
    run = a4_gate.replay(few, latents, FakeClient(broken=perception), "sys", out, concurrency=2)
    assert (run["played"], run["lost"]) == (5, 1)
    run = a4_gate.replay(few, latents, FakeClient(), "sys", out, concurrency=2)
    assert (run["played"], run["lost"]) == (1, 0)


# --- règle et rapport -----------------------------------------------------------

def _records(situations, closer: dict[str, int], fallbacks: dict[str, int] | None = None):
    """Rejeu fictif : sous chaque condition, les `closer[c]` premières situations rapprochent,
    et les `fallbacks[c]` dernières sont des replis."""
    fallbacks = fallbacks or {}
    n = len(situations)
    out = []
    for c in a4_gate.CONDITIONS:
        for k, s in enumerate(situations):
            fb = k >= n - fallbacks.get(c, 0)
            out.append({"seed": s["seed"], "step": s["step"], "pursuer": s["pursuer"], "condition": c,
                        "closer": k < closer[c] and not fb, "fallback": fb, "thinking_tokens": 2000})
    return out


def test_the_gate_passes_when_l_beats_n_stays_close_to_t_and_keeps_its_format(situations):
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 130, "L": 170}))
    assert [r[3] for r in a4_gate.verdict(b)] == [True, True, True]


@pytest.mark.parametrize("closer, fallbacks, failed", [
    ({"T": 186, "N": 165, "L": 170}, {}, 0),        # 5 discordances contre 0 : p = 0,0625
    ({"T": 186, "N": 100, "L": 165}, {}, 1),        # 81,3 % contre 91,6 % : plus de 10 points
    ({"T": 186, "N": 100, "L": 180}, {"L": 11}, 2),  # 11 replis : plus de 5 % des 203 situations
    ({"T": 186, "N": 100, "L": 180}, {"T": 2, "L": 5}, 2),  # 5 replis contre 2 : plus du double
])
def test_each_criterion_can_fail_on_its_own(situations, closer, fallbacks, failed):
    b = a4_gate.behavior(situations, _records(situations, closer, fallbacks))
    assert [k for k, r in enumerate(a4_gate.verdict(b)) if not r[3]] == [failed]


def test_ten_points_exactly_is_accepted(situations):
    # T 186 / 203 = 91,6 % ; L doit rapprocher au moins 91,6 % - 10 points = 81,6 %, soit 166
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 100, "L": 166}))
    assert a4_gate.verdict(b)[1][3]
    b = a4_gate.behavior(situations, _records(situations, {"T": 186, "N": 100, "L": 165}))
    assert not a4_gate.verdict(b)[1][3]


def test_an_incomplete_replay_is_refused(situations):
    with pytest.raises(SystemExit, match="ne couvre pas"):
        a4_gate.behavior(situations, _records(situations, {"T": 1, "N": 1, "L": 1})[:-1])


def test_the_report_states_the_verdict_and_the_offline_curve(situations):
    records = _records(situations, {"T": 186, "N": 130, "L": 170})
    ce = a4_gate.ce_summary([{"id": "a", "tokens": 10, "T": 1.0, "N": 2.0, "L32": 1.2, "M32": 2.0}])
    text = a4_gate.report(situations, records, ce, {"inner": {"val_cosine": 0.2},
                          "outer": {"best": {"val_ce": 1.2, "examples": 3000}}}, "abcd")
    assert "**Verdict : la porte est franchie.**" in text
    assert "| L32 | 1,2000 | 80,0 % |" in text and "Liens `abcd`" in text
    failed = a4_gate.report(situations, _records(situations, {"T": 186, "N": 130, "L": 131}), None, {}, "x")
    assert "n’est pas franchie" in failed and "lien dédié" in failed


# --- calcul sur le modèle miniature ----------------------------------------------

def test_ce_record_measures_every_condition_on_the_tiny_model(tiny_gemma_dir, tmp_path):
    import torch
    from tokenizers import Tokenizer

    from chase.llm import links as lk
    from chase.llm.latent import load_frozen
    from scripts.a4_data import pairs

    system, tools, records = read_trace(str(A2_TRACE))
    e = sorted((e for e in pairs(records) if e["seed"] == 0),
               key=lambda e: len(e["receiver_turn"]["thinking"]))[0]
    model = load_frozen(str(tiny_gemma_dir), device="cpu", dtype=torch.float32)
    tok = Tokenizer.from_file(str(tiny_gemma_dir / "tokenizer.json"))
    torch.manual_seed(0)
    lk.save_inner(lk.Adapter(64), str(tmp_path))
    lk.save_outer(lk.CrossModelAdapter(64, 64), str(tmp_path))
    messenger = a4_gate.Messenger(model, tok, str(tmp_path), system, tools)
    v = messenger.from_turn(e["sender"], 32)
    assert v.shape == (32, 64)
    states = {e["id"]: torch.randn(128, 64), "autre": torch.randn(128, 64)}
    encode = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
    r = a4_gate.ce_record(model, encode, tok.token_to_id("<pad>"), system, tools, e, messenger,
                          states, "autre")
    assert set(r) == {"id", "tokens", "T", "N", "L8", "L16", "L32", "L64", "L128", "M32"}
    assert all(r[k] > 0 for k in r if k not in ("id", "tokens"))
```

- [ ] **Step 2: Vérifier qu'ils échouent**

Run: `.venv/Scripts/python.exe -m pytest -q tests/test_a4_gate.py`
Expected: FAIL, `ImportError: cannot import name 'a4_gate' from 'scripts'`.

- [ ] **Step 3: Rendre la clé de reprise de `equivalence` paramétrable**

Dans `scripts/equivalence.py`, remplacer la signature de `_played_keys` par :

```python
def _played_keys(path: Path, key_of=key) -> set[tuple]:
```

et, dans son corps, `done.add(key(json.loads(line)))` par `done.add(key_of(json.loads(line)))`.

- [ ] **Step 4: Implémenter**

Créer `scripts/a4_gate.py` :

```python
"""La porte hors ligne d'A4 (jalon 3, sous-projet 2). Spec :
docs/superpowers/specs/2026-10-15-jalon3-a4-design.md, § La porte hors ligne.

    python -m scripts.a4_gate select --out results/jalon3_a4_porte/situations.jsonl
    python -m scripts.a4_gate ce --examples E --trace T --cache C --links L --out O
    python -m scripts.a4_gate replay --situations S --links L --out O --concurrency 16
    python -m scripts.a4_gate report --situations S --replay O --ce C --links L \\
        [--master results/jalon3_a4_maitre] --out results/jalon3_a4_porte.md

**Mesure 1, l'entropie croisée** (`ce`), sur les exemples de validation des données
maîtres : la perte de la réponse du maître sous T (le JSON d'origine), N (aucun message),
L(m) pour m = 8, 16, 32, 64 et 128, et M (à m = 32, le latent d'un autre exemple). Elle
donne la part de l'écart récupérée, R(m) = (CE_N − CE_L) / (CE_N − CE_T). Diagnostic, hors
de la règle.

**Mesure 2, le comportement** (`select`, `replay`). Les 203 situations de la campagne A2 où
seul le coéquipier voyait la cible au pas précédent (mesure (b) de msg_usage.py) : le
récepteur ne la voit ni au pas t ni au pas t − 1, et son coéquipier la voyait au pas t − 1.
Chacune est rejouée sous T, N et L(32), en appels entrelacés, sur la pile bf16, avec la
validation d'A4 dans les trois conditions (`TransformersClient.decide_latent`). Le tour de
l'émetteur est reconstruit à partir de la trace. On compte les coups qui rapprochent de la
case où le coéquipier voyait la cible. `replay` reprend un fichier interrompu ; une décision
perdue sur une panne de la pile n'est pas écrite (comme `scripts.equivalence replay`).

**La règle, fixée d'avance** (`report`). La campagne m = 32 est lancée si :
1. L(32) rapproche plus souvent que N (McNemar exact, bilatéral, p < 0,05) ;
2. L(32) reste à 10 points au plus sous T ;
3. les replis sous L(32) restent sous 5 % des situations, et ne dépassent pas le double de
   ceux de T (un repli isolé est toléré quand T n'en a aucun, comme au test d'équivalence).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chase.config import ChaseConfig
from chase.env import ChaseEnv
from chase.llm.config import LLMConfig
from chase.llm.message import count_tokens, load_tokenizer
from chase.llm.prompts import system_prompt, with_message
from chase.moves import Move
from scripts.a4_data import HF_MODEL_DIR, load_cache, receiver_tokens
from scripts.compare_arms import mcnemar_p
from scripts.equivalence import A2_LLM, A2_TRACE, _played_keys, lost, read_trace

CFG = ChaseConfig().replace(max_steps=60, size=15, n_loops=1, min_loop_len=6, min_spawn_dist=6)
CONDITIONS = ("T", "N", "L")
GATE_LENGTH = 32
LENGTHS = (8, 16, 32, 64, 128)


def _visible(record: dict) -> bool:
    """La deuxième ligne de la perception dit si la cible est visible."""
    return not record["perception"].split("\n")[1].startswith("Cible non visible")


def next_cell(g, here: int, move: Move) -> int:
    if move == Move.STAY:
        return here
    return next((n for n in g.neighbors[here] if g.move_between(here, n) == move), here)


# --- les situations -------------------------------------------------------------

def select(records: list[dict], cfg: ChaseConfig = CFG) -> list[dict]:
    """Les situations de la mesure (b) : seul le coéquipier voyait la cible au pas
    précédent. Chacune garde le prompt du récepteur, le tour de l'émetteur et les coups qui
    rapprochent de la case où la cible était vue."""
    by = {(r["seed"], r["step"], r["pursuer"]): r for r in records}
    out, graphs = [], {}
    for r in sorted(records, key=lambda r: (r["seed"], r["step"], r["pursuer"])):
        if r["step"] == 0 or r["fallback"] or _visible(r):
            continue
        i, j = r["pursuer"], 1 - r["pursuer"]
        mine, mate = by[(r["seed"], r["step"] - 1, i)], by[(r["seed"], r["step"] - 1, j)]
        if _visible(mine) or not _visible(mate):
            continue
        if mate["fallback"] or r["message_in"] != mate["message_out"]:
            # jamais dans A2 : un coéquipier qui voit la cible a toujours écrit son message
            raise ValueError(f"seed {r['seed']}, pas {r['step']} : pas de message de l'émetteur")
        if r["seed"] not in graphs:
            env = ChaseEnv(cfg)
            env.reset(seed=r["seed"])
            graphs[r["seed"]] = env.graph
        g = graphs[r["seed"]]
        here, seen = g.index[tuple(r["pos"])], g.index[tuple(mate["target"])]
        closer = [m.name for m in Move if g.dist[next_cell(g, here, m), seen] < g.dist[here, seen]]
        out.append({"seed": r["seed"], "step": r["step"], "pursuer": i,
                    "user_prompt": r["user_prompt"], "message": r["message_in"],
                    "closer": closer, "a2_move": r["move"],
                    "sender": {k: mate[k] for k in ("user_prompt", "thinking", "raw_arguments")}})
    return out


def user_prompt(situation: dict, condition: str) -> str:
    """Le prompt du récepteur sous une condition : T tel quel, N sans message, L avec le
    marqueur d'emplacement des vecteurs."""
    user = situation["user_prompt"]
    if condition == "T":
        return user
    return with_message(user, None, latent=condition == "L")


# --- le message latent ----------------------------------------------------------

class Messenger:
    """Le message latent d'un tour d'émetteur : états de l'émetteur, puis les deux liens."""

    def __init__(self, model, tokenizer, links_dir: str, system: str, tools: list[dict]):
        from chase.llm import links as lk
        self.model, self.tokenizer, self.system, self.tools = model, tokenizer, system, tools
        h = model.config.hidden_size
        self.inner = lk.load_inner(links_dir, h, model.device)
        self.outer = lk.load_outer(links_dir, h, model.device)

    def from_states(self, states, m: int):
        import torch

        from chase.llm import links as lk
        with torch.no_grad():
            return lk.message(self.inner, self.outer, states.to(self.model.device), m, self.model.dtype)

    def from_turn(self, sender: dict, m: int):
        from chase.llm.latent import sender_states
        from scripts.a4_data import sender_tokens
        ids, cut = sender_tokens(self.tokenizer, self.system, self.tools, sender)
        return self.from_states(sender_states(self.model, ids, cut, m), m)


# --- mesure 1 : l'entropie croisée ----------------------------------------------

def mismatched(ids: list[str], seed: int = 0) -> dict[str, str]:
    """À chaque exemple, un autre exemple tiré au hasard (permutation sans point fixe)."""
    order = random.Random(seed).sample(ids, len(ids))
    return {a: order[(k + 1) % len(order)] for k, a in enumerate(order)}


def ce_record(model, encode, filler: int, system: str, tools: list[dict], example: dict,
              messenger: Messenger, states: dict, other: str) -> dict:
    import torch

    from chase.llm.latent import completion_loss, prompt_embeds
    turn_ = example["receiver_turn"]
    out = {"id": example["id"]}

    def loss(user, vectors=None):
        ids, start, target = receiver_tokens(encode, system, tools, user, turn_,
                                             0 if vectors is None else len(vectors), filler)
        slot = None if vectors is None else (start, vectors)
        with torch.no_grad():
            out["tokens"] = len(target)
            return completion_loss(model, prompt_embeds(model, ids, slot), target).item()

    out["T"] = loss(turn_["user_prompt"])
    out["N"] = loss(with_message(turn_["user_prompt"], None))
    latent_user = with_message(turn_["user_prompt"], None, latent=True)
    for m in LENGTHS:
        out[f"L{m}"] = loss(latent_user, messenger.from_states(states[example["id"]], m))
    out[f"M{GATE_LENGTH}"] = loss(latent_user, messenger.from_states(states[other], GATE_LENGTH))
    return out


def ce_summary(records: list[dict]) -> dict:
    """Entropies croisées par token (pondérées par la longueur des réponses), et R(m)."""
    tokens = sum(r["tokens"] for r in records)
    keys = [k for k in records[0] if k not in ("id", "tokens")]
    mean = {k: sum(r[k] * r["tokens"] for r in records) / tokens for k in keys}
    gap = mean["N"] - mean["T"]
    recovered = {k: (mean["N"] - mean[k]) / gap for k in keys if k[0] in "LM"} if gap else {}
    return {"examples": len(records), "tokens": tokens, "ce": mean, "recovered": recovered}


# --- mesure 2 : le comportement -------------------------------------------------

def gate_key(record: dict) -> tuple:
    return record["seed"], record["step"], record["pursuer"], record["condition"]


def replay_record(situation: dict, condition: str, result) -> dict:
    return {"seed": situation["seed"], "step": situation["step"], "pursuer": situation["pursuer"],
            "condition": condition, "move": result.move.name,
            "closer": result.move.name in situation["closer"], "fallback": result.fallback,
            "retries": result.retries, "thinking_tokens": count_tokens(result.thinking),
            "completion_tokens": result.completion_tokens, "latency_ms": result.latency_ms,
            "finish_reason": result.finish_reason, "attempt_errors": result.attempt_errors,
            "thinking": result.thinking, "raw_arguments": result.raw_arguments}


def replay(situations: list[dict], latents: dict, client, system: str, out: str,
           concurrency: int) -> dict:
    """Rejoue, en appels entrelacés, les (situation, condition) absents de `out`."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _played_keys(path, gate_key)
    todo = [(s, c) for s in situations for c in CONDITIONS
            if (s["seed"], s["step"], s["pursuer"], c) not in done]
    lock = threading.Lock()
    count = {"played": 0, "lost": 0, "completion_tokens": 0}

    def play(item):
        s, c = item
        latent = latents[(s["seed"], s["step"], s["pursuer"])] if c == "L" else None
        result = client.decide_latent(system, user_prompt(s, c), latent)
        with lock:
            if lost(result):
                count["lost"] += 1
                return
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(replay_record(s, c, result), ensure_ascii=False) + "\n")
            count["played"] += 1
            count["completion_tokens"] += result.completion_tokens

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(play, todo))
    return {**count, "wall_s": time.monotonic() - t0}


# --- rapport --------------------------------------------------------------------

def behavior(situations: list[dict], records: list[dict]) -> dict:
    """Coups qui rapprochent et replis par condition, et discordances entre L et N."""
    want = {(s["seed"], s["step"], s["pursuer"], c) for s in situations for c in CONDITIONS}
    got = {gate_key(r): r for r in records}
    if set(got) != want or len(got) != len(records):
        raise SystemExit(f"le rejeu ne couvre pas les situations : {len(want - set(got))} manquantes, "
                         f"{len(records) - len(want & set(got))} en trop ou doublées")
    keys = [(s["seed"], s["step"], s["pursuer"]) for s in situations]
    closer = {c: [got[k + (c,)]["closer"] for k in keys] for c in CONDITIONS}
    return {
        "n": len(keys),
        "closer": {c: sum(v) for c, v in closer.items()},
        "fallbacks": {c: sum(got[k + (c,)]["fallback"] for k in keys) for c in CONDITIONS},
        "thinking": {c: sum(got[k + (c,)]["thinking_tokens"] for k in keys) / len(keys) for c in CONDITIONS},
        "b": sum(l and not n for l, n in zip(closer["L"], closer["N"])),  # L rapproche, pas N
        "c": sum(n and not l for l, n in zip(closer["L"], closer["N"])),
        "a2": sum(s["a2_move"] in s["closer"] for s in situations),
    }


def verdict(b: dict) -> list[tuple[str, str, str, bool]]:
    n, cl, fb = b["n"], b["closer"], b["fallbacks"]
    p = mcnemar_p(b["b"], b["c"])
    cap = max(2 * fb["T"], 1)
    return [
        ("1. L(32) rapproche plus souvent que N", "McNemar exact, p < 0,05",
         f"{_pct(cl['L'], n)} contre {_pct(cl['N'], n)}, p = {_num(f'{p:.3g}')}",
         cl["L"] > cl["N"] and p < 0.05),
        ("2. L(32) à 10 points au plus sous T", f"au moins {_pct1(cl['T'] / n - 0.10)}",
         _pct1(cl["L"] / n), 10 * cl["L"] >= 10 * cl["T"] - n),
        ("3. Replis sous L(32)", f"moins de 5 % des situations et au plus {cap}",
         str(fb["L"]), 20 * fb["L"] < n and fb["L"] <= cap),
    ]


def _num(text: str) -> str:
    return text.replace(".", ",").replace("%", " %")


def _pct1(x: float) -> str:
    return _num(f"{x:.1%}")


def _pct(k: int, n: int) -> str:
    return f"{_pct1(k / n)} ({k} / {n})"


def report(situations: list[dict], records: list[dict], ce: dict | None, links_meta: dict,
           fingerprint: str, master_table: str | None = None) -> str:
    b = behavior(situations, records)
    rows = verdict(b)
    ok = all(r[3] for r in rows)
    n = b["n"]
    lines = [
        "# Jalon 3, A4 — porte hors ligne",
        "",
        f"**Verdict : la porte {'est franchie' if ok else 'n’est pas franchie'}.** "
        + ("On lance la campagne m = 32 (plan 3)." if ok else
           "On entraîne un lien dédié à m = 32, sans tirage de longueur, puis on refait le test "
           "(spec A4, § Si la porte échoue)."),
        "",
        f"Liens `{fingerprint}`. Situations : les {n} décisions de la campagne A2 (seeds 0 à 29) où "
        "seul le coéquipier voyait la cible au pas précédent, rejouées sur la pile bf16 sous trois "
        "conditions, en appels entrelacés, avec la validation d'A4.",
        "",
        "## Mesure 2 : le comportement (la règle)",
        "",
        "| | T (JSON d'A2) | N (aucun message) | L(32) |",
        "|---|---|---|---|",
        f"| Coups qui rapprochent de la cible vue | {_pct(b['closer']['T'], n)} | "
        f"{_pct(b['closer']['N'], n)} | {_pct(b['closer']['L'], n)} |",
        f"| Replis | {b['fallbacks']['T']} | {b['fallbacks']['N']} | {b['fallbacks']['L']} |",
        f"| Pensée moyenne (tokens) | {b['thinking']['T']:.0f} | {b['thinking']['N']:.0f} | "
        f"{b['thinking']['L']:.0f} |",
        "",
        f"Dans la campagne A2, ces situations rapprochaient {_pct(b['a2'], n)}. Discordances "
        f"entre L(32) et N : {b['b']} situations où seul L rapproche, {b['c']} où seul N rapproche.",
        "",
        "| Critère | Seuil | Mesure | Rempli |",
        "|---|---|---|---|",
    ]
    lines += [f"| {c} | {s} | {m} | {'oui' if r else 'non'} |" for c, s, m, r in rows]
    if ce:
        lines += ["", "## Mesure 1 : l'entropie croisée (diagnostic)", "",
                  f"{ce['examples']} exemples de validation des données maîtres (seeds 224 à 229), "
                  f"{ce['tokens']} tokens de réponse. Entropie croisée par token de la réponse du maître.",
                  "", "| Condition | Entropie croisée | Part de l'écart récupérée |", "|---|---|---|"]
        for k, v in ce["ce"].items():
            share = ce["recovered"].get(k)
            lines.append(f"| {k} | {_num(f'{v:.4f}')} | {'—' if share is None else _pct1(share)} |")
    if links_meta:
        best = links_meta.get("outer", {}).get("best") or {}
        lines += ["", "## Les liens", "",
                  f"- Lien interne : cosinus de validation {_num(f'{links_meta['inner']['val_cosine']:.4f}')}."
                  if "inner" in links_meta else "- Lien interne : —",
                  f"- Lien externe : meilleure entropie croisée de validation (m = 32) "
                  f"{_num(f'{best.get('val_ce', float('nan')):.4f}')}, après {best.get('examples', '—')} "
                  "exemples." if best else "- Lien externe : —"]
    if master_table:
        lines += ["", "## Les données maîtres, comparées à A2 (non apparié)", "", master_table]
    return "\n".join(lines) + "\n"


# --- ligne de commande ----------------------------------------------------------

def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--trace", default=A2_TRACE)
    p.add_argument("--out", required=True)
    p = sub.add_parser("ce")
    for name in ("--examples", "--trace", "--cache", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p.add_argument("--limit", type=int, help="essai : les N premiers exemples de validation")
    p = sub.add_parser("replay")
    for name in ("--situations", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--trace", default=A2_TRACE)
    p.add_argument("--hf-model", default=HF_MODEL_DIR)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, help="essai : les N premières situations")
    p = sub.add_parser("report")
    for name in ("--situations", "--replay", "--links", "--out"):
        p.add_argument(name, required=True)
    p.add_argument("--ce")
    p.add_argument("--master", help="dossier des données maîtres (journal.jsonl, trace)")
    p.add_argument("--a2", default="results/jalon2_a2")
    args = parser.parse_args(argv)

    if args.cmd == "select":
        system, _, records = read_trace(args.trace)
        if system != system_prompt("A2"):
            raise SystemExit("le prompt système d'A2 a changé depuis la campagne")
        situations = select(records)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in situations),
                                  encoding="utf-8")
        a2 = sum(s["a2_move"] in s["closer"] for s in situations)
        print(f"{len(situations)} situations ({a2} rapprochent dans A2) écrites dans {args.out}")
        return 0
    if args.cmd == "ce":
        from tokenizers import Tokenizer

        from chase.llm.latent import load_frozen
        system, tools, _ = read_trace(args.trace)
        tokenizer = Tokenizer.from_file(str(Path(args.hf_model) / "tokenizer.json"))
        model = load_frozen(args.hf_model)
        messenger = Messenger(model, tokenizer, args.links, system, tools)
        val = [e for e in _jsonl(args.examples) if e["split"] == "val"][:args.limit]
        states = load_cache(args.cache)
        other = mismatched([e["id"] for e in val])
        path = Path(args.out)
        done = {r["id"] for r in _jsonl(args.out)} if path.exists() else set()
        encode = lambda t: tokenizer.encode(t, add_special_tokens=False).ids  # noqa: E731
        filler = tokenizer.token_to_id("<pad>")
        for k, e in enumerate(v for v in val if v["id"] not in done):
            record = ce_record(model, encode, filler, system, tools, e, messenger, states, other[e["id"]])
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if k % 20 == 0:
                print(f"{len(done) + k + 1}/{len(val)} exemples", flush=True)
        print(json.dumps(ce_summary(_jsonl(args.out)), indent=2))
        return 0
    if args.cmd == "replay":
        from chase.llm import links as lk
        from scripts.run_llm import transformers_client
        load_tokenizer()  # avant les threads : truststore modifie ssl pour tout le processus
        system, tools, _ = read_trace(args.trace)
        situations = _jsonl(args.situations)[:args.limit]
        meta_path = Path(args.out + ".meta.json")
        fingerprint = lk.fingerprint(args.links)
        old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        if old is not None and old["links"] != fingerprint:
            raise SystemExit(f"ce rejeu a été écrit avec les liens {old['links']}, pas {fingerprint}")
        client = transformers_client(replace(LLMConfig(), **A2_LLM), args.hf_model, args.concurrency)
        engine = client.engine
        messenger = Messenger(engine.model, engine.tokenizer, args.links, system, tools)
        latents = {(s["seed"], s["step"], s["pursuer"]): messenger.from_turn(s["sender"], GATE_LENGTH)
                   for s in situations}
        run = replay(situations, latents, client, system, args.out, args.concurrency)
        passes = (old or {}).get("passes", []) + [run]
        meta_path.write_text(json.dumps({"links": fingerprint, "concurrency": args.concurrency,
                                         "passes": passes}, indent=2), encoding="utf-8")
        print(json.dumps(run))
        if run["lost"]:
            print(f"{run['lost']} décisions perdues sur une panne de la pile : relancer la même "
                  "commande, elle les rejouera", file=sys.stderr)
            return 1
        return 0
    from chase.llm import links as lk
    from scripts.a4_data import arm_summary, compare_table
    links_meta_path = Path(args.links) / "links.json"
    links_meta = json.loads(links_meta_path.read_text(encoding="utf-8")) if links_meta_path.exists() else {}
    ce = ce_summary(_jsonl(args.ce)) if args.ce else None
    master = compare_table(arm_summary(args.a2), arm_summary(args.master)) if args.master else None
    text = report(_jsonl(args.situations), _jsonl(args.replay), ce, links_meta,
                  lk.fingerprint(args.links), master)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Vérifier qu'ils passent**

```bash
.venv/Scripts/python.exe -m pytest -q tests/test_a4_gate.py tests/test_equivalence.py
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_a4_gate.py
```

Expected: `.venv` : tous verts sauf le test du modèle miniature, sauté. `.venv-a4` : `16 passed`.

- [ ] **Step 6: Écrire les situations de la porte**

```bash
.venv/Scripts/python.exe -m scripts.a4_gate select --out results/jalon3_a4_porte/situations.jsonl
```

Expected: `203 situations (186 rapprochent dans A2) écrites dans results/jalon3_a4_porte/situations.jsonl`. Le fichier fait environ 2 Mo.

- [ ] **Step 7: Commit**

```bash
git add scripts/equivalence.py scripts/a4_gate.py tests/test_a4_gate.py results/jalon3_a4_porte/situations.jsonl
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : porte hors ligne : situations, entropie croisée, rejeu sous T, N et L, règle

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 11: La chaîne hors ligne sur le pod, et son test de bout en bout

Au sous-projet 1, le pod est resté inactif 2 h 15 entre deux rejeux. Ici, une seule tâche détachée enchaîne toutes les étapes après les données maîtres, et chaque étape reprend d'elle-même : la relancer après une coupure ne refait que ce qui manque.

**Files:**
- Create: `scripts/pod/job.sh`
- Create: `scripts/pod/a4_offline.sh`
- Test: `tests/test_a4_pipeline.py`

- [ ] **Step 1: Écrire le test de bout en bout**

Créer `tests/test_a4_pipeline.py` :

```python
"""La chaîne hors ligne d'A4 de bout en bout, par les lignes de commande, sur le gemma-4
miniature en fp32 sur CPU : exemples, cache, lien interne, lien externe, entropie croisée,
rejeu de la porte et rapport, dans l'ordre de scripts/pod/a4_offline.sh. Les données
maîtres sont un extrait de la trace d'A2 (8 seeds, 6 pas). Le test vérifie que les
commandes s'enchaînent, pas la qualité. Sauté sans torch, transformers ou GEMMA4_HF_DIR."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts import a4_data, a4_gate, train_links  # noqa: E402

A2 = Path(__file__).resolve().parents[1] / "results" / "jalon2_a2"


@pytest.fixture
def master(tmp_path) -> Path:
    """Un faux dossier de données maîtres : les 6 premiers pas des seeds 0 à 7 d'A2."""
    out = tmp_path / "maitre"
    (out / "trace").mkdir(parents=True)
    for name in ("system_prompt.txt", "tools.json"):
        shutil.copy(A2 / "trace" / name, out / "trace" / name)
    for seed in range(8):
        lines = (A2 / "trace" / f"seed_{seed}.jsonl").read_text(encoding="utf-8").splitlines()
        keep = [l for l in lines if json.loads(l)["step"] < 6]
        (out / "trace" / f"seed_{seed}.jsonl").write_text("\n".join(keep) + "\n", encoding="utf-8")
    journal = [l for l in (A2 / "journal.jsonl").read_text(encoding="utf-8").splitlines()
               if json.loads(l)["seed"] < 8]
    (out / "journal.jsonl").write_text("\n".join(journal) + "\n", encoding="utf-8")
    return out


@pytest.fixture
def on_cpu(tiny_gemma_dir, monkeypatch):
    """Le modèle et le moteur des commandes, ramenés sur le CPU, en fp32, et un budget de
    8 tokens par réponse."""
    from chase.llm import latent
    from chase.llm.hf_client import TransformersClient
    from chase.llm.hf_engine import HFEngine
    import scripts.run_llm as run_llm

    real = latent.load_frozen

    def cpu(model_dir, *args, **kwargs):
        return real(model_dir, device="cpu", dtype=torch.float32)

    monkeypatch.setattr(latent, "load_frozen", cpu)
    monkeypatch.setattr(train_links, "load_frozen", cpu)
    monkeypatch.setattr(run_llm, "transformers_client", lambda cfg, model_dir, batch: TransformersClient(
        replace(cfg, max_tokens=8), HFEngine.load(model_dir, device="cpu", dtype=torch.float32,
                                                  max_batch=batch)))
    return str(tiny_gemma_dir)


def test_the_offline_chain_runs_end_to_end(master, on_cpu, tmp_path):
    hf, trace, out = on_cpu, str(master / "trace"), tmp_path / "a4"
    examples, cache, links = str(out / "examples.jsonl"), str(out / "cache"), str(out / "links")
    assert a4_data.main(["examples", "--trace", trace, "--out", examples]) == 0
    assert a4_data.main(["cache", "--examples", examples, "--trace", trace, "--out", cache,
                         "--hf-model", hf]) == 0
    assert len(list(Path(cache).glob("states_*.safetensors"))) == 8
    assert train_links.main(["inner", "--trace", trace, "--out", links, "--hf-model", hf,
                             "--limit", "3"]) == 0
    assert train_links.main(["outer", "--examples", examples, "--trace", trace, "--cache", cache,
                             "--links", links, "--hf-model", hf, "--limit", "2", "--epochs", "1",
                             "--eval-every", "2"]) == 0
    meta = json.loads((Path(links) / "links.json").read_text(encoding="utf-8"))
    assert set(meta) == {"inner", "outer"} and meta["outer"]["best"] is not None
    assert a4_gate.main(["ce", "--examples", examples, "--trace", trace, "--cache", cache,
                         "--links", links, "--out", str(out / "ce.jsonl"), "--hf-model", hf,
                         "--limit", "2"]) == 0
    situations = str(out / "situations.jsonl")
    assert a4_gate.main(["select", "--out", situations]) == 0
    one = Path(situations).read_text(encoding="utf-8").splitlines()[:1]
    Path(situations).write_text(one[0] + "\n", encoding="utf-8")
    porte = str(out / "porte.jsonl")
    assert a4_gate.main(["replay", "--situations", situations, "--links", links, "--out", porte,
                         "--hf-model", hf, "--concurrency", "3"]) == 0
    assert len(Path(porte).read_text(encoding="utf-8").splitlines()) == 3
    report = str(tmp_path / "porte.md")
    assert a4_gate.main(["report", "--situations", situations, "--replay", porte,
                         "--ce", str(out / "ce.jsonl"), "--links", links, "--master", str(master),
                         "--a2", str(A2), "--out", report]) == 0
    text = Path(report).read_text(encoding="utf-8")
    assert "**Verdict" in text and "## Mesure 1" in text and "Données maîtres" in text
```

- [ ] **Step 2: Le lancer**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
.venv-a4/Scripts/python.exe -m pytest -q tests/test_a4_pipeline.py
```

Expected: `1 passed`, en 1 à 2 min. Il ne dépend d'aucun code nouveau de cette tâche : il vérifie que les lignes de commande des tâches 8 à 10 s'enchaînent comme dans `a4_offline.sh`. S'il échoue, corriger la commande en cause avant d'aller plus loin.

- [ ] **Step 3: Créer `scripts/pod/job.sh`**

```bash
#!/usr/bin/env bash
# Lance, suit ou arrête sur le pod une tâche longue (A4 : la chaîne hors ligne), détachée de
# toute session SSH ou Claude Code : elle survit à la déconnexion. Le journal va dans
# /workspace/results/<nom>/run.log, le PID dans .../pid. Les étapes d'A4 reprennent
# d'elles-mêmes là où elles en étaient : relancer `start` après une coupure.
#
#   job.sh start  <nom> <commande> [arguments]
#   job.sh status <nom>
#   job.sh stop   <nom>
set -euo pipefail

cmd=${1:?usage : job.sh start|status|stop <nom> [commande arguments]}
name=${2:?nom de la tâche manquant}
shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DIR=/workspace/results/$name

running() { [ -f "$DIR/pid" ] && kill -0 "$(cat "$DIR/pid")" 2>/dev/null; }

case $cmd in
start)
    if running; then
        echo "$name tourne déjà" >&2
        exit 1
    fi
    [ $# -gt 0 ] || { echo "commande manquante" >&2; exit 2; }
    mkdir -p "$DIR"
    cd "$REPO"
    # segments extensibles : la mémoire des lots varie d'un appel à l'autre
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup "$@" \
        >> "$DIR/run.log" 2>&1 < /dev/null &
    echo $! > "$DIR/pid"
    echo "$name lancé ; suivi : bash $0 status $name"
    ;;
status)
    if running; then echo "$name : en cours"; else echo "$name : arrêté"; fi
    tail -n 5 "$DIR/run.log" 2>/dev/null || true
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    ;;
stop)
    # setsid a fait du processus le chef de son groupe : on arrête aussi ses enfants
    if running; then kill -- "-$(cat "$DIR/pid")"; echo "$name arrêté"; else echo "$name ne tournait pas"; fi
    ;;
*)
    echo "commande inconnue : $cmd (start|status|stop)" >&2
    exit 2
    ;;
esac
```

- [ ] **Step 4: Créer `scripts/pod/a4_offline.sh`**

```bash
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
```

- [ ] **Step 5: Vérifier la syntaxe**

```bash
bash -n scripts/pod/job.sh && bash -n scripts/pod/a4_offline.sh && echo syntaxe-ok
```

Expected: `syntaxe-ok`. `.gitattributes` garde les fins de ligne LF des `*.sh`.

- [ ] **Step 6: Commit**

```bash
git add scripts/pod/job.sh scripts/pod/a4_offline.sh tests/test_a4_pipeline.py
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : chaîne hors ligne détachée sur le pod, test de bout en bout

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 12: Vérification locale complète

- [ ] **Step 1: Toute la suite, dans les deux venvs**

```bash
export GEMMA4_HF_DIR="$HOME/gemma4-hf"
RECURSIVEMAS_REPO=D:/Projets_Info/RecurciveMas/exemple/RecursiveMAS .venv-a4/Scripts/python.exe -m pytest -q
unset GEMMA4_HF_DIR
.venv/Scripts/python.exe -m pytest -q
```

Expected: `433 passed` dans `.venv-a4` ; `390 passed, 9 skipped` dans `.venv`.

- [ ] **Step 2: Relecture du code**

Avec la skill `superpowers:requesting-code-review`, sur le diff depuis `6169882`. Points à faire vérifier en particulier :
- les positions des états de l'émetteur (de `cut − 1` à `cut + 126`) ;
- le décalage d'une position entre les états du récepteur et ses tokens cibles, dans `completion_loss` ;
- le plafonnement des logits ;
- le gel du modèle : aucun gradient dans ses poids ;
- la reprise du lien externe ;
- la règle de la porte, en entiers.

---

### Task 13: Le pod (point d'arrêt : accord de l'utilisateur)

Les tâches 13 à 16 engagent de l'argent. Chaque création ou redémarrage de pod attend l'accord explicite de l'utilisateur sur la carte et le prix horaire.

- [ ] **Step 1: Annoncer le coût et faire recharger le crédit**

Avec les outils MCP RunPod (`get-capacity`, `list-gpu-types`), chercher une **A40 48 Go en Secure Cloud**. Annoncer à l'utilisateur :
- le prix horaire relevé (de 0,49 à 0,59 $/h aux dernières campagnes) ;
- l'estimation, environ **53 h de pod, soit environ 26 à 32 $** :

  | Étape | Durée estimée |
  |---|---|
  | Installation (LM Studio, puis pile bf16 pendant la campagne) | 30 min |
  | Données maîtres, A2 sur LM Studio, seeds 200 à 229 | environ 29 h 30 (durée de la campagne A2) |
  | Essai de la chaîne (`--limit`) | 30 min |
  | Cache des états de l'émetteur (2 500 passes) | environ 1 h |
  | Lien interne (environ 2 200 tours) | environ 1 h |
  | Lien externe (2 passes, environ 4 200 exemples, 6 mesures de validation) | 6 à 8 h |
  | Entropie croisée (432 exemples, 13 conditions et un déroulé de 128 pas par exemple) | environ 2 h 15 |
  | Rejeu de la porte (609 décisions, lots de 16, 37 tokens/s) | environ 12 h |

- le crédit : il restait environ 1,90 $ après le sous-projet 1. L'API ne le donne pas (`get-organization` répond 403) : le demander à l'utilisateur, et lui faire recharger au moins 35 $.

Attendre son accord.

- [ ] **Step 2: Créer le pod**

Mêmes paramètres qu'au plan 1, Task 12, Step 2 :
- **Carte** : A40, Secure Cloud ;
- **Image** : le modèle PyTorch officiel de RunPod, CUDA 12.8 ou plus récent ;
- **Volume** : **80 Go** sur `/workspace` (GGUF 10,8 Go, poids bf16 24 Go, deux venvs, cache des états 2,6 Go, liens et résultats) ;
- **Port** : SSH (22).

Pièges connus :
- le stock change d'une minute à l'autre : revérifier, et redemander l'accord si la carte ou le prix changent ;
- avec `runpodctl` sous Git Bash, préfixer par `MSYS_NO_PATHCONV=1` ;
- l'adresse et le port SSH changent à chaque démarrage : les lire avec `get-pod` (`ssh.direct`).

- [ ] **Step 3: Déployer, installer les deux piles, vérifier LM Studio**

```bash
scripts/pod/deploy.sh <ip> <port>
ssh -p <port> root@<ip> 'setsid nohup bash /workspace/chase_mas/scripts/pod/setup_hf.sh > /workspace/setup_hf.log 2>&1 < /dev/null &'
```

`setup_hf.sh` tourne pendant la campagne : il ne prend le GPU qu'un instant, pour son garde-fou. Il doit avoir fini, sur `pile bf16 prête`, avant la Task 15.

Puis refaire les deux vérifications du plan 1 (Task 13, Step 0), sans lesquelles les données maîtres ne seraient pas un A2 :
1. le moteur de LM Studio est `llama.cpp-linux-x86_64-nvidia-cuda12-avx2@2.41.0`, ou noter celui qui tourne ;
2. la pénalité de répétition par défaut donne l'empreinte de `repeat_penalty` 1,1, et diffère de 1,0. **Sinon, s'arrêter** et en parler à l'utilisateur.

---

### Task 14: Les données maîtres, A2 sur les seeds 200 à 229

- [ ] **Step 1: Lancer la campagne, détachée**

Les options sont celles de la campagne A2 (`results/jalon2_a2.md`). Seules les seeds changent.

```bash
ssh -p <port> root@<ip> bash /workspace/chase_mas/scripts/pod/campaign.sh start a4maitre \
    --arm A2 --max-tokens 5600 --timeout 900 --first-seed 200 --episodes 30 --concurrency 8 \
    --set max_steps=60 size=15 n_loops=1 min_loop_len=6 min_spawn_dist=6 \
    --trace /workspace/results/a4maitre/trace
```

- [ ] **Step 2: Suivre, à la demande**

```bash
ssh -p <port> root@<ip> bash /workspace/chase_mas/scripts/pod/campaign.sh status a4maitre
```

Durée attendue : environ 29 h 30. Ne pas lancer de surveillance en arrière-plan depuis Claude Code : elle serait tuée quand la mémoire du PC manque.

Après les premiers épisodes, contrôler les replis :

```bash
ssh -p <port> root@<ip> 'cat /workspace/results/a4maitre/journal.jsonl | /workspace/venv/bin/python -c "import json,sys; r=[json.loads(l) for l in sys.stdin]; print(len(r), \"épisodes\", sum(x[\"stats\"][\"fallback_count\"] for x in r), \"replis\")"'
```

Expected : de l'ordre de 2,5 % des décisions, comme A2. Si les replis dépassent nettement ce taux, chercher la cause dans `run.log` et la trace avant de continuer.

Une campagne arrêtée (pod gelé, processus tué) reprend avec la même commande `start`.

- [ ] **Step 3: Contrôler les données à la fin**

Quand `status` dit `arrêté` avec 30 épisodes :

```bash
ssh -p <port> root@<ip> 'cd /workspace/chase_mas; /workspace/venv/bin/python -m scripts.a4_data check-reconstruction --trace /workspace/results/a4maitre/trace; /workspace/venv/bin/python -m scripts.a4_data compare --a2 results/jalon2_a2 --master /workspace/results/a4maitre'
```

Expected :
- environ 97 % des tours au compte exact de LM Studio, comme sur A2 ;
- un tableau où les données maîtres ont une pensée moyenne, un taux de replis et un taux de relances du même ordre qu'A2.

C'est le « bonus » de la spec, une preuve d'équivalence non appariée : il est rapporté, pas jugé.

---

### Task 15: La chaîne hors ligne

- [ ] **Step 1: Essai rapide, pour mesurer les durées et attraper une erreur**

Après la fin de `setup_hf.sh` (`tail -n 1 /workspace/setup_hf.log` : `pile bf16 prête`), libérer le GPU de LM Studio, puis faire tourner chaque étape sur quelques exemples, dans un dossier d'essai :

```bash
ssh -p <port> root@<ip> 'export PATH=/root/.lmstudio/bin:$PATH; lms unload --all; nvidia-smi --query-gpu=memory.used --format=csv,noheader'
ssh -p <port> root@<ip> 'cd /workspace/chase_mas; PY=/workspace/venv-a4/bin/python; T=/workspace/results/a4maitre/trace; E=/workspace/results/a4essai; mkdir -p $E; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
  $PY -m scripts.a4_data examples --trace $T --out $E/examples.jsonl && \
  $PY -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1], encoding=\"utf-8\")]; t=sorted((e for e in r[40:] if e[\"split\"]==\"train\"), key=lambda e: -len(e[\"receiver_turn\"][\"thinking\"])); [print(json.dumps(e, ensure_ascii=False)) for e in t[:3]]" $E/examples.jsonl > $E/few.jsonl && \
  head -n 40 $E/examples.jsonl >> $E/few.jsonl && grep "\"split\": \"val\"" $E/examples.jsonl | head -n 8 >> $E/few.jsonl && \
  time $PY -m scripts.a4_data cache --examples $E/few.jsonl --trace $T --out $E/cache && \
  time $PY -m scripts.train_links inner --trace $T --out $E/links --limit 20 && \
  time $PY -m scripts.train_links outer --examples $E/few.jsonl --trace $T --cache $E/cache --links $E/links --limit 8 --epochs 1 --eval-every 8 && \
  time $PY -m scripts.a4_gate ce --examples $E/few.jsonl --trace $T --cache $E/cache --links $E/links --out $E/ce.jsonl --limit 4 && \
  time $PY -m scripts.a4_gate replay --situations results/jalon3_a4_porte/situations.jsonl --links $E/links --out $E/porte.jsonl --limit 2 --concurrency 2' 2>&1 | tail -n 40
```

Expected :
- `nvidia-smi` sous 1 000 MiB après le déchargement ;
- chaque commande se termine sans erreur ;
- les durées permettent d'extrapoler : cache, environ 1,4 s par exemple ; lien interne, environ 1,5 s par tour ; lien externe, environ 5 s par exemple, plus la mesure de validation ; entropie croisée, environ 18 s par exemple (13 conditions et un déroulé de 128 pas) ;
- la mémoire de pointe tient dans la carte (`nvidia-smi` pendant le lien externe : moins de 45 Go). `few.jsonl` commence par les 3 exemples d'entraînement aux réponses les plus longues : `outer --limit 8` les prend, et le pic relevé est celui du pire cas. C'est important, car `train_outer` ne coupe pas un exemple qui manque de mémoire : la reprise rejouerait la même suite et retomberait sur le même exemple ;
- le mini-rejeu de la porte (2 situations, 6 décisions, injection et déroulé en bf16 sur la carte) écrit 6 lignes dans `$E/porte.jsonl`, sans décision perdue.

**Si une extrapolation dépasse nettement le tableau de la Task 13**, la donner à l'utilisateur avant de lancer la chaîne. Pour le lien externe, la molette de la spec (perte limitée aux 1 024 premiers tokens de pensée et à l'appel d'outil) coupe le coût environ de moitié. **Si le lien externe manque de mémoire**, réduire `chunk` dans `completion_loss` (512 → 256) avant toute autre chose.

Effacer ensuite le dossier d'essai : `ssh -p <port> root@<ip> rm -rf /workspace/results/a4essai`.

- [ ] **Step 2: Lancer la chaîne, détachée**

```bash
ssh -p <port> root@<ip> bash /workspace/chase_mas/scripts/pod/job.sh start a4hors bash scripts/pod/a4_offline.sh
```

- [ ] **Step 3: Suivre, étape par étape**

```bash
ssh -p <port> root@<ip> bash /workspace/chase_mas/scripts/pod/job.sh status a4hors
ssh -p <port> root@<ip> 'grep "^===" /workspace/results/a4hors/run.log'
```

Les lignes `===` datent chaque étape. À vérifier en route :
- **le lien interne** : la distance cosinus moyenne (`interne … distance cosinus`) baisse au fil des pas ;
- **le lien externe** : l'entropie croisée d'entraînement baisse, et les lignes `validation à N exemples` donnent la meilleure valeur. Une validation qui monte dès la première mesure veut dire que le lien apprend par cœur : le noter pour le rapport ;
- **l'entropie croisée** : `wc -l /workspace/results/a4/ce.jsonl` atteint 432 ;
- **le rejeu de la porte** : `wc -l /workspace/results/a4/porte.jsonl` atteint 609 (203 × 3). Le fichier `porte.jsonl.meta.json` garde l'empreinte des liens et chaque passage.

Une coupure (pod gelé, processus tué) se reprend avec la même commande `start`. Seul le rejeu est relancé de lui-même : une panne passagère dans le lien externe ou l'entropie croisée arrête la chaîne. Il faut donc passer voir `job.sh status a4hors` régulièrement.

**Ne jamais redéployer pendant un run.** `deploy.sh` efface `/workspace/chase_mas`, puis `setup.sh` recharge LM Studio sur le GPU. Pendant la campagne maître, cela casse des requêtes (replis) ; pendant la chaîne, cela prend environ 10 Go de GPU (manque de mémoire). Un correctif du code ne se déploie qu'avant la campagne, ou entre sa fin et `job.sh start a4hors`.

**Une erreur CUDA persistante.** Le moteur survit à l'erreur, mais chaque requête suivante échoue aussitôt. Ces décisions sont perdues, pas écrites, et le rejeu sort en erreur ; `a4_offline.sh` le relance alors dans un nouveau processus, jusqu'à trois fois. Au-delà, la chaîne s'arrête sur `rejeu incomplet (essai 3)` : lire `run.log` avant de relancer.

---

### Task 16: Rapatriement, rapport, arrêt du pod

- [ ] **Step 1: Rapatrier et vérifier les empreintes**

Les traces et les résultats vont dans le dépôt. Les poids des liens (environ 420 Mo) vont dans `links/a4/` (à ajouter à `.gitignore`) : le plan 3 en aura besoin, et le volume disparaît avec le pod.

Par `tar` à travers `ssh` : avec le protocole SFTP des versions récentes d'OpenSSH, `scp` ne développe pas les accolades d'un chemin distant.

```bash
echo "links/" >> .gitignore
mkdir -p results/jalon3_a4_maitre results/jalon3_a4_porte links/a4
ssh -p <port> root@<ip> 'tar -C /workspace/results/a4maitre -cf - journal.jsonl table.md run.log trace' | tar -C results/jalon3_a4_maitre -xf -
ssh -p <port> root@<ip> 'tar -C /workspace/results/a4 -cf - ce.jsonl ce.jsonl.meta.json porte.jsonl porte.jsonl.meta.json' | tar -C results/jalon3_a4_porte -xf -
ssh -p <port> root@<ip> 'tar -C /workspace/results/a4/links --exclude outer_checkpoint.pt -cf - .' | tar -C links/a4 -xf -
ssh -p <port> root@<ip> cat /workspace/results/a4hors/run.log > results/jalon3_a4_porte/chaine.log
ssh -p <port> root@<ip> cat /workspace/venv-a4/VERSIONS.txt > results/jalon3_a4_porte/VERSIONS.txt
cp links/a4/links.json results/jalon3_a4_porte/links.json
ssh -p <port> root@<ip> 'cd /workspace/results && md5sum a4maitre/journal.jsonl a4/ce.jsonl a4/ce.jsonl.meta.json a4/porte.jsonl a4/links/outer.pt a4/links/inner/adapter.pt'
md5sum results/jalon3_a4_maitre/journal.jsonl results/jalon3_a4_porte/ce.jsonl results/jalon3_a4_porte/ce.jsonl.meta.json results/jalon3_a4_porte/porte.jsonl links/a4/outer.pt links/a4/inner/adapter.pt
```

Expected: les mêmes empreintes, deux à deux.

- [ ] **Step 2: Le rapport**

```bash
.venv-a4/Scripts/python.exe -m scripts.a4_gate report \
  --situations results/jalon3_a4_porte/situations.jsonl --replay results/jalon3_a4_porte/porte.jsonl \
  --ce results/jalon3_a4_porte/ce.jsonl --links links/a4 --master results/jalon3_a4_maitre \
  --out results/jalon3_a4_porte.md
```

Le rapport refuse un rejeu qui ne couvre pas les 609 décisions. S'il le refuse, compléter le rejeu sur le pod encore allumé (relancer `job.sh start a4hors …`), puis refaire le Step 1.

- [ ] **Step 3: Arrêter le pod**

Le pod est arrêté par `pod-action` (`stop`), une fois le rapport produit. Relever le coût (`list-pod-billing`). La suppression, qui efface le volume, revient à l'utilisateur : tout ce qu'il faut au plan 3 est rapatrié.

- [ ] **Step 4: Compléter le rapport à la main**

Ajouter à `results/jalon3_a4_porte.md` une section « Contexte » :
- le pod (identifiant, carte, data center, prix), les dates et durées de chaque étape (lignes `===` de `chaine.log` et `run.log` de la campagne), le coût total ;
- les versions (`VERSIONS.txt`, moteur de LM Studio), la révision du code (`/workspace/chase_mas/REVISION`), l'empreinte des liens ;
- la reconstruction des tours des données maîtres (Task 14, Step 3) ;
- les précisions de ce plan : positions des états de l'émetteur, bornées à la valeur de `message` ; message L(32) de la porte construit par le déroulé latent ; validation d'A4 dans les trois conditions ; tolérance d'un repli isolé ; issues mortes renvoyées au plan 3 ; pénalité de répétition sous T et sous L ;
- l'écart entre entraînement et inférence, lu dans la mesure 1 : R(m) des états lus (L) contre R(m) du déroulé (D). Si D reste loin sous L, le lien interne ne comble pas l'écart du papier : c'est la première piste si la porte échoue, avant le lien dédié ;
- la courbe hors ligne R(m) et ce qu'elle dit du deuxième point (spec : `m = 8` si L(8) reste à 10 points de L(32) au test de comportement du plan 3, sinon 128) ;
- le témoin M : s'il récupère une part non nulle de l'écart, le lien transmet en partie un biais constant ; le dire.

- [ ] **Step 5: Commit**

```bash
git add .gitignore results/jalon3_a4_porte.md results/jalon3_a4_porte/ results/jalon3_a4_maitre/
git commit -m "$(cat <<'EOF'
Jalon 3 (A4) : données maîtres, liens et porte hors ligne

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 6: Mettre à jour la mémoire du projet et annoncer la suite**

Dans la mémoire (`project_jalon3_a4.md`) : le verdict de la porte, l'empreinte et l'emplacement des liens (`links/a4/`), les durées réelles, le coût, l'état du pod.

Suite selon le verdict :
- **porte franchie** : plan 3 (déroulé latent, bras A4, moteur à lots continus, pilote, campagne `m = 32`), avec la skill `superpowers:writing-plans` ;
- **porte non franchie** : lien dédié à `m = 32` (ajouter `--lengths` à `train_links outer`), puis refaire le rejeu de la porte (spec, § Si la porte échoue). S'il échoue encore, rapporter le résultat négatif, sans campagne.
