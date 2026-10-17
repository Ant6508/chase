# Jalon 3, A4 — test d'équivalence de pile : Q6_K contre bf16

**Verdict : la pile bf16 est équivalente à la pile Q6_K.**

Situations : 200 décisions de la campagne A2 (seeds 0 à 29, hors replis de la trace), 60 avec la cible visible et 140 sans, tirées au hasard par `scripts/equivalence.py select` (graine 0). Chacune est rejouée avec son prompt système et son prompt utilisateur exacts, message texte compris, avec les options de la campagne A2 (`max_tokens` 5 600, 2 relances). Gabarit `031f45711a263bdb`.

| | Q6_K (LM Studio) | bf16 (transformers) |
|---|---|---|
| Accord avec le coup de la trace | 92,0 % (184 / 200) | 89,0 % (178 / 200) |
| … cible visible | 98,3 % (59 / 60) | 98,3 % (59 / 60) |
| … cible non visible | 89,3 % (125 / 140) | 85,0 % (119 / 140) |
| Pensée moyenne, situations sans repli des deux côtés (195) (tokens) | 2250 | 2169 |
| … même mesure dans la trace d'A2 | 2218 | |
| Replis | 3 | 2 |
| Décisions relancées | 26 | 14 |
| Appels d'outil lisibles, par tentative | 83,8 % | 91,2 % |
| Latence moyenne | 183 s | 512 s |
| Débit total, réponses retenues (tokens/s) | 75, à 8 en parallèle | 33, par lots de 8 |
| Mémoire GPU de pointe, allouée / réservée | — | 28,9 Go / 29,8 Go |

Accord direct entre les deux rejeux, hors replis : 94,4 % (184 / 195).

Sonde par lots de 16 : 32 situations tirées au hasard, 37 tokens/s, mémoire de pointe 35,5 Go allouée, 36,5 Go réservée.

## La règle, fixée d'avance

| Critère | Seuil | Mesure | Rempli |
|---|---|---|---|
| 1. Accord avec le coup de la trace | au plus 5 points sous Q6_K (92,0 %) | 89,0 % | oui |
| 2. Pensée moyenne, mêmes situations | à ± 15 % de Q6_K | -3,6 % | oui |
| 3. Replis | au plus 6 | 2 | oui |

## Contexte

- **Le pod.**
  - `guoesfacpxmpgf` : A40 48 Go Secure, EU-SE-1, hôte CUDA 13.0 (pilote 580.159.04), 0,59 $/h.
  - Créé le 2026-10-16 à 16h38 UTC, mis en pause le 2026-10-17 vers 01h48 UTC : 9 h 09 de fonctionnement.
  - Coût : environ 5,40 $ (4,92 $ facturés au moment du rapport, la facturation étant en retard).
  - Environ 2 h 15 d'inactivité sont comprises dans ce coût : de 18h35 à 19h51 après le rejeu Q6_K, et de 23h49 à 00h52 après le rejeu bf16, pendant une interruption de la session.
- **Les versions.**
  - LM Studio, avec le moteur `llama.cpp-linux-x86_64-nvidia-cuda12-avx2@2.41.0` : celui d'A2 et d'A3, vérifié avant le rejeu.
  - La pile bf16 : `torch 2.11.0+cu128` et `transformers 5.19.0`.
  - Le code : `d034175`. Le gabarit : `031f45711a263bdb`.
- **Les rejeux** (heures UTC).

  | Rejeu | Horaire | Durée |
  |---|---|---|
  | Q6_K | 16h47 → 18h35 | 1 h 47 |
  | bf16, lots de 8 | 19h51 → 23h49 | 3 h 55 |
  | Sonde, lots de 16 (32 situations) | 00h52 → 01h23 | 31 min |
  | Seul (8 situations) | 01h26 → 01h46 | 20 min |

  La sonde et la mesure seule ont été réduites (de 48 à 32 situations et de 16 à 8) pour tenir le budget.
- **La pénalité de répétition.** Elle a été vérifiée sur le pod avant le rejeu (plan, Task 13, Step 0). La sortie par défaut de LM Studio y est identique à celle de `repeat_penalty` 1,1 et différente de celle de 1,0, comme en local. La pile bf16 la reproduit.
- **L'essai de fumée.** Sur CPU, le vrai modèle bf16 commence bien sa réponse par `<|channel>thought\n` : la pensée est lue.
- **Le critère 3.** La règle tolère un repli isolé quand Q6_K n'en a aucun. Cette tolérance est sans objet ici : Q6_K a 3 replis.
- **Le bruit propre à la pile bf16.**
  - Sur les 8 situations rejouées seules, le coup est celui du rejeu en lot dans les 8 cas, et celui de la trace dans les 8 cas.
  - La pensée, elle, diffère mot pour mot dans les 8 cas.
  - Sur cet échantillon, les arrondis bf16 du calcul par lots changent donc le texte, pas la décision.
- **La latence n'est pas comparable.** Côté bf16, elle inclut la fenêtre de 0,5 s et l'attente du lot statique : chaque requête attend la plus longue de son lot.
- **Les appels lisibles.** Ils sont plus nombreux en bf16 (91,2 % contre 83,8 %). LM Studio rejette par un HTTP 400 « peg-gemma4 » des appels que notre lecteur accepte, d'où aussi moins de relances côté bf16 (14 contre 26).
- **Les logits.** Ils sont en bf16 côté transformers et en f32 côté llama.cpp. C'est une source d'écart de plus, plus petite que le bruit du Q6_K.
- **Le débit.**
  - **Les chiffres.** 33 tokens/s retenus par lots de 8, 37 par lots de 16 et 14 seul, contre 75 pour LM Studio. Les tokens des tentatives relancées ne sont pas comptés, ce qui sous-estime le débit d'environ 25 à 30 % des deux côtés. Un pas dure environ 170 ms pour un lot de 8, et 72 ms seul.
  - **Pour le plan 2.** Le débit est sous le seuil de 60 tokens/s : les données maîtres seront générées sur LM Studio, avec reconstruction des tours (spec, § Les données maîtres).
  - **Ce qui le limite.** C'est le lot statique : chaque lot dure autant que sa plus longue réponse, et doubler la taille des lots ne fait gagner que 12 %. Lancer en parallèle les deux appels d'un pas (point ouvert de la spec) ne suffirait donc pas.
  - **Pour la campagne A4.** À ce débit, une campagne d'environ 2 700 décisions de près de 2 500 tokens de pensée durerait environ 55 h. Elle demandera un moteur à lots continus, à concevoir dans le plan 3.
- **La mémoire GPU.** 28,9 Go au plus par lots de 8 et 35,5 Go par lots de 16, sous les 46 Go de l'A40.
- **La puissance de la règle.** Sur 200 décisions, deux piles identiques échouent au critère 3 dans 13 à 18 % des cas quand les replis sont rares, et au critère 1 dans environ 5 % des cas. Ici, les trois critères sont remplis avec marge.

## Suite

La pile bf16 est équivalente : on passe au plan 2 (données maîtres A2 sur les seeds 200 à 229, liens, porte hors ligne). Le débit mesuré y change un point : les données maîtres seront générées sur LM Studio.
