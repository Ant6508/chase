# Jalon 3, A4 — porte hors ligne

**Verdict : la porte n’est pas franchie.** On entraîne un lien dédié à m = 32, sans tirage de longueur, puis on refait le test (spec A4, § Si la porte échoue).

Liens `408b50d365e0ca4c`. Situations : les 203 décisions de la campagne A2 (seeds 0 à 29) où seul le coéquipier voyait la cible au pas précédent, rejouées sur la pile bf16 sous trois conditions, en appels entrelacés, avec la validation d'A4.

## Mesure 2 : le comportement (la règle)

| | T (JSON d'A2) | N (aucun message) | L(32) |
|---|---|---|---|
| Coups qui rapprochent de la cible vue | 88,7 % (180 / 203) | 74,4 % (151 / 203) | 65,5 % (133 / 203) |
| Replis | 0 | 0 | 3 |
| Pensée moyenne (tokens) | 2552 | 2308 | 2482 |

Dans la campagne A2, ces situations rapprochaient 91,6 % (186 / 203). Discordances entre L(32) et N : 10 situations où seul L rapproche, 28 où seul N rapproche. La pensée moyenne porte sur toutes les décisions, replis compris.

| Critère | Seuil | Mesure | Rempli |
|---|---|---|---|
| 1. L(32) rapproche plus souvent que N | McNemar exact, p < 0,05 | 65,5 % (133 / 203) contre 74,4 % (151 / 203), p = 0,0051 | non |
| 2. L(32) à 10 points au plus sous T | au moins 78,7 % | 65,5 % | non |
| 3. Replis sous L(32) | moins de 5 % des situations et au plus 1 | 3 | non |

## Mesure 1 : l'entropie croisée (diagnostic)

630 exemples de validation des données maîtres (seeds 224 à 229), 1780880 tokens de réponse. Entropie croisée par token de la réponse du maître ; R est la part de l'écart entre N et T récupérée.

| Condition | Entropie croisée | R |
|---|---|---|
| T | 0,1877 | — |
| N | 0,2349 | — |
| M32 | 0,2153 | 41,4 % |

L(m) : les états lus en teacher forcing, ceux de l'entraînement du lien externe, bornés à la valeur du message : un exemple dont la valeur est courte en a moins de m. D(m) : le déroulé latent de la campagne, toujours m vecteurs. L'écart entre les deux est celui entre l'entraînement et l'inférence.

| m | L(m) : entropie croisée | L(m) : R | D(m) : entropie croisée | D(m) : R | Exemples où L(m) a moins de m vecteurs |
|---|---|---|---|---|---|
| 8 | 0,2159 | 40,3 % | 0,2159 | 40,2 % | 0 |
| 16 | 0,2155 | 41,1 % | 0,2155 | 41,2 % | 0 |
| 32 | 0,2152 | 41,6 % | 0,2152 | 41,6 % | 0 |
| 64 | 0,2150 | 42,1 % | 0,2151 | 41,9 % | 151 |
| 128 | 0,2148 | 42,4 % | 0,2150 | 42,1 % | 170 |

## Les liens

- Lien interne : distance cosinus de validation (1 − cos) 0,0640.
- Lien externe : meilleure entropie croisée de validation (m = 32) 0,2152, après 3444 exemples.

## Les données maîtres, comparées à A2 (non apparié)

| | A2 | Données maîtres |
|---|---|---|
| Captures | 18 / 30 | 19 / 30 |
| Décisions | 2732 | 2542 |
| Replis | 68 (2,5 %) | 66 (2,6 %) |
| Décisions relancées | 443 (16,2 %) | 445 (17,5 %) |
| Pensée moyenne (tokens) | 2455 | 2652 |
| Positions par message | 138 | 154 |

## Contexte

- **Pod** : `8rhneaewu1s3w9`, NVIDIA A40 Secure (CA-MTL-1 ; EU-SE-1 n'avait plus de stock à la création), 0,59 $/h plus le stockage, volume de 80 Go. Créé le 2026-12-04 à 15h26 UTC, arrêté le 2026-12-06 vers 18h12 UTC (environ 50 h 45). Coût total : **30,68 $** (solde passé de 36,73 $ à 6,05 $). Le pod est arrêté mais pas supprimé : son volume coûte encore 0,022 $/h.
- **Code** : révision `1456a71` (fichier `results/jalon3_a4_porte/REVISION.txt`). Pile bf16 : torch 2.11.0+cu128, CUDA 12.8, transformers 5.19.0 (`VERSIONS.txt`).
- **Données maîtres** (A2 sur les seeds 200 à 229, LM Studio headless) : lancées le 2026-12-04 vers 15h34 UTC, finies le 2026-12-05 à 11h37 UTC (environ 20 h). Moteur LM Studio `llama.cpp-linux-x86_64-nvidia-cuda12-avx2` **2.84.0**, alors qu'A2 tournait sur 2.41.0, qui n'est plus téléchargeable. Pénalité de répétition par défaut (1,1) vérifiée.
- **Reconstruction des tours** : 91,3 % au compte exact de LM Studio, contre 97,4 % dans A2. 155 tours sont à −1 token (36 dans A2). La cause est impossible à établir, car la trace ne garde pas les tokens générés ; c'est probablement le changement de moteur. Ces tours sont plutôt courts, et l'écart est jugé négligeable.
- **Chaîne hors ligne** (`scripts/pod/a4_offline.sh`, journal `chaine.log`), du 2026-12-05 à 12h04 UTC au 2026-12-06 à 17h39 UTC (29 h 35) : exemples et cache des états 1 h 20, lien interne 1 h 11, lien externe 11 h 08, entropie croisée 6 h 31, rejeu de la porte 9 h 25 (609 décisions, aucune perdue, 1 607 315 tokens de complétion). Le lien externe a été entraîné avec la perte sur toute la réponse, sans la limiter aux 1 024 premiers tokens de pensée (décision de l'utilisateur).
- **Précisions du plan** : les états de l'émetteur sont pris sur la plage bornée à la valeur de `message` (au plus 128) ; à la porte, L(32) est construit par le déroulé latent (cache KV), comme il le serait en campagne.

### Lecture

- **L contre D** : l'écart entre l'entraînement (états lus) et l'inférence (déroulé latent) est nul à toutes les longueurs. Le déroulé n'est pas en cause.
- **R(m) est plat** (40 à 42 % de m = 8 à m = 128), et **le témoin M32, le latent d'une autre situation, récupère autant que L32** (41,4 % contre 41,6 % ; L32 est meilleur que M32 sur 351 exemples sur 630, avec un écart moyen de 0,0001). Le lien transmet donc un biais constant (« une réponse avec message ressemble à ceci ») et presque aucun contenu propre à la situation.
- **Au comportement, L(32) fait significativement moins bien que N** (65,5 % contre 74,4 %, 10 discordances contre 28, p = 0,0051). Le message latent ne renseigne pas le récepteur, il le perturbe. T reste nettement au-dessus de N (+14,3 points) : les situations testent bien quelque chose que le texte transmet.
- Comme le problème est le contenu et non la longueur, l'essai de rattrapage prévu par la spec (lien dédié à m = 32, sans tirage de longueur) a peu de chances de franchir la porte. Le choix entre ce rattrapage et le rapport du résultat négatif reste à faire.

## Conclusion : A4 est clos sur un résultat négatif

**Décision de l'utilisateur (2026-12-06)** : on ne fait pas le rattrapage prévu par la spec (lien dédié à m = 32), et on ne lance pas de campagne A4 (plan 3). Le pod a été supprimé ; les liens entraînés sont conservés en local dans `links/a4`, ignoré par git.

### Ce que le message latent fait au récepteur

Sous L, le récepteur **invente un message de son coéquipier** : sa réflexion recopie un JSON au bon format (« Teammate's message: `{"moi":"C5a.6","cible":null,"candidates":{…}}` »), mais au contenu fabriqué ; quelques réflexions le disent « illisible ». Voici le premier champ `"cible"` écrit dans chaque réflexion. Le comptage se fait par motif, donc il est approximatif : il peut parfois attraper le brouillon du message que le récepteur va lui-même envoyer.

| | Cible donnée | `"cible": null` | Pas de champ cible écrit |
|---|---|---|---|
| T | 57 | 6 | 140 |
| L(32) | 0 | 68 | 135 |
| N | 0 | 31 | 172 |

Dans ces 203 situations, le coéquipier voyait pourtant la cible. Le lien a appris la forme d'un message, pas son contenu, ce qui concorde avec le témoin M à l'entropie croisée. C'est pire que pas de message du tout : sous N, le récepteur se sait sans information ; sous L, il croit en avoir une, fausse. D'où L(32) significativement sous N.

### Part de nos choix et part du cadre

- **Nos choix** :
  - la perte (l'entropie croisée sur toute la réponse du maître, environ 2 500 tokens de pensée) laissait un raccourci : apprendre le style d'une réponse avec message. Aucun terme ne l'interdisait (un terme contrastif L contre M, ou une perte centrée sur le champ `cible`, l'aurait fait) ;
  - environ 2 000 exemples d'entraînement, vus moins de deux fois ;
  - aucune sonde intermédiaire pour dire où l'information se perd (émetteur, lien ou récepteur).
- **Le cadre** : RecursiveMAS fait collaborer des agents qui partagent la même entrée et s'échangent du raisonnement. Ici l'information est asymétrique : le message doit porter un fait discret et privé, la case de la cible, que le texte transmet en quelques tokens.
- **Portée pour le projet** : même un canal latent réussi aurait peu déplacé la courbe coût × performance. Le coût d'une décision est dominé par la pensée (environ 2 300 à 2 650 tokens), pas par le message (22 tokens pour A3, environ 140 pour A2). Et les captures dépendent peu de la communication (A1bis 16/30, A2 18/30, A3 16/30), le goulot étant la phase de capture.
