# Jalon 3, bras A4 — RecursiveMAS, canal latent distillé du canal JSON d'A2

Date : 2026-10-15
Statut : validé section par section avec l'utilisateur le 2026-10-15, à relire avant les plans.
Construit sur les specs d'A2 (`docs/superpowers/specs/2026-09-29-jalon2-a2-design.md`) et d'A3
(`docs/superpowers/specs/2026-10-08-jalon2-a3-design.md`), et sur la note de préparation
[`results/jalon3_recursivemas_gemma4.md`](../../../results/jalon3_recursivemas_gemma4.md). Tout ce
qui n'est pas redit ici reste valable.

## Contexte

Le jalon 2 est terminé. Les bras texte sont rapportés dans [`results/jalon2_a2.md`](../../../results/jalon2_a2.md),
[`results/jalon2_a2p.md`](../../../results/jalon2_a2p.md) et [`results/jalon2_a3.md`](../../../results/jalon2_a3.md).

| Bras | Captures sur 30 | Confinement à T | Positions par message | Pensée par décision |
|---|---|---|---|---|
| A1bis, témoin sans message | 19 | 0,118 | 0 | 492 tokens |
| A2, JSON non contraint | 18 | 0,059 | 138 | 2 455 tokens |
| A2', A2 avec consigne d'usage | 15 | 0,085 | 119 | 2 344 tokens |
| A3, JSON minimal borné | 16 | 0,127 | 22 | 1 179 tokens |
| R2 / P2, plafonds mécaniques | 25 / 27 | 0,029 / 0,030 | — | — |

- **Le canal texte ne change pas les captures.** Aucun bras à canal ne se distingue d'A1bis.
- **Il est pourtant utilisé.** Avec A2, le récepteur rejoint la cible vue par son coéquipier
  92 % du temps (186 situations sur 203), contre 63 % pour A1bis. Les deux poursuivants s'écartent
  en exploration. A2 perd la cible dans 2 seeds, contre 5 pour A1bis et A3.
- **A2 n'exploite pas l'information négative** (les lieux vus vides), faute de consigne d'usage.
- **Le goulot est la phase de capture**, qui est une question de décision et pas de canal.

Le rapport A3 reformule la question d'A4 : le latent porte-t-il, à budget égal, ce que le texte
minimal perd ?

## Ce que fait RecursiveMAS, lu dans le code

Clone local du dépôt [RecursiveMAS/RecursiveMAS](https://github.com/RecursiveMAS/RecursiveMAS),
commit `38f7da4` (la note de préparation lisait `cbfcaab`). Fichiers : `train/model.py`,
`train/outer/sequential.py`, `train/outer/common.py`, `inference/inference_utils/inference_mas.py`.

**À l'entraînement.**
- **Le message** est la suite des états cachés de dernière couche de l'émetteur sur les tokens de
  son propre texte de réponse, rejoué en teacher forcing. Il passe par le lien interne de
  l'émetteur, puis par le lien externe. `trim_latent` en garde **les `max_latent_tokens` premiers**
  (80 par défaut). Le résultat remplace un marqueur d'emplacement dans le prompt du récepteur.
- **Le récepteur** est lui aussi rejoué en teacher forcing sur un texte de réponse cible. La perte
  est l'entropie croisée sur ce texte.
- **Seuls les liens externes sont entraînés** dans cette boucle. Les liens internes ont été
  entraînés avant, puis gelés ; le gradient les traverse.
- **Le lien interne** s'entraîne seul, modèle gelé : il transforme l'état caché d'une position
  en plongement du token suivant (perte cosinus, plus 0,1 de MSE).
- **Les textes cibles** viennent des jeux de données du papier (plan, plan révisé, réponse).

**À l'inférence.** L'émetteur n'écrit aucun texte. `autoregressive_latent_rollout` fait `m` pas
latents depuis la fin de son prompt : l'état caché de la dernière position passe par le lien
interne et devient l'entrée suivante. Les `m` états, passés par le lien interne puis par le lien
externe, forment le message. Le dépôt refait une passe complète à chaque pas, sans cache KV. Les
réglages publiés prennent `latent_length` entre 16 et 64.

## Décisions prises avec l'utilisateur (2026-10-15)

1. **Cible d'entraînement : distiller le canal texte.** Le récepteur apprend à produire, avec le
   message latent, la réponse qu'il avait produite avec le message texte. La politique de décision
   reste celle du LLM gelé : seul le canal change (SPEC, § 3). La supervision par la tâche (le coup
   de R2) est écartée, parce que le lien apprendrait à dicter le coup plutôt qu'à transmettre
   l'information.
2. **Bras maître : A2.** C'est le bras JSON de référence de la SPEC (« pas estropié »), sans
   consigne de stratégie, et c'est lui qui porte l'ensemble candidat.
3. **« Même modèle de base » : un test d'équivalence de pile.** On ne rejoue une campagne témoin
   en bf16 que si le test échoue.
4. **Longueurs latentes : une campagne à `m = 32` d'abord.** C'est le budget égal avec A3. Le
   deuxième point est choisi ensuite, par une règle fixée ici.
5. **Pile : un moteur `transformers` dans le processus**, qui regroupe en lots les appels des
   threads des parties. Pas de serveur HTTP, pas de vLLM.
6. **Découpage : une spec, trois sous-projets** (pile, liens, jeu), avec un plan d'implémentation
   par sous-projet et une porte à la fin de chacun.

## Objectif

Produire les points latents de la courbe de Pareto de la SPEC (§ 3) :
- en abscisse, `m` positions par message dans le contexte du récepteur, contre 22 pour A3 et 138
  pour A2 ;
- en ordonnée, le confinement à T (métrique principale) et les captures ;
- à politique de décision identique : même modèle gelé, même prompt et même outil qu'A2, même
  perception, croyance de R1.

## Non-objectifs

- **La supervision par la tâche.** Pas de coup de R2 ou de P2 comme cible (décision 1).
- **La phase de capture.** C'est une question de décision, hors du périmètre du canal.
- **La sonde linéaire du jalon 4.** Les latents émis sont seulement gardés pour elle.
- **Le bras A0** (un agent solo pour les deux poursuivants).
- **Toucher aux bras joués.** Les prompts, outils, empreintes et journaux d'A1 à A3 ne changent pas.
- **Les règles du jeu, la croyance, la cible et le profil.** Le jalon 1 est figé.
- **Une consigne de stratégie** dans les prompts.

## Le protocole d'un pas

### Ce qui ne change pas par rapport à A2

- Le prompt système et l'outil `move` d'A2, mot pour mot, avec leur empreinte.
- La perception, la croyance individuelle de R1, le délai d'un pas : un message émis au pas `t`
  est lu au pas `t+1`, par le seul coéquipier.
- La pensée activée, `max_tokens` à 5 600, température 0, 2 relances.
- La pénalité de répétition de 1,1 que LM Studio applique par défaut, même à température 0, sur les
  64 derniers tokens. Constat du 2026-10-16 : sur gemma-4-12b, la sortie par défaut est identique à
  celle de `repeat_penalty` 1,1, et différente de celle de 1,0. Toutes les campagnes du jalon 2 ont
  donc décodé avec cette pénalité ; la pile bf16 la reproduit.
- Le profil réduit (`max_steps=60 size=15 n_loops=1 min_loop_len=6 min_spawn_dist=6`) et les
  seeds 0 à 29.

### L'émetteur

1. Il génère son tour comme en A2 : la pensée, puis l'appel `move` complet, message texte compris.
2. Le harnais lit `direction` dans cet appel. C'est le coup joué.
3. Le harnais coupe la séquence **juste avant le premier token de la valeur de `message`**, dans
   la syntaxe native d'appel d'outil de Gemma 4. Il déroule `m` pas latents depuis ce préfixe :
   état caché de la dernière position, puis lien interne, puis entrée suivante.
4. Les `m` états passent par le lien interne puis par le lien externe, et partent dans la boîte
   d'envoi.

**Le message texte n'est jamais transmis.** Il est gardé dans la trace, décodé, comme diagnostic :
c'est « ce que l'émetteur aurait dit ». Il donne des paires (latent, texte) alignées pour la sonde
du jalon 4, et il sert au rapport pour savoir ce que l'émetteur savait. Il coûte environ 140
tokens générés pour rien, soit 5 % du tour ; ce coût est compté et rapporté à part.

**Pourquoi couper là.**
- **Le même contexte qu'à l'entraînement.** À l'entraînement, le message est fait des états
  cachés sur les tokens de cette valeur ; à l'inférence, le déroulé part du même préfixe.
- **L'ordre des arguments.** Dans les traces d'A2, l'appel écrit `direction`, puis `message`, puis
  `reasoning` dans 2 661 cas sur 2 669 lisibles. Le préfixe contient donc la pensée et le coup.
- **L'équivalent exact du champ que le latent remplace.**

### Le récepteur

Son prompt utilisateur est celui d'A2 : la perception, puis `message_block`, c'est-à-dire l'en-tête
du message suivi du message reçu. Les `m` vecteurs prennent la place du JSON, à l'endroit que
`message_block` documente déjà pour A4. Au premier pas, ou après un repli du coéquipier, il lit
« Aucun message reçu. », comme en A2. Il pense ensuite et joue comme en A2.

### La validation

Il n'y a plus de schéma de message à valider : un latent ne peut pas être mal formé. Une
tentative est invalide si :
- elle n'a pas d'appel d'outil lisible, ou pas de `direction` valide ;
- son appel n'a pas d'argument `message` : le déroulé n'aurait pas de point de départ.

Après 2 relances, l'agent joue `STAY` sans message, `fallback=True`, et son coéquipier lit
« Aucun message reçu. ».

### La mesure

- `message_tokens = m` pour chaque message émis : c'est le nombre de positions occupées dans le
  contexte du récepteur, l'unité de la SPEC (§ 3).
- `thinking_tokens` compte la pensée, comme avant.
- `discarded_message_tokens`, un nouveau compteur, relève les tokens du message texte généré puis
  jeté.

## Sous-projet 1 : la pile bf16 et le test d'équivalence

### La pile

- **Le modèle.** `google/gemma-4-12B-it` en bf16, une seule copie gelée, partagée par les deux
  poursuivants. `transformers` 5.10 ou plus (5.19.0 épinglé par le plan du sous-projet 1).
- **Le décodage de LM Studio.** Le gabarit de chat du GGUF qu'utilisait LM Studio, pensée activée,
  et la pénalité de répétition de llama.cpp (1,1 sur les 64 derniers tokens, prompt compris), puis
  le choix glouton.
- **Le correctif du gabarit.** Le texte complet d'un tour est le prompt de génération, plus la
  réponse, plus la fin de tour (note de préparation, § Compatibilité). Sans lui, les tokens de
  réponse sont mal repérés.
- **Le moteur.** Il regroupe en lots les requêtes concurrentes des threads des parties, génère à
  partir de vecteurs d'entrée (pour pouvoir injecter un message), et fait le déroulé latent avec un
  cache KV.
- **Le GPU.** Une A40 48 Go, la carte d'A2 et d'A3, pour tout ce qui touche au jeu : le test
  d'équivalence, les données maîtres et la campagne. L'entraînement des liens peut passer sur une
  autre carte de 48 Go ou plus si l'A40 manque en stock.

### Le test d'équivalence

**Les situations.** Environ 200 décisions tirées au hasard des traces de la campagne A2 (seeds 0
à 29), réparties entre l'exploration et la poursuite. Chacune est rejouée avec son prompt système
et son prompt utilisateur exacts, message texte compris : c'est la condition d'A2.

**Deux rejeux, sur le même pod A40, l'un après l'autre.**
- **Q6_K** : LM Studio, la pile d'A2. Il mesure le bruit propre de cette pile (à température 0,
  le serveur n'est pas déterministe sous créneaux parallèles ; le chiffre d'A1v3, 23 sur 24, est
  trop mince).
- **bf16** : la nouvelle pile.

**La règle, fixée d'avance.** La pile bf16 est déclarée équivalente si les trois conditions sont
réunies :
1. son taux d'accord avec le coup de la trace n'est pas inférieur de plus de 5 points à celui du
   rejeu Q6_K ;
2. sa pensée moyenne reste à ± 15 % de celle du rejeu Q6_K, sur les mêmes situations ;
3. son taux de replis ne dépasse pas le double de celui du rejeu Q6_K.

Sinon, on joue une campagne témoin A2 en bf16 sur les seeds 0 à 29 avant d'aller plus loin
(environ 30 h et 15 à 18 $).

**Ce que le test mesure en plus.**
- **Le débit total**, avec 8 puis 16 séquences par lot. En dessous d'environ 60 tokens/s, les
  données maîtres sont générées sur LM Studio, avec reconstruction des tours (sous-projet 2).
- **La mémoire de pointe.**
- **Le taux d'appels d'outil lus correctement.**

## Sous-projet 2 : les données, les liens et la porte hors ligne

### Les données maîtres

- **Le jeu.** A2 rejoué tel quel sur les **seeds 200 à 229**, avec les options de la campagne A2.
  Ces seeds n'ont servi ni aux campagnes (0 à 29), ni aux situations témoins (30 à 129). On
  n'apprend donc pas sur les cartes d'évaluation.
- **La pile.** La pile bf16, une fois le test d'équivalence passé : les tokens générés sont alors
  connus exactement, sans reconstruction. Si son débit est trop faible, on se replie sur LM Studio,
  et les tours sont reconstruits avec le gabarit de chat à partir de la pensée et des arguments
  décodés (mise en garde de la spec A2, § Points ouverts).
- **Un exemple** est une paire : le tour de l'émetteur au pas `t`, et la réponse complète du
  récepteur au pas `t+1`, qui avait reçu le message texte de ce tour. On en attend environ 2 600.
- **Le découpage se fait par seed** : 24 seeds pour l'entraînement, 6 pour la validation.
- **Un bonus.** Ce jeu est aussi un A2 en bf16 sur d'autres seeds. Ses agrégats (captures,
  pensée, relances) sont comparés à ceux d'A2 en Q6_K : une preuve d'équivalence de plus, non
  appariée.

### Le lien interne

- **Un seul, partagé**, puisque les deux poursuivants sont symétriques et ont le même modèle.
- **Type** `ln_res_adapter` (« 2layer_ln_res » dans le dépôt), comme dans le papier.
- **Perte.** Cosinus, plus 0,1 de MSE, entre l'état caché d'une position et le plongement du token
  suivant.
- **Données.** Les complétions entières des données maîtres, pensée et appel d'outil compris, sur
  les seeds d'entraînement.
- Il est ensuite gelé ; le gradient du lien externe le traverse.

### Le lien externe

- **Un seul, partagé.** Type `outer_ln_res_adapter`, de 3 840 à 7 680 puis 3 840, plus le résiduel :
  environ 74 M de paramètres.
- **Perte.** Entropie croisée sur la complétion entière du récepteur au pas `t+1` (pensée et appel
  d'outil), en teacher forcing. Dans son prompt, le JSON reçu est remplacé par les `m` vecteurs.
- **Les états de l'émetteur sont calculés une seule fois** et mis en cache : les états de dernière
  couche sur les 128 premiers tokens de la valeur de `message`, dans le contexte du tour de
  l'émetteur. L'émetteur est gelé et le gradient ne le traverse pas, donc le résultat est le même
  qu'en le recalculant. Chaque pas d'entraînement ne fait ensuite passer que le récepteur.
- **Longueur.** `m` est tiré à chaque exemple parmi 8, 16, 32, 64 et 128 ; on garde les `m`
  premiers états, comme `trim_latent`. Un seul lien sert ainsi à tout le balayage hors ligne. Les
  messages d'A2 font de 31 à 258 tokens (médiane 167) : à `m = 32`, la troncature coupe donc
  presque toujours dans `candidates`. Les états gardés voient pourtant tout le contexte de
  l'émetteur, y compris la pensée où il rédige ses `candidates` : le lien peut apprendre à en
  extraire ce qui sert au récepteur.
- **Le choix du lien.** Arrêt anticipé sur l'entropie croisée des 6 seeds de validation, à
  `m = 32`.
- **Réglages.** Ceux du dépôt par défaut, sauf mention contraire dans le plan.

**Coût estimé.** Environ 1 h pour le cache, 1 à 2 h pour le lien interne et 8 h pour le lien
externe (2 passes sur environ 2 100 exemples de 4 400 tokens, avec checkpointing et entropie
croisée calculée par morceaux). Soit environ 11 h d'A40, 6 à 7 $. **Molette, si c'est trop cher :**
limiter la perte aux 1 024 premiers tokens de pensée et à l'appel d'outil, ce qui coupe le coût
environ de moitié.

### La porte hors ligne

On compare quatre conditions sur les mêmes situations, chez le récepteur :
- **T** : le message texte d'origine, le JSON d'A2 ;
- **N** : aucun message (« Aucun message reçu. ») ;
- **L(m)** : le message latent, calculé depuis le tour de l'émetteur ;
- **M** : le latent d'une autre situation tirée au hasard. Ce témoin vérifie que le lien transmet
  le contenu du message, et pas un biais constant.

**Mesure 1 : l'entropie croisée, sans génération.**
- La perte de la complétion du maître sous chaque condition, sur les 6 seeds de validation.
- L'indicateur est la part de l'écart récupérée : `R(m) = (CE_N − CE_L(m)) / (CE_N − CE_T)`, pour
  `m` = 8, 16, 32, 64 et 128, et pour M à `m = 32`.
- C'est la courbe de Pareto hors ligne. **Elle ne compte pas dans la porte** : elle sert de
  diagnostic et aide à choisir le deuxième point.

**Mesure 2 : le comportement, avec génération.**
- **Les situations.** Les 203 situations de la campagne A2 (seeds 0 à 29) où seul le coéquipier
  voit la cible ; A2 y rapproche de la cible 91,6 % du temps, A1bis 63,3 %. Le tour de l'émetteur au
  pas précédent est reconstruit avec le gabarit de chat, à partir de la pensée et des arguments
  décodés de la trace. On n'entraîne pas sur ces seeds : il n'y a pas de fuite.
- **Ce qu'on mesure.** La part des coups qui rapprochent de la cible, sous T, N et L(32). Les trois
  conditions sont générées sur la pile bf16, en appels entrelacés : la règle compare L(32) à T
  rejoué, pas aux 91,6 % de la campagne.
- **Pour information seulement**, les issues mortes quand seuls les lieux vus vides les écartent.
  A2 n'exploitait pas cette information : la distillation ne peut pas la donner à A4.
- **Coût.** Environ 3 × 203 × 2 700 tokens, soit 2 à 3 h de pod.

**La règle, fixée d'avance.** La campagne `m = 32` est lancée si les trois conditions sont réunies :
1. L(32) rapproche de la cible plus souvent que N, de façon significative (McNemar exact,
   bilatéral, p < 0,05) ;
2. L(32) reste à 10 points au plus sous T ;
3. les replis sous L(32) restent sous 5 % des situations, et ne dépassent pas le double de ceux de
   T : l'injection ne casse pas le format des réponses.

**Si la porte échoue :**
1. on entraîne un lien dédié à `m = 32` (sans tirage de longueur), puis on refait le test ;
2. s'il échoue encore, on rapporte le résultat négatif (le lien n'apprend pas à transmettre ce que
   le texte transmettait), sans campagne.

## Sous-projet 3 : le bras A4 en jeu

### Le pilote

Seeds 0 à 7, 8 parties en parallèle, mêmes options que la campagne. On surveille les replis et
leurs causes, la pensée par décision, les réponses coupées, les tokens jetés et la latence.
**Règle fixée d'avance :** on s'arrête et on cherche la cause si plus de 5 % des décisions finissent
en repli. Sinon, on enchaîne.

### La campagne

```bash
campaign.sh start a4m32 --arm A4 --backend transformers --links /workspace/links/a4 \
    --latent-length 32 --max-tokens 5600 --timeout 900 --first-seed 0 --episodes 30 \
    --concurrency 8 --set max_steps=60 size=15 n_loops=1 min_loop_len=6 min_spawn_dist=6 \
    --trace /workspace/results/a4m32/trace
```

- La même commande reprend le journal du pilote. Le journal enregistre l'empreinte des poids des
  liens et `m` ; la reprise refuse un journal écrit avec d'autres liens ou une autre longueur.
- Exécution détachée sur le pod, surveillance par `campaign.sh status`.
- À la fin : rapatrier dans `results/jalon3_a4m32/`, vérifier les MD5, mettre le pod en pause.

### Le deuxième point

Choisi après la campagne `m = 32`, par un test de comportement à `m = 8` et `m = 128` sur les 203
situations de la porte :
- si L(8) reste à 10 points au plus de L(32), le deuxième point est **`m = 8`**, moins cher qu'A3 ;
- sinon, c'est **`m = 128`**, à budget égal avec A2.

Même pilote, même campagne, même rapport.

### Le rapport `results/jalon3_a4.md`

- **Le tableau.** R0, R1, R2, P2, P3, A1bis, A2, A2', A3 et A4 : confinement à T (métrique
  principale), confinement moyen, captures avec leur IC à 95 %, médiane des pas jusqu'à la capture.
- **Les comparaisons appariées** (McNemar exact, `scripts/compare_arms.py`) :
  - **A4 contre A2** : même récepteur, même prompt, canal latent au lieu du texte (comparaison
    principale) ;
  - **A4 contre A3** : à budget égal, 32 positions contre 22 ;
  - A4 contre A1bis, R2 et P2.
- **La courbe de Pareto.** Les points texte (A1bis, A3, A2', A2) et les points latents, avec la
  courbe hors ligne `R(m)`.
- **L'usage du message**, mesures (a) à (d) des rapports précédents (`msg_usage.py`). Le message
  texte jeté sert de « ce que l'émetteur savait ».
- **Le test d'équivalence et la comparaison non appariée** des données maîtres avec A2.
- **Les coûts.** Positions, pensée, tokens jetés, relances, latence, temps mural, dollars, et le
  coût de l'entraînement.
- **La revendication**, ci-dessous.

## La revendication

- **Ce qu'A4 ne montre pas** : que des agents découvrent quoi se dire. Le lien est appris à imiter
  le canal JSON d'A2, un protocole conçu par nous (SPEC, § 3).
- **Ce qu'A4 montre, ou non** : à politique de décision identique (modèle gelé, prompt d'A2), un
  canal latent de `m` positions transporte-t-il ce que le JSON transportait à 138 positions ?
- **Ce que la distillation implique.** A4 est plafonné par A2 : un gain de captures sur A2 n'est
  pas attendu. Le gain attendu est en positions, à comportement égal. A2 ne se servait pas de
  l'information négative : A4 ne s'en servira pas non plus.
- **L'écart avec le papier.** Le papier supervise ses liens par la tâche, sur ses propres jeux de
  données. Ici, la cible est la réponse d'un bras texte, et le schéma à deux agents symétriques qui
  échangent à chaque pas est propre au projet.

## Architecture du code

Branche `jalon3-a4`. Dépendance optionnelle `requirements-a4.txt` (torch, `transformers` 5.10 ou
plus, safetensors). Le reste du projet n'en dépend pas.

| Module | Rôle |
|---|---|
| `chase/llm/gemma_format.py` (nouveau) | Rendu d'un tour avec le gabarit de chat, correctif compris. Lecture de la pensée et de l'appel d'outil natif de Gemma 4. Position du premier token de la valeur de `message`. |
| `chase/llm/hf_engine.py` (nouveau) | Chargement d'une copie bf16. Lots formés à la volée entre les threads. Génération à partir de vecteurs d'entrée. Déroulé latent avec cache KV. Coupe un lot en deux et le rejoue en cas de manque de mémoire GPU. |
| `chase/llm/hf_client.py` (nouveau) | `TransformersClient`. `decide(...)` respecte le protocole `LLMClient` actuel (rejeux texte, données maîtres). `decide_latent(system, user, latent_in)` renvoie le résultat et `latent_out`. |
| `chase/llm/links.py` (nouveau) | Liens interne et externe. Classes réécrites, mais noms de poids identiques à ceux du dépôt (`Adapter`, `CrossModelAdapter`), pour rester chargeables par son code. On ne dépend ni de son `transformers` épinglé à 5.3.0, ni de ses schémas à 3 agents. |
| `chase/llm/prompts.py` | `"A4"` dans `ARMS`, avec le prompt et l'outil d'A2. `message_block` gagne une variante qui place le marqueur d'emplacement. |
| `chase/llm/policy.py` | En A4, la boîte de réception contient un tenseur `m × 3840` ou rien. `message_tokens = m`, et `discarded_message_tokens`. |
| `scripts/run_llm.py` | `--backend {lmstudio,transformers}`, `--arm A4`, `--links DIR`, `--latent-length m`. Les latents émis sont écrits à part, un fichier par seed en fp16 (environ 25 Mo), pour la sonde du jalon 4. |
| `scripts/equivalence.py` (nouveau) | Le test d'équivalence de pile. |
| `scripts/a4_data.py` (nouveau) | Les paires émetteur et récepteur tirées des traces, et le cache des états de l'émetteur. |
| `scripts/train_links.py` (nouveau) | Le lien interne, puis le lien externe. |
| `scripts/a4_gate.py` (nouveau) | La porte hors ligne et le test du deuxième point. |
| `scripts/pod/` | L'installation de la pile bf16 (venv torch, poids Hugging Face du modèle). |

**Deux écarts au code du papier, aux calculs équivalents.**
1. **Le cache KV pendant le déroulé.** Le dépôt refait une passe complète à chaque pas latent ;
   avec un préfixe de 4 400 tokens, cela ferait environ 30 s par message.
2. **Le cache des états de l'émetteur pendant l'entraînement** (§ Le lien externe).

## Gestion des erreurs

| Cas | Comportement |
|---|---|
| Réponse sans appel d'outil lisible, ou sans `direction` valide | relance ; après 2 relances, `STAY` sans message, `fallback=True` |
| Appel sans argument `message` | idem : le déroulé n'a pas de point de départ |
| Réponse coupée à `max_tokens` | idem |
| Manque de mémoire GPU dans un lot | le moteur coupe le lot en deux et le rejoue, sans perdre la partie |
| Liens ou longueur différents de ceux du journal | la reprise refuse le journal |

Aucune exception n'interrompt un épisode ni une campagne.

## Tests (sans GPU, sans réseau)

Même approche que le test de fumée `scripts/recursivemas_smoke.py` : la vraie config et le vrai
gabarit de gemma-4-12B-it, un modèle rétréci à poids aléatoires, sur CPU. Les tests sont sautés si
torch ou les fichiers du tokenizer manquent.

- **Format** : lecture d'un appel natif et de la pensée ; position du premier token de la valeur
  de `message`, quel que soit l'ordre des arguments ; le texte complet d'un tour commence bien par
  le prompt de génération (correctif du gabarit).
- **Moteur** : l'injection place les `m` vecteurs exactement à l'emplacement prévu ; le déroulé
  avec cache KV donne les mêmes états que sans cache, à la tolérance du calcul flottant près ; un
  lot coupé en deux donne les mêmes sorties.
- **Canal** : en A4, un latent émis par le poursuivant 0 au pas `t` arrive chez le poursuivant 1 au
  pas `t+1`, et chez lui seul ; le premier pas et le pas qui suit un repli donnent « Aucun message
  reçu. » ; `message_tokens` vaut `m`.
- **Liens** : aller-retour des poids, et chargement par les noms de poids du dépôt.
- **Prompts** : le prompt système et l'outil d'A4 ont l'empreinte d'A2 ; les empreintes d'A1 à A3
  restent figées.
- **`run_llm`** : `--arm A4` exige `--backend transformers` et `--links` ; la reprise refuse un
  journal écrit avec d'autres liens.

## Ordre des travaux et coûts

| Étape | Sous-projet | Porte ou issue | Pod | Coût estimé |
|---|---|---|---|---|
| 1. Pile bf16 et test d'équivalence | 1 | règle du test d'équivalence | 2-3 h | ~1,5 $ |
| 2. Données maîtres A2, seeds 200 à 229 | 2 | — | ~30 h | ~15-18 $ |
| 3. Entraînement des liens | 2 | — | ~11 h | ~6-7 $ |
| 4. Porte hors ligne | 2 | règle de la porte | 2-3 h | ~1,5 $ |
| 5. Pilote, seeds 0 à 7 | 3 | plus de 5 % de replis : arrêt | compris dans 6 | — |
| 6. Campagne `m = 32`, seeds 0 à 29 | 3 | rapport | ~30 h | ~15-18 $ |
| **Jusqu'au premier rapport** | | | | **~40-46 $** |
| 7. Deuxième point (`m = 8` ou 128) | 3 | règle du deuxième point | ~30 h | ~15-18 $ |

Prix de référence : A40 Secure, 0,49 à 0,59 $/h. L'argent s'engage étape par étape : un échec à
une porte arrête la suite. Le crédit RunPod doit être rechargé avant les étapes 2 et 6. La durée de
la campagne suppose une pensée proche de celle d'A2 (même prompt) et un débit proche de LM Studio ;
le test d'équivalence donnera le vrai débit.

## Réserves connues d'avance

- **L'écart entre entraînement et inférence.** À l'entraînement, le message est fait d'états sur
  des tokens de texte ; à l'inférence, il est déroulé en latent. C'est l'écart du papier, que le
  lien interne doit combler.
- **La taille de l'échantillon.** 30 seeds donnent environ ± 18 points sur les captures.
- **Le test d'équivalence porte sur des coups isolés**, pas sur des parties.
- **La reconstruction des tours d'A2** pour la porte. `raw_arguments` est la réécriture de LM
  Studio : le tour de l'émetteur est reconstruit par le gabarit de chat à partir de la pensée et
  des arguments décodés, pas relu tel qu'il a été généré.
- **L'entraînement à longueurs mêlées** peut être moins bon à `m = 32` qu'un lien dédié. C'est
  pourquoi la porte prévoit un lien dédié avant de conclure à un échec.

## Points ouverts (non traités ici)

- **La campagne témoin A2 en bf16**, seulement si le test d'équivalence échoue.
- **Les deux appels d'un pas sont indépendants** (chacun lit la boîte de réception du pas
  précédent). Les lancer en parallèle doublerait la taille des lots, sans rien changer au jeu. À
  décider dans le plan du sous-projet 1, d'après le débit mesuré.
- **La sonde linéaire du jalon 4**, sur les latents gardés et les messages texte jetés.
- **La phase de capture**, toujours le vrai chantier pour approcher P2, hors du périmètre du canal.
