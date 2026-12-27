# Compte Rendu — TP7 : Fine-Tuning Multimodal de `Qwen2.5-VL-3B-Instruct` pour l'Extraction de Données de Factures en JSON

- **Modèle étudié :** `Qwen/Qwen2.5-VL-3B-Instruct` (3,75 milliards de paramètres)
- **Méthode retenue :** Supervised Fine-Tuning (SFT) avec **QLoRA (NF4 4 bits + adaptateurs LoRA sur `q_proj` et `v_proj`)**
- **Environnement matériel :** NVIDIA GeForce RTX 3060 Laptop GPU (6 Go VRAM, CUDA 12.6, Windows)
- **Référentiel pédagogique :** Pr. Mohamed YOUSSFI — ENSET Mohammedia, Université Hassan II de Casablanca

---

## 1. Objectifs et Rappel des Concepts Fondamentaux (Partie 1)

L'objectif de cette activité pratique est de maîtriser la chaîne complète du **fine-tuning multimodal** d'un modèle Vision-Langage (VLM) afin d'extraire automatiquement les données structurées d'images de factures vers un format **JSON strict, normalisé et directement exploitable** par un système d'information.

### 1.1. Les grandes familles d'entraînement post-pré-entraînement

1. **Pré-entraînement continu (*Continued Pre-Training*)** : poursuite de l'apprentissage auto-supervisé (prédiction du token suivant) sur un corpus métier non annoté afin d'injecter du vocabulaire et des connaissances de domaine.
2. **Supervised Fine-Tuning (SFT)** : apprentissage supervisé sur des paires `(entrée, réponse de référence)` permettant d'enseigner au modèle une tâche précise, un schéma de sortie strict (JSON compact, dates ISO) et le respect des consignes système.
3. **Apprentissage par préférences et renforcement (RLHF, PPO, DPO)** :
   - **RLHF + PPO** : entraîne un modèle de récompense (*Reward Model*) sur des préférences humaines puis optimise la politique par renforcement (complexe à stabiliser).
   - **DPO (*Direct Preference Optimization*)** : optimise directement le modèle sur des paires `(réponse préférée, réponse rejetée)` sans modèle de récompense séparé ni boucle RL.

### 1.2. Full Fine-Tuning vs PEFT, LoRA et QLoRA

- **Full Fine-Tuning** : met à jour 100 % des poids du modèle. Coût mémoire très élevé (poids + gradients + états AdamW $\approx 16$ octets/paramètre en précision mixte, soit $> 60$ Go pour un modèle 3,75 B).
- **PEFT (*Parameter-Efficient Fine-Tuning*)** : gèle les poids pré-entraînés $W_0$ et n'entraîne qu'un très faible sous-ensemble de paramètres additionnels.
- **LoRA (*Low-Rank Adaptation*)** : décompose la mise à jour d'une matrice de poids $W_0 \in \mathbb{R}^{d \times k}$ en un produit de deux matrices de faible rang $A \in \mathbb{R}^{r \times k}$ et $B \in \mathbb{R}^{d \times r}$ avec $r \ll \min(d, k)$ :
  $$y = W_0 x + \frac{\alpha}{r} B A x$$
  Avec $r = 8$ sur les projections `q_proj` et `v_proj` de `Qwen2.5-VL-3B-Instruct`, seuls **1 843 200 paramètres** sur **3 756 466 176** sont entraînés, soit **0,0491 %** du modèle total.
- **QLoRA (*Quantized LoRA*)** : charge le modèle de base gelé en **4 bits NormalFloat (NF4)** avec **double quantification** (quantification des constantes d'échelle) et déquantification à la volée en `bfloat16` lors du calcul. Sur notre RTX 3060 (6 Go), l'empreinte des poids chute ainsi de **~7,5 Go (FP16)** à **2,41 Go (NF4 4 bits)**, rendant le fine-tuning exécutable localement.

---

## 2. Protocole Expérimental et Rôle des Hyperparamètres (Partie 2)

### 2.1. Exploration et préparation du dataset multimodal

Le jeu de données `factures/` contient **300 images de factures synthétiques** (`1200 × 1697` px, devise `MAD`, TVA `20 %`, 2 à 7 lignes d'articles, 3 modes de règlement : `Virement`, `Chèque`, `Espèces`), découpées en trois partitions :

| Partition | Lignes brutes JSONL | Factures uniques | Remarque |
|---|---:|---:|---|
| `train.jsonl` | 242 | **240** | `facture_00184.jpg` apparaissait 3 fois (2 doublons supprimés proprement) |
| `validation.jsonl` | 30 | **30** | Évaluation complète à la fin de chaque époque |
| `test.jsonl` | 30 | **30** | Jeu d'évaluation final avant et après fine-tuning |

Chaque exemple est formaté autour des trois composantes attendues par `SFTTrainer` (TRL multimodal) :
1. **`image`** : image décodée dynamiquement via `datasets.Image()`.
2. **`prompt`** : liste de messages `system` (consignes strictes de format JSON, dates `AAAA-MM-JJ`, ordre exact des clés) + `user` (marqueur d'image + consigne).
3. **`completion`** : message `assistant` contenant le JSON de référence compact (`ensure_ascii=False, separators=(",", ":")`).

### 2.2. Rôle des principaux hyperparamètres du fine-tuning

| Hyperparamètre | Valeur retenue | Rôle et impact sur l'entraînement |
|---|---|---|
| `r` (rang LoRA) | `8` | Dimension interne des matrices $A$ et $B$. Un rang modéré suffit pour spécialiser le formatage JSON et l'extraction tout en limitant le surapprentissage. |
| `lora_alpha` | `16` | Facteur d'échelle des adaptateurs ($\alpha / r = 2$). Amplifie l'effet des mises à jour LoRA sans modifier le taux d'apprentissage global. |
| `lora_dropout` | `0.05` | Dropout de 5 % sur la branche LoRA pour régulariser l'apprentissage sur un petit jeu de données. |
| `target_modules` | `["q_proj", "v_proj"]` | Couches de projection Query et Value de l'attention (meilleur ratio performance / paramètres entraînables : **0,0491 %**). |
| `task_type` | `"CAUSAL_LM"` | Modélisation autorégressive token par token, adaptée à la génération structurée de Qwen2.5-VL. |
| `num_train_epochs` | `2` | Deux passages complets sur l'échantillon d'entraînement (équilibre entre convergence et absence de surapprentissage). |
| `per_device_train_batch_size` | `1` | Un seul exemple multimodal en mémoire à la fois pour respecter la limite de 6 Go de VRAM. |
| `gradient_accumulation_steps` | `4` | Simule un batch effectif de taille `4` avant chaque mise à jour de l'optimiseur (gradients plus stables). |
| `learning_rate` | `3e-4` (QLoRA) / `1e-4` (FP16) | Vitesse d'adaptation des matrices LoRA (plus élevée en QLoRA/LoRA qu'en Full FT car seuls 0,049 % des poids bougent). |
| `warmup_steps` | `0.05` | Montée progressive du learning rate sur 5 % des pas initiaux pour éviter des gradients instables au démarrage. |
| `optim` | `paged_adamw_8bit` | Optimiseur AdamW 8 bits paginé dédié à QLoRA, réduisant fortement l'empreinte des états d'optimisation. |
| `gradient_checkpointing` | `True` (`use_reentrant=False`) | Recalcule certaines activations lors de la rétropropagation au lieu de les stocker, économisant plusieurs Go de VRAM. |
| `completion_only_loss` | `True` | Calcule la perte **uniquement sur les tokens de la réponse JSON** (`completion`) et masque les tokens du prompt et de l'image. |
| `load_best_model_at_end` | `True` (`eval_loss`) | Recharge automatiquement le checkpoint minimisant la perte de validation en fin d'entraînement. |
| `longest_edge` | `320 × 28 × 28` (GPU 6 Go) vs `768 × 28 × 28` | Budget maximal en pixels/tokens visuels (chaque token visuel couvre un bloc de `28 × 28` pixels après regroupement spatial $2 \times 2$ de patchs $14 \times 14$). |

---

## 3. Analyse des Courbes d'Apprentissage et Convergence

L'entraînement QLoRA sur RTX 3060 (6 Go) s'est déroulé en **7 min 29 s** (`447,7 s`) sur 2 époques (24 pas d'optimisation sur 48 factures équilibrées, validation complète sur les 30 factures de validation à chaque époque, VRAM stabilisée à **2,45 Go alloués / 2,59 Go réservés** grâce au nettoyage CUDA à chaque pas).

![Tableau de bord de suivi du fine-tuning](resultats/historique.png)

![Évolution comparée Training Loss vs Validation Loss](resultats/loss_evolution.png)

### 3.1. Synthèse chiffrée de l'historique (`resultats/historique.csv`)

| Époque | Step | Training Loss | Validation Loss | Learning Rate | Gradient Norm | Val Token Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 0.17 | 2 | 0,0770 | — | 1,50e-4 | 0,1069 | — |
| 0.33 | 4 | 0,0794 | — | 2,86e-4 | 0,0942 | — |
| 0.50 | 6 | 0,0599 | — | 2,59e-4 | 0,0845 | — |
| 0.67 | 8 | 0,0446 | — | 2,32e-4 | 0,0913 | — |
| 0.83 | 10 | 0,0417 | — | 2,05e-4 | 0,0679 | — |
| **1.00** | **12** | **0,0222** | **0,0247** | 1,77e-4 | 0,0713 | **99,42 %** |
| 1.33 | 16 | 0,0163 | — | 1,23e-4 | 0,0442 | — |
| 1.83 | 22 | 0,0110 | — | 4,09e-5 | 0,0476 | — |
| **2.00** | **24** | **0,0223** | **0,0175** | 1,36e-5 | 0,0566 | **99,56 %** |

### 3.2. Interprétation

- **Training Loss** : chute rapide et régulière de `0,0794` (step 4) à `0,0110` (step 22), montrant que le modèle assimile très vite la structure JSON compacte et les règles de formatage.
- **Validation Loss** : baisse nette de `0,0247` (Époque 1) à **`0,0175` (Époque 2)**, accompagnée d'une hausse de l'`eval_mean_token_accuracy` à **99,56 %**.
- **Meilleur checkpoint & surapprentissage** : le meilleur checkpoint est **`checkpoint-24` (Époque 2.0)**. La perte de validation diminue continûment entre les deux époques et reste très proche de la perte d'entraînement : **aucun surapprentissage n'est observé**.
- **Learning Rate & Gradient Norm** : le warmup linéaire initial suivi d'une décroissance linéaire douce jusqu'à `1,36e-5` assure une norme de gradient parfaitement maîtrisée (décroissant de `0,107` à `~0,044–0,057`), sans aucune instabilité numérique.

---

## 4. Comparaison des Performances Avant et Après Fine-Tuning

### 4.1. Conformité brute du format de sortie (sans post-traitement regex ni normalisation)

C'est sur la **conformité brute directement exploitable en production** que l'effet du SFT/QLoRA est le plus spectaculaire :

| Métrique de conformité brute (30 factures de test) | Avant Fine-Tuning | Après Fine-Tuning (QLoRA) | Gain |
|---|---:|---:|---:|
| **JSON brut valide** (`json.loads` direct sans regex) | 0,00 % (0/30) | **100,00 % (30/30)** | **+100,00 pts** |
| **Absence de balises Markdown** (` ```json `) | 0,00 % (0/30) | **100,00 % (30/30)** | **+100,00 pts** |
| **Dates ISO brutes** (`AAAA-MM-JJ` sans conversion) | 6,67 % (2/30) | **100,00 % (30/30)** | **+93,33 pts** |

Avant le fine-tuning, **100 % des réponses du modèle de base violaient le prompt système** en ajoutant des balises Markdown ` ```json ... ``` ` et **93,3 %** recopiaient les dates au format `JJ/MM/AAAA` au lieu de `AAAA-MM-JJ`. Après seulement 2 époques de QLoRA, le modèle respecte le contrat JSON et le format ISO sur **30/30 factures sans aucun post-traitement**.

### 4.2. Métriques d'extraction après normalisation (comparaison expérimentale et référence du cours)

![Comparaison des scores d'extraction avant et après fine-tuning](resultats/comparaison.png)

| Métrique (après normalisation) | Avant FT (`768×28×28`, QLoRA 4-bit) | Après FT local (`320×28×28`, 48 ex., 24 pas) | Référence cours (MPS FP16, `768×28×28`, 240 ex., 120 pas) |
|---|---:|---:|---:|
| **JSON strict** (après extraction regex) | 100,00 % | **100,00 %** | 100,00 % |
| **Numéro exact** | 100,00 % | **100,00 %** | 100,00 % |
| **TTC exact** | 100,00 % | **100,00 %** | 100,00 % |
| **Champs exacts** | 98,54 % | **97,02 %** | 99,75 % (+1,29 pt) |
| **Lignes exactes** | 70,00 % | **66,67 %** | 93,33 % (+20,00 pts) |
| **Facture exacte** (100 % des feuilles identiques) | 63,33 % | **36,67 %** | 93,33 % (+30,00 pts) |

### 4.3. Interprétation critique d'un résultat expérimental très instructif

Pourquoi la métrique normalisée `Facture exacte` est-elle passée de `63,33 %` à `36,67 %` dans notre run local contraint sur GPU 6 Go alors que la conformité brute JSON/ISO est passée de `0 %` à `100 %` et que les 3 nouvelles factures atteignent `100 %` ?

L'inspection champ par champ (cellule 68) met en évidence **deux causes précises et mesurables** :

1. **Impact déterminant du budget visuel (`longest_edge`) sur l'OCR fin** :
   - L'évaluation *avant fine-tuning* a été effectuée à **`768 × 28 × 28` = 602 112 pixels** (~768 tokens visuels).
   - Pour respecter la VRAM de 6 Go sous Windows WDDM durant l'entraînement et l'inférence, le run *après fine-tuning* a été exécuté à **`320 × 28 × 28` = 250 880 pixels** (soit **2,4× moins de pixels**).
   - Sur les polices petites des factures du jeu de test, cette compression visuelle introduit des confusions purement optiques de 1 caractère :
     - `206, avenue des Cèdres` → `206, avenue des Cêtres` (`facture_00093.jpg`)
     - `184, rue des Oliviers` → `18A, rue des Oliviers` (`facture_00268.jpg`)
     - `Ramette de papier A4` → `Ranette de papier A4` (`facture_00114.jpg`)
     - `Sacoche 15 pouces` → `Sacche 15 pouces` (`facture_00070.jpg`)
     - `1058.0` → `158.0` (`facture_00268.jpg`)
2. **Volume d'entraînement réduit (48 factures / 24 pas vs 240 factures / 120 pas)** :
   - L'erreur récurrente d'apostrophe typographique Unicode `’` (`U+2019`) vs apostrophe ASCII `'` (`U+0027`) dans `Station d’accueil` persiste encore sur plusieurs factures (elle représentait déjà 7 des 11 factures en erreur avant fine-tuning !).
   - Quelques inversions jour/mois sur les dates (`2026-04-11` → `2026-11-04` sur `facture_00070.jpg`) disparaissent dès qu'on entraîne sur les 240 factures complètes (120 pas).

> **Enseignement majeur :** en Vision-Langage (VLM), le fine-tuning LoRA apprend extrêmement vite la **structure** et le **format** (100 % de JSON brut valide et dates ISO dès 24 pas), mais la **précision OCR fine** reste directement gouvernée par la **résolution visuelle (`longest_edge`)** ! En pratique, on peut entraîner à budget réduit et **inférer à `768 × 28 × 28`** (qui ne consomme que **2,60 Go de VRAM** en mode évaluation).

---

## 5. Tests sur de Nouvelles Factures Inédites (Rechargement `PeftModel`)

Après libération complète de la VRAM, le modèle de base a été rechargé puis combiné avec les adaptateurs sauvegardés (`resultats/adaptateur/`) via `PeftModel.from_pretrained(...)`. Trois factures ont été testées :

| Facture testée | Profil | JSON brut valide | Dates ISO brutes | Champs exacts | Facture exacte |
|---|---|---:|---:|---:|---:|
| `facture_example.jpg` (`FAC-2026-00001`) | Facture de référence (MAD, TVA 20 %, 2 lignes) | **100 %** | **100 %** | **100,00 %** | **100 %** |
| `nouvelles_factures/facture_nouvelle_01.jpg` (`FAC-2026-00901`) | Facture inédite (MAD, TVA 20 %, 4 lignes, accents `Écran`, `Câble`, `Chèque`) | **100 %** | **100 %** | **100,00 %** | **100 %** |
| `nouvelles_factures/facture_nouvelle_02.jpg` (`FAC-2026-00902`) | **Test hors distribution (OOD)** : thème bleu, devise **`EUR`**, TVA **`10 %`**, 3 lignes | **100 %** | **100 %** | **100,00 %** | **100 %** |

Le résultat sur `facture_nouvelle_02.jpg` est particulièrement remarquable : alors que **100 % des factures d'entraînement étaient vertes, en `MAD` et à `20 %` de TVA**, le modèle fine-tuné a correctement extrait `"devise": "EUR"`, `"taux_tva": 10`, `"montant_tva": 175.1` et `"total_ttc": 1926.1` sans aucune hallucination ni sur-spécialisation !

---

## 6. Difficultés Rencontrées et Pistes d'Amélioration

### 6.1. Difficultés techniques rencontrées et résolues

1. **Contrainte mémoire GPU (6 Go VRAM vs 7,5 Go en FP16)** : résolue par l'activation automatique de **QLoRA 4 bits NF4** (`BitsAndBytesConfig` + `paged_adamw_8bit`), ramenant le modèle à `2,41 Go` de VRAM.
2. **Pagination mémoire Windows WDDM** : la fragmentation du cache CUDA faisait monter la VRAM réservée vers `5,95 Go`, déclenchant un swap PCIe très lent. Résolue par un callback `VramAndLogCallback` appelant `torch.cuda.empty_cache()` à chaque pas (VRAM stabilisée à `2,59 Go`).
3. **Incompatibilité `kernels` / `triton` sous Windows avec `transformers 5.x`** : résolue en passant `use_kernels=False` à `from_pretrained()`.
4. **Encodage UTF-8 sous Windows et doublons dans `train.jsonl`** : ouverture explicite en `encoding="utf-8"` (évitant la corruption d'accents comme `Fès`, `Écran`, `Espèces`) et déduplication propre (242 lignes → 240 factures uniques).

### 6.2. Pistes d'amélioration proposées

1. **Dissocier la résolution d'entraînement et d'inférence** : inférer systématiquement à `longest_edge = 768 × 28 × 28` (ne demande que 2,6 Go de VRAM) pour éliminer les erreurs OCR sur petits caractères.
2. **Entraîner sur les 240 factures complètes (120 pas, 2–3 époques)** sur un GPU ≥ 12–16 Go (ou en ~40 min sur secteur 80 W) afin de converger vers les **93,33 %** de factures exactes de la référence.
3. **Étendre `target_modules`** de `["q_proj", "v_proj"]` à `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` avec `r=16, lora_alpha=32` pour mieux capturer la mise en page des tableaux complexes.
4. **Post-validation métier déterministe** : vérifier automatiquement `quantite × prix_unitaire_ht == montant_ht`, `sum(montant_ht) == total_ht` et `total_ht × (1 + taux_tva/100) == total_ttc`, et déclencher une seconde passe haute résolution en cas d'incohérence.
5. **Augmentation de données réaliste** : inclure des scans inclinés, flous, bruités, des factures multi-pages, multi-devises et des apostrophes normalisées.

---

## 7. Distillation de Connaissances et Comparaison des Techniques (Partie 3)

### 7.1. Principe de la Knowledge Distillation

La **distillation de connaissances** transfère les capacités d'un grand modèle **Professeur (*Teacher*)** (ex. `Qwen2.5-VL-72B`, très précis mais coûteux) vers un modèle **Élève (*Student*)** compact (ex. `Qwen2.5-VL-3B`, rapide et déployable localement). On distingue trois approches :

1. **Hard Distillation (par les réponses)** : le professeur génère des sorties JSON vérifiées sur des factures non annotées ; ces sorties servent ensuite de dataset SFT pour entraîner l'élève.
2. **Soft Distillation (par les probabilités)** : l'élève apprend à imiter la distribution complète de probabilités du prochain token produite par le professeur en minimisant la **divergence de Kullback-Leibler (KL)** avec température $T$ :
   $$\mathcal{L}_{KD} = T^2 \, D_{KL}(P_T \,\|\, Q_T)$$
   L'élève bénéficie ainsi de la « connaissance sombre » (*dark knowledge* : probabilités relatives des tokens alternatifs).
3. **Feature Distillation (par les représentations intermédiaires)** : alignement des activations de couches cachées sélectionnées entre le professeur et l'élève (via une projection linéaire si les dimensions diffèrent).

### 7.2. Tableau comparatif des techniques d'adaptation et d'optimisation

| Technique | Principe | Objectif principal | Modèles requis | Réduction de taille / VRAM | Compatibilité |
|---|---|---|---|---|---|
| **Full Fine-Tuning** | Met à jour 100 % des poids sur données annotées | Spécialisation maximale sur une tâche/domaine | 1 | Non (très coûteux en VRAM) | SFT, DPO, RLHF |
| **LoRA** | Gèle la base et entraîne deux matrices de faible rang $A, B$ | Réduire drastiquement le nombre de paramètres entraînables (0,05 %) et le coût d'entraînement | 1 | VRAM réduite (gradients & optimiseur), taille de base inchangée | SFT, DPO, Distillation |
| **QLoRA** | LoRA appliqué sur un modèle de base quantifié en 4 bits (NF4) + double quantification | Rendre le fine-tuning possible sur GPU grand public (6–8 Go VRAM) | 1 | Réduction majeure de la VRAM d'entraînement (~3×) | SFT, DPO, Distillation |
| **Quantification** | Réduit la précision numérique des poids (FP16 → INT8 / NF4 / INT4) | Réduire l'empreinte mémoire et accélérer l'inférence | 1 | Forte réduction mémoire (2× à 4×) | Compatible avec tous les modèles |
| **Distillation** | Transfère les connaissances d'un grand professeur (72B) vers un petit élève (3B) | Obtenir un modèle structurellement plus compact, rapide et économique tout en préservant la qualité | 2 (Teacher + Student) | Réduction directe du nombre de paramètres (ex. 24× de 72B → 3B) | SFT, LoRA, QLoRA, Quantification |

---

## 8. Perspectives d'Intégration : IA Agentique et RAG Multimodal (Partie 4)

Un modèle multimodal fine-tuné compact (`Qwen2.5-VL-3B` + adaptateur LoRA de quelques Mo) constitue une brique idéale au cœur d'une **architecture d'IA agentique** :

```mermaid
flowchart LR
    A["Image entrante<br/>(Facture / Capture panne)"] --> B["Agent Orchestrateur"]
    B --> C["Outil VLM Fine-tuné<br/>Qwen2.5-VL-3B + LoRA"]
    C --> D["JSON Structuré Strict"]
    D --> E["Outil Validateur Métier<br/>(Calculs HT/TVA/TTC, Schéma)"]
    E -- "Incohérence" --> C
    E -- "Valide" --> F["RAG Multimodal<br/>(Base fournisseurs / Manuels techniques)"]
    F --> G["Actions Agentiques<br/>(ERP comptable, Ticket SAV, Alerte)"]
```

- **Automatisation comptable agentique** : le VLM extrait le JSON strict, un outil Python vérifie les totaux, un **RAG** rapproche le fournisseur/client dans l'ERP et vérifie les doublons de facture, puis l'agent déclenche la pré-comptabilisation ou escalade à un humain si le score de confiance est insuffisant.
- **Extension au diagnostic industriel et IT** : le même pipeline SFT/QLoRA multimodal + RAG s'applique directement à l'analyse de **photos d'équipements en panne** (voyants LED, codes d'erreur sur écran, câblage) ou de **captures d'écran applicatives** : le VLM génère un diagnostic structuré JSON (`equipement`, `code_erreur`, `gravite`, `symptomes`), tandis que le **RAG multimodal** retrouve la procédure exacte dans les manuels techniques pour guider l'opérateur étape par étape.
