# TP7 — Fine-Tuning Multimodal de LLM (`Qwen2.5-VL-3B-Instruct` + QLoRA)

Extraction automatique de données structurées au format **JSON strict** à partir d'images de factures à l'aide du modèle Vision-Langage **`Qwen/Qwen2.5-VL-3B-Instruct`**, adapté par **Supervised Fine-Tuning (SFT)** et **QLoRA (NF4 4 bits + LoRA sur `q_proj` et `v_proj`)**.

---

## Livrables du dépôt

| Fichier / Dossier | Description |
|---|---|
| [`factures_fine_tuning_multimodal_explications.ipynb`](factures_fine_tuning_multimodal_explications.ipynb) | **Version pédagogique complète**, exécutée de bout en bout sur RTX 3060 (6 Go), commentée et enrichie (diagnostic d'erreurs, tests sur nouvelles factures, synthèse théorique et IA agentique) |
| [`factures_fine_tuning_multimodal.ipynb`](factures_fine_tuning_multimodal.ipynb) | **Version épurée** centrée sur le code Python et ses sorties d'exécution |
| [`COMPTE_RENDU.md`](COMPTE_RENDU.md) | **Compte rendu synthétique complet** (concepts, hyperparamètres, courbes, tableau comparatif, analyse des erreurs, distillation et architecture agentique) |
| [`resultats/adaptateur/`](resultats/adaptateur) | Adaptateurs LoRA sauvegardés (`r=8, alpha=16`, 1 843 200 paramètres entraînables = **0,0491 %**) + configuration du processeur |
| [`resultats/historique.csv`](resultats/historique.csv) & [`resultats/historique.png`](resultats/historique.png) | Historique complet et tableau de bord 4 courbes (*Training Loss, Validation Loss, Learning Rate, Gradient Norm*) |
| [`resultats/comparaison.csv`](resultats/comparaison.csv) & [`resultats/comparaison.png`](resultats/comparaison.png) | Tableau et graphique comparatifs Avant vs Après fine-tuning sur les 30 factures de test |
| [`resultats/diagnostic_format_erreurs.csv`](resultats/diagnostic_format_erreurs.csv) | Diagnostic brut de conformité JSON / Markdown / dates ISO avant et après fine-tuning |
| [`nouvelles_factures/`](nouvelles_factures) & [`resultats/predictions_nouvelles_factures.json`](resultats/predictions_nouvelles_factures.json) | Nouvelles factures synthétiques inédites (dont une facture OOD `EUR / TVA 10 %`) + résultats d'extraction |
| [`scripts/generate_new_invoices.py`](scripts/generate_new_invoices.py) | Script de génération des nouvelles factures de test avec vérité terrain |
| [`factures/`](factures) | Dataset multimodal (240 factures uniques `train`, 30 `validation`, 30 `test`) |
| [`requirements.txt`](requirements.txt) | Liste complète des dépendances Python |

---

## Aperçu des résultats obtenus (RTX 3060 6 Go — QLoRA 4 bits)

### 1. Conformité brute au format JSON (sans post-traitement regex)

| Métrique (30 factures de test) | Avant Fine-Tuning | Après Fine-Tuning (QLoRA) | Gain |
|---|---:|---:|---:|
| **JSON brut valide (`json.loads` direct)** | 0,00 % (0/30) | **100,00 % (30/30)** | **+100,00 pts** |
| **Absence de balises Markdown (` ```json `)** | 0,00 % (0/30) | **100,00 % (30/30)** | **+100,00 pts** |
| **Dates ISO brutes (`AAAA-MM-JJ`)** | 6,67 % (2/30) | **100,00 % (30/30)** | **+93,33 pts** |

### 2. Courbes d'apprentissage (2 époques — meilleur checkpoint à l'Époque 2, `eval_loss = 0,0175`, `Val Token Accuracy = 99,56 %`)

![Courbes d'apprentissage QLoRA](resultats/historique.png)

### 3. Comparaison Avant / Après sur les 30 factures de test

![Comparaison Avant vs Après](resultats/comparaison.png)

> Voir [`COMPTE_RENDU.md`](COMPTE_RENDU.md) pour l'analyse détaillée de l'impact du budget visuel (`320 × 28 × 28` vs `768 × 28 × 28`) sur les erreurs OCR fines, la comparaison avec la référence du cours (Apple Silicon FP16 : **93,33 %** de factures exactes) et les pistes d'amélioration.

### 4. Tests sur nouvelles factures inédites (rechargement `PeftModel`)

- `facture_example.jpg` (`FAC-2026-00001`) : **100 % exact**
- `nouvelles_factures/facture_nouvelle_01.jpg` (`MAD`, TVA `20 %`, 4 lignes) : **100 % exact**
- `nouvelles_factures/facture_nouvelle_02.jpg` (**hors distribution** : thème bleu, devise `EUR`, TVA `10 %`, 3 lignes) : **100 % exact**

---

## Installation et reproduction

```bash
# 1. Créer un environnement virtuel Python 3.11
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. Installer PyTorch avec CUDA (si GPU NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Installer les dépendances du TP
pip install -r requirements.txt

# 4. Lancer Jupyter Notebook
jupyter notebook factures_fine_tuning_multimodal_explications.ipynb
```

---

## Technologies utilisées

- **Python 3.11** & **Jupyter Notebook**
- **PyTorch (CUDA)**, **Hugging Face Transformers**, **PEFT (LoRA)**, **TRL (`SFTTrainer`)**, **BitsAndBytes (QLoRA NF4 4 bits)**, **Datasets**
- **Pillow**, **Pandas**, **Matplotlib**
