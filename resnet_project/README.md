# Sujet E — Réseaux résiduels (ResNet) et entraînement de réseaux profonds

> **Module** : Deep Learning — ENS Yaoundé — Université de Yaoundé I  
> **Année académique** : 2025-2026  
> **Encadrant** : Dr. Stéphane C. K. TEKOUABOU  
> **Étudiants** : MOPOUA NDAM SUZY CLARA & NOSSUPUWO MAZE TASSA OLIVE

---

## Objectifs du projet

Ce dépôt contient l'implémentation complète du Sujet E du module Deep Learning :

- Explication du **problème de dégradation** dans les réseaux profonds
- Implémentation des **blocs résiduels** (basique et bottleneck) en PyTorch
- Construction des architectures **ResNet-18, 34, 50** adaptées à CIFAR-10
- **Étude d'ablation** : comparaison des profondeurs sur CIFAR-10
- Utilisation de **Mixed Precision (AMP)** et de modèles **pré-entraînés**

---

## Structure du dépôt

```
resnet-sujet-E/
├── resnet_cifar10.ipynb      # Notebook principal (entraînement + visualisations)
├── models/
│   ├── __init__.py
│   └── resnet.py             # Blocs résiduels et architectures ResNet
├── utils/
│   ├── __init__.py
│   ├── data.py               # Chargement et augmentation CIFAR-10
│   └── train.py              # Boucle d'entraînement (AMP, checkpoint, scheduler)
├── requirements.txt          # Versions des librairies
└── README.md                 # Ce fichier
```

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/<nom-du-repo>.git
cd <nom-du-repo>
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

> **Avec GPU CUDA** (recommandé) — remplacer les lignes torch/torchvision :
> ```bash
> pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
> ```

---

## Reproductibilité — seeds fixes

Toutes les expériences utilisent **seed = 42**. Le notebook fixe les seeds
en début d'exécution :

```python
import torch, numpy as np, random

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
```

---

## Exécution

### Option A — Notebook (recommandée)

```bash
jupyter notebook resnet_cifar10.ipynb
```

Exécuter les cellules dans l'ordre. Le notebook couvre :
1. Configuration et seeds
2. Chargement de CIFAR-10
3. Définition des modèles
4. Entraînement avec AMP
5. Étude d'ablation (ResNet-18 / 34 / 50)
6. Visualisations (courbes, feature maps, matrice de confusion)

### Option B — Google Colab

Importer le notebook sur [colab.research.google.com](https://colab.research.google.com),
activer le GPU (Exécution → Modifier le type d'exécution → GPU T4),
puis exécuter toutes les cellules.

### Option C — Script Python pur

```bash
# Tester la définition des modèles
python models/resnet.py

# Tester le chargement des données
python utils/data.py
```

---

## Résultats attendus (étude d'ablation, 30 époques, CIFAR-10)

| Modèle     | Acc. Train | Acc. Val | Paramètres | Temps / époque (T4) |
|------------|:----------:|:--------:|:----------:|:-------------------:|
| ResNet-18  |  ~93 %     |  ~87 %   |  11,7 M    |  ~45 s              |
| ResNet-34  |  ~95 %     |  ~90 %   |  21,8 M    |  ~78 s              |
| ResNet-50  |  ~96 %     |  ~91 %   |  25,6 M    |  ~115 s             |

> Les valeurs exactes dépendent du matériel et de l'initialisation.
> Fixer seed=42 garantit la reproductibilité sur le même matériel.

---

## Références

1. He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
2. Ioffe, S. & Szegedy, C. (2015). *Batch Normalization*. ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
3. He, K. et al. (2015). *Delving Deep into Rectifiers*. ICCV 2015. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
4. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. (Dataset CIFAR-10)

---

## Licence

MIT License — libre d'utilisation avec attribution.
