"""
utils/data.py
=============
Chargement, prétraitement et augmentation du dataset CIFAR-10.

Auteurs : MOPOUA NDAM SUZY CLARA  &  NOSSUPUWO MAZE TASSA OLIVE
Module  : Deep Learning — ENS Yaoundé — 2025-2026
Sujet E : Réseaux résiduels (ResNet) et entraînement de réseaux profonds
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# ──────────────────────────────────────────────────────────────────────────────
# Statistiques de normalisation CIFAR-10
# (calculées sur le jeu d'entraînement complet)
# ──────────────────────────────────────────────────────────────────────────────
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

# Noms des 10 classes
CIFAR10_CLASSES = [
    "avion", "automobile", "oiseau", "chat", "cerf",
    "chien", "grenouille", "cheval", "bateau", "camion"
]


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    Retourne le pipeline de transformations pour l'entraînement ou l'évaluation.

    Entraînement — augmentations appliquées :
        1. RandomCrop(32, padding=4)   : recadrage aléatoire avec rembourrage
        2. RandomHorizontalFlip(p=0.5) : retournement horizontal aléatoire
        3. ColorJitter(...)            : variation légère de couleur/luminosité
        4. ToTensor()                  : conversion PIL → tenseur [0, 1]
        5. Normalize(mean, std)        : normalisation par canal

    Évaluation — pas d'augmentation, seulement la normalisation.

    Paramètres
    ----------
    train : True pour entraînement, False pour validation/test
    """
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            ),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])


def get_dataloaders(
    data_dir:   str = "./data",
    batch_size: int = 128,
    val_split:  float = 0.1,
    num_workers:int = 4,
    seed:       int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Construit et retourne les DataLoaders CIFAR-10 pour train / val / test.

    Le jeu d'entraînement original (50 000 images) est découpé en :
        - train : (1 - val_split) × 50 000 images  (avec augmentation)
        - val   : val_split        × 50 000 images  (sans augmentation)
    Le jeu de test (10 000 images) reste intact.

    Paramètres
    ----------
    data_dir    : chemin où CIFAR-10 sera téléchargé (créé automatiquement)
    batch_size  : taille des mini-batchs
    val_split   : fraction du train utilisée pour la validation (défaut 10 %)
    num_workers : processus parallèles pour le chargement des données
    seed        : graine aléatoire pour la reproductibilité du découpage

    Retourne
    --------
    (train_loader, val_loader, test_loader)
    """
    # Téléchargement automatique si absent
    full_train = datasets.CIFAR10(
        root=data_dir, train=True,
        transform=get_transforms(train=True),
        download=True
    )
    full_train_novalid = datasets.CIFAR10(
        root=data_dir, train=True,
        transform=get_transforms(train=False),  # pas d'augmentation pour la val
        download=False
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False,
        transform=get_transforms(train=False),
        download=True
    )

    # Découpage train / val avec seed fixe
    n_total   = len(full_train)                  # 50 000
    n_val     = int(n_total * val_split)         # 5 000
    n_train   = n_total - n_val                  # 45 000

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(n_total), [n_train, n_val], generator=generator
    )

    # Sous-ensembles avec les transformations correctes
    train_subset = torch.utils.data.Subset(full_train,       list(train_indices))
    val_subset   = torch.utils.data.Subset(full_train_novalid, list(val_indices))

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True    # accélère le transfert CPU → GPU
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"[data.py] CIFAR-10 chargé depuis '{data_dir}'")
    print(f"  Train   : {len(train_subset):>6} images")
    print(f"  Val     : {len(val_subset):>6} images")
    print(f"  Test    : {len(test_dataset):>6} images")
    print(f"  Batch   : {batch_size}")

    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# Test rapide
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=64)

    images, labels = next(iter(train_loader))
    print(f"\nBatch d'exemple : images={list(images.shape)}, labels={list(labels.shape)}")
    print(f"Valeurs image  : min={images.min():.3f}, max={images.max():.3f}")
    print(f"Classes        : {[CIFAR10_CLASSES[l] for l in labels[:8].tolist()]}")
