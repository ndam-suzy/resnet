"""
utils/train.py
==============
Boucle d'entraînement et d'évaluation avec :
    - Mixed Precision (AMP) via torch.cuda.amp
    - Cosine Annealing LR scheduler
    - Sauvegarde du meilleur modèle (checkpoint)
    - Suivi des métriques (loss, accuracy) par époque

Auteurs : MOPOUA NDAM SUZY CLARA  &  NOSSUPUWO MAZE TASSA OLIVE
Module  : Deep Learning — ENS Yaoundé — 2025-2026
Sujet E : Réseaux résiduels (ResNet) et entraînement de réseaux profonds
"""

import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR


# ──────────────────────────────────────────────────────────────────────────────
# Fonctions utilitaires
# ──────────────────────────────────────────────────────────────────────────────

def accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Calcule l'accuracy top-1 sur un batch.

    Paramètres
    ----------
    outputs : logits du modèle  [batch, num_classes]
    labels  : étiquettes vraies [batch]

    Retourne
    --------
    accuracy en pourcentage (float)
    """
    _, predicted = outputs.max(dim=1)
    correct = predicted.eq(labels).sum().item()
    return 100.0 * correct / labels.size(0)


def save_checkpoint(state: dict, filepath: str) -> None:
    """Sauvegarde un checkpoint PyTorch sur disque."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    print(f"  [checkpoint] Sauvegardé → {filepath}")


def load_checkpoint(filepath: str, model: nn.Module, device: torch.device) -> dict:
    """
    Charge un checkpoint et restaure les poids du modèle.

    Retourne le dictionnaire complet du checkpoint (epoch, best_acc, etc.)
    """
    ckpt = torch.load(filepath, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"  [checkpoint] Chargé depuis '{filepath}' (époque {ckpt.get('epoch', '?')})")
    return ckpt


# ──────────────────────────────────────────────────────────────────────────────
# Boucle d'UNE époque — entraînement
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:      nn.Module,
    loader:     torch.utils.data.DataLoader,
    criterion:  nn.Module,
    optimizer:  torch.optim.Optimizer,
    scaler:     GradScaler,
    device:     torch.device,
    use_amp:    bool = True,
) -> tuple[float, float]:
    """
    Effectue une époque complète d'entraînement.

    Utilise la Mixed Precision (AMP) si use_amp=True et si un GPU est disponible.
    AMP exécute les opérations de forward en float16 et conserve float32
    pour les parties critiques (accumulation de gradient), réduisant la
    mémoire GPU d'environ 40 % et accélérant le calcul de 1,5× à 3×.

    Retourne
    --------
    (loss_moyenne, accuracy_moyenne) sur l'époque
    """
    model.train()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # ── Forward pass (AMP) ──────────────────────────────────────────────
        with autocast(enabled=(use_amp and device.type == "cuda")):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        # ── Backward pass (AMP) ─────────────────────────────────────────────
        # GradScaler multiplie la loss par un facteur pour éviter le underflow
        # en float16, puis divise les gradients avant la mise à jour.
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_acc  += accuracy(outputs.detach(), labels)
        n_batches  += 1

    return total_loss / n_batches, total_acc / n_batches


# ──────────────────────────────────────────────────────────────────────────────
# Boucle d'UNE époque — évaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(
    model:     nn.Module,
    loader:    torch.utils.data.DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple[float, float]:
    """
    Évalue le modèle sur un jeu de données (validation ou test).

    torch.no_grad() désactive le calcul du graphe de gradient,
    réduisant la consommation mémoire et accélérant l'évaluation.

    Retourne
    --------
    (loss_moyenne, accuracy_moyenne)
    """
    model.eval()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item()
            total_acc  += accuracy(outputs, labels)
            n_batches  += 1

    return total_loss / n_batches, total_acc / n_batches


# ──────────────────────────────────────────────────────────────────────────────
# Boucle d'entraînement COMPLÈTE
# ──────────────────────────────────────────────────────────────────────────────

def train(
    model:        nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader:   torch.utils.data.DataLoader,
    num_epochs:   int   = 30,
    lr:           float = 0.01,
    weight_decay: float = 1e-4,
    momentum:     float = 0.9,
    use_amp:      bool  = True,
    checkpoint_dir: str = "./checkpoints",
    model_name:   str   = "resnet",
) -> dict:
    """
    Entraîne le modèle sur num_epochs époques et retourne l'historique
    des métriques (utile pour les courbes dans le notebook).

    Optimiseur : SGD + momentum (identique à He et al. 2015)
    Scheduler  : CosineAnnealingLR — fait décroître lr de lr_0 vers 0
                 progressivement sur num_epochs itérations, sans paliers brutaux.

    Paramètres
    ----------
    model          : instance nn.Module déjà déplacée sur device
    train_loader   : DataLoader d'entraînement
    val_loader     : DataLoader de validation
    num_epochs     : nombre d'époques
    lr             : taux d'apprentissage initial
    weight_decay   : régularisation L2 des poids
    momentum       : momentum du SGD
    use_amp        : activer Mixed Precision (True recommandé sur GPU)
    checkpoint_dir : dossier pour sauvegarder les checkpoints
    model_name     : préfixe du fichier checkpoint

    Retourne
    --------
    history : dict avec listes 'train_loss', 'train_acc', 'val_loss', 'val_acc'
    """
    device = next(model.parameters()).device

    # ── Fonction de perte ────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()

    # ── Optimiseur SGD ───────────────────────────────────────────────────────
    optimizer = SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True      # SGD de Nesterov : convergence légèrement meilleure
    )

    # ── Scheduler Cosine Annealing ───────────────────────────────────────────
    # lr décroît de lr jusqu'à 0 suivant une demi-période de cosinus.
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0)

    # ── GradScaler pour AMP ──────────────────────────────────────────────────
    scaler = GradScaler(enabled=(use_amp and device.type == "cuda"))

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":  [],
        "lr":         []
    }
    best_val_acc = 0.0

    print(f"\n{'─'*65}")
    print(f"  Entraînement : {model_name}  |  {num_epochs} époques  |  device: {device}")
    print(f"  LR initiale  : {lr}  |  AMP : {use_amp and device.type == 'cuda'}")
    print(f"{'─'*65}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # Entraînement
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp
        )
        # Validation
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        # Mise à jour du scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Enregistrement de l'historique
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(
            f"  Époque {epoch:03d}/{num_epochs} | "
            f"train loss: {tr_loss:.4f}  acc: {tr_acc:.2f}% | "
            f"val loss: {va_loss:.4f}  acc: {va_acc:.2f}% | "
            f"lr: {current_lr:.6f} | {elapsed:.1f}s"
        )

        # Sauvegarde du meilleur modèle
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            save_checkpoint(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optimizer":   optimizer.state_dict(),
                    "best_val_acc": best_val_acc,
                    "history":     history,
                },
                filepath=os.path.join(checkpoint_dir, f"{model_name}_best.pth")
            )

    print(f"\n  Meilleure accuracy de validation : {best_val_acc:.2f}%")
    print(f"{'─'*65}\n")
    return history
