"""
models/resnet.py
================
Définition des blocs résiduels (basique et bottleneck) et des
architectures ResNet-18, 34, 50, 101, 152 adaptées à CIFAR-10.

Auteurs : MOPOUA NDAM SUZY CLARA  &  NOSSUPUWO MAZE TASSA OLIVE
Module  : Deep Learning — ENS Yaoundé — 2025-2026
Sujet E : Réseaux résiduels (ResNet) et entraînement de réseaux profonds
"""

import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# 1.  BLOC RÉSIDUEL BASIQUE  (utilisé dans ResNet-18 et ResNet-34)
# ──────────────────────────────────────────────────────────────────────────────
class BasicBlock(nn.Module):
    """
    Bloc résiduel basique : deux convolutions 3×3.

    Structure interne :
        x ──► Conv3×3 ──► BN ──► ReLU ──► Conv3×3 ──► BN ──► (+x) ──► ReLU ──► y
              └──────────────────── skip connection ────────────────────┘

    Le facteur d'expansion est 1 : la sortie a le même nombre de canaux
    que l'intérieur du bloc.
    """
    expansion = 1  # rapport canaux_sortie / canaux_intérieur

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """
        Paramètres
        ----------
        in_channels  : nombre de canaux en entrée du bloc
        out_channels : nombre de canaux en sortie du bloc
        stride       : stride de la première convolution (1 = même résolution,
                       2 = sous-échantillonnage spatial ×2)
        """
        super().__init__()

        # ── Branche principale ──
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2   = nn.BatchNorm2d(out_channels)

        # ── Skip connection (projection si dimensions différentes) ──
        # Nécessaire quand stride > 1 OU quand le nombre de canaux change.
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels * self.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)          # chemin de raccourci

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity                       # F(x) + x  ← addition résiduelle
        out = self.relu(out)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# 2.  BLOC BOTTLENECK  (utilisé dans ResNet-50, 101, 152)
# ──────────────────────────────────────────────────────────────────────────────
class Bottleneck(nn.Module):
    """
    Bloc bottleneck : 1×1 (réduction) → 3×3 → 1×1 (expansion).

    Structure interne :
        x ──► Conv1×1 ──► BN ──► ReLU
           ──► Conv3×3 ──► BN ──► ReLU
           ──► Conv1×1 ──► BN
           ──► (+x)    ──► ReLU ──► y
              └───────── skip connection ────────┘

    Le facteur d'expansion est 4 : la sortie a 4× plus de canaux que
    l'intérieur du bottleneck (ex: 64 canaux internes → 256 en sortie).
    """
    expansion = 4

    def __init__(self, in_channels: int, mid_channels: int, stride: int = 1):
        """
        Paramètres
        ----------
        in_channels  : canaux en entrée
        mid_channels : canaux internes du bottleneck (conv 3×3)
        stride       : stride de la conv 3×3 (pour sous-échantillonnage)
        """
        super().__init__()
        out_channels = mid_channels * self.expansion

        # Conv 1×1 : réduction du nombre de canaux
        self.conv1 = nn.Conv2d(in_channels, mid_channels,
                               kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm2d(mid_channels)

        # Conv 3×3 : extraction des caractéristiques spatiales
        self.conv2 = nn.Conv2d(mid_channels, mid_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(mid_channels)

        # Conv 1×1 : expansion vers out_channels
        self.conv3 = nn.Conv2d(mid_channels, out_channels,
                               kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_channels)

        self.relu  = nn.ReLU(inplace=True)

        # Skip connection avec projection si nécessaire
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))    # 1×1 réduction
        out = self.relu(self.bn2(self.conv2(out)))  # 3×3
        out = self.bn3(self.conv3(out))             # 1×1 expansion

        out += identity                             # addition résiduelle
        out = self.relu(out)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# 3.  CLASSE RESNET GÉNÉRIQUE
# ──────────────────────────────────────────────────────────────────────────────
class ResNet(nn.Module):
    """
    Architecture ResNet générique, adaptée à CIFAR-10 (images 32×32).

    Différences avec la version ImageNet originale :
    - La première couche convolutive utilise un noyau 3×3 (au lieu de 7×7)
      avec stride=1 (au lieu de stride=2) car les images CIFAR-10 sont petites.
    - Le MaxPooling initial est supprimé pour la même raison.

    Structure des stages :
        Stem  ──► Stage1 ──► Stage2 ──► Stage3 ──► Stage4 ──► GAP ──► FC
        3×3        64          128         256         512      →N classes
    """

    def __init__(
        self,
        block,           # BasicBlock ou Bottleneck
        num_blocks: list,# nombre de blocs par stage [s1, s2, s3, s4]
        num_classes: int = 10
    ):
        super().__init__()
        self.in_channels = 64  # canaux après le stem, mis à jour dans _make_layer

        # ── Stem : première couche convolutive ──────────────────────────────
        # Noyau 3×3 (adapté CIFAR-10) au lieu de 7×7 (ImageNet)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
            # Pas de MaxPool : images 32×32 trop petites
        )

        # ── Quatre stages de blocs résiduels ────────────────────────────────
        self.stage1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.stage2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.stage3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.stage4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # ── Tête de classification ───────────────────────────────────────────
        self.gap = nn.AdaptiveAvgPool2d((1, 1))   # Global Average Pooling
        self.fc  = nn.Linear(512 * block.expansion, num_classes)

        # ── Initialisation He pour toutes les couches convolutives ───────────
        self._init_weights()

    def _make_layer(self, block, mid_channels: int, num_blocks: int, stride: int):
        """
        Construit un stage composé de `num_blocks` blocs résiduels.

        Le premier bloc utilise le stride demandé (pour sous-échantillonner
        si stride=2) ; les blocs suivants ont stride=1.
        """
        layers = []

        # Premier bloc : peut changer résolution ET nombre de canaux
        if block == BasicBlock:
            layers.append(block(self.in_channels, mid_channels, stride))
            self.in_channels = mid_channels * block.expansion
        else:  # Bottleneck
            layers.append(block(self.in_channels, mid_channels, stride))
            self.in_channels = mid_channels * block.expansion

        # Blocs suivants : même résolution, même nombre de canaux
        for _ in range(1, num_blocks):
            if block == BasicBlock:
                layers.append(block(self.in_channels, mid_channels, stride=1))
            else:
                layers.append(block(self.in_channels, mid_channels, stride=1))

        return nn.Sequential(*layers)

    def _init_weights(self):
        """
        Initialisation de He (Kaiming) pour les couches Conv2d,
        et initialisation constante pour les BatchNorm.
        Référence : He et al., 'Delving Deep into Rectifiers', ICCV 2015.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)   # gamma = 1
                nn.init.zeros_(m.bias)    # beta  = 0
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)      # [B, 64, 32, 32]

        x = self.stage1(x)    # [B,  64, 32, 32]
        x = self.stage2(x)    # [B, 128, 16, 16]
        x = self.stage3(x)    # [B, 256,  8,  8]
        x = self.stage4(x)    # [B, 512,  4,  4]

        x = self.gap(x)       # [B, 512,  1,  1]
        x = x.flatten(1)      # [B, 512]
        x = self.fc(x)        # [B, num_classes]
        return x


# ──────────────────────────────────────────────────────────────────────────────
# 4.  FONCTIONS DE CONSTRUCTION DES VARIANTES
# ──────────────────────────────────────────────────────────────────────────────

def resnet18(num_classes: int = 10) -> ResNet:
    """ResNet-18 : blocs basiques, [2, 2, 2, 2] blocs par stage. ~11,7 M params."""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)

def resnet34(num_classes: int = 10) -> ResNet:
    """ResNet-34 : blocs basiques, [3, 4, 6, 3] blocs par stage. ~21,8 M params."""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)

def resnet50(num_classes: int = 10) -> ResNet:
    """ResNet-50 : blocs bottleneck, [3, 4, 6, 3] blocs par stage. ~25,6 M params."""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)

def resnet101(num_classes: int = 10) -> ResNet:
    """ResNet-101 : blocs bottleneck, [3, 4, 23, 3] blocs par stage. ~44,5 M params."""
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes)

def resnet152(num_classes: int = 10) -> ResNet:
    """ResNet-152 : blocs bottleneck, [3, 8, 36, 3] blocs par stage. ~60,2 M params."""
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes)


# ──────────────────────────────────────────────────────────────────────────────
# 5.  TEST RAPIDE (exécution directe du fichier)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositif : {device}\n")

    # Lot fictif CIFAR-10 : 4 images, 3 canaux, 32×32 pixels
    x = torch.randn(4, 3, 32, 32).to(device)

    for name, model_fn in [
        ("ResNet-18",  resnet18),
        ("ResNet-34",  resnet34),
        ("ResNet-50",  resnet50),
    ]:
        model = model_fn(num_classes=10).to(device)
        y     = model(x)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{name:12s} | sortie: {list(y.shape)} | paramètres: {n_params:.1f} M")
