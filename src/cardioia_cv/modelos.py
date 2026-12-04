"""Modelos (CNN do zero e ResNet18 com transfer learning), treino, métricas e Grad-CAM."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


class CNNSimples(nn.Module):
    """CNN pequena treinada do zero: 4 blocos (conv-BN-ReLU) + max pooling e cabeça densa.

    Entrada (N, 1, 128, 128). Saída: 1 logit (cardiomegalia).
    """

    def __init__(self, dropout: float = 0.4):
        super().__init__()

        def bloco(cin, cout, n_conv=2):
            camadas = []
            for k in range(n_conv):
                camadas += [nn.Conv2d(cin if k == 0 else cout, cout, 3, padding=1, bias=False),
                            nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return nn.Sequential(*camadas, nn.MaxPool2d(2))

        # O 1º bloco tem uma convolução só: em 128x128 ele é o trecho mais caro em CPU.
        self.features = nn.Sequential(bloco(1, 16, 1), bloco(16, 32), bloco(32, 64), bloco(64, 128))
        self.cabeca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 64),
            nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.cabeca(self.features(x)).squeeze(1)

    def camada_gradcam(self):
        return self.features[-1]


class ResNetTransfer(nn.Module):
    """ResNet18 pré-treinada no ImageNet com a última camada trocada por 1 saída."""

    def __init__(self, pretreinado: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.rede = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretreinado else None)
        self.rede.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.rede.fc.in_features, 1))

    def forward(self, x):
        return self.rede(x).squeeze(1)

    def congelar_backbone(self, ate_layer: str | None = None):
        """Congela tudo menos a cabeça; com `ate_layer='layer4'` libera também a layer4."""
        for nome, p in self.rede.named_parameters():
            livre = nome.startswith("fc.") or (ate_layer is not None and nome.startswith(ate_layer + "."))
            p.requires_grad = livre

    def camada_gradcam(self):
        return self.rede.layer4


def aumentar(x: torch.Tensor) -> torch.Tensor:
    """Data augmentation leve, sem espelhamento (o coração fica do lado esquerdo do tórax).

    Pequena rotação (até 7 graus), translação (até 6%) e zoom (0,93 a 1,07) por imagem.
    """
    n = x.shape[0]
    ang = (torch.rand(n) * 2 - 1) * (7 * np.pi / 180)
    esc = 1 + (torch.rand(n) * 2 - 1) * 0.07
    tx, ty = [(torch.rand(n) * 2 - 1) * 0.06 for _ in range(2)]
    cos, sen = torch.cos(ang) / esc, torch.sin(ang) / esc
    theta = torch.stack([torch.stack([cos, -sen, tx], 1), torch.stack([sen, cos, ty], 1)], 1)
    grade = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grade, padding_mode="border", align_corners=False)


@torch.no_grad()
def prever_proba(modelo: nn.Module, x: np.ndarray, lote: int = 256) -> np.ndarray:
    modelo.eval()
    saidas = []
    for i in range(0, len(x), lote):
        saidas.append(torch.sigmoid(modelo(torch.from_numpy(x[i:i + lote]))).numpy())
    return np.concatenate(saidas)


def treinar(modelo, x_tr, y_tr, x_val, y_val, epocas=10, lote=64, lr=1e-3, peso_pos=1.0,
            augment=True, paciencia=4, semente=42, log=print):
    """Treino com BCE ponderada, AdamW, cosine LR e early stopping pela AUC de validação.

    Retorna o histórico (perda, AUC de validação) e deixa no modelo os melhores pesos.
    """
    torch.manual_seed(semente)
    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    passos = epocas * int(np.ceil(len(x_tr) / lote))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=passos, pct_start=0.15)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(peso_pos))
    hist = {"perda_treino": [], "perda_val": [], "auc_val": []}
    melhor, melhor_estado, sem_melhora = -1.0, None, 0
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))
    for ep in range(1, epocas + 1):
        t0 = time.time()
        modelo.train()
        perm = torch.randperm(len(xt))
        soma = 0.0
        for i in range(0, len(xt), lote):
            idx = perm[i:i + lote]
            xb, yb = xt[idx], yt[idx]
            if augment:
                xb = aumentar(xb)
            opt.zero_grad()
            perda = crit(modelo(xb), yb)
            perda.backward()
            opt.step()
            sched.step()
            soma += perda.item() * len(idx)
        p_val = prever_proba(modelo, x_val)
        perda_val = float(F.binary_cross_entropy(torch.from_numpy(p_val).clamp(1e-6, 1 - 1e-6),
                                                 torch.from_numpy(y_val.astype(np.float32))))
        auc = roc_auc_score(y_val, p_val)
        hist["perda_treino"].append(soma / len(xt))
        hist["perda_val"].append(perda_val)
        hist["auc_val"].append(auc)
        log(f"época {ep:2d}/{epocas} | perda treino {soma / len(xt):.4f} | perda val {perda_val:.4f} "
            f"| AUC val {auc:.4f} | {time.time() - t0:.0f}s")
        if auc > melhor:
            melhor, sem_melhora = auc, 0
            melhor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                log(f"early stopping: {paciencia} épocas sem melhorar a AUC de validação")
                break
    modelo.load_state_dict(melhor_estado)
    return hist


def escolher_limiar(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Limiar que maximiza o F1 na validação (o teste não é usado para escolher nada)."""
    candidatos = np.unique(np.round(p_val, 4))
    f1s = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in candidatos]
    return float(candidatos[int(np.argmax(f1s))])


def metricas(y: np.ndarray, p: np.ndarray, limiar: float) -> dict:
    pred = (p >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "limiar": round(limiar, 4),
        "acuracia": accuracy_score(y, pred),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "especificidade": float(tn / (tn + fp)),
        "f1": f1_score(y, pred, zero_division=0),
        "auc_roc": roc_auc_score(y, p),
        "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn),
    }


def gradcam(modelo: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Mapa Grad-CAM (H, W) em [0, 1] para uma imagem (1, C, H, W)."""
    camada = modelo.camada_gradcam()
    guardado = {}
    h1 = camada.register_forward_hook(lambda m, i, o: guardado.__setitem__("ativ", o))
    h2 = camada.register_full_backward_hook(lambda m, gi, go: guardado.__setitem__("grad", go[0]))
    try:
        modelo.eval()
        estados = [p.requires_grad for p in modelo.parameters()]
        for p in modelo.parameters():
            p.requires_grad_(True)
        x = x.clone().requires_grad_(True)
        modelo.zero_grad()
        modelo(x).sum().backward()
        for p, e in zip(modelo.parameters(), estados):
            p.requires_grad_(e)
    finally:
        h1.remove()
        h2.remove()
    pesos = guardado["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((pesos * guardado["ativ"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
