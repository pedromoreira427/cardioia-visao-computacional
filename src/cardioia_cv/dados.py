"""Leitura e pré-processamento do ChestMNIST (NIH ChestX-ray14) para a tarefa
binária cardiomegalia x sem cardiomegalia.

O arquivo chestmnist_128.npz tem 112 mil imagens 128x128 em tons de cinza.
Carregar o conjunto de treino inteiro ocuparia 1,3 GB de RAM, então as imagens
são lidas em blocos direto do .npz e só as selecionadas ficam na memória.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

URL_128 = "https://zenodo.org/records/10519652/files/chestmnist_128.npz?download=1"
MD5_128 = "db107e5590b27930b62dbaf558aebee3"

# Índice da coluna "cardiomegaly" entre os 14 rótulos do ChestMNIST.
IDX_CARDIOMEGALIA = 1
CLASSES = ["Sem cardiomegalia", "Cardiomegalia"]
TAMANHO = 128

# Média e desvio do ImageNet (usados no transfer learning).
IMAGENET_MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rotulos_binarios(caminho_npz: Path, split: str) -> np.ndarray:
    """Retorna 1 para cardiomegalia e 0 para o resto (14 rótulos -> 1)."""
    with np.load(caminho_npz) as z:
        rotulos = z[f"{split}_labels"]
    return rotulos[:, IDX_CARDIOMEGALIA].astype(np.int64)


def ler_imagens(caminho_npz: Path, split: str, indices: np.ndarray, bloco: int = 4000) -> np.ndarray:
    """Lê só as imagens de `indices`, percorrendo o .npy interno em blocos.

    Funciona com .npz comprimido ou não, porque lê o fluxo em sequência.
    """
    indices = np.sort(np.asarray(indices))
    saida = np.empty((len(indices), TAMANHO, TAMANHO), dtype=np.uint8)
    with zipfile.ZipFile(caminho_npz) as zf, zf.open(f"{split}_images.npy") as f:
        versao = np.lib.format.read_magic(f)
        leitor = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[versao]
        forma, _, dtype = leitor(f)
        n, h, w = forma
        assert (h, w) == (TAMANHO, TAMANHO) and dtype == np.uint8
        por_img = h * w
        pos = 0
        for inicio in range(0, n, bloco):
            qtd = min(bloco, n - inicio)
            buf = np.frombuffer(f.read(qtd * por_img), dtype=np.uint8).reshape(qtd, h, w)
            fim = inicio + qtd
            # Índices que caem neste bloco.
            j = pos
            while j < len(indices) and indices[j] < fim:
                j += 1
            if j > pos:
                saida[pos:j] = buf[indices[pos:j] - inicio]
                pos = j
            if pos == len(indices):
                break
    return saida


def amostrar_indices(rotulos: np.ndarray, razao_neg: int, semente: int) -> np.ndarray:
    """Mantém todos os positivos e sorteia `razao_neg` negativos para cada positivo."""
    rng = np.random.default_rng(semente)
    pos = np.flatnonzero(rotulos == 1)
    neg = np.flatnonzero(rotulos == 0)
    neg = rng.choice(neg, size=min(len(neg), razao_neg * len(pos)), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def para_float(imagens_u8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1], formato (N, 1, H, W)."""
    return (imagens_u8.astype(np.float32) / 255.0)[:, None, :, :]


def padronizar_cnn(x01: np.ndarray, media: float, desvio: float) -> np.ndarray:
    """Padronização z-score com média e desvio calculados só no treino."""
    return (x01 - media) / desvio


def padronizar_imagenet(x01: np.ndarray) -> np.ndarray:
    """Cinza (N, 1, H, W) -> RGB (N, 3, H, W) normalizado com as estatísticas do ImageNet."""
    x3 = np.repeat(x01, 3, axis=1)
    return (x3 - IMAGENET_MEDIA[None, :, None, None]) / IMAGENET_DESVIO[None, :, None, None]


def preparar_imagem_upload(img_pil, tamanho: int = TAMANHO) -> np.ndarray:
    """Imagem qualquer enviada pelo usuário -> uint8 (H, W) igual ao dataset.

    Converte para tons de cinza, corta o centro em quadrado e redimensiona.
    """
    from PIL import Image

    img = img_pil.convert("L")
    w, h = img.size
    lado = min(w, h)
    img = img.crop(((w - lado) // 2, (h - lado) // 2, (w + lado) // 2, (h + lado) // 2))
    img = img.resize((tamanho, tamanho), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)
