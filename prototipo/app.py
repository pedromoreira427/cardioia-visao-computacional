"""Protótipo CardioIA Visão: upload de um raio-X de tórax e resultado dos dois modelos.

Rodar a partir da raiz do repositório:
    python prototipo/app.py
e abrir http://127.0.0.1:5000
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from matplotlib import colormaps
from PIL import Image, UnidentifiedImageError

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from cardioia_cv import dados, modelos  # noqa: E402

AMOSTRAS = RAIZ / "prototipo" / "amostras"
CFG = json.loads((RAIZ / "models" / "config_modelos.json").read_text(encoding="utf-8"))
MEDIA, DESVIO = CFG["media_treino"], CFG["desvio_treino"]

torch.set_grad_enabled(False)
cnn = modelos.CNNSimples()
cnn.load_state_dict(torch.load(RAIZ / "models" / "cnn_simples.pt", map_location="cpu"))
resnet = modelos.ResNetTransfer(pretreinado=False)
resnet.load_state_dict(torch.load(RAIZ / "models" / "resnet18_transfer.pt", map_location="cpu"))
cnn.eval()
resnet.eval()

MODELOS = {
    "cnn_simples": {
        "nome": "CNN simples (do zero)", "rede": cnn,
        "entrada": lambda u8: dados.padronizar_cnn(dados.para_float(u8), MEDIA, DESVIO).astype(np.float32),
        "metricas": CFG["metricas_teste"]["CNN do zero"],
    },
    "resnet18_transfer": {
        "nome": "ResNet18 (transfer learning)", "rede": resnet,
        "entrada": lambda u8: dados.padronizar_imagenet(dados.para_float(u8)).astype(np.float32),
        "metricas": CFG["metricas_teste"]["ResNet18 (transfer)"],
    },
}
# O modelo principal (mostrado primeiro) é o de maior AUC no teste.
MODELOS = dict(sorted(MODELOS.items(), key=lambda kv: -kv[1]["metricas"]["auc_roc"]))
PRINCIPAL = MODELOS[next(iter(MODELOS))]["nome"]

app = Flask(__name__)


@app.template_filter("br")
def numero_br(valor: float, casas: int = 2) -> str:
    """0.768 -> '0,77' (vírgula decimal)."""
    return f"{valor:.{casas}f}".replace(".", ",")

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
FORMATOS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def png_base64(arr_rgb_u8: np.ndarray, tamanho: int = 320) -> str:
    img = Image.fromarray(arr_rgb_u8).resize((tamanho, tamanho), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def sobrepor_mapa(cinza_u8: np.ndarray, cam: np.ndarray, alfa: float = 0.42) -> np.ndarray:
    base = np.repeat(cinza_u8[..., None], 3, axis=2).astype(np.float32) / 255
    calor = colormaps["jet"](cam)[..., :3]
    return (np.clip((1 - alfa) * base + alfa * calor, 0, 1) * 255).astype(np.uint8)


def faixa(prob: float, limiar: float) -> tuple[str, str]:
    """Texto e cor para leigos. A zona de dúvida fica a 0,15 do limiar."""
    if prob >= limiar + 0.15:
        return "Sugere cardiomegalia", "alto"
    if prob >= limiar:
        return "Possível cardiomegalia (perto do limiar)", "medio"
    if prob >= limiar - 0.15:
        return "Provavelmente sem cardiomegalia (perto do limiar)", "medio"
    return "Sem sinal de cardiomegalia", "baixo"


def analisar(img_pil: Image.Image, com_mapa: bool = True) -> dict:
    u8 = dados.preparar_imagem_upload(img_pil)[None]
    resultado = {"imagem": png_base64(np.repeat(u8[0][..., None], 3, axis=2)), "modelos": []}
    for chave, m in MODELOS.items():
        x = torch.from_numpy(m["entrada"](u8))
        prob = float(torch.sigmoid(m["rede"](x))[0])
        limiar = float(CFG["limiares"][chave])
        texto, nivel = faixa(prob, limiar)
        item = {
            "chave": chave, "nome": m["nome"], "probabilidade": round(prob, 4), "limiar": round(limiar, 4),
            "classe": dados.CLASSES[int(prob >= limiar)], "texto": texto, "nivel": nivel,
            "metricas": {k: round(float(m["metricas"][k]), 3) for k in ("recall", "precisao", "f1", "auc_roc")},
        }
        if com_mapa:
            with torch.enable_grad():
                cam = modelos.gradcam(m["rede"], x)
            item["mapa"] = png_base64(sobrepor_mapa(u8[0], cam))
        resultado["modelos"].append(item)
    return resultado


def abrir_imagem(dados_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(dados_bytes))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        abort(400, "Arquivo não é uma imagem válida.")


@app.get("/")
def inicio():
    amostras = sorted(p.name for p in AMOSTRAS.glob("*.png"))
    return render_template("index.html", amostras=amostras, cfg=CFG, modelos=MODELOS)


@app.route("/analisar", methods=["GET", "POST"])
def rota_analisar():
    """POST com arquivo ou amostra; GET /analisar?amostra=<nome> abre um exame do teste por link."""
    arq = request.files.get("imagem")
    amostra = request.values.get("amostra")
    if amostra:
        caminho = (AMOSTRAS / Path(amostra).name)
        if not caminho.exists():
            abort(404)
        img, nome = Image.open(caminho), caminho.name
    elif arq and arq.filename:
        if Path(arq.filename).suffix.lower() not in FORMATOS:
            abort(400, "Formato não aceito. Use PNG, JPG, BMP ou WEBP.")
        img, nome = abrir_imagem(arq.read()), arq.filename
    else:
        abort(400, "Envie uma imagem ou escolha uma amostra.")
    resultado = analisar(img)
    gabarito = None
    if nome.startswith("teste_"):
        gabarito = "Cardiomegalia" if nome.startswith("teste_cardiomegalia") else "Sem cardiomegalia"
    return render_template("resultado.html", r=resultado, nome=nome, gabarito=gabarito, principal=PRINCIPAL)


@app.post("/api/classificar")
def api_classificar():
    """API JSON (sem mapas) para integração com outros módulos do CardioIA."""
    arq = request.files.get("imagem")
    if not arq:
        return jsonify(erro="envie o arquivo no campo 'imagem'"), 400
    r = analisar(abrir_imagem(arq.read()), com_mapa=False)
    return jsonify(modelos=r["modelos"], aviso="Protótipo acadêmico. Não usar para diagnóstico.")


@app.get("/amostras/<path:nome>")
def amostras(nome):
    return send_from_directory(AMOSTRAS, nome)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def erro(e):
    msg = "Arquivo maior que 8 MB." if e.code == 413 else getattr(e, "description", str(e))
    return render_template("erro.html", msg=msg), e.code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
