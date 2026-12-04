# CardioIA Visão: triagem de cardiomegalia em raio-X de tórax com CNN

**Pipeline completo de visão computacional em imagens médicas: pré-processamento do NIH ChestX-ray14, CNN treinada do zero contra ResNet18 com transfer learning e um protótipo web em Flask que mostra a probabilidade e o mapa Grad-CAM de cada exame.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white) ![Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

## ✨ Destaques

- **CNN do zero com AUC de 0,908 e recall de 0,77** para cardiomegalia no teste, com pacientes que não aparecem no treino.
- **Comparação honesta com transfer learning:** a ResNet18 do ImageNet ficou atrás (AUC de 0,848), e o motivo (domínio distante e overfitting no fine-tuning) está medido nas curvas.
- **Avaliação também na prevalência real** (22.433 exames, 2,6% positivos), mostrando por que a acurácia engana em dados médicos.
- **Protótipo Flask com Grad-CAM:** upload, probabilidade, limiar, leitura em linguagem simples e o mapa de onde a rede olhou.
- **Pipeline que cabe em 8 GB de RAM e CPU:** leitura do dataset em blocos, sem GPU.

![Resultado no protótipo](docs/img/11_prototipo_resultado.png)

> ⚠️ Projeto acadêmico (FIAP, Fase 4 do CardioIA). Não deve ser usado para diagnóstico.

---

## 📜 Descrição

A Fase 4 do CardioIA leva o projeto para as **imagens médicas**. O protótipo responde a uma pergunta de triagem: **este raio-X de tórax sugere cardiomegalia** (coração aumentado)? A cardiomegalia aparece na radiografia como uma silhueta cardíaca maior que metade da largura do tórax e está ligada a insuficiência cardíaca, hipertensão e doenças das válvulas.

**Parte 1, pré-processamento.** NIH ChestX-ray14 (112 mil raios-X, versão ChestMNIST 128×128), rótulo binário a partir dos 14 achados, amostragem 1:3 para lidar com a prevalência de 2,5%, leitura em blocos para caber em 8 GB de RAM, normalização separada para cada rede, conversão de formatos e data augmentation sem espelhamento. Relatório: [`docs/relatorio_parte1_preprocessamento.md`](docs/relatorio_parte1_preprocessamento.md).

**Parte 2, classificação.** Duas abordagens com os mesmos dados: uma CNN de 4 blocos treinada do zero e uma ResNet18 pré-treinada no ImageNet (primeiro só a cabeça, depois fine-tuning da `layer4`). Limiar escolhido na validação, avaliação no teste separado por paciente, com acurácia, precisão, recall, especificidade, F1, AUC e matriz de confusão, e também no teste completo, na prevalência real. Relatório: [`docs/relatorio_parte2_cnn.md`](docs/relatorio_parte2_cnn.md).

**Protótipo.** Aplicação Flask: o usuário envia um raio-X (ou escolhe um exame do teste), e a página mostra a probabilidade de cada modelo, o limiar, uma faixa de leitura em linguagem simples e o **Grad-CAM**, que indica onde a rede olhou. Também há uma rota `POST /api/classificar` que devolve JSON.

## 📊 Resultados

Teste com 2.328 raios-X (25% com cardiomegalia), limiar escolhido na validação:

| Modelo | Acurácia | Precisão | Recall | Especificidade | F1 | AUC-ROC |
|---|---|---|---|---|---|---|
| **CNN do zero** | **0,843** | **0,660** | **0,768** | **0,868** | **0,710** | **0,908** |
| ResNet18 (transfer) | 0,770 | 0,528 | 0,746 | 0,778 | 0,618 | 0,848 |

No teste completo (22.433 exames, 2,6% positivos), a AUC se mantém (0,902 e 0,847), mas a precisão cai para 0,12 e 0,08: em triagem real, cada alerta precisa de confirmação médica.

![Matrizes de confusão e curva ROC](docs/img/07_matrizes_roc.png)

![Grad-CAM](docs/img/09_gradcam.png)

---

## 📁 Estrutura de pastas

```
cardioia-visao-computacional/
├── notebooks/
│   ├── 01_preprocessamento.ipynb     # Parte 1 (roda no Colab ou local)
│   └── 02_cnn_classificacao.ipynb    # Parte 2: CNN do zero, ResNet18, métricas, Grad-CAM
├── src/cardioia_cv/
│   ├── dados.py                      # leitura em blocos, amostragem, normalização, upload
│   └── modelos.py                    # CNN, ResNet18, treino, métricas, Grad-CAM
├── prototipo/
│   ├── app.py                        # Flask: upload, resultado e API JSON
│   ├── templates/                    # páginas HTML
│   └── amostras/                     # 12 raios-X do teste em PNG
├── models/                           # pesos treinados (.pt) e limiares/métricas (JSON)
├── resultados/                       # métricas em CSV e histórico de treino
├── docs/
│   ├── relatorio_parte1_preprocessamento.md / .pdf
│   ├── relatorio_parte2_cnn.md / .pdf
│   └── img/                          # gráficos e prints das métricas
└── data/                             # baixado pelo notebook (fora do Git)
```

## 🔧 Como executar

**No Google Colab:** [![Parte 1 no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedromoreira427/cardioia-visao-computacional/blob/main/notebooks/01_preprocessamento.ipynb) Parte 1 · [![Parte 2 no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedromoreira427/cardioia-visao-computacional/blob/main/notebooks/02_cnn_classificacao.ipynb) Parte 2 (o código roda em CPU; o treino completo leva cerca de 1 hora). A primeira célula clona o repositório e o notebook 01 baixa o dataset (1,4 GB). Rode o 01 e depois o 02.

**Localmente (Python 3.11):**

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_preprocessamento.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_cnn_classificacao.ipynb
```

**Protótipo** (usa os pesos já salvos em `models/`, não precisa retreinar):

```bash
python prototipo/app.py
```

Abra http://127.0.0.1:5000. Para a API:

```bash
curl -F "imagem=@prototipo/amostras/<arquivo>.png" http://127.0.0.1:5000/api/classificar
```

## 🎥 Vídeo

[Apresentação no YouTube (3 min 31 s)](https://youtu.be/eUtgESwpdZM): pré-processamento, comparação entre a CNN do zero e a ResNet18, Grad-CAM e o protótipo Flask funcionando.

## 🗃 Dados e créditos

- NIH ChestX-ray14: Wang, X. et al., CVPR 2017. Imagens do NIH Clinical Center.
- ChestMNIST (MedMNIST v2): Yang, J. et al., Scientific Data 2023, licença CC BY 4.0.
- ResNet18 pré-treinada: torchvision (ImageNet).

## 👨‍🎓 Autor

**Pedro Gustavo França Moreira** · RM 568262 · FIAP, Tecnologia em Inteligência Artificial (turma 2TIAOA)
[LinkedIn](https://www.linkedin.com/in/pedrogu-moreira) · [GitHub](https://github.com/pedromoreira427)

Tutora: Sabrina Otoni · Atividade "Visão Computacional na Clínica" (Fase 4, Cap. 1).

## 📋 Licença

MIT. Ver [LICENSE](LICENSE).
