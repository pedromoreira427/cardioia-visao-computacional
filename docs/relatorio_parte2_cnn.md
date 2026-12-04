# Relatório da Parte 2: classificação de cardiomegalia com CNN

**Projeto:** CardioIA Fase 4, Visão Computacional na Clínica · **Aluno:** Pedro Gustavo França Moreira (RM 568262) · **Notebook:** [`notebooks/02_cnn_classificacao.ipynb`](../notebooks/02_cnn_classificacao.ipynb)

## 1. As duas abordagens

| | CNN simples do zero | ResNet18 com transfer learning |
|---|---|---|
| Arquitetura | 4 blocos conv 3×3 + BatchNorm + ReLU + max pooling (16, 32, 64 e 128 filtros), global average pooling, dropout 0,4, densa de 64, saída 1 | ResNet18 do ImageNet (torchvision) com a última camada trocada por dropout 0,3 + 512 → 1 |
| Parâmetros treinados | 299.697 (todos) | fase 1: 513 (só a cabeça); fase 2: 8.394.241 (`layer4` + cabeça) de 11,2 milhões |
| Entrada | 1×128×128, z-score do treino | 3×128×128 (cinza repetido), normalização do ImageNet |
| Treino | até 15 épocas, lr máx. 3e-3 | fase 1: até 4 épocas, lr 3e-3; fase 2: até 8 épocas, lr 3e-4 |

Itens comuns: AdamW (weight decay 1e-4), *one-cycle learning rate*, lotes de 64, BCE com peso 3 para os positivos (compensa a proporção 1:3), data augmentation leve sem espelhamento e **early stopping pela AUC de validação**, guardando os pesos da melhor época. Escolhi a ResNet18 e não a VGG16 porque tem 12 vezes menos parâmetros (11 milhões contra 138 milhões), o que torna o fine-tuning possível em CPU.

O **limiar de decisão** de cada modelo foi o que maximiza o F1 na validação (CNN 0,64; ResNet 0,40). O teste só foi usado no fim, uma vez.

## 2. Resultados no teste (2.328 imagens, 25% com cardiomegalia, pacientes que não estão no treino)

| Modelo | Acurácia | Precisão | Recall | Especificidade | F1 | AUC-ROC |
|---|---|---|---|---|---|---|
| **CNN do zero** | **0,843** | **0,660** | **0,768** | **0,868** | **0,710** | **0,908** |
| ResNet18 (transfer) | 0,770 | 0,528 | 0,746 | 0,778 | 0,618 | 0,848 |

Matrizes de confusão: a CNN acertou 447 dos 582 casos de cardiomegalia (135 falsos negativos) com 230 falsos positivos; a ResNet acertou 434 (148 falsos negativos) com 388 falsos positivos. Prints: [`img/07_matrizes_roc.png`](img/07_matrizes_roc.png) e [`img/08_comparacao_metricas.png`](img/08_comparacao_metricas.png).

**Teste completo, na prevalência real (22.433 imagens, 2,6% positivas).** A AUC quase não muda (CNN 0,902; ResNet 0,847), mas a precisão cai para 0,12 (CNN) e 0,08 (ResNet): com poucos doentes, até uma taxa pequena de falso positivo gera muitos alarmes (3.167 para 447 acertos, no caso da CNN). Por isso a acurácia sozinha engana: um modelo que respondesse sempre "normal" teria 97% de acurácia e recall zero.

## 3. Por que a CNN do zero venceu o transfer learning

O resultado esperado seria o contrário. Três motivos, todos visíveis no notebook:

1. **Domínio distante.** Os filtros da ResNet foram aprendidos em fotos coloridas do ImageNet. Com o backbone congelado, a AUC parou em 0,73: essas características pouco dizem sobre a silhueta do coração em tons de cinza.
2. **Overfitting no fine-tuning.** Liberar a `layer4` dá 8,4 milhões de parâmetros para 7.800 imagens. A perda de treino caiu de 0,88 para 0,19 enquanto a de validação subiu depois da 4ª época de fine-tuning (curvas em [`img/06_curvas_treino.png`](img/06_curvas_treino.png)). O early stopping guardou a melhor época (AUC de validação 0,852).
3. **A tarefa é de forma, não de textura.** Cardiomegalia é "o coração ocupa mais da metade do tórax". Uma rede pequena, treinada só nesse tipo de imagem, aprende isso bem com 300 mil parâmetros.

Com GPU, os próximos passos seriam fine-tuning da rede inteira com taxa de aprendizado menor, entrada em 224 px e pesos pré-treinados em raio-X (por exemplo, os do TorchXRayVision), que tendem a superar o ImageNet nesse domínio.

## 4. Interpretabilidade (Grad-CAM)

Nos acertos, o mapa da ResNet18 se concentra na área cardíaca. Num falso negativo, o calor ficou no ombro, ou seja, a rede olhou para o lugar errado ([`img/09_gradcam.png`](img/09_gradcam.png)). Entre os exemplos positivos do treino aparecem marca-passos e eletrodos, o que indica um **atalho possível**: pacientes cardíacos costumam ter mais dispositivos, e a rede pode aprender o dispositivo em vez do coração (não medi essa frequência; fica como ponto a investigar). O Grad-CAM no protótipo existe para que esse tipo de erro fique visível para quem usa.

## 5. Protótipo

Aplicação Flask (`prototipo/app.py`): upload de imagem (PNG, JPG, BMP ou WEBP) ou escolha de um dos 12 exames do teste; pré-processamento idêntico ao do treino; resultado dos dois modelos com probabilidade, limiar, faixa de leitura em linguagem simples ("perto do limiar" quando a diferença é menor que 0,15), Grad-CAM e as métricas do modelo. O modelo principal é o de maior AUC no teste (hoje, a CNN). Há também a rota `POST /api/classificar`, que devolve JSON para integração com os outros módulos do CardioIA. Prints: [`img/10_prototipo_inicio.png`](img/10_prototipo_inicio.png) e [`img/11_prototipo_resultado.png`](img/11_prototipo_resultado.png).

## 6. Limitações

- Rótulos do NIH extraídos de laudos por mineração de texto, com erro.
- Resolução de 128 px e treino só em CPU (o tempo registrado na célula da CNN inclui uma suspensão do computador durante a madrugada; o treino em si levou cerca de 30 minutos).
- O protótipo não verifica se a imagem enviada é de fato um raio-X de tórax frontal.
- Uso exclusivamente acadêmico: não serve para diagnóstico.
