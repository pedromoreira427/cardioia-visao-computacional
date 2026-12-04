# Relatório da Parte 1: pré-processamento e organização das imagens

**Projeto:** CardioIA Fase 4, Visão Computacional na Clínica · **Aluno:** Pedro Gustavo França Moreira (RM 568262) · **Notebook:** [`notebooks/01_preprocessamento.ipynb`](../notebooks/01_preprocessamento.ipynb)

## 1. Dataset escolhido

**NIH ChestX-ray14** (Wang et al., 2017): 112.120 raios-X de tórax frontais de 30.805 pacientes, com 14 achados rotulados por mineração de texto dos laudos. É o dataset indicado no enunciado. Uso a versão **ChestMNIST 128×128** do MedMNIST v2 (Yang et al., 2023, licença CC BY 4.0), que traz as mesmas imagens recortadas e reduzidas, com os splits oficiais.

**Por que essa versão:** o arquivo original tem 42 GB em 1024×1024, inviável para treinar em CPU num prazo curto. A 128×128 ainda mostra bem a silhueta do coração (ver `docs/img/03_resolucoes.png`: a 32 px ela some). O arquivo de 1,4 GB tem o MD5 conferido no notebook.

**Tarefa:** o CardioIA é um projeto de cardiologia, então dos 14 achados uso a **cardiomegalia** (aumento da área do coração na radiografia, ligado a insuficiência cardíaca, hipertensão e valvopatias). Problema binário: cardiomegalia sim (1) ou não (0). As imagens com outras doenças ficam entre os negativos, de propósito: o modelo precisa aprender o tamanho do coração, e não só "o pulmão está anormal".

## 2. Etapas do pipeline

| # | Etapa | O que foi feito | Justificativa |
|---|---|---|---|
| 1 | Download e integridade | Download do Zenodo e conferência do MD5 | garantir que o arquivo veio inteiro |
| 2 | Exploração | Frequência dos 14 achados, prevalência por split e coocorrências | entender o desbalanceamento antes de decidir |
| 3 | Rótulo binário | coluna `cardiomegaly` dos 14 rótulos | foco cardiológico |
| 4 | Amostragem | todos os positivos + 3 negativos sorteados por positivo, em cada split (semente 42) | prevalência de só 2,5%; treino em CPU |
| 5 | Leitura eficiente | o `.npz` é lido em blocos de 4.000 imagens e só as sorteadas ficam na memória | o treino inteiro ocuparia 1,3 GB de RAM |
| 6 | Redimensionamento | 128×128 nas duas redes; uploads passam por cinza → recorte central quadrado → bilinear 128×128 | mesma entrada no treino e no protótipo |
| 7 | Normalização | CNN do zero: [0, 1] e z-score com média e desvio **do treino**. ResNet18: cinza repetido em 3 canais e normalização do **ImageNet** | cada rede recebe a escala que espera; estatísticas só do treino evitam vazamento |
| 8 | Conversão de formatos | uint8 (N, H, W) → float32 (N, C, H, W) do PyTorch; 1 → 3 canais para a ResNet; 12 imagens do teste exportadas em PNG para o protótipo | entrada das redes e teste do upload |
| 9 | Data augmentation (só no treino) | rotação ±7°, translação ±6% e zoom ±7%, sorteados a cada lote; **sem espelhamento** | espelhar poria o coração do lado direito (anatomia rara) |
| 10 | Persistência | `data/processed/cardiomegalia_128.npz` (uint8, 4× menor que float32) e `estatisticas.json` | a Parte 2 e o protótipo leem a mesma configuração |

## 3. Treino, validação e teste

Uso os splits oficiais do MedMNIST. O **teste é a lista oficial do NIH, separada por paciente** do treino: nenhum paciente do teste aparece no treino, o que evita resultados inflados por reconhecer a mesma pessoa. A validação vem do conjunto de treino original e é usada só para early stopping e para escolher o limiar de decisão.

| Conjunto | Imagens no ChestMNIST | Cardiomegalia (prevalência) | Amostra usada (1:3) |
|---|---|---|---|
| Treino | 78.468 | 1.950 (2,49%) | 7.800 (1.950 + 5.850) |
| Validação | 11.219 | 240 (2,14%) | 960 (240 + 720) |
| Teste | 22.433 | 582 (2,59%) | 2.328 (582 + 1.746) |

Em 39% dos casos a cardiomegalia é o único achado; nos demais, aparece mais com derrame pleural (38%) e infiltração (21%). Média e desvio do treino após a conversão para [0, 1]: 0,496 e 0,247.

## 4. Decisões e limitações

- **Proporção 1:3 em vez da real.** Facilita o treino e não descarta nenhum positivo, mas deixa as métricas mais otimistas que num cenário real. Por isso a Parte 2 também avalia no **teste completo** (22.433 imagens, prevalência de 2,6%).
- **Rótulos com ruído.** Os rótulos do NIH vêm de processamento automático de laudos, não de leitura das imagens. Isso limita o desempenho máximo de qualquer modelo.
- **Resolução.** 128 px é suficiente para a silhueta cardíaca, mas perde detalhes finos. Para outros achados (nódulos, por exemplo) seria preciso resolução maior.
- **A validação pode compartilhar pacientes com o treino**, porque não há garantia de que o MedMNIST a separou por paciente. O efeito fica restrito à escolha do limiar e do early stopping; o teste, que mede o resultado final, é separado por paciente.

## Referências

- Wang, X. et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks*. CVPR, 2017.
- Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data, 2023.
