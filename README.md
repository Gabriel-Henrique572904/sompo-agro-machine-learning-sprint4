# Machine Learning & Modeling — Sprint 3

## Objetivo

Construir, avaliar e interpretar modelos capazes de prever a ocorrência de falha em máquinas utilizando características operacionais.

A Sprint 3 evolui o baseline produzido na Sprint 2, corrigindo limitações relacionadas à pequena quantidade de registros, ao uso de poucas variáveis e ao possível vazamento de dados.

## Conjunto de dados

O treinamento utiliza o **AI4I 2020 Predictive Maintenance Dataset**, contendo 10.000 registros e 14 colunas.

O AI4I é um conjunto público de dados sintéticos realistas, desenvolvido para representar condições de manutenção preditiva industrial.

Fontes:

* [AI4I 2020 no Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
* [AI4I 2020 no UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

A `Base_Ouro_V2_SompoAgro.csv`, construída na Sprint 2 pela integração de conjuntos públicos de manutenção, agricultura e logística, foi preservada como histórico da evolução do projeto. O treinamento da Sprint 3 utiliza o AI4I completo para manter coerência entre as variáveis operacionais e o alvo previsto.

## Variável-alvo

A variável-alvo utilizada é:

```text
Machine failure
```

* `0`: máquina sem falha;
* `1`: máquina com falha.

A base possui forte desbalanceamento:

* 9.661 registros sem falha;
* 339 registros com falha.

## Variáveis utilizadas

Foram utilizadas seis características operacionais:

* `Type`;
* `Air temperature [K]`;
* `Process temperature [K]`;
* `Rotational speed [rpm]`;
* `Torque [Nm]`;
* `Tool wear [min]`.

As colunas `UDI` e `Product ID` foram excluídas por serem identificadores.

As colunas `TWF`, `HDF`, `PWF`, `OSF` e `RNF` não foram utilizadas porque representam tipos de falha diretamente relacionados à variável-alvo, o que poderia causar vazamento de dados.

## Preparação dos dados

O processamento incluiu:

* verificação de duplicidades e valores ausentes;
* One-Hot Encoding da variável `Type`;
* padronização das variáveis numéricas com `StandardScaler`;
* divisão holdout estratificada;
* 80% dos registros para treinamento;
* 20% dos registros para teste;
* balanceamento de pesos durante o treinamento.

## Modelos avaliados

Foram treinados dois algoritmos:

1. Regressão Logística;
2. Random Forest.

O Random Forest também passou por tuning básico com `GridSearchCV` e validação cruzada estratificada.

Melhores parâmetros encontrados:

* `n_estimators`: 400;
* `max_depth`: sem limite fixo;
* `min_samples_split`: 2;
* `min_samples_leaf`: 2.

## Resultados

| Modelo                 | Accuracy | Precision | Recall | F1-score |    AUC |
| ---------------------- | -------: | --------: | -----: | -------: | -----: |
| Regressão Logística    |   82,45% |    14,18% | 82,35% |   24,19% | 90,70% |
| Random Forest          |   98,00% |    91,18% | 45,59% |   60,78% | 96,34% |
| Random Forest ajustado |   98,10% |    80,00% | 58,82% |   67,80% | 96,99% |

O Random Forest ajustado foi selecionado como modelo final por apresentar o melhor equilíbrio entre precision, recall, F1-score e AUC.

No conjunto de teste, o modelo final:

* identificou 40 das 68 falhas;
* gerou 10 falsos alarmes;
* não identificou 28 falhas;
* classificou corretamente 1.922 registros sem falha.

## Variáveis mais importantes

| Variável                | Importância |
| ----------------------- | ----------: |
| Torque                  |      30,53% |
| Velocidade de rotação   |      30,13% |
| Desgaste da ferramenta  |      20,01% |
| Temperatura do ar       |      10,15% |
| Temperatura do processo |       7,22% |
| Tipo do produto         |       1,98% |

Torque, velocidade de rotação e desgaste da ferramenta foram os sinais mais relevantes para as decisões do modelo.

Essas importâncias representam a contribuição das variáveis para as previsões do Random Forest e não comprovam, isoladamente, uma relação causal.

## Estrutura do projeto

```text
Machine Learning & Modeling
├── Dados
│   ├── ai4i2020.csv
│   └── Base_Ouro_V2_SompoAgro.csv
├── Evidências
├── Notebook
│   └── Sprint3_Machine_Learning_SompoAgro.ipynb
├── .gitignore
└── README.md
```
## Modelo exportado

O pipeline final foi exportado localmente no formato `.joblib` para integração com o MVP desenvolvido em Computational Thinking with Python.

Por se tratar de um artefato binário gerado automaticamente, o arquivo não é versionado neste repositório. A célula localizada no final do notebook permite reproduzir e baixar o modelo treinado.


## Como executar

1. Baixe ou clone este repositório.
2. Abra `Sprint3_Machine_Learning_SompoAgro.ipynb` no Google Colab.
3. Selecione **Ambiente de execução → Executar tudo**.
4. Quando solicitado, envie os dois arquivos presentes na pasta `Dados`.
5. Aguarde o treinamento, o tuning e a geração dos resultados.

## Bibliotecas utilizadas

* pandas;
* matplotlib;
* seaborn;
* scikit-learn.

## Limitações

O AI4I é um conjunto sintético realista e possui forte desbalanceamento entre máquinas com e sem falha.

Embora o modelo final apresente AUC de 96,99%, ainda deixou de identificar 28 das 68 falhas presentes no conjunto de teste. Como evolução futura, podem ser avaliados outros métodos de balanceamento, ajuste do limiar de decisão e validação com dados coletados em campo.

## Contexto acadêmico

Trabalho desenvolvido para a disciplina **Machine Learning & Modeling — Sprint 3**, no contexto do Challenge FIAP/Sompo Agro.
