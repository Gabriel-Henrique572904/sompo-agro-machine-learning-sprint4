# Machine Learning & Modeling — Sprint 3 e Sprint 4

## Objetivo

Desenvolver, avaliar e aplicar modelos de Machine Learning capazes de prever a ocorrência de falhas em máquinas utilizando características operacionais.

Na Sprint 3, foram desenvolvidos e comparados modelos preditivos, com seleção de um Random Forest ajustado.

Na Sprint 4, o modelo final foi integrado a uma aplicação interativa desenvolvida com Streamlit, permitindo inserir dados operacionais de um equipamento, estimar a probabilidade de falha e visualizar uma classificação de risco.

O projeto faz parte do Challenge FIAP/Sompo Agro.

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

## Modelos avaliados — Sprint 3

Foram treinados dois algoritmos:

1. Regressão Logística;
2. Random Forest.

O Random Forest também passou por tuning básico com `GridSearchCV` e validação cruzada estratificada.

Melhores parâmetros encontrados:

* `n_estimators`: 400;
* `max_depth`: sem limite fixo;
* `min_samples_split`: 2;
* `min_samples_leaf`: 2.

### Resultados

| Modelo | Accuracy | Precision | Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 82,45% | 14,18% | 82,35% | 24,19% | 90,70% |
| Random Forest | 98,00% | 91,18% | 45,59% | 60,78% | 96,34% |
| Random Forest ajustado | 98,10% | 80,00% | 58,82% | 67,80% | 96,99% |

O Random Forest ajustado foi selecionado como modelo final por apresentar o melhor equilíbrio entre precision, recall, F1-score e AUC.

No conjunto de teste, o modelo final:

* identificou 40 das 68 falhas;
* gerou 10 falsos alarmes;
* não identificou 28 falhas;
* classificou corretamente 1.922 registros sem falha.

## Variáveis mais importantes

| Variável | Importância |
|---|---:|
| Torque | 30,53% |
| Velocidade de rotação | 30,13% |
| Desgaste da ferramenta | 20,01% |
| Temperatura do ar | 10,15% |
| Temperatura do processo | 7,22% |
| Tipo do produto | 1,98% |

Torque, velocidade de rotação e desgaste da ferramenta foram os sinais mais relevantes para as decisões do modelo.

Essas importâncias representam a contribuição global das variáveis para as previsões do Random Forest e não comprovam, isoladamente, uma relação causal.

## Aplicação interativa — Sprint 4

Na Sprint 4, o modelo Random Forest ajustado foi integrado a uma aplicação desenvolvida com **Streamlit**.

A aplicação permite que o usuário informe os dados operacionais de um equipamento e solicite uma análise preditiva.

### Funcionalidades

* Seleção do tipo do equipamento: L, M ou H;
* Entrada da temperatura do ar;
* Entrada da temperatura do processo;
* Entrada da velocidade de rotação;
* Entrada do torque;
* Entrada do desgaste da ferramenta;
* Cálculo da probabilidade estimada de falha;
* Classificação do risco em BAIXO, MODERADO ou ALTO;
* Apresentação de uma interpretação dos resultados;
* Visualização gráfica da importância global das variáveis.

### Classificação do risco

A aplicação utiliza os seguintes intervalos demonstrativos:

| Probabilidade estimada | Classificação |
|---|---|
| Abaixo de 20% | BAIXO |
| De 20% até abaixo de 50% | MODERADO |
| Igual ou acima de 50% | ALTO |

Esses intervalos são critérios adotados para a demonstração da aplicação. Não representam limites oficiais ou faixas de risco validadas pela Sompo Agro.

### Cenários demonstrados

Foram utilizados três cenários para demonstrar o funcionamento da aplicação:

| Cenário | Probabilidade estimada | Classificação |
|---|---:|---|
| Baixo risco | 0,00% | BAIXO |
| Risco moderado | 44,78% | MODERADO |
| Alto risco | 71,88% | ALTO |

As capturas de tela dos três cenários estão organizadas na pasta `Evidências`.

### Interpretação dos resultados

Além da probabilidade e da classificação, a aplicação apresenta mensagens interpretativas para orientar a leitura dos resultados:

* **BAIXO:** recomenda manter o acompanhamento periódico do equipamento.
* **MODERADO:** recomenda atenção aos parâmetros operacionais e avaliação preventiva.
* **ALTO:** recomenda avaliação técnica e inspeção preventiva do equipamento.

A aplicação também apresenta um gráfico com a importância global das variáveis utilizadas pelo modelo. Essa visualização não representa uma explicação individual da previsão de cada equipamento.

## Estrutura do projeto

```text
Machine Learning & Modeling
├── Dados
│   ├── ai4i2020.csv
│   └── Base_Ouro_V2_SompoAgro.csv
├── Evidências
│   ├── cenário_baixo
│   ├── cenário_moderado
│   └── cenário_alto
├── Modelo
│   ├── modelo_random_forest_sprint3.joblib
│   └── modelo_random_forest_sprint4.joblib
├── Notebook
│   ├── Sprint3_Machine_Learning_SompoAgro.ipynb
│   └── Sprint4_Machine_Learning_SompoAgro.ipynb
├── app.py
├── .gitignore
└── README.md
```

Os arquivos `.joblib` são artefatos binários gerados pelo treinamento dos modelos. Caso não estejam versionados no GitHub, devem ser gerados novamente pelo notebook correspondente e colocados na pasta `Modelo` para execução local da aplicação.

## Como executar a aplicação

### 1. Instalar as bibliotecas

Com o Python instalado, abra o terminal na pasta do projeto e execute:

```bash
pip install streamlit pandas matplotlib scikit-learn joblib
```

### 2. Verificar o modelo

Confirme que o arquivo abaixo está presente:

```text
Modelo/modelo_random_forest_sprint4.joblib
```

### 3. Iniciar a aplicação

No terminal, execute:

```bash
python -m streamlit run app.py
```

O Streamlit abrirá a aplicação no navegador. Caso isso não aconteça automaticamente, utilize o endereço local informado no terminal, normalmente:

```text
http://localhost:8501
```

### 4. Realizar uma análise

1. Selecione o tipo do equipamento.
2. Informe os parâmetros operacionais.
3. Clique em **Analisar risco**.
4. Consulte a probabilidade estimada, a classificação, a interpretação e o gráfico de importância das variáveis.

## Como executar os notebooks

1. Baixe ou clone este repositório.
2. Abra o notebook desejado no Google Colab.
3. Selecione **Ambiente de execução → Executar tudo**.
4. Quando solicitado, envie os arquivos presentes na pasta `Dados`.
5. Aguarde o processamento, o treinamento e a geração dos resultados.

## Bibliotecas utilizadas

* pandas;
* matplotlib;
* seaborn;
* scikit-learn;
* Streamlit;
* joblib.

## Limitações

O AI4I é um conjunto sintético realista e possui forte desbalanceamento entre máquinas com e sem falha.

Embora o modelo final apresente AUC de 96,99%, ainda deixou de identificar 28 das 68 falhas presentes no conjunto de teste.

A aplicação apresenta estimativas produzidas pelo modelo treinado com essa base. Os resultados não representam garantias de ocorrência de falha nem substituem inspeções ou avaliações técnicas.

Os intervalos de classificação de risco utilizados na aplicação são demonstrativos e podem ser ajustados futuramente mediante validação com dados reais e critérios operacionais.

Como evolução futura, podem ser avaliados outros métodos de balanceamento, ajuste do limiar de decisão e validação com dados coletados em campo.

## Contexto acadêmico

Trabalho desenvolvido para a disciplina **Machine Learning & Modeling — Sprint 3 e Sprint 4**, no contexto do Challenge FIAP/Sompo Agro.
