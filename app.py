
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# ==========================================
# 1. CARREGAMENTO DO MODELO
# ==========================================

PASTA_PROJETO = Path(__file__).resolve().parent

CAMINHO_MODELO = (
    PASTA_PROJETO
    / "Modelo"
    / "modelo_random_forest_sprint4.joblib"
)

modelo = joblib.load(CAMINHO_MODELO)

# ==========================================
# 2. CONFIGURAÇÃO DA APLICAÇÃO
# ==========================================

st.set_page_config(
    page_title="Sompo Agro - Análise de Risco",
    page_icon="🌱",
    layout="wide"
)

st.title("Sompo Agro - Análise de Risco Operacional")
st.subheader("Análise preditiva de falhas em máquinas")

st.write(
    "Informe os dados operacionais do equipamento "
    "para avaliar o risco estimado de falha."
)

# ==========================================
# 3. ENTRADA DE DADOS
# ==========================================

tipo = st.selectbox(
    "Tipo do equipamento",
    ["L", "M", "H"]
)

temperatura_ar = st.number_input(
    "Temperatura do ar (K)",
    min_value=250.0,
    max_value=350.0,
    value=300.0
)

temperatura_processo = st.number_input(
    "Temperatura do processo (K)",
    min_value=250.0,
    max_value=350.0,
    value=310.0
)

velocidade_rotacao = st.number_input(
    "Velocidade de rotação (rpm)",
    min_value=0,
    max_value=5000,
    value=1500
)

torque = st.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=100.0,
    value=40.0
)

desgaste_ferramenta = st.number_input(
    "Desgaste da ferramenta (min)",
    min_value=0,
    max_value=300,
    value=100
)

# ==========================================
# 4. PROCESSAMENTO E PREDIÇÃO
# ==========================================

if st.button("Analisar risco", type="primary"):

    dados = pd.DataFrame([{
        "Air temperature [K]": temperatura_ar,
        "Process temperature [K]": temperatura_processo,
        "Rotational speed [rpm]": velocidade_rotacao,
        "Torque [Nm]": torque,
        "Tool wear [min]": desgaste_ferramenta,
        "Type": tipo
    }])

    predicao = modelo.predict(dados)[0]
    probabilidades = modelo.predict_proba(dados)[0]

    indice_falha = list(modelo.classes_).index(1)
    probabilidade_falha = probabilidades[indice_falha]

    # ======================================
    # 5. CLASSIFICAÇÃO DO RISCO
    # ======================================

    if probabilidade_falha < 0.20:
        classificacao = "BAIXO"

    elif probabilidade_falha < 0.50:
        classificacao = "MODERADO"

    else:
        classificacao = "ALTO"

    # ======================================
    # 6. RESULTADOS
    # ======================================

    st.divider()
    st.header("Resultado da análise")

    st.metric(
        "Probabilidade estimada de falha",
        f"{probabilidade_falha:.2%}"
    )

    if classificacao == "BAIXO":
        st.success("Classificação do risco: BAIXO")

    elif classificacao == "MODERADO":
        st.warning("Classificação do risco: MODERADO")

    else:
        st.error("Classificação do risco: ALTO")

    if predicao == 1:
        st.warning(
            "O modelo sinalizou possibilidade de falha."
        )
    else:
        st.info(
            "O modelo não sinalizou falha na classificação."
        )

    # ======================================
    # 7. INTERPRETAÇÃO
    # ======================================

    if classificacao == "BAIXO":

        mensagem = (
            "O modelo identificou baixa probabilidade de falha "
            "para os dados operacionais informados. Recomenda-se "
            "manter o acompanhamento periódico do equipamento."
        )

    elif classificacao == "MODERADO":

        mensagem = (
            "O modelo identificou uma probabilidade moderada "
            "de falha. Recomenda-se atenção aos parâmetros "
            "operacionais e avaliação preventiva."
        )

    else:

        mensagem = (
            "O modelo identificou elevada probabilidade "
            "estimada de falha. Recomenda-se avaliação "
            "técnica e inspeção preventiva do equipamento."
        )

    st.subheader("Interpretação dos resultados")
    st.info(mensagem)

    # ======================================
    # 8. IMPORTÂNCIA DAS VARIÁVEIS
    # ======================================

    pipeline_preprocessamento = (
        modelo.named_steps["preprocessamento"]
    )

    modelo_rf = modelo.named_steps["modelo"]

    nomes_variaveis = (
        pipeline_preprocessamento.get_feature_names_out()
    )

    importancias = modelo_rf.feature_importances_

    tabela = pd.DataFrame({
        "Variável": nomes_variaveis,
        "Importância": importancias
    })

    tabela["Variável"] = (
        tabela["Variável"]
        .str.replace("numericas__", "", regex=False)
        .str.replace(
            "categoricas__Type_",
            "Tipo: ",
            regex=False
        )
    )

    tabela["Importância (%)"] = (
        tabela["Importância"] * 100
    )

    tabela = tabela.sort_values(
        "Importância (%)",
        ascending=True
    )

    # ======================================
    # 9. GRÁFICO
    # ======================================

    st.subheader("Principais fatores de influência")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        tabela["Variável"],
        tabela["Importância (%)"]
    )

    ax.set_xlabel("Importância (%)")
    ax.set_ylabel("Variáveis operacionais")
    ax.set_title(
        "Importância Global das Variáveis - Random Forest"
    )

    fig.tight_layout()
    st.pyplot(fig)

    st.caption(
        "A importância das variáveis representa a influência "
        "global dos atributos no modelo, não uma explicação "
        "individual da previsão deste equipamento."
    )

    st.caption(
        "Esta análise é informativa e não substitui "
        "uma avaliação técnica."
    )