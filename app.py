# -*- coding: utf-8 -*-
"""
PREVISÃO DA CONTA DE LUZ NO VERÃO
---------------------------------
Papel : Desenvolvedor Python focado em finanças domésticas e IA.
Tarefa: O usuário informa as horas de uso do ar-condicionado e o app
        projeta a conta de luz usando uma rede neural (TensorFlow),
        mostrando a evolução do gasto em um gráfico de linha.

Como rodar localmente:
    pip install -r requirements.txt
    streamlit run app.py

Como rodar no Render (Start Command):
    streamlit run app.py --server.port $PORT --server.address 0.0.0.0
"""

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------------------------
# 1) CONFIGURAÇÃO DA PÁGINA
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Previsão da Conta de Luz no Verão",
    page_icon="⚡",
    layout="centered",
)

# ---------------------------------------------------------------------------
# 2) MODELO DE IA (TensorFlow)
# ---------------------------------------------------------------------------
# Ideia: o ar-condicionado tem uma potência "de etiqueta" (kW), mas na prática
# o compressor liga e desliga, então o consumo REAL é menor que
# (horas x potência). A rede neural aprende essa relação a partir de dados.
#
# Entrada : consumo nominal do ar no mês  = horas_no_mes x potencia_kw
# Saída   : consumo real do ar no mês (kWh)
#
# Como não temos dados reais, geramos dados sintéticos (didático) em que o
# compressor trabalha, em média, ~70% do tempo, com um pouco de ruído.


@st.cache_resource(show_spinner="Treinando a rede neural...")
def treinar_modelo():
    """Gera dados sintéticos, treina o modelo e devolve o modelo pronto."""
    rng = np.random.default_rng(42)  # semente fixa = resultado reproduzível

    # 2.000 exemplos de consumo nominal entre 0 e 1.500 kWh/mês
    x = rng.uniform(0, 1500, size=(2000, 1)).astype("float32")

    # Consumo real = ~70% do nominal + ruído aleatório
    ruido = rng.normal(0, 8, size=(2000, 1)).astype("float32")
    y = (0.70 * x + ruido).clip(min=0)

    # Rede neural pequena: 2 camadas ocultas + 1 neurônio de saída
    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1,)),
            tf.keras.layers.Normalization(),  # ajusta a escala da entrada
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1),  # saída: kWh consumidos pelo ar
        ]
    )
    # A camada Normalization precisa "conhecer" os dados antes de treinar
    modelo.layers[0].adapt(x)

    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mse")
    modelo.fit(x, y, epochs=40, batch_size=64, verbose=0)
    return modelo


modelo = treinar_modelo()

# ---------------------------------------------------------------------------
# 3) INTERFACE DO USUÁRIO
# ---------------------------------------------------------------------------
st.title("⚡ Previsão da Conta de Luz no Verão")
st.caption(
    "Informe o uso do ar-condicionado e veja a projeção da sua conta de energia."
)

st.subheader("Dados de uso")

col1, col2 = st.columns(2)
with col1:
    horas_dia = st.slider("Horas de ar-condicionado por dia", 0.0, 24.0, 8.0, 0.5)
    dias_mes = st.number_input("Dias no mês", min_value=28, max_value=31, value=30)
with col2:
    potencia_kw = st.selectbox(
        "Potência do aparelho",
        options=[0.8, 1.0, 1.4, 2.0],
        index=1,
        format_func=lambda v: {
            0.8: "9.000 BTU (~0,8 kW)",
            1.0: "12.000 BTU (~1,0 kW)",
            1.4: "18.000 BTU (~1,4 kW)",
            2.0: "24.000 BTU (~2,0 kW)",
        }[v],
    )
    consumo_base = st.number_input(
        "Consumo da casa sem o ar (kWh/mês)", min_value=0, max_value=1000, value=150
    )

tarifa = st.number_input(
    "Tarifa de energia (R$ por kWh)", min_value=0.10, max_value=3.00, value=0.90, step=0.05
)
taxa_fixa = st.number_input(
    "Taxas fixas (iluminação pública etc., R$)", min_value=0.0, max_value=200.0, value=15.0
)

# ---------------------------------------------------------------------------
# 4) PROJEÇÃO COM A IA
# ---------------------------------------------------------------------------


def prever_conta(horas_acumuladas):
    """Recebe as horas de ar ligadas (um número ou lista) e devolve a conta (R$)."""
    horas_acumuladas = np.array(horas_acumuladas, dtype="float32").reshape(-1, 1)
    nominal = horas_acumuladas * potencia_kw  # consumo "de etiqueta"
    kwh_ar = modelo.predict(nominal, verbose=0).flatten()  # IA estima o real
    kwh_ar = np.maximum(kwh_ar, 0)
    kwh_total = consumo_base + kwh_ar
    return kwh_total * tarifa + taxa_fixa, kwh_ar


if st.button("Calcular projeção", type="primary"):
    # Evolução dia a dia: no dia N, o ar já ficou ligado N x horas_dia
    dias = np.arange(1, dias_mes + 1)
    horas_acumuladas = dias * horas_dia
    contas, _ = prever_conta(horas_acumuladas)

    conta_final = float(contas[-1])
    _, kwh_ar_mes = prever_conta([dias_mes * horas_dia])
    conta_sem_ar, _ = prever_conta([0])

    # --- Resultados em destaque ---
    st.subheader("Resultado")
    m1, m2, m3 = st.columns(3)
    m1.metric("Conta projetada", f"R$ {conta_final:,.2f}")
    m2.metric("Consumo do ar", f"{float(kwh_ar_mes[0]):,.0f} kWh")
    m3.metric(
        "Custo extra do ar",
        f"R$ {conta_final - float(conta_sem_ar[0]):,.2f}",
    )

    # --- Gráfico de linha: evolução do gasto ao longo do mês ---
    st.subheader("Evolução do gasto ao longo do mês")
    df_evolucao = pd.DataFrame(
        {"Gasto acumulado (R$)": contas}, index=pd.Index(dias, name="Dia do mês")
    )
    st.line_chart(df_evolucao)

    # --- Gráfico de linha: quanto custaria variar as horas por dia ---
    st.subheader("E se eu usar mais ou menos o ar?")
    horas_teste = np.arange(0, 25, 1)
    contas_teste, _ = prever_conta(horas_teste * dias_mes)
    df_cenarios = pd.DataFrame(
        {"Conta do mês (R$)": contas_teste},
        index=pd.Index(horas_teste, name="Horas de ar por dia"),
    )
    st.line_chart(df_cenarios)

    st.info(
        "Projeção estimativa baseada em um modelo treinado com dados sintéticos. "
        "O valor real depende da bandeira tarifária, impostos e da sua distribuidora."
    )
