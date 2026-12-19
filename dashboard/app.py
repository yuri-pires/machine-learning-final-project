"""Dashboard Streamlit: risco de óbito hospitalar no SUPPORT2.

Executar a partir da raiz do projeto:  streamlit run dashboard/app.py
"""
import gzip
import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent

# [atributo, rótulo, mínimo, máximo, passo]
NUMERICOS = {
    "Paciente": [("age", "Idade (anos)", 18, 102, 1), ("num.co", "Nº de comorbidades", 0, 9, 1),
                 ("hday", "Dia da internação na entrada do estudo", 1, 148, 1)],
    "Sinais do 3º dia": [("scoma", "Escore de coma SUPPORT (0 a 100)", 0, 100, 1), ("meanbp", "Pressão arterial média (mmHg)", 0, 195, 1),
                         ("hrt", "Frequência cardíaca (bpm)", 0, 300, 1), ("resp", "Frequência respiratória (irpm)", 0, 90, 1),
                         ("temp", "Temperatura (°C)", 31.0, 42.0, 0.1)],
    "Exames do 3º dia": [("wblc", "Leucócitos (mil/mm³)", 0.0, 200.0, 0.1), ("pafi", "PaO₂/FiO₂", 12, 900, 1),
                         ("alb", "Albumina (g/dL)", 0.4, 29.0, 0.1), ("bili", "Bilirrubina (mg/dL)", 0.1, 63.0, 0.1),
                         ("crea", "Creatinina (mg/dL)", 0.1, 22.0, 0.1), ("sod", "Sódio (mEq/L)", 110, 181, 1),
                         ("ph", "pH arterial", 6.8, 7.8, 0.01), ("glucose", "Glicose (mg/dL)", 0, 1100, 1),
                         ("bun", "Nitrogênio ureico, BUN (mg/dL)", 1, 300, 1), ("urine", "Volume de urina (mL/dia)", 0, 9000, 10)],
}
CATEGORICOS = {
    "dzgroup": ("Grupo de doença", {"ARF/MOSF w/Sepsis": "Insuf. respiratória ou múltipla com sepse", "CHF": "Insuficiência cardíaca",
                                    "COPD": "DPOC", "Cirrhosis": "Cirrose", "Colon Cancer": "Câncer de cólon", "Coma": "Coma",
                                    "Lung Cancer": "Câncer de pulmão", "MOSF w/Malig": "Falência múltipla com câncer"}),
    "ca": ("Câncer", {"no": "Não", "yes": "Sim, sem metástase", "metastatic": "Metastático"}),
    "sex": ("Sexo registrado", {"female": "Feminino", "male": "Masculino"}),
}
EXEMPLOS = {
    "Insuficiência cardíaca, estável": dict(dzgroup="CHF", ca="no", sex="male", age=68, **{"num.co": 2}, hday=1, scoma=0, meanbp=84, hrt=88,
                                            resp=20, temp=36.6, wblc=8.5, pafi=310, alb=3.5, bili=0.8, crea=1.3, sod=138, ph=7.42),
    "Sepse": dict(dzgroup="ARF/MOSF w/Sepsis", ca="no", sex="female", age=64, **{"num.co": 1}, hday=4, scoma=26, meanbp=66, hrt=118,
                  resp=28, temp=38.4, wblc=17, pafi=160, alb=2.3, bili=1.9, crea=2.1, sod=137, ph=7.36, bun=42, urine=1500),
    "Coma profundo": dict(dzgroup="Coma", ca="no", sex="male", age=72, **{"num.co": 1}, hday=2, scoma=100, meanbp=70, hrt=110,
                          resp=12, temp=37.8, wblc=14, pafi=220, alb=2.8, bili=0.9, crea=1.6, sod=141, ph=7.38),
}
TODOS_NUM = [c for lista in NUMERICOS.values() for c in lista]


@st.cache_resource
def carregar():
    with gzip.open(RAIZ / "modelo" / "modelo_final.pkl.gz", "rb") as f:
        artefato = cloudpickle.load(f)
    ref = json.loads((RAIZ / "modelo" / "referencia_treino.json").read_text(encoding="utf-8"))
    return artefato, ref


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def aplicar(valores, so_exames=False):
    """Preenche o formulário via session_state (campo ausente do exemplo fica vazio)."""
    for c, *_ in TODOS_NUM:
        st.session_state[c] = "" if c not in valores else str(valores[c])
    if not so_exames:
        for c in CATEGORICOS:
            if c in valores:
                st.session_state[c] = valores[c]


st.set_page_config(page_title="SUPPORT2: risco de óbito hospitalar", layout="wide")
artefato, ref = carregar()
pipe, limiar = artefato["pipeline"], artefato["limiar"]

if "iniciado" not in st.session_state:
    st.session_state["iniciado"] = True
    aplicar(EXEMPLOS["Sepse"])

st.title("Risco de óbito hospitalar no SUPPORT2")
st.write("Informe os dados do paciente até o 3º dia de estudo. A previsão é recalculada a cada mudança.")
st.error("**Uso exclusivamente didático.** O modelo foi treinado com pacientes de 1989 a 1994, em cinco hospitais dos EUA. "
         "Não deve apoiar decisões clínicas.")

esq, dir_ = st.columns([1.7, 1], gap="large")

with esq:
    st.subheader("Pacientes fictícios de exemplo")
    botoes = st.columns(len(EXEMPLOS) + 1)
    for col, nome in zip(botoes, EXEMPLOS):
        col.button(nome, on_click=aplicar, args=(EXEMPLOS[nome],), use_container_width=True)
    botoes[-1].button("Limpar exames", on_click=aplicar, args=({}, True), use_container_width=True)

    paciente, invalidos = {}, []
    st.markdown("**Diagnóstico e perfil**")
    cols = st.columns(len(CATEGORICOS))
    for col, (c, (rotulo, ops)) in zip(cols, CATEGORICOS.items()):
        paciente[c] = col.selectbox(rotulo, list(ops), format_func=ops.get, key=c)

    for titulo, lista in NUMERICOS.items():
        st.markdown(f"**{titulo}**")
        cols = st.columns(3)
        for i, (c, rotulo, mn, mx, _) in enumerate(lista):
            txt = cols[i % 3].text_input(rotulo, key=c, placeholder="não medido", help=f"Faixa observada: {mn} a {mx}").strip()
            if not txt:
                continue
            try:
                v = float(txt.replace(",", "."))
            except ValueError:
                invalidos.append(rotulo)
                continue
            if not mn <= v <= mx:
                invalidos.append(rotulo)
            else:
                paciente[c] = v
    st.caption("Campo vazio é tratado como exame não realizado e recebe a mediana do treino, como no Pipeline. "
               "Albumina acima de 7 também é tratada como ausente.")

with dir_:
    st.subheader("Risco previsto")
    if invalidos:
        st.warning("Revise os campos com valor inválido ou fora da faixa observada no estudo: " + ", ".join(invalidos) + ".")
    else:
        linha = pd.DataFrame([{c: paciente.get(c, np.nan) for c in artefato["colunas_entrada"]}])
        risco = float(pipe.predict_proba(linha)[0, 1])
        alerta = risco >= limiar
        st.metric("Probabilidade de óbito", pct(risco))
        st.progress(min(risco, 1.0), text=f"limiar {pct(limiar)}")
        (st.error if alerta else st.success)(
            "▲ Acima do limiar: classificado como risco de óbito" if alerta else "● Abaixo do limiar: classificado como sobrevivente")
        base = ref["obito_por_grupo"].get(paciente["dzgroup"])
        preenchidos = sum(c in paciente for c, *_ in TODOS_NUM)
        st.markdown(f"- Mortalidade geral no treino: **{pct(ref['prevalencia'])}**\n"
                    f"- Mortalidade neste grupo de doença: **{pct(base)}**\n"
                    f"- Campos preenchidos: **{preenchidos} de {len(TODOS_NUM)}**")
        if base < 0.15:
            st.caption("Atenção: neste grupo de doença o modelo deixa de identificar a maioria dos óbitos. "
                       "Um resultado abaixo do limiar não significa baixo risco individual.")
        else:
            st.caption("Probabilidade estimada por uma floresta aleatória. O limiar foi escolhido por validação cruzada "
                       "para equilibrar recall e especificidade.")
