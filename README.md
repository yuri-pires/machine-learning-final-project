# Predição de óbito hospitalar com o SUPPORT2

Trabalho prático da disciplina **IA004 — Aprendizado de Máquina Supervisionado** (Especialização em IA Avançada, UFRGS, 2026/2).

**Grupo:** Yuri Pires e Gabriel Leal

**Pergunta:** com as informações disponíveis até o 3º dia de estudo, um paciente em estado grave vai morrer durante a internação?

## Resultado final

Modelo: **Random Forest otimizada** (500 árvores, `min_samples_leaf=8`, `max_features="sqrt"`), dentro de um `Pipeline` do scikit-learn, com limiar de decisão ajustado para 0,28.

| Métrica | Validação (10 folds) | Teste [IC 95%] |
|---|---|---|
| AUC-ROC | 0,818 ± 0,023 | 0,826 [0,804; 0,847] |
| AUC-PR (referência: 0,259) | 0,635 ± 0,038 | 0,635 [0,589; 0,682] |
| Brier (referência: 0,192) | 0,142 ± 0,007 | 0,141 [0,132; 0,150] |
| Recall | 0,751 ± 0,047 | 0,748 [0,706; 0,788] |
| Precisão | 0,496 ± 0,029 | 0,505 [0,468; 0,544] |

- **Escolha do modelo:** na comparação de 8 algoritmos, Random Forest, Gradient Boosting e Regressão Logística empataram. Após a otimização (validação cruzada aninhada), a Random Forest supera o Gradient Boosting em 0,007 de AUC-ROC (IC 95%: 0,003 a 0,010) e a Regressão Logística em 0,012 (IC 95%: 0,004 a 0,020).
- **Maior ganho prático:** o ajuste do limiar, que levou o recall de 0,38 para 0,75 na validação.
- **Principal limitação:** o modelo perde a maioria dos óbitos em insuficiência cardíaca, DPOC e cânceres de pulmão e cólon, e alerta quase todos os pacientes em coma e em falência múltipla com câncer. A causa é a taxa de óbito de cada grupo com um limiar único, não erro de calibração.

**O modelo é didático e não deve ser usado em decisões clínicas.** Detalhes em [`model_card.pdf`](model_card.pdf).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `entrega_final.ipynb` | **entrega final:** Pipeline, seleção de atributos, comparação estatística, otimização, teste e discussão |
| `model_card.pdf` | model card em português (`model_card.html` é o arquivo-fonte) |
| `dashboard/app.py` | dashboard em Streamlit (bônus, seção 9.3), que carrega o Pipeline salvo (`streamlit run dashboard/app.py`) |
| `modelo/referencia_treino.json` | mortalidade geral e por grupo de doença no treino, exibidas no dashboard |
| `modelo/modelo_final.pkl.gz` | modelo serializado (Pipeline e limiar) |
| `dados/split_support2.csv` | partição de cada paciente (treino ou teste), definida na entrega parcial |
| `entrega_parcial_support2.ipynb` | entrega parcial: análise exploratória e modelagem inicial |
| `requirements.txt` | dependências |

## Como executar

Requer Python 3 (entrega final executada com a versão 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook entrega_final.ipynb
```

No Jupyter, use **Kernel → Restart & Run All**. A execução completa leva cerca de 20 minutos em um computador com 12 processadores lógicos, e bem mais no Colab gratuito. No Colab, instale antes `imbalanced-learn` e `cloudpickle` e envie para a pasta `dados/` o arquivo `split_support2.csv` (o `support2.csv` é baixado do UCI automaticamente).

Para abrir o dashboard:

```bash
streamlit run dashboard/app.py
```

Para usar o modelo salvo, com as mesmas versões das bibliotecas:

```python
import joblib
import gzip, cloudpickle
with gzip.open("modelo/modelo_final.pkl.gz", "rb") as f:
    artefato = cloudpickle.load(f)
prob = artefato["pipeline"].predict_proba(X)[:, 1]   # X: DataFrame com as colunas originais do SUPPORT2 (sem o alvo)
alerta = prob >= artefato["limiar"]                  # limiar 0,28
```

## Dados

[SUPPORT2](https://archive.ics.uci.edu/dataset/880/support2), do UCI Machine Learning Repository: 9.105 pacientes hospitalizados em estado grave em cinco centros médicos dos EUA, entre 1989 e 1994. O alvo é `hospdead` (25,9% de óbitos).

O arquivo de dados não está no repositório. O notebook usa `dados/support2.csv`, se existir; caso contrário, baixa o arquivo do UCI.

Citação: Harrell, F. *SUPPORT2* [Dataset]. UCI Machine Learning Repository. DOI registrado na página: [10.3886/ICPSR02957.v2](https://doi.org/10.3886/ICPSR02957.v2).

## Metodologia

1. **Remoção de vazamento:** saem os outros desfechos, custos, tempo de internação, escores e estimativas prontas, ordens de não reanimar, o identificador e um índice já imputado pelos autores.
2. **Split 80/20 estratificado** com `SEED = 42`, feito uma única vez, antes da análise exploratória, e reutilizado na entrega final.
3. **Pipeline único:** limpeza, `log1p`, imputação, padronização, one-hot, seleção de atributos e modelo, reajustados em cada fold. Verificado com rótulos embaralhados (AUC 0,504).
4. **Seleção de atributos:** informação mútua, importância por Random Forest e RFE, por validação cruzada; ficaram 25 de 37 colunas (regra do 1 erro padrão).
5. **Comparação de 8 algoritmos** em 10×10 folds: Friedman, Nemenyi, Wilcoxon e teste t pareado corrigido (Nadeau e Bengio) com Holm.
6. **Otimização** dos três modelos empatados, com busca aleatória e validação cruzada aninhada; a escolha final sai de intervalos de confiança, com regra de desempate definida antes.
7. **Desbalanceamento** (pesos, undersampling, oversampling, SMOTE), **calibração** (Platt e isotônica) e **limiar** decididos por validação cruzada no treino.
8. **Teste** usado uma única vez, só com o modelo final, com IC por bootstrap e desempenho por subgrupo.

## Limitações

- Dados antigos, de um único país e sem validação externa.
- **Variáveis de entrevista** (`adlp`, `adls`, `edu`, `income`) ficaram fora por precaução: a ausência delas varia com o tempo até o óbito, o que pode indicar vazamento.
- **`scoma`**, o atributo mais importante, é descrito pelo UCI como previsto por um modelo. Sem ele, a AUC-ROC cai de 0,818 para 0,799.
- **`race`** é descartada pela seleção de atributos e não é usada pelo modelo final.

## Uso de IA

Ferramentas de IA generativa foram usadas como apoio na escrita do código e das interpretações, conforme permitido pelo enunciado.
