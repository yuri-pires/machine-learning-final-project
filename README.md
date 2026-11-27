# Predição de óbito hospitalar com o SUPPORT2

Trabalho prático da disciplina **IA004 — Aprendizado de Máquina Supervisionado** (Especialização em IA Avançada, UFRGS, 2026/2).

> **Status:** rascunho da entrega parcial, em revisão pelo grupo.

**Pergunta:** com as informações disponíveis até o 3º dia de estudo, um paciente em estado grave vai morrer durante a internação?

## Resultados parciais

Validação cruzada estratificada de 10 folds no conjunto de treino (média ± desvio padrão), sem otimização de hiperparâmetros.

| Modelo | AUC-ROC | AUC-PR | Recall |
|---|---|---|---|
| Regressão Logística | 0,806 ± 0,016 | 0,612 | 0,408 |
| SVM (RBF) | 0,785 ± 0,017 | 0,600 | 0,337 |
| Naive Bayes Gaussiano | 0,783 ± 0,016 | 0,562 | 0,679 |
| Árvore de decisão podada | 0,780 ± 0,015 | 0,556 | 0,327 |
| KNN (k = 7) | 0,747 ± 0,016 | 0,498 | 0,299 |
| Árvore de decisão sem poda | 0,628 ± 0,012 | 0,344 | 0,460 |
| Referência (classe majoritária) | 0,500 | 0,259 | 0,000 |

- Ainda não há teste estatístico entre os modelos.
- O **conjunto de teste não foi avaliado**: ele será usado uma única vez, na entrega final.
- O recall usa o limiar padrão. Com ele, a regressão logística identifica menos da metade dos óbitos.

## Dados

[SUPPORT2](https://archive.ics.uci.edu/dataset/880/support2), do UCI Machine Learning Repository: 9.105 pacientes hospitalizados em estado grave em cinco centros médicos dos EUA, entre 1989 e 1994. O alvo é `hospdead` (25,9% de óbitos).

O arquivo de dados não está no repositório. O notebook usa `dados/support2.csv`, se existir; caso contrário, baixa o arquivo do UCI.

Citação: Harrell, F. *SUPPORT2* [Dataset]. UCI Machine Learning Repository. DOI registrado na página: [10.3886/ICPSR02957.v2](https://doi.org/10.3886/ICPSR02957.v2).

## Como executar

Requer Python 3 (desenvolvido com a versão 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook entrega_parcial_support2.ipynb
```

No Jupyter, use **Kernel → Restart & Run All**.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `entrega_parcial_support2.ipynb` | notebook com análise, pré-processamento, modelos e discussão |
| `dados/split_support2.csv` | identificador de cada paciente e sua partição (treino ou teste) |
| `requirements.txt` | dependências |

## Metodologia

1. **Remoção de vazamento:** saem os outros desfechos, custos, tempo de internação, escores e estimativas prontas, ordens de não reanimar, o identificador e um índice já imputado pelos autores.
2. **Split 80/20 estratificado** com `SEED = 42`, feito antes da análise exploratória.
3. **Análise exploratória no treino:** Mann-Whitney e qui-quadrado com correção de Bonferroni e tamanho do efeito.
4. **Pré-processamento sem vazamento:** `log1p` em atributos assimétricos, mediana, moda, one-hot e padronização, com ajuste apenas no treino de cada fold.
5. **Modelagem:** os mesmos 10 folds para todos os modelos, com comparação entre treino e validação.

## Decisões em aberto e limitações

- **Variáveis de entrevista** (`adlp`, `adls`, `edu`, `income`) ficaram fora do modelo principal. A ausência delas varia com o tempo até o óbito, o que pode indicar vazamento; não há confirmação na documentação.
- **`scoma`** é descrito pelo UCI como previsto por um modelo e precisa ser investigado.
- **`race`** foi mantida como atributo; as implicações éticas serão discutidas na entrega final.
- O pré-processamento foi escolhido com os mesmos folds usados para comparar os modelos, o que pode deixar a estimativa levemente otimista.
- Os dados são antigos e de um único país. **O modelo não deve ser usado em decisões clínicas.**

## Próximos passos (entrega final)

- Pipeline do scikit-learn reutilizando o mesmo split.
- Seleção de atributos com pelo menos dois métodos.
- Teste de Friedman e comparações par a par.
- Otimização de hiperparâmetros, limiar de decisão e calibração.
- Avaliação única no teste, model card e vídeo.

## Uso de IA

Ferramentas de IA generativa foram usadas como apoio na escrita do código e das interpretações, conforme permitido pelo enunciado.
