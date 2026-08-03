# Análise Exploratória de Diamantes

Projeto de análise exploratória de dados (EDA) do dataset **Diamonds**, utilizando `pandas`, `matplotlib` e `seaborn` para visualizar relações entre características físicas dos diamantes e seu preço.

## Estrutura do projeto

```
diamonds.csv/
├── Base_diamonds/
│   └── diamonds.csv     # Dataset com dados dos diamantes
├── main.py              # Script principal de análise exploratória (EDA)
├── limpeza_dados.py     # Script de limpeza e validação dos dados
├── modelo_ml.py         # Treinamento e avaliação do modelo de ML
├── requirements.txt     # Dependências do projeto
├── venv/                # Ambiente virtual Python
└── README.md
```

## Dataset

O arquivo `diamonds.csv` contém as seguintes colunas:

| Coluna    | Descrição                                              |
|-----------|---------------------------------------------------------|
| `carat`   | Peso do diamante (quilates)                              |
| `cut`     | Qualidade do corte (Fair, Good, Very Good, Premium, Ideal) |
| `color`   | Cor do diamante (de D a J)                                |
| `clarity` | Clareza (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF)          |
| `depth`   | Percentual de profundidade total                          |
| `table`   | Largura do topo do diamante em relação ao ponto mais largo |
| `price`   | Preço em USD                                              |
| `x`, `y`, `z` | Dimensões do diamante (comprimento, largura, profundidade) em mm |

## Requisitos

- Python 3.13+
- Bibliotecas listadas em `requirements.txt`:
  - `pandas`
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`

## Instalação

1. Crie e ative o ambiente virtual:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Instale as dependências:

   ```powershell
   .\venv\Scripts\pip.exe install -r requirements.txt
   ```

## Como executar

```powershell
.\venv\Scripts\python.exe main.py
```

## O que o script faz

O `main.py` carrega o dataset e gera uma figura com 4 gráficos:

1. **Quilates x Preço** — dispersão colorida por qualidade do corte.
2. **Matriz de correlação** — correlação entre as variáveis numéricas (`carat`, `depth`, `table`, `price`, `x`, `y`, `z`).
3. **Distribuição de preço por corte** — boxplot do preço agrupado por qualidade de corte.
4. **Preço médio por faixa de quilates e corte** — gráfico de barras agrupando os diamantes em faixas de peso (0–0.5, 0.5–1.0, 1.0–1.5, 1.5–2.0, >2.0) e comparando o preço médio por tipo de corte.

## Limpeza dos dados (`limpeza_dados.py`)

Script responsável por identificar e remover inconsistências do dataset bruto:

- Remove a coluna de índice antiga (`Unnamed: 0`), se existir.
- Remove registros duplicados.
- Filtra inconsistências físicas:
  - Dimensões `x`, `y`, `z` iguais ou menores que zero.
  - Valores extremos/erros de digitação em `y` e `z` (`y < 30`, `1 ≤ z < 30`).
  - `depth` fora do intervalo `[50, 75]`.
  - `table` fora do intervalo `[50, 80]`.

Ao final, imprime um resumo com a quantidade e o percentual de registros removidos.

Execução:

```powershell
.\venv\Scripts\python.exe limpeza_dados.py
```

## Modelo de Machine Learning (`modelo_ml.py`)

Script que treina um modelo de regressão para **prever o preço de um diamante** a partir de suas características.

**Pipeline:**

1. **Limpeza dos dados** — reaplica os mesmos filtros de `limpeza_dados.py`.
2. **Engenharia de features:**
   - `volume = x * y * z`
   - `log_carat = log(carat)` e `log_price = log(price)` (transformação logarítmica para reduzir a assimetria da distribuição de preços)
   - Encoding ordinal de `cut`, `color` e `clarity` (mapeando cada categoria para um valor numérico crescente de qualidade)
3. **Separação treino/teste** — 80% treino / 20% teste (`random_state=42`)
4. **Modelo:** `RandomForestRegressor` (100 árvores, `n_jobs=-1`)
5. **Avaliação:**
   - **R² Score** — variância do preço explicada pelo modelo
   - **MAE (Erro Médio Absoluto)** — erro médio em USD, calculado após converter as previsões de volta da escala logarítmica
6. **Simulação** — previsão de preço para um diamante de exemplo (1.0 quilate, corte Ideal, cor D, pureza VS1)
7. **Visualizações:**
   - Dispersão entre preço real x preço previsto (com linha de referência 1:1)
   - Importância relativa de cada variável no modelo

Execução:

```powershell
.\venv\Scripts\python.exe modelo_ml.py
```

## Licença

Uso livre para fins de estudo e portfólio.
