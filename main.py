import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Carregar os dados
# Certifique-se de que o arquivo 'diamonds.csv' está na mesma pasta do código
df = pd.read_csv('Base_diamonds/diamonds.csv')

# 2. Configurar o tema visual do Seaborn
sns.set_theme(style="whitegrid")

# Criar uma figura com grade 2x2 para acomodar os 4 gráficos
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# ==============================================================================
# GRÁFICO 1: Relação entre Quilates (Carat) e Preço
# ==============================================================================
sns.scatterplot(
    data=df, 
    x='carat', 
    y='price', 
    hue='cut', 
    alpha=0.5, 
    ax=axes[0, 0], 
    palette='viridis'
)
axes[0, 0].set_title('1. Relação entre Quilates (Carat) e Preço ($)', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Quilates (Carat)')
axes[0, 0].set_ylabel('Preço (USD)')

# ==============================================================================
# GRÁFICO 2: Matriz de Correlação das Variáveis Numéricas
# ==============================================================================
corr_cols = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']
corr = df[corr_cols].corr()

sns.heatmap(
    corr, 
    annot=True, 
    cmap='coolwarm', 
    fmt=".2f", 
    ax=axes[0, 1], 
    cbar=True
)
axes[0, 1].set_title('2. Matriz de Correlação das Variáveis Numéricas', fontsize=13, fontweight='bold')

# ==============================================================================
# GRÁFICO 3: Distribuição de Preço por Qualidade de Corte
# ==============================================================================
cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']

sns.boxplot(
    data=df, 
    x='cut', 
    y='price', 
    order=cut_order, 
    ax=axes[1, 0], 
    palette='Set2'
)
axes[1, 0].set_title('3. Distribuição de Preço por Qualidade de Corte', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Corte')
axes[1, 0].set_ylabel('Preço (USD)')

# ==============================================================================
# GRÁFICO 4: Preço Médio por Faixa de Quilates e Corte (Agrupamento)
# ==============================================================================
# Criar faixas para o peso do diamante (Carat)
df['carat_group'] = pd.cut(
    df['carat'], 
    bins=[0, 0.5, 1.0, 1.5, 2.0, 5.0], 
    labels=['0-0.5', '0.5-1.0', '1.0-1.5', '1.5-2.0', '>2.0']
)

# Agrupar dados por faixa de peso e corte para calcular a média de preço
avg_price_cut = df.groupby(['carat_group', 'cut'], observed=False)['price'].mean().reset_index()

sns.barplot(
    data=avg_price_cut, 
    x='carat_group', 
    y='price', 
    hue='cut', 
    ax=axes[1, 1], 
    palette='magma'
)
axes[1, 1].set_title('4. Preço Médio por Faixa de Quilates e Corte', fontsize=13, fontweight='bold')
axes[1, 1].set_xlabel('Faixa de Quilates')
axes[1, 1].set_ylabel('Preço Médio (USD)')

# Ajustar o layout para evitar sobreposição de elementos
plt.tight_layout()

# Exibir os gráficos na tela
plt.show()