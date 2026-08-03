import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# --- 1. CARREGAR E LIMPAR DADOS ---
df = pd.read_csv('Base_diamonds/diamonds.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
df = df.drop_duplicates()

df_clean = df[
    (df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0) &
    (df['y'] < 30) & (df['z'] < 30) & (df['z'] >= 1) &
    (df['depth'] >= 50) & (df['depth'] <= 75) &
    (df['table'] >= 50) & (df['table'] <= 80)
].copy()

# --- 2. ENGENHARIA DE FEATURES ---
df_clean['volume'] = df_clean['x'] * df_clean['y'] * df_clean['z']
df_clean['log_carat'] = np.log(df_clean['carat'])
df_clean['log_price'] = np.log(df_clean['price'])

cut_map = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5}
color_map = {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7}
clarity_map = {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}

df_clean['cut_encoded'] = df_clean['cut'].map(cut_map)
df_clean['color_encoded'] = df_clean['color'].map(color_map)
df_clean['clarity_encoded'] = df_clean['clarity'].map(clarity_map)

# --- 3. SEPARAÇÃO TREINO/TESTE ---
features = ['log_carat', 'cut_encoded', 'color_encoded', 'clarity_encoded', 'depth', 'table', 'volume']
X = df_clean[features]
y = df_clean['log_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# --- 4. TREINAMENTO DO MODELO ---
print("🚀 Treinando o modelo Random Forest...")
modelo = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
modelo.fit(X_train, y_train)

# --- 5. AVALIAÇÃO DO MODELO ---
y_pred_log = modelo.predict(X_test)

# Converter previsões de volta de Log para Dólares ($)
y_pred = np.exp(y_pred_log)
y_test_real = np.exp(y_test)

r2 = r2_score(y_test_real, y_pred)
mae = mean_absolute_error(y_test_real, y_pred)

print("\n--- RESULTADOS DO MODELO ---")
print(f"🎯 Precisão (R² Score): {r2 * 100:.2f}%")
print(f"💵 Erro Médio (MAE): ± ${mae:.2f} USD")

# --- 6. SIMULAÇÃO: PREVER UM NOVO DIAMANTE ---
# Exemplo: Diamante de 1.0 quilate, Corte Ideal, Cor D, Pureza VS1
novo_diamante = pd.DataFrame([{
    'log_carat': np.log(1.0),
    'cut_encoded': 5,      # Ideal
    'color_encoded': 7,    # D (Melhor cor)
    'clarity_encoded': 5,  # VS1
    'depth': 61.5,
    'table': 57.0,
    'volume': 6.4 * 6.4 * 3.9  # aprox x*y*z
}])

preco_previsto_log = modelo.predict(novo_diamante)
preco_previsto = np.exp(preco_previsto_log)[0]

print(f"\n💎 Preço estimado para o Diamante Exemplo: ${preco_previsto:.2f} USD")

import matplotlib.pyplot as plt
import seaborn as sns

# Configurar estilo visual
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ==============================================================================
# GRÁFICO 1: Preço Real vs. Preço Previsto
# ==============================================================================
sns.scatterplot(x=y_test_real, y=y_pred, alpha=0.3, ax=axes[0], color='indigo')

# Linha ideal de acerto perfeito (y = x)
axes[0].plot([0, 20000], [0, 20000], '--r', linewidth=2, label='Previsão Perfeita (1:1)')
axes[0].set_title('1. Preço Real vs. Preço Previsto (USD)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Preço Real ($)')
axes[0].set_ylabel('Preço Previsto ($)')
axes[0].legend()

# ==============================================================================
# GRÁFICO 2: Importância das Atributos no Modelo
# ==============================================================================
importances = pd.Series(modelo.feature_importances_, index=features).sort_values(ascending=True)

importances.plot(kind='barh', ax=axes[1], color='teal')
axes[1].set_title('2. Importância das Variáveis no Modelo', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Importância Relativa')

plt.tight_layout()
plt.show()