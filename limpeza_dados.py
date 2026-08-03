import pandas as pd

# 1. Carregar dataset
df = pd.read_csv('Base_diamonds/diamonds.csv')

# Remover coluna de índice antigo se existir
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# 2. Remover duplicatas exatas
print(f"Linhas antes do deduplicate: {len(df)}")
df = df.drop_duplicates()
print(f"Linhas após remover duplicatas: {len(df)}")

# 3. Aplicar Filtros de Consistência Física
df_clean = df[
    # Remover dimensões nulas
    (df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0) &
    
    # Corrigir erros de digitação extremos
    (df['y'] < 30) & (df['z'] < 30) & (df['z'] >= 1) &
    
    # Manter proporções fisicamente coerentes
    (df['depth'] >= 50) & (df['depth'] <= 75) &
    (df['table'] >= 50) & (df['table'] <= 80)
].copy()

# 4. Resumo da Limpeza
removidos = len(df) - len(df_clean)
print(f"\n✅ Limpeza Concluída!")
print(f"Registros removidos: {removidos} ({removidos / len(df) * 100:.2f}% do total)")
print(f"Tamanho final do dataset limpo: {len(df_clean)} registros.")