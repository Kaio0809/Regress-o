import pandas as pd
import numpy as np
from pathlib import Path

Path('dados').mkdir(exist_ok=True)
Path('resultados').mkdir(exist_ok=True)

url = 'https://raw.githubusercontent.com/Kaio0809/Dataset_Filmes/refs/heads/main/dados/filmes_completos.csv'

df_filmes = pd.read_csv(
    url,
    sep=',',
    encoding='utf-8',
    index_col=False
)

colunas = [
    'data_lancamento',
    'ano',
    'generos',
    'orcamento_usd',
    'bilheteria_usd',
    'duracao_min',
    'codigos_paises',
    'popularidade',
    'elenco_principal',
    'diretores'
]

df = df_filmes[colunas].copy()

historico = df.dropna(subset=['ano', 'popularidade']).copy()
historico = historico[historico['popularidade'] >= 0]

df = df[
    (df['orcamento_usd'] > 0) &
    (df['bilheteria_usd'] > 0) &
    (df['duracao_min'] > 0)
].copy()

df['mes'] = pd.to_datetime(
    df['data_lancamento'],
    errors='coerce'
).dt.month

df = df.dropna().copy()
df = df[df['ano'].between(2015, 2026)].copy()

df['mes_sen'] = np.sin(2 * np.pi * (df['mes'] - 1) / 12)
df['mes_cos'] = np.cos(2 * np.pi * (df['mes'] - 1) / 12)


def separar_itens(valor):
    if pd.isna(valor):
        return []

    return list(dict.fromkeys(
        item.strip()
        for item in str(valor).split(',')
        if item.strip() not in ['', 'False', '-', '[]']
    ))


def popularidade_individual(dados, coluna):
    base = dados[[coluna, 'popularidade']].copy()

    base[coluna] = base[coluna].apply(separar_itens)
    base = base.explode(coluna).dropna(subset=[coluna])

    return (
        base.groupby(coluna)['popularidade']
        .sum()
        .sort_values(ascending=False)
    )


def popularidade_acumulada(df, historico, coluna):
    resultado = pd.Series(0.0, index=df.index)

    for ano in sorted(df['ano'].unique()):
        dados_anteriores = historico[historico['ano'] < ano]

        popularidades = popularidade_individual(
            dados_anteriores,
            coluna
        )

        indices = df['ano'] == ano

        resultado.loc[indices] = df.loc[indices, coluna].apply(
            lambda valor: sum(
                popularidades.get(item, 0)
                for item in separar_itens(valor)
            )
        )

    return resultado


df['elenco'] = popularidade_acumulada(
    df,
    historico,
    'elenco_principal'
)

df['direcao'] = popularidade_acumulada(
    df,
    historico,
    'diretores'
)

df['pop_pais'] = popularidade_acumulada(
    df,
    historico,
    'codigos_paises'
)

historico_treino = historico[historico['ano'] <= 2025]

pop_atores = popularidade_individual(
    historico_treino,
    'elenco_principal'
)

pop_diretores = popularidade_individual(
    historico_treino,
    'diretores'
)

pop_paises = popularidade_individual(
    historico_treino,
    'codigos_paises'
)

teste = df[df['ano'] == 2026].copy()
df = df[df['ano'].between(2015, 2025)].copy()

colunas = [
    'ano',
    'generos',
    'orcamento_usd',
    'duracao_min',
    'pop_pais',
    'mes_sen',
    'mes_cos',
    'elenco',
    'direcao'
]

xtreino = df[colunas].copy()
ytreino = df['bilheteria_usd'].copy()

xteste = teste[colunas].copy()
yteste = teste['bilheteria_usd'].copy()

for coluna, prefixo in [('generos', 'genero_')]:
    encoded_treino = (
        xtreino[coluna]
        .str.replace(', ', ',', regex=False)
        .str.get_dummies(sep=',')
        .add_prefix(prefixo)
    )

    encoded_teste = (
        xteste[coluna]
        .str.replace(', ', ',', regex=False)
        .str.get_dummies(sep=',')
        .add_prefix(prefixo)
    )

    encoded_teste = encoded_teste.reindex(
        columns=encoded_treino.columns,
        fill_value=0
    )

    xtreino = pd.concat(
        [xtreino.drop(columns=coluna), encoded_treino],
        axis=1
    )

    xteste = pd.concat(
        [xteste.drop(columns=coluna), encoded_teste],
        axis=1
    )

xtreino.to_csv('dados/x_treino.csv', index=False)
ytreino.to_csv('dados/y_treino.csv', index=False)

xteste.to_csv('dados/x_teste.csv', index=False)
yteste.to_csv('dados/y_teste.csv', index=False)

with open('resultados/informacoes.txt', 'w', encoding='utf-8') as arquivo:

    arquivo.write('===== INFORMAÇÕES GERAIS =====\n\n')

    arquivo.write(f'Dataset original: {df_filmes.shape}\n')
    arquivo.write('Período de treinamento: 2015 a 2025\n')
    arquivo.write('Período de teste: 2026\n')
    arquivo.write('Variável resposta: bilheteria_usd\n\n')

    arquivo.write(f'X treino: {xtreino.shape}\n')
    arquivo.write(f'Y treino: {ytreino.shape}\n')
    arquivo.write(f'X teste: {xteste.shape}\n')
    arquivo.write(f'Y teste: {yteste.shape}\n\n')

    arquivo.write('===== INFORMAÇÕES DO TREINAMENTO =====\n\n')
    xtreino.info(buf=arquivo)

    arquivo.write('\n===== INFORMAÇÕES DO TESTE =====\n\n')
    xteste.info(buf=arquivo)

    arquivo.write('\n===== QUANTIDADE DE FILMES POR ANO =====\n\n')
    arquivo.write(df.groupby('ano').size().to_string())

    arquivo.write('\n\n===== POPULARIDADE DOS PAÍSES =====\n\n')
    arquivo.write(pop_paises.to_string())

    arquivo.write('\n\n===== TOP 30 ATORES =====\n\n')
    arquivo.write(pop_atores.head(30).to_string())

    arquivo.write('\n\n===== TOP 30 DIRETORES =====\n\n')
    arquivo.write(pop_diretores.head(30).to_string())

    arquivo.write('\n\n===== ESTATÍSTICAS DESCRITIVAS =====\n\n')
    arquivo.write(xtreino.describe().to_string())

    arquivo.write('\n\n===== BILHETERIA - TREINO =====\n\n')
    arquivo.write(ytreino.describe().to_string())

    arquivo.write('\n\n===== BILHETERIA - TESTE =====\n\n')
    arquivo.write(yteste.describe().to_string())

    arquivo.write('\n\n===== VALORES AUSENTES - TREINO =====\n\n')
    arquivo.write(xtreino.isna().sum().to_string())

    arquivo.write('\n\n===== VALORES AUSENTES - TESTE =====\n\n')
    arquivo.write(xteste.isna().sum().to_string())

    arquivo.write('\n\n===== VARIÁVEIS EXPLICATIVAS =====\n\n')

    for i, coluna in enumerate(xtreino.columns, start=1):
        arquivo.write(f'{i}. {coluna}\n')

print(f'X treino: {xtreino.shape}')
print(f'Y treino: {ytreino.shape}')
print(f'X teste: {xteste.shape}')
print(f'Y teste: {yteste.shape}')

print('\nArquivos salvos em: dados/ ou resultados/')