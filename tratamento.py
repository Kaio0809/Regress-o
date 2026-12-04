import pandas as pd
import numpy as np
from pathlib import Path

url = 'https://raw.githubusercontent.com/Kaio0809/Dataset_Filmes/refs/heads/main/dados/filmes_completos.csv'

df_filmes = pd.read_csv(url, sep=',', encoding='utf-8', index_col=False)

df = df_filmes[['data_lancamento','ano','generos','orcamento_usd','bilheteria_usd','duracao_min','codigos_paises']].copy()

inflacao_dolar_cpi = {2000: 3.4,2001: 1.6,2002: 2.4,2003: 1.9,2004: 3.3,2005: 3.4,2006: 2.5,2007: 4.1,2008: 0.1,2009: 2.7,2010: 1.5,
    2011: 3.0,2012: 1.7,2013: 1.5,2014: 0.8,2015: 0.7,2016: 2.1,2017: 2.1,2018: 1.9,2019: 2.3,2020: 1.4,
    2021: 7.0,2022: 6.5,2023: 3.4,2024: 2.9,2025: 2.7,2026: 3.7}

def fator_correcao(ano, ano_base=2025):
    ano = int(ano)

    if ano < ano_base:
        return np.prod([1 + inflacao_dolar_cpi[a] / 100 for a in range(ano + 1, ano_base + 1)])

    if ano > ano_base:
        return 1 / np.prod([1 + inflacao_dolar_cpi[a] / 100 for a in range(ano_base + 1, ano + 1)])

    return 1.0


df = df[(df['orcamento_usd'] > 0) & (df['bilheteria_usd'] > 0) & (df['duracao_min'] > 0)].copy()
df['mes'] = pd.to_datetime(df['data_lancamento'],errors='coerce').dt.month
df = df.dropna().copy()

df = df[df['ano'].between(2015, 2026)].copy()

df['fator_correcao'] = df['ano'].map(fator_correcao)

df['orcamento_usd'] *= df['fator_correcao']
df['bilheteria_usd'] *= df['fator_correcao']

df['lucro'] = df['bilheteria_usd'] - df['orcamento_usd']

df = df.drop(columns='fator_correcao')


df['mes_sen'] = np.sin(2 * np.pi * (df['mes'] - 1) / 12)
df['mes_cos'] = np.cos(2 * np.pi * (df['mes'] - 1) / 12)

teste = df[df['ano'] == 2026].copy()
df = df[df['ano'].between(2015, 2025)].copy()

colunas = ['ano','generos','orcamento_usd','duracao_min','codigos_paises','mes_sen','mes_cos']

xtreino = df[colunas].copy()
ytreino = df['lucro'].copy()

xteste = teste[colunas].copy()
yteste = teste['lucro'].copy()

for coluna, prefixo in [('generos', 'genero_'),('codigos_paises', 'pais_')]:
    encoded_treino = (xtreino[coluna].str.replace(', ', ',', regex=False).str.get_dummies(sep=',').add_prefix(prefixo))

    encoded_teste = (xteste[coluna].str.replace(', ', ',', regex=False).str.get_dummies(sep=',').add_prefix(prefixo))

    encoded_teste = encoded_teste.reindex(columns=encoded_treino.columns,fill_value=0)

    xtreino = pd.concat([xtreino.drop(columns=coluna), encoded_treino],axis=1)

    xteste = pd.concat([xteste.drop(columns=coluna), encoded_teste],axis=1)

xtreino.to_csv('dados/x_treino.csv', index=False)
ytreino.to_csv('dados/y_treino.csv', index=False)

xteste.to_csv('dados/x_teste.csv', index=False)
yteste.to_csv('dados/y_teste.csv', index=False)

with open('resultados/informacoes.txt', 'w', encoding='utf-8') as arquivo:

    arquivo.write('===== INFORMAÇÕES GERAIS =====\n\n')

    arquivo.write(f'Dataset original: {df_filmes.shape}\n')
    arquivo.write(f'Período de treinamento: 2015 a 2025\n')
    arquivo.write(f'Período de teste: 2026\n\n')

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

    arquivo.write('\n\n===== ESTATÍSTICAS DESCRITIVAS =====\n\n')
    arquivo.write(df.describe().to_string())

    arquivo.write('\n\n===== ESTATÍSTICAS DO LUCRO - TREINO =====\n\n')
    arquivo.write(ytreino.describe().to_string())

    arquivo.write('\n\n===== ESTATÍSTICAS DO LUCRO - TESTE =====\n\n')
    arquivo.write(yteste.describe().to_string())

    arquivo.write('\n\n===== VALORES AUSENTES =====\n\n')
    arquivo.write(xtreino.isna().sum().to_string())

    arquivo.write('\n\n===== VARIÁVEIS EXPLICATIVAS =====\n\n')

    for i, coluna in enumerate(xtreino.columns, start=1):
        arquivo.write(f'{i}. {coluna}\n')

print(f'X treino: {xtreino.shape}')
print(f'Y treino: {ytreino.shape}')
print(f'X teste: {xteste.shape}')
print(f'Y teste: {yteste.shape}')

print(f'\nArquivos salvos em: dados/ ou resultados/')