import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

Path('graficos').mkdir(exist_ok=True)

x = pd.read_csv('dados/x_treino.csv', index_col=False)
y = pd.read_csv('dados/y_treino.csv', index_col=False)

df = pd.concat([x, y], axis=1)

df['mes'] = (
    np.rint(
        np.arctan2(df['mes_sen'], df['mes_cos'])
        * 12 / (2 * np.pi)
    ).astype(int) % 12
) + 1


def analise_univariada(df, coluna):
    dados = df[coluna]

    media = dados.mean()
    mediana = dados.median()

    plt.figure(figsize=(10, 5))

    plt.hist(
        dados,
        bins=25,
        edgecolor='black',
        color='steelblue'
    )

    plt.axvline(
        media,
        linestyle='--',
        color='red',
        label=f'Média: {media:,.2f}'
    )

    plt.axvline(
        mediana,
        linestyle=':',
        color='green',
        label=f'Mediana: {mediana:,.2f}'
    )

    plt.title(f'Distribuição de {coluna}')
    plt.xlabel(coluna)
    plt.ylabel('Frequência')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'graficos/hist_{coluna}.png', dpi=300)
    plt.close()


def heatmap(df):
    correlacao = df.corr(method='pearson')

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        correlacao,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        center=0,
        square=True
    )

    plt.title('Matriz de Correlação')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('graficos/matriz_corr.png', dpi=300)
    plt.close()

    return correlacao


def frequencias(df, titulo, coisa):
    freq = df.eq(1).sum().sort_values(ascending=False)

    freq.index = freq.index.str.replace(
        r'^(genero_|pais_)', '', regex=True
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    barras = ax.barh(
        freq.index,
        freq.values,
        color='steelblue',
        height=0.7
    )

    ax.invert_yaxis()
    ax.bar_label(barras, padding=5, fontsize=10)
    ax.set_xlim(0, max(1, freq.max() * 1.15))

    ax.set_title(titulo, fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Frequência')
    ax.set_ylabel(coisa)

    ax.set_axisbelow(True)
    ax.grid(axis='x', linestyle='--', alpha=0.25)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)

    plt.tight_layout()
    plt.savefig(
        f'graficos/{titulo}.png',
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()

    return freq


def scatterplot(df, x, y):
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        color='green',
        alpha=0.5,
        s=25,
        ax=ax
    )

    plt.title(f'{x} × {y}')
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'graficos/scatter_{x}_{y}.png', dpi=300)
    plt.close()


def boxplot(df, coluna):
    fig, ax = plt.subplots(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x=coluna,
        color='steelblue',
        width=0.5,
        ax=ax
    )

    plt.title(f'Boxplot de {coluna}')
    plt.xlabel(coluna)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'graficos/boxplot_{coluna}.png', dpi=300)
    plt.close()


def boxplot_categorico(df, coluna, rotulo, titulo, top=None):

    if coluna in df.columns:

        grupos = df.groupby(coluna)['bilheteria_usd'].apply(list)

        dados = pd.DataFrame({
            categoria: pd.Series(valores)
            for categoria, valores in grupos.items()
        })

    else:

        colunas = [
            c for c in df.columns
            if c.startswith(coluna)
        ]

        frequencias = (
            df[colunas].sum().sort_values(ascending=False)
        )

        categorias = (
            frequencias.head(top).index
            if top is not None
            else frequencias.index
        )

        dados = pd.DataFrame({
            c.replace(coluna, '', 1): df['bilheteria_usd'].where(df[c] == 1)
            for c in categorias
        })

    dados = dados / 1e6

    plt.figure(figsize=(12, 8))

    sns.boxplot(
        data=dados,
        orient='h',
        color='steelblue',
        showfliers=False
    )

    plt.title(titulo)
    plt.xlabel('Bilheteria (milhões de dólares)')
    plt.ylabel(rotulo)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'graficos/{titulo}.png', dpi=300)
    plt.close()


variaveis_quantitativas = [
    'orcamento_usd',
    'duracao_min',
    'pop_pais',
    'elenco',
    'direcao',
    'bilheteria_usd'
]

for coluna in variaveis_quantitativas:
    analise_univariada(df, coluna)
    boxplot(df, coluna)


crr = heatmap(df[[
    'orcamento_usd',
    'duracao_min',
    'pop_pais',
    'elenco',
    'direcao',
    'ano',
    'mes_sen',
    'mes_cos',
    'bilheteria_usd'
]])


freq_gen = frequencias(
    df.filter(regex='^genero_'),
    'Frequências Gêneros',
    'Gêneros'
)


for coluna in variaveis_quantitativas:
    if coluna != 'bilheteria_usd':
        scatterplot(df, coluna, 'bilheteria_usd')


boxplot_categorico(
    df, 'genero_', 'Gênero', 'Boxplot Gêneros'
)

boxplot_categorico(
    df, 'ano', 'Ano', 'Boxplot Anos'
)

boxplot_categorico(
    df, 'mes', 'Mês', 'Boxplot Meses'
)


print('Análise exploratória concluída.')
print('Gráficos salvos na pasta graficos/')