import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    linear_reset
)

from statsmodels.stats.stattools import jarque_bera

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

Path('resultados').mkdir(exist_ok=True)
Path('graficos').mkdir(exist_ok=True)

alpha = 0.05


def testes_hipoteses(modelo):

    jb, p_jb, assimetria, curtose = jarque_bera(
        modelo.resid
    )

    bp, p_bp, f_bp, p_f_bp = het_breuschpagan(
        modelo.resid,
        modelo.model.exog
    )

    modelo_reset = sm.OLS(
        modelo.model.endog,
        modelo.model.exog
    ).fit()

    reset = linear_reset(
        modelo_reset,
        power=2,
        use_f=True,
        cov_type='HC3'
    )

    resultados = pd.DataFrame({
        'Teste': [
            'Jarque-Bera',
            'Breusch-Pagan',
            'RESET'
        ],

        'Estatistica': [
            jb,
            bp,
            float(reset.fvalue)
        ],

        'p_valor': [
            p_jb,
            p_bp,
            float(reset.pvalue)
        ]
    })

    resultados['Rejeitar_H0'] = (
        resultados['p_valor'] < alpha
    )

    return resultados


def calcular_vif(X):

    dados = []

    matriz = X.to_numpy()

    for i, coluna in enumerate(X.columns):

        if coluna == 'const':

            continue

        dados.append({
            'Variavel': coluna,

            'VIF': variance_inflation_factor(
                matriz,
                i
            )
        })

    return pd.DataFrame(dados).sort_values(
        'VIF',
        ascending=False
    )


def calcular_influencia(modelo):

    influencia = modelo.get_influence()

    n = int(modelo.nobs)
    p = int(modelo.df_model + 1)

    dados = pd.DataFrame({
        'observacao': np.arange(n),

        'observado': np.asarray(
            modelo.model.endog
        ),

        'ajustado': np.asarray(
            modelo.fittedvalues
        ),

        'residuo': np.asarray(
            modelo.resid
        ),

        'residuo_studentizado':
            influencia.resid_studentized_internal,

        'alavancagem':
            influencia.hat_matrix_diag,

        'cook':
            influencia.cooks_distance[0]
    })

    dados['outlier'] = (
        dados['residuo_studentizado'].abs() > 3
    )

    dados['alta_alavancagem'] = (
        dados['alavancagem'] > 2 * p / n
    )

    dados['influente'] = (
        dados['cook'] > 4 / n
    )

    return dados


def analisar_residuos(modelo, influencia):

    residuos = influencia['residuo']

    studentizados = influencia[
        'residuo_studentizado'
    ].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    resumo = residuos.describe()

    resumo['variancia'] = residuos.var()
    resumo['assimetria'] = residuos.skew()
    resumo['curtose_Pearson'] = residuos.kurt() + 3

    resumo['MAE'] = residuos.abs().mean()

    resumo['RMSE'] = np.sqrt(
        (residuos ** 2).mean()
    )

    resumo['erro_padrao_residual'] = np.sqrt(
        modelo.mse_resid
    )

    resumo['residuos_positivos_pct'] = (
        (residuos > 0).mean() * 100
    )

    resumo['residuos_negativos_pct'] = (
        (residuos < 0).mean() * 100
    )

    resumo['studentizados_maior_2_pct'] = (
        (studentizados.abs() > 2).mean() * 100
    )

    resumo['studentizados_maior_3_pct'] = (
        (studentizados.abs() > 3).mean() * 100
    )

    return resumo


def graficos_diagnostico(modelo, influencia, pasta):

    n = int(modelo.nobs)
    p = int(modelo.df_model + 1)

    fig, ax = plt.subplots(
        2, 3,
        figsize=(19, 11)
    )

    sns.scatterplot(
        data=influencia,
        x='ajustado',
        y='residuo',
        color='steelblue',
        alpha=0.4,
        ax=ax[0, 0]
    )

    ax[0, 0].axhline(
        0,
        color='red',
        linestyle='--'
    )

    ax[0, 0].set_title(
        'Resíduos × Ajustados'
    )

    ax[0, 0].set_xlabel(
        'Bilheteria ajustada (US$ milhões)'
    )

    ax[0, 0].set_ylabel(
        'Resíduo (US$ milhões)'
    )

    studentizados = influencia[
        'residuo_studentizado'
    ].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    sm.qqplot(
        studentizados,
        line='45',
        ax=ax[0, 1]
    )

    ax[0, 1].set_title(
        'Q-Q Plot'
    )

    sns.histplot(
        studentizados,
        bins=40,
        kde=True,
        color='steelblue',
        ax=ax[0, 2]
    )

    ax[0, 2].set_title(
        'Distribuição dos Resíduos'
    )

    ax[1, 0].scatter(
        influencia['ajustado'],

        np.sqrt(
            influencia['residuo_studentizado'].abs()
        ),

        color='steelblue',
        alpha=0.4,
        s=20
    )

    ax[1, 0].set_title(
        'Escala-Localização'
    )

    ax[1, 0].set_xlabel(
        'Valores ajustados'
    )

    ax[1, 0].set_ylabel(
        'Raiz do resíduo studentizado absoluto'
    )

    ax[1, 1].scatter(
        influencia['observacao'],
        influencia['alavancagem'],
        color='steelblue',
        alpha=0.5,
        s=20
    )

    ax[1, 1].axhline(
        2 * p / n,
        color='red',
        linestyle='--'
    )

    ax[1, 1].set_title(
        'Alavancagem'
    )

    ax[1, 2].stem(
        influencia['observacao'],
        influencia['cook'],
        markerfmt=' ',
        basefmt=' '
    )

    ax[1, 2].axhline(
        4 / n,
        color='red',
        linestyle='--'
    )

    ax[1, 2].set_title(
        'Distância de Cook'
    )

    for eixo in ax.flatten():

        eixo.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        pasta / 'diagnostico.png',
        dpi=300
    )

    plt.close()


def residuos_explicativas(modelo, pasta):

    dados = pd.DataFrame(
        modelo.model.exog,
        columns=modelo.model.exog_names
    )

    dados['residuo'] = np.asarray(
        modelo.resid
    )

    if 'ano' in dados.columns:

        dados['ano'] += 2015

    candidatas = [
        'ano',
        'orcamento_usd',
        'duracao_min',
        'pop_pais',
        'elenco',
        'direcao',
        'mes_sen',
        'mes_cos'
    ]

    variaveis = [
        c for c in candidatas
        if c in dados.columns
    ]

    if not variaveis:

        return

    linhas = int(np.ceil(
        len(variaveis) / 2
    ))

    fig, axes = plt.subplots(
        linhas,
        2,
        figsize=(16, 5 * linhas),
        squeeze=False
    )

    for ax, variavel in zip(
        axes.flatten(),
        variaveis
    ):

        sns.regplot(
            data=dados,
            x=variavel,
            y='residuo',
            lowess=True,

            scatter_kws={
                'alpha': 0.3,
                's': 15,
                'color': 'steelblue'
            },

            line_kws={
                'color': 'darkorange'
            },

            ax=ax
        )

        ax.axhline(
            0,
            color='red',
            linestyle='--'
        )

        ax.set_title(
            f'Resíduos × {variavel}'
        )

        ax.grid(alpha=0.2)

    for ax in axes.flatten()[len(variaveis):]:

        ax.set_visible(False)

    plt.tight_layout()

    plt.savefig(
        pasta / 'residuos_explicativas.png',
        dpi=300
    )

    plt.close()


def diagnostico_completo(modelo, nome):

    pasta_resultados = Path(
        f'resultados/diagnostico_{nome}'
    )

    pasta_graficos = Path(
        f'graficos/diagnostico_{nome}'
    )

    pasta_resultados.mkdir(
        parents=True,
        exist_ok=True
    )

    pasta_graficos.mkdir(
        parents=True,
        exist_ok=True
    )

    X = pd.DataFrame(
        modelo.model.exog,
        columns=modelo.model.exog_names
    )

    n, p = X.shape

    testes = testes_hipoteses(modelo)
    vif = calcular_vif(X)
    influencia = calcular_influencia(modelo)

    resumo_residuos = analisar_residuos(
        modelo,
        influencia
    )

    resumo_influencia = pd.Series({
        'Observacoes': n,

        'Outliers':
            influencia['outlier'].sum(),

        'Alta_alavancagem':
            influencia['alta_alavancagem'].sum(),

        'Influentes':
            influencia['influente'].sum(),

        'Limite_alavancagem': 2 * p / n,

        'Limite_cook': 4 / n
    })

    print(f'\n===== DIAGNÓSTICO: {nome.upper()} =====\n')

    print('\nTESTES DE HIPÓTESES\n')
    print(testes.to_string(index=False))

    print('\nVIF\n')
    print(vif.to_string(index=False))

    print('\nANÁLISE DOS RESÍDUOS\n')
    print(resumo_residuos)

    print('\nOBSERVAÇÕES INFLUENTES\n')
    print(resumo_influencia)

    testes.to_csv(
        pasta_resultados / 'testes_hipoteses.csv',
        index=False
    )

    vif.to_csv(
        pasta_resultados / 'vif.csv',
        index=False
    )

    influencia.to_csv(
        pasta_resultados / 'influencia.csv',
        index=False
    )

    resumo_residuos.to_csv(
        pasta_resultados / 'resumo_residuos.csv'
    )

    resumo_influencia.to_csv(
        pasta_resultados / 'resumo_influencia.csv'
    )

    with open(
        pasta_resultados / 'diagnostico.txt',
        'w',
        encoding='utf-8'
    ) as arquivo:

        arquivo.write(
            '===== TESTES DE HIPÓTESES =====\n\n'
        )

        arquivo.write(
            testes.to_string(index=False)
        )

        arquivo.write(
            '\n\n===== VIF =====\n\n'
        )

        arquivo.write(
            vif.to_string(index=False)
        )

        arquivo.write(
            '\n\n===== ANÁLISE DOS RESÍDUOS =====\n\n'
        )

        arquivo.write(
            resumo_residuos.to_string()
        )

        arquivo.write(
            '\n\n===== RESUMO DE INFLUÊNCIA =====\n\n'
        )

        arquivo.write(
            resumo_influencia.to_string()
        )

        arquivo.write(
            '\n\n===== TOP 10 DISTÂNCIA DE COOK =====\n\n'
        )

        arquivo.write(
            influencia.nlargest(
                10, 'cook'
            ).to_string(index=False)
        )

    graficos_diagnostico(
        modelo,
        influencia,
        pasta_graficos
    )

    residuos_explicativas(
        modelo,
        pasta_graficos
    )

    return {
        'testes': testes,
        'vif': vif,
        'residuos': resumo_residuos,
        'influencia': resumo_influencia
    }


modelo_inicial = sm.load(
    'resultados/modelo_inicial.pkl'
)

modelo_final = sm.load(
    'resultados/modelo_final.pkl'
)

diagnostico_inicial = diagnostico_completo(
    modelo_inicial,
    'inicial'
)

diagnostico_final = diagnostico_completo(
    modelo_final,
    'final'
)

comparacao_diagnostico = pd.DataFrame({

    'Inicial': {
        'R2': modelo_inicial.rsquared,

        'R2_ajustado':
            modelo_inicial.rsquared_adj,

        'VIF_maximo':
            diagnostico_inicial['vif']['VIF'].max(),

        'Outliers':
            diagnostico_inicial['influencia']['Outliers'],

        'Influentes':
            diagnostico_inicial['influencia']['Influentes']
    },

    'Final': {
        'R2': modelo_final.rsquared,

        'R2_ajustado':
            modelo_final.rsquared_adj,

        'VIF_maximo':
            diagnostico_final['vif']['VIF'].max(),

        'Outliers':
            diagnostico_final['influencia']['Outliers'],

        'Influentes':
            diagnostico_final['influencia']['Influentes']
    }

}).T

comparacao_diagnostico.to_csv(
    'resultados/comparacao_diagnostico.csv'
)


x_teste = pd.read_csv(
    'dados/x_teste.csv'
).astype(float)

y_teste = pd.read_csv(
    'dados/y_teste.csv'
)['bilheteria_usd'].astype(float)

x_teste['orcamento_usd'] /= 1e6
x_teste['ano'] -= 2015

y_teste /= 1e6

X_teste = sm.add_constant(
    x_teste,
    has_constant='add'
)

if len(X_teste) != len(y_teste):

    raise ValueError(
        'X teste e y teste possuem tamanhos diferentes.'
    )

if X_teste.empty:

    raise ValueError(
        'O conjunto de teste está vazio.'
    )


def calcular_metricas(observado, previsto):

    observado = np.asarray(observado)
    previsto = np.asarray(previsto)

    erros = observado - previsto

    sqres = np.sum(erros ** 2)

    sqtotal = np.sum(
        (observado - observado.mean()) ** 2
    )

    return {
        'n': len(observado),

        'MAE': np.mean(
            np.abs(erros)
        ),

        'MSE': np.mean(
            erros ** 2
        ),

        'RMSE': np.sqrt(
            np.mean(erros ** 2)
        ),

        'Vies': np.mean(erros),

        'R2_teste': (
            1 - sqres / sqtotal
            if sqtotal > 0
            else np.nan
        )
    }


def prever(modelo, X_teste):

    nomes = modelo.model.exog_names

    return np.asarray(
        modelo.predict(
            X_teste[nomes]
        )
    )


previsao_inicial = prever(
    modelo_inicial,
    X_teste
)

previsao_final = prever(
    modelo_final,
    X_teste
)

previsao_baseline = np.repeat(
    modelo_inicial.model.endog.mean(),
    len(y_teste)
)

orcamento = X_teste['orcamento_usd'].to_numpy()

lucro_real = y_teste.to_numpy() - orcamento

lucro_inicial = previsao_inicial - orcamento
lucro_final = previsao_final - orcamento
lucro_baseline = previsao_baseline - orcamento

metricas_teste = pd.DataFrame({

    'Baseline': calcular_metricas(
        y_teste,
        previsao_baseline
    ),

    'Inicial': calcular_metricas(
        y_teste,
        previsao_inicial
    ),

    'Final': calcular_metricas(
        y_teste,
        previsao_final
    )

}).T

metricas_lucro = pd.DataFrame({

    'Baseline': calcular_metricas(
        lucro_real,
        lucro_baseline
    ),

    'Inicial': calcular_metricas(
        lucro_real,
        lucro_inicial
    ),

    'Final': calcular_metricas(
        lucro_real,
        lucro_final
    )

}).T

print('\n===== MÉTRICAS DE BILHETERIA — 2026 =====\n')
print(metricas_teste)

print('\n===== MÉTRICAS DE LUCRO — 2026 =====\n')
print(metricas_lucro)

metricas_teste.to_csv(
    'resultados/metricas_teste.csv'
)

metricas_lucro.to_csv(
    'resultados/metricas_lucro.csv'
)


intervalos = modelo_final.get_prediction(
    X_teste[modelo_final.model.exog_names]
).summary_frame(alpha=alpha)

validacao = pd.read_csv(
    'resultados/validacao_modelo_final.csv'
)


def intervalos_empiricos(validacao, orcamento, previsao):

    limites = np.unique(
        validacao['Orcamento'].quantile(
            [0.25, 0.50, 0.75]
        ).to_numpy()
    )

    grupos = np.searchsorted(
        limites,
        validacao['Orcamento'].to_numpy(),
        side='right'
    )

    grupos_teste = np.searchsorted(
        limites,
        orcamento,
        side='right'
    )

    residuos = validacao['Residuo'].to_numpy()

    inferiores = []
    superiores = []

    for grupo, previsto in zip(
        grupos_teste,
        previsao
    ):

        amostra = residuos[
            grupos == grupo
        ]

        if len(amostra) < 30:

            amostra = residuos

        q_inf, q_sup = np.quantile(
            amostra,
            [alpha / 2, 1 - alpha / 2]
        )

        inferiores.append(
            previsto + q_inf
        )

        superiores.append(
            previsto + q_sup
        )

    return (
        np.asarray(inferiores),
        np.asarray(superiores)
    )


ip_inferior, ip_superior = intervalos_empiricos(
    validacao,
    orcamento,
    previsao_final
)

previsoes = pd.DataFrame({
    'Ano': X_teste['ano'].to_numpy() + 2015,

    'Orcamento': orcamento,

    'Bilheteria_real': y_teste.to_numpy(),

    'Bilheteria_prevista_inicial': previsao_inicial,

    'Bilheteria_prevista_final': previsao_final,

    'IC_media_inferior':
        intervalos['mean_ci_lower'].to_numpy(),

    'IC_media_superior':
        intervalos['mean_ci_upper'].to_numpy(),

    'IP_empirico_inferior': ip_inferior,

    'IP_empirico_superior': ip_superior,

    'Lucro_real': lucro_real,

    'Lucro_previsto_inicial': lucro_inicial,

    'Lucro_previsto_final': lucro_final,

    'IC_lucro_inferior':
        intervalos['mean_ci_lower'].to_numpy() - orcamento,

    'IC_lucro_superior':
        intervalos['mean_ci_upper'].to_numpy() - orcamento,

    'IP_lucro_inferior': ip_inferior - orcamento,

    'IP_lucro_superior': ip_superior - orcamento,

    'Residuo': y_teste.to_numpy() - previsao_final
})

previsoes['Dentro_IP_empirico'] = (

    (
        previsoes['Bilheteria_real']
        >= previsoes['IP_empirico_inferior']
    )

    &

    (
        previsoes['Bilheteria_real']
        <= previsoes['IP_empirico_superior']
    )
)

cobertura = previsoes[
    'Dentro_IP_empirico'
].mean() * 100

print(
    f'\nCobertura do intervalo preditivo empírico: {cobertura:.2f}%'
)

previsoes.to_csv(
    'resultados/previsoes_2026.csv',
    index=False
)


def grafico_previsoes(observado, previsto, titulo, nome):

    observado = np.asarray(observado)
    previsto = np.asarray(previsto)

    minimo = min(
        observado.min(),
        previsto.min()
    )

    maximo = max(
        observado.max(),
        previsto.max()
    )

    plt.figure(figsize=(9, 7))

    plt.scatter(
        observado,
        previsto,
        color='steelblue',
        alpha=0.6,
        s=30
    )

    plt.plot(
        [minimo, maximo],
        [minimo, maximo],
        color='red',
        linestyle='--',
        label='Previsão perfeita'
    )

    plt.title(titulo)
    plt.xlabel('Valores observados (US$ milhões)')
    plt.ylabel('Valores previstos (US$ milhões)')
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f'graficos/{nome}.png',
        dpi=300
    )

    plt.close()


grafico_previsoes(
    y_teste,
    previsao_inicial,
    'Bilheteria observada × prevista — Modelo inicial',
    'previsao_modelo_inicial'
)

grafico_previsoes(
    y_teste,
    previsao_final,
    'Bilheteria observada × prevista — Modelo final',
    'previsao_modelo_final'
)

grafico_previsoes(
    lucro_real,
    lucro_final,
    'Lucro observado × previsto — Modelo final',
    'previsao_lucro'
)


plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=previsoes,
    x='Bilheteria_prevista_final',
    y='Residuo',
    color='steelblue',
    alpha=0.5
)

plt.axhline(
    0,
    color='red',
    linestyle='--'
)

plt.title('Resíduos no conjunto de teste de 2026')

plt.xlabel(
    'Bilheteria prevista (US$ milhões)'
)

plt.ylabel(
    'Resíduo (US$ milhões)'
)

plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    'graficos/residuos_teste_2026.png',
    dpi=300
)

plt.close()


metricas_teste[['MAE', 'RMSE']].plot(
    kind='bar',
    figsize=(10, 6),
    color=['steelblue', 'darkorange']
)

plt.title('Comparação dos erros de previsão — 2026')
plt.xlabel('Modelo')
plt.ylabel('Erro (US$ milhões)')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.2)
plt.tight_layout()

plt.savefig(
    'graficos/comparacao_erros_2026.png',
    dpi=300
)

plt.close()


with open(
    'resultados/avaliacao_final.txt',
    'w',
    encoding='utf-8'
) as arquivo:

    arquivo.write(
        '===== COMPARAÇÃO DOS DIAGNÓSTICOS =====\n\n'
    )

    arquivo.write(
        comparacao_diagnostico.to_string()
    )

    arquivo.write(
        '\n\n===== MÉTRICAS DE BILHETERIA =====\n\n'
    )

    arquivo.write(
        metricas_teste.to_string()
    )

    arquivo.write(
        '\n\n===== MÉTRICAS DE LUCRO =====\n\n'
    )

    arquivo.write(
        metricas_lucro.to_string()
    )

    arquivo.write(
        '\n\n===== COBERTURA PREDITIVA =====\n\n'
    )

    arquivo.write(
        f'Cobertura empírica: {cobertura:.2f}%\n'
    )

    arquivo.write(
        'Intervalos aproximados construídos com os erros '
        'da validação temporal, agrupados por orçamento.'
    )

print('\nDiagnóstico e avaliação preditiva concluídos.')