import pandas as pd
import numpy as np
import statsmodels.api as sm

from pathlib import Path

Path('resultados').mkdir(exist_ok=True)

alpha = 0.05

x = pd.read_csv('dados/x_treino.csv').astype(float)
y = pd.read_csv('dados/y_treino.csv')['bilheteria_usd'].astype(float)

x['orcamento_usd'] /= 1e6
y /= 1e6

x['ano'] -= 2015

X = sm.add_constant(x, has_constant='add')

n, p = X.shape
posto = np.linalg.matrix_rank(X.to_numpy())

print(f'Observações: {n}')
print(f'Parâmetros: {p}')
print(f'Posto da matriz: {posto}')

if posto < p:
    raise ValueError('A matriz de delineamento não possui posto completo.')

if n <= p:
    raise ValueError('Graus de liberdade residuais insuficientes.')


def salvar_texto(nome, secoes):

    with open(f'resultados/{nome}.txt', 'w', encoding='utf-8') as arquivo:

        for titulo, conteudo in secoes.items():

            arquivo.write(f'\n===== {titulo} =====\n\n')
            arquivo.write(str(conteudo))
            arquivo.write('\n')


def ajustar_modelo(X, y, robusto=False):

    modelo = sm.OLS(y, X).fit()

    if robusto:

        modelo = modelo.get_robustcov_results(
            cov_type='HC3',
            use_t=True
        )

    return modelo


def tabela_anova(modelo):

    return pd.DataFrame({
        'Fonte': ['Regressão', 'Resíduos', 'Total'],

        'SQ': [
            modelo.ess,
            modelo.ssr,
            modelo.centered_tss
        ],

        'GL': [
            modelo.df_model,
            modelo.df_resid,
            modelo.nobs - 1
        ],

        'QM': [
            modelo.mse_model,
            modelo.mse_resid,
            np.nan
        ],

        'F': [
            modelo.fvalue,
            np.nan,
            np.nan
        ],

        'p_valor': [
            modelo.f_pvalue,
            np.nan,
            np.nan
        ]
    })


def tabela_coeficientes(modelo):

    ic = np.asarray(
        modelo.conf_int(alpha=alpha)
    )

    dados = pd.DataFrame({
        'Coeficiente': np.asarray(modelo.params),
        'Erro_padrao': np.asarray(modelo.bse),
        't': np.asarray(modelo.tvalues),
        'p_valor': np.asarray(modelo.pvalues),
        'IC_inferior': ic[:, 0],
        'IC_superior': ic[:, 1]
    }, index=modelo.model.exog_names)

    dados['Significativo'] = (
        dados['p_valor'] < alpha
    )

    return dados


def metricas_modelo(modelo):

    return pd.Series({
        'n': modelo.nobs,
        'Variaveis': int(modelo.df_model),
        'R2': modelo.rsquared,
        'R2_ajustado': modelo.rsquared_adj,
        'AIC': modelo.aic,
        'BIC': modelo.bic,
        'SQRes': modelo.ssr,
        'Erro_padrao_residual': np.sqrt(modelo.mse_resid),
        'F_global': modelo.fvalue,
        'p_valor_F': modelo.f_pvalue
    })


def teste_f_parcial(modelo, variaveis):

    nomes = modelo.model.exog_names

    indices = [
        nomes.index(v)
        for v in variaveis
    ]

    R = np.eye(len(nomes))[indices]

    teste = modelo.f_test(R)

    return {
        'F': float(teste.fvalue),
        'GL_numerador': teste.df_num,
        'GL_denominador': teste.df_denom,
        'p_valor': float(teste.pvalue),
        'Significativo': float(teste.pvalue) < alpha
    }


def testes_conjuntos(modelo):

    nomes = modelo.model.exog_names

    grupos = {
        'Generos': [
            c for c in nomes
            if c.startswith('genero_')
        ],

        'Sazonalidade': [
            c for c in ['mes_sen', 'mes_cos']
            if c in nomes
        ]
    }

    resultados = {
        grupo: teste_f_parcial(modelo, variaveis)
        for grupo, variaveis in grupos.items()
        if variaveis
    }

    return pd.DataFrame(resultados).T


modelo = ajustar_modelo(X, y)

anova = tabela_anova(modelo)
coeficientes = tabela_coeficientes(modelo)
metricas = metricas_modelo(modelo)
testes_parciais = testes_conjuntos(modelo)

significativas = coeficientes[
    coeficientes['Significativo']
].drop(index='const', errors='ignore')

print('\n===== MODELO INICIAL =====\n')
print(modelo.summary())

print('\n===== TABELA ANOVA =====\n')
print(anova.to_string(index=False))

print('\n===== VARIÁVEIS SIGNIFICATIVAS =====\n')
print(significativas)

print('\n===== TESTES F PARCIAIS =====\n')
print(testes_parciais)

anova.to_csv(
    'resultados/anova.csv',
    index=False
)

coeficientes.to_csv(
    'resultados/coeficientes.csv'
)

metricas.to_csv(
    'resultados/metricas.csv'
)

testes_parciais.to_csv(
    'resultados/testes_parciais.csv'
)

salvar_texto('inferencia', {
    'TABELA ANOVA': anova.to_string(index=False),
    'MÉTRICAS': metricas,
    'COEFICIENTES': coeficientes,
    'VARIÁVEIS SIGNIFICATIVAS': significativas,
    'TESTES F PARCIAIS': testes_parciais
})

with open(
    'resultados/modelo_inicial.txt',
    'w',
    encoding='utf-8'
) as arquivo:

    arquivo.write(modelo.summary().as_text())

modelo.save('resultados/modelo_inicial.pkl')


modelo_robusto = modelo.get_robustcov_results(
    cov_type='HC3',
    use_t=True
)

coeficientes_robustos = tabela_coeficientes(
    modelo_robusto
)

testes_parciais_robustos = testes_conjuntos(
    modelo_robusto
)

comparacao_inferencia = pd.DataFrame({
    'Coeficiente': coeficientes['Coeficiente'],
    'EP_convencional': coeficientes['Erro_padrao'],
    'EP_robusto': coeficientes_robustos['Erro_padrao'],
    'p_convencional': coeficientes['p_valor'],
    'p_robusto': coeficientes_robustos['p_valor'],
    'Significativo_convencional': coeficientes['Significativo'],
    'Significativo_robusto': coeficientes_robustos['Significativo']
})

print('\n===== MODELO ROBUSTO HC3 =====\n')
print(modelo_robusto.summary())

coeficientes_robustos.to_csv(
    'resultados/coeficientes_robustos.csv'
)

comparacao_inferencia.to_csv(
    'resultados/comparacao_inferencia.csv'
)

testes_parciais_robustos.to_csv(
    'resultados/testes_parciais_robustos.csv'
)

salvar_texto('modelo_robusto', {
    'MODELO ROBUSTO HC3': modelo_robusto.summary().as_text(),
    'COMPARAÇÃO DA INFERÊNCIA': comparacao_inferencia,
    'TESTES F PARCIAIS ROBUSTOS': testes_parciais_robustos
})

modelo_robusto.save(
    'resultados/modelo_robusto.pkl'
)


influencia = modelo.get_influence()

cook = pd.Series(
    influencia.cooks_distance[0],
    index=X.index
)

limite_cook = 4 / n

top10 = cook.nlargest(10).index
influentes = cook[cook > limite_cook].index


def ajustar_sensibilidade(indices):

    X_reduzido = X.drop(index=indices)
    y_reduzido = y.drop(index=indices)

    if np.linalg.matrix_rank(X_reduzido.values) < X_reduzido.shape[1]:

        print('Modelo de sensibilidade sem posto completo.')

        return None

    return ajustar_modelo(
        X_reduzido,
        y_reduzido,
        robusto=True
    )


modelos_sensibilidade = {
    'Completo': modelo_robusto,
    'Sem_top10': ajustar_sensibilidade(top10),
    'Sem_influentes': ajustar_sensibilidade(influentes)
}

modelos_sensibilidade = {
    nome: mod
    for nome, mod in modelos_sensibilidade.items()
    if mod is not None
}

resumo_sensibilidade = pd.DataFrame({
    nome: {
        'n': mod.nobs,
        'R2': mod.rsquared,
        'R2_ajustado': mod.rsquared_adj,
        'Erro_padrao_residual': np.sqrt(mod.mse_resid)
    }

    for nome, mod in modelos_sensibilidade.items()

}).T

coef_sensibilidade = pd.DataFrame({
    nome: pd.Series(
        mod.params,
        index=mod.model.exog_names
    )

    for nome, mod in modelos_sensibilidade.items()
})

p_sensibilidade = pd.DataFrame({
    nome: pd.Series(
        mod.pvalues,
        index=mod.model.exog_names
    )

    for nome, mod in modelos_sensibilidade.items()
})

significancia_sensibilidade = p_sensibilidade < alpha

print('\n===== ANÁLISE DE SENSIBILIDADE =====\n')
print(resumo_sensibilidade)

print('\n===== COMPARAÇÃO DOS COEFICIENTES =====\n')
print(coef_sensibilidade)

resumo_sensibilidade.to_csv(
    'resultados/sensibilidade_metricas.csv'
)

coef_sensibilidade.to_csv(
    'resultados/sensibilidade_coeficientes.csv'
)

p_sensibilidade.to_csv(
    'resultados/sensibilidade_pvalores.csv'
)

significancia_sensibilidade.to_csv(
    'resultados/sensibilidade_significancia.csv'
)

salvar_texto('sensibilidade', {
    'MÉTRICAS': resumo_sensibilidade,
    'COEFICIENTES': coef_sensibilidade,
    'VALORES-P': p_sensibilidade,
    'SIGNIFICÂNCIA': significancia_sensibilidade
})


def selecao_variaveis(X, y, metodo, criterio):

    obrigatorias = ['const', 'orcamento_usd']

    sazonalidade = [
        c for c in ['mes_sen', 'mes_cos']
        if c in X.columns
    ]

    grupos_selecao = {
        c: [c]
        for c in X.columns
        if c not in obrigatorias + sazonalidade
    }

    if sazonalidade:

        grupos_selecao['sazonalidade'] = sazonalidade

    cache = {}

    def obter_colunas(grupos):

        selecionadas = obrigatorias.copy()

        for grupo in grupos:

            selecionadas.extend(
                grupos_selecao[grupo]
            )

        return [
            c for c in X.columns
            if c in selecionadas
        ]

    def avaliar(grupos):

        chave = frozenset(grupos)

        if chave not in cache:

            colunas = obter_colunas(grupos)

            matriz = X[colunas].to_numpy()

            beta, _, rank, _ = np.linalg.lstsq(
                matriz,
                np.asarray(y),
                rcond=None
            )

            if rank < len(colunas):

                cache[chave] = np.inf

            else:

                erros = np.asarray(y) - matriz @ beta

                sqres = np.sum(erros ** 2)

                sqres = max(
                    sqres,
                    np.finfo(float).tiny
                )

                n_local = len(y)
                p_local = len(colunas)

                base = n_local * np.log(
                    sqres / n_local
                )

                if criterio == 'aic':

                    cache[chave] = base + 2 * p_local

                elif criterio == 'bic':

                    cache[chave] = (
                        base + p_local * np.log(n_local)
                    )

                else:

                    raise ValueError('Critério inválido.')

        return cache[chave]

    if metodo == 'backward':

        selecionados = list(grupos_selecao)

    elif metodo in ['forward', 'stepwise']:

        selecionados = []

    else:

        raise ValueError('Método inválido.')

    melhor_valor = avaliar(selecionados)

    while True:

        candidatos = []

        if metodo in ['forward', 'stepwise']:

            for grupo in grupos_selecao:

                if grupo not in selecionados:

                    novo = selecionados + [grupo]

                    candidatos.append(
                        (avaliar(novo), novo)
                    )

        if metodo in ['backward', 'stepwise']:

            for grupo in selecionados:

                novo = [
                    g for g in selecionados
                    if g != grupo
                ]

                candidatos.append(
                    (avaliar(novo), novo)
                )

        if not candidatos:

            break

        valor, novo = min(
            candidatos,
            key=lambda item: item[0]
        )

        if valor < melhor_valor - 1e-8:

            selecionados = novo
            melhor_valor = valor

        else:

            break

    colunas = obter_colunas(selecionados)

    return ajustar_modelo(
        X[colunas],
        y
    )


def gerar_modelos(X, y):

    modelos = {
        'Completo': ajustar_modelo(X, y)
    }

    for metodo in ['backward', 'forward', 'stepwise']:

        for criterio in ['aic', 'bic']:

            nome = f'{metodo.capitalize()}_{criterio.upper()}'

            print(f'Executando {nome}...')

            modelos[nome] = selecao_variaveis(
                X,
                y,
                metodo,
                criterio
            )

    return modelos


modelos_selecao = gerar_modelos(X, y)

comparacao_modelos = pd.DataFrame({
    nome: metricas_modelo(mod)

    for nome, mod in modelos_selecao.items()

}).T.sort_values('AIC')

variaveis_selecionadas = pd.DataFrame({
    nome: [
        variavel in mod.model.exog_names
        for variavel in X.columns
    ]

    for nome, mod in modelos_selecao.items()

}, index=X.columns)

print('\n===== COMPARAÇÃO DOS MODELOS =====\n')
print(comparacao_modelos.to_string())

print('\n===== VARIÁVEIS SELECIONADAS =====\n')
print(variaveis_selecionadas.to_string())

comparacao_modelos.to_csv(
    'resultados/comparacao_modelos.csv'
)

variaveis_selecionadas.to_csv(
    'resultados/variaveis_selecionadas.csv'
)

for nome, mod in modelos_selecao.items():

    mod_robusto = mod.get_robustcov_results(
        cov_type='HC3',
        use_t=True
    )

    salvar_texto(f'modelo_{nome}', {
        'MODELO': mod_robusto.summary().as_text()
    })


def validacao_temporal(X, y, anos_validacao):

    resultados = []

    for ano in anos_validacao:

        ano_centrado = ano - 2015

        mascara_treino = X['ano'] < ano_centrado
        mascara_validacao = X['ano'] == ano_centrado

        Xtr = X.loc[mascara_treino].copy()
        ytr = y.loc[mascara_treino].copy()

        Xval = X.loc[mascara_validacao].copy()
        yval = y.loc[mascara_validacao].copy()

        if Xtr.empty or Xval.empty:

            raise ValueError(
                f'Sem observações suficientes para validar {ano}.'
            )

        colunas = [
            c for c in Xtr.columns
            if c == 'const' or Xtr[c].nunique() > 1
        ]

        if not all(
            c in colunas for c in ['mes_sen', 'mes_cos']
        ):

            colunas = [
                c for c in colunas
                if c not in ['mes_sen', 'mes_cos']
            ]

        Xtr = Xtr[colunas]
        Xval = Xval[colunas]

        if 'orcamento_usd' not in Xtr.columns:

            raise ValueError(
                f'Orçamento constante no treinamento de {ano}.'
            )

        if np.linalg.matrix_rank(Xtr.values) < Xtr.shape[1]:

            raise ValueError(
                f'Matriz sem posto completo na validação de {ano}.'
            )

        modelos_fold = gerar_modelos(Xtr, ytr)

        for nome, mod in modelos_fold.items():

            variaveis = mod.model.exog_names

            previsao = mod.predict(
                Xval[variaveis]
            )

            dados = pd.DataFrame({
                'Modelo': nome,
                'Ano': ano,
                'Observado': yval.to_numpy(),
                'Previsto': np.asarray(previsao),
                'Orcamento': Xval['orcamento_usd'].to_numpy(),
                'Variaveis': int(mod.df_model)
            })

            dados['Residuo'] = (
                dados['Observado'] - dados['Previsto']
            )

            resultados.append(dados)

        print(f'Validação de {ano} concluída.')

    return pd.concat(
        resultados,
        ignore_index=True
    )


def metricas_previsao(dados):

    observado = dados['Observado']
    previsto = dados['Previsto']

    erros = observado - previsto

    sqres = (erros ** 2).sum()

    sqtotal = (
        (observado - observado.mean()) ** 2
    ).sum()

    return pd.Series({
        'n': len(dados),
        'MAE': erros.abs().mean(),
        'MSE': (erros ** 2).mean(),
        'RMSE': np.sqrt((erros ** 2).mean()),

        'R2_validacao': (
            1 - sqres / sqtotal
            if sqtotal > 0
            else np.nan
        )
    })


validacao = validacao_temporal(
    X,
    y,
    [2023, 2024, 2025]
)

metricas_validacao = pd.DataFrame({
    nome: metricas_previsao(dados)

    for nome, dados in validacao.groupby('Modelo')

}).T.sort_values('RMSE')

metricas_por_ano = pd.DataFrame([
    {

        'Modelo': nome,
        'Ano': ano,

        **metricas_previsao(dados).to_dict()

    }

    for (nome, ano), dados in validacao.groupby(
        ['Modelo', 'Ano']
    )
])

validacao.to_csv(
    'resultados/previsoes_validacao.csv',
    index=False
)

metricas_validacao.to_csv(
    'resultados/metricas_validacao.csv'
)

metricas_por_ano.to_csv(
    'resultados/metricas_validacao_ano.csv',
    index=False
)

comparacao_final = comparacao_modelos.join(
    metricas_validacao[[
        'MAE',
        'MSE',
        'RMSE',
        'R2_validacao'
    ]]
)

comparacao_final = comparacao_final.sort_values(
    ['RMSE', 'Variaveis', 'BIC']
)

print('\n===== COMPARAÇÃO FINAL DOS MODELOS =====\n')
print(comparacao_final.to_string())

comparacao_final.to_csv(
    'resultados/comparacao_final.csv'
)


melhor_modelo = comparacao_final.index[0]

modelo_final_ols = modelos_selecao[melhor_modelo]

modelo_final = modelo_final_ols.get_robustcov_results(
    cov_type='HC3',
    use_t=True
)

coeficientes_finais = tabela_coeficientes(
    modelo_final
)

metricas_finais = metricas_modelo(
    modelo_final
)

testes_finais = testes_conjuntos(
    modelo_final
)

anova_final = tabela_anova(
    modelo_final_ols
)

print('\n===== MODELO FINAL =====\n')
print(f'Método escolhido: {melhor_modelo}')
print(modelo_final.summary())

print('\n===== VARIÁVEIS DO MODELO FINAL =====\n')

for variavel in modelo_final.model.exog_names:

    print(variavel)

modelo_final.save(
    'resultados/modelo_final.pkl'
)

coeficientes_finais.to_csv(
    'resultados/coeficientes_finais.csv'
)

metricas_finais.to_csv(
    'resultados/metricas_finais.csv'
)

testes_finais.to_csv(
    'resultados/testes_finais.csv'
)

anova_final.to_csv(
    'resultados/anova_final.csv',
    index=False
)

pd.Series(
    modelo_final.model.exog_names,
    name='Variaveis'
).to_csv(
    'resultados/variaveis_modelo_final.csv',
    index=False
)

validacao.loc[
    validacao['Modelo'] == melhor_modelo
].to_csv(
    'resultados/validacao_modelo_final.csv',
    index=False
)

salvar_texto('modelo_final', {

    'MÉTODO ESCOLHIDO': melhor_modelo,

    'MODELO FINAL': modelo_final.summary().as_text(),

    'COEFICIENTES': coeficientes_finais,

    'MÉTRICAS': metricas_finais,

    'TABELA ANOVA CONVENCIONAL':
        anova_final.to_string(index=False),

    'TESTES PARCIAIS ROBUSTOS': testes_finais,

    'VALIDAÇÃO': metricas_validacao.loc[melhor_modelo]

})

print('\nRegressão concluída.')