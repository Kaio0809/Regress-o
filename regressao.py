import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

Path('resultados').mkdir(exist_ok=True)

x = pd.read_csv('dados/x_treino.csv')
y = pd.read_csv('dados/y_treino.csv')['bilheteria_usd']

x = x.astype(float)
y = y.astype(float)

x['orcamento_usd'] /= 1e6
y /= 1e6

x['ano'] -= 2015

X = sm.add_constant(x)

n, p = X.shape
posto = np.linalg.matrix_rank(X.to_numpy())

print(f'Observações: {n}')
print(f'Parâmetros: {p}')
print(f'Posto da matriz: {posto}')

if posto < p:
    raise ValueError('A matriz de delineamento não possui posto completo.')

if n <= p:
    raise ValueError('Graus de liberdade residuais insuficientes.')

modelo = sm.OLS(y, X).fit()

print(modelo.summary())

with open('resultados/modelo_inicial.txt', 'w', encoding='utf-8') as arquivo:
    arquivo.write(modelo.summary().as_text())

modelo.save('resultados/modelo_inicial.pkl')


# Inferência 


alpha = 0.05

anova = pd.DataFrame({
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

ic = modelo.conf_int(alpha=alpha)

coeficientes = pd.DataFrame({
    'Coeficiente': modelo.params,
    'Erro_padrao': modelo.bse,
    't': modelo.tvalues,
    'p_valor': modelo.pvalues,
    'IC_inferior': ic[0],
    'IC_superior': ic[1]
})

coeficientes['Significativo'] = (
    coeficientes['p_valor'] < alpha
)

metricas = pd.Series({
    'R2': modelo.rsquared,
    'R2_ajustado': modelo.rsquared_adj,
    'AIC': modelo.aic,
    'BIC': modelo.bic,
    'Erro_padrao_residual': np.sqrt(modelo.mse_resid),
    'F_global': modelo.fvalue,
    'p_valor_F': modelo.f_pvalue
})


def teste_f_parcial(modelo, variaveis):

    nomes = modelo.model.exog_names

    indices = [nomes.index(v) for v in variaveis]

    R = np.eye(len(nomes))[indices]

    teste = modelo.f_test(R)

    return {
        'F': float(teste.fvalue),
        'GL_numerador': teste.df_num,
        'GL_denominador': teste.df_denom,
        'p_valor': float(teste.pvalue),
        'Significativo': float(teste.pvalue) < alpha
    }


grupos = {
    'Generos': [
        c for c in X.columns
        if c.startswith('genero_')
    ],

    'Sazonalidade': [
        'mes_sen',
        'mes_cos'
    ]
}

testes_parciais = pd.DataFrame({
    grupo: teste_f_parcial(modelo, variaveis)
    for grupo, variaveis in grupos.items()
    if variaveis
}).T

significativas = coeficientes[
    coeficientes['Significativo']
].drop(index='const', errors='ignore')

print('\n===== TABELA ANOVA =====\n')
print(anova.to_string(index=False))

print('\n===== MÉTRICAS =====\n')
print(metricas)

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

with open('resultados/inferencia.txt', 'w', encoding='utf-8') as arquivo:

    arquivo.write('===== TABELA ANOVA =====\n\n')
    arquivo.write(anova.to_string(index=False))

    arquivo.write('\n\n===== MÉTRICAS =====\n\n')
    arquivo.write(metricas.to_string())

    arquivo.write('\n\n===== COEFICIENTES =====\n\n')
    arquivo.write(coeficientes.to_string())

    arquivo.write('\n\n===== VARIÁVEIS SIGNIFICATIVAS =====\n\n')
    arquivo.write(significativas.to_string())

    arquivo.write('\n\n===== TESTES F PARCIAIS =====\n\n')
    arquivo.write(testes_parciais.to_string())