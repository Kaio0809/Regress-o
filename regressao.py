import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

Path('resultados').mkdir(exist_ok=True)

x = pd.read_csv('dados/x_treino.csv')
y = pd.read_csv('dados/y_treino.csv')['lucro']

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