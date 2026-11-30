"""
Modelos e busca de hiperparâmetros (Cap. 3, Seção 3.4).

Protocolo:
  1. Para cada (base, modelo), Grid Search: treina cada combinação da grade no
     conjunto de TREINO com a semente SEMENTE_BUSCA e mede F1 macro na VALIDAÇÃO.
  2. Com a melhor combinação, treina de novo no TREINO para cada uma das 5 seeds
     (a Regressão Logística é determinística, então é treinada uma vez só).
  3. Desempenho final (acurácia e F1 macro) medido no TESTE.
"""
import warnings

from lightgbm import LGBMClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import config

DETERMINISTICOS = {"LR"}


def criar(nome, params, semente):
    if nome == "LR":
        return LogisticRegression(max_iter=5000, **params)
    if nome == "RF":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                      random_state=semente, **params)
    if nome == "XGB":
        return XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=-1, random_state=semente,
                             verbosity=0, **params)
    if nome == "LGBM":
        return LGBMClassifier(n_estimators=200, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, n_jobs=-1, random_state=semente,
                              verbose=-1, **params)
    if nome == "MLP":
        return MLPClassifier(max_iter=2000, early_stopping=False,
                             random_state=semente, **params)
    raise ValueError(nome)


def _treinar(modelo, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        modelo.fit(X, y)
    return modelo


def buscar_hiperparametros(nome, base):
    melhor, melhor_score, historico = None, -1.0, []
    for params in ParameterGrid(config.GRADES[nome]):
        m = _treinar(criar(nome, params, config.SEMENTE_BUSCA), base.X_treino, base.y_treino)
        score = f1_score(base.y_val, m.predict(base.X_val), average="macro")
        historico.append({"params": params, "f1_val": score})
        if score > melhor_score:
            melhor, melhor_score = params, score
    return melhor, melhor_score, historico


def treinar_final(nome, params, semente, base):
    m = _treinar(criar(nome, params, semente), base.X_treino, base.y_treino)
    pred = m.predict(base.X_teste)
    desempenho = {
        "acuracia": accuracy_score(base.y_teste, pred),
        "f1_macro": f1_score(base.y_teste, pred, average="macro"),
    }
    return m, desempenho
