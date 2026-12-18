"""
Verificação da parada antecipada no Perceptron de Múltiplas Camadas (Cap. 3, Seção 3.4).

Responde à pergunta da banca: a parada antecipada prejudica o MLP em muitas bases
ou só em uma? Para cada base, treina o MLP com e sem parada antecipada, nas cinco
sementes, em duas condições:
  * mesmos hiperparâmetros da análise principal (escolhidos sem parada antecipada);
  * hiperparâmetros escolhidos de novo na validação, já com parada antecipada.
As duas versões são treinadas no mesmo ambiente, de modo que a comparação é interna.

Saída: tabelas/mlp_parada_antecipada.csv (F1 macro médio no teste por base e condição).
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier

import config
import dados


def mlp(params, semente, parada):
    p = dict(params)
    if "hidden_layer_sizes" in p:
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    return MLPClassifier(max_iter=2000, early_stopping=parada, random_state=semente, **p)


def f1_teste(params, parada, base):
    vals = []
    for s in config.SEMENTES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = mlp(params, s, parada).fit(base.X_treino, base.y_treino)
        vals.append(f1_score(base.y_teste, m.predict(base.X_teste), average="macro"))
    return float(np.mean(vals))


def busca(base, parada):
    melhor, score = None, -1.0
    for params in ParameterGrid(config.GRADES["MLP"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = mlp(params, config.SEMENTE_BUSCA, parada).fit(base.X_treino, base.y_treino)
        sc = f1_score(base.y_val, m.predict(base.X_val), average="macro")
        if sc > score:
            melhor, score = params, sc
    return melhor


def main():
    hp = pd.read_csv(config.PASTA_TABELAS / "hiperparametros.csv")
    hp = hp[hp.modelo == "MLP"].set_index("base").params.map(json.loads)
    saida = config.PASTA_TABELAS / "mlp_parada_antecipada.csv"
    feitas = set(pd.read_csv(saida).base) if saida.exists() else set()
    for nome in dados.listar_bases():
        if nome in feitas or nome not in hp.index:
            continue
        base = dados.carregar(nome)
        params = hp[nome]
        linha = {"base": nome, "n_treino": len(base.y_treino),
                 "f1_sem": f1_teste(params, False, base),
                 "f1_com_mesmos": f1_teste(params, True, base)}
        p_es = busca(base, True)
        linha["params_com"] = json.dumps(p_es)
        linha["f1_com_rebusca"] = f1_teste(p_es, True, base)
        pd.DataFrame([linha]).to_csv(saida, mode="a", header=not saida.exists(), index=False)
        print(nome, {k: round(v, 3) for k, v in linha.items() if k.startswith("f1")}, flush=True)


if __name__ == "__main__":
    main()
