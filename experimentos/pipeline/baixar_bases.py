"""
Baixa as bases do OpenML e salva em experimentos/dados/ como CSV + JSON.

Rodar UMA vez, no seu Mac (precisa de internet):
    python pipeline/baixar_bases.py              # baixa a lista BASES abaixo
    python pipeline/baixar_bases.py credit-g     # baixa só uma
    python pipeline/baixar_bases.py --cc18       # bases do OpenML-CC18 com até 60 features
    python pipeline/baixar_bases.py --teste      # sem internet: 3 bases do scikit-learn,
                                                 # só para testar o pipeline

Para cada base são gravados:
    dados/<nome>.csv   -> features + coluna "alvo"
    dados/<nome>.json  -> origem, id do OpenML, quais colunas são categóricas

O id do OpenML impresso na tela vai para a tabela de caracterização (Cap. 4).
"""
import json
import sys

import pandas as pd

from config import PASTA_DADOS

# Relação preliminar do Cap. 3, Seção 3.2, buscada por nome+versão no OpenML.
# Se algum nome falhar, o script avisa e segue; corrija o nome conferindo em
# https://www.openml.org/search?type=data  e anote o id.
BASES = [
    ("credit-g", 1),
    ("diabetes", 1),
    ("wdbc", 1),
    ("ionosphere", 1),
    ("sonar", 1),
    ("spambase", 1),
    ("banknote-authentication", 1),
    ("blood-transfusion-service-center", 1),
    ("mushroom", 1),
    ("adult", 2),
    ("bank-marketing", 1),
    # Nomes abaixo: conferir no site do OpenML antes de confiar
    ("heart-statlog", 1),
    ("default-of-credit-card-clients", 1),
    ("wine-quality-red", 1),
]


def salvar(nome, X, y, meta):
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    df = X.copy()
    df["alvo"] = y.astype(str).values
    df.to_csv(PASTA_DADOS / f"{nome}.csv", index=False)
    with open(PASTA_DADOS / f"{nome}.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  ok  {nome}: {X.shape[0]} instâncias, {X.shape[1]} features, "
          f"{y.nunique()} classes, categóricas={len(meta['categoricas'])}")


def baixar_openml(nome, versao):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name=nome, version=versao, as_frame=True, parser="auto")
    X, y = d.data, d.target
    categoricas = [c for c in X.columns
                   if str(X[c].dtype) in ("category", "object", "bool")]
    meta = {
        "fonte": "OpenML",
        "nome_openml": nome,
        "versao_openml": versao,
        "id_openml": int(d.details.get("id")) if d.details.get("id") else None,
        "url": d.url if hasattr(d, "url") else None,
        "categoricas": categoricas,
    }
    salvar(nome, X, y, meta)


def bases_de_teste():
    """Bases do próprio scikit-learn (sem internet), só para testar o código."""
    import numpy as np
    from sklearn.datasets import load_breast_cancer, load_wine

    for loader, nome in [(load_breast_cancer, "teste-breast-cancer"),
                         (load_wine, "teste-wine")]:
        d = loader(as_frame=True)
        salvar(nome, d.data, d.target, {"fonte": "scikit-learn", "categoricas": []})

    # base sintética mista (numéricas + categóricas + ausentes), para exercitar
    # o one-hot e o agrupamento de colunas de volta para a feature original
    rng = np.random.default_rng(0)
    n = 800
    X = pd.DataFrame({
        "idade": rng.normal(40, 10, n).round(),
        "renda": rng.lognormal(8, 0.5, n).round(2),
        "dividas": rng.normal(0, 1, n),
        "estado_civil": rng.choice(["solteiro", "casado", "divorciado"], n),
        "habitacao": rng.choice(["propria", "aluguel", "gratis"], n),
        "ruido": rng.normal(0, 1, n),
    })
    X.loc[rng.choice(n, 40, replace=False), "renda"] = np.nan
    logit = (0.05 * (X["idade"] - 40) - 1.2 * X["dividas"]
             + 0.8 * (X["habitacao"] == "propria") - 0.5 * (X["estado_civil"] == "divorciado"))
    y = pd.Series((logit + rng.logistic(size=n) > 0).astype(int))
    salvar("teste-sintetica", X, y,
           {"fonte": "sintética", "categoricas": ["estado_civil", "habitacao"]})


def baixar_cc18(max_features=60):
    """Baixa as bases do OpenML-CC18 (Bischl et al., 2021) com até max_features features.

    O CC18 é um conjunto curado de bases de classificação (suite 99 do OpenML).
    Bases com muitas features ficam de fora porque o KernelSHAP fica caro demais.
    """
    import openml
    from sklearn.datasets import fetch_openml

    suite = openml.study.get_suite(99)
    try:
        lista = openml.datasets.list_datasets(data_id=list(suite.data), output_format="dataframe")
    except TypeError:
        lista = openml.datasets.list_datasets(data_id=list(suite.data))
    lista = lista.sort_values("NumberOfInstances")
    for _, linha in lista.iterrows():
        did, nome = int(linha["did"]), str(linha["name"])
        n_feat = int(linha["NumberOfFeatures"]) - 1        # o OpenML conta o alvo
        if n_feat > max_features:
            print(f"  pula {nome} (id {did}): {n_feat} features")
            continue
        if (PASTA_DADOS / f"{nome}.csv").exists():
            print(f"  já existe {nome}")
            continue
        try:
            d = fetch_openml(data_id=did, as_frame=True, parser="auto")
            X, y = d.data, d.target
            if y is None or getattr(y, "ndim", 1) != 1:
                print(f"  pula {nome}: alvo ausente ou múltiplo")
                continue
            categoricas = [c for c in X.columns
                           if str(X[c].dtype) in ("category", "object", "bool")]
            salvar(nome, X, y, {"fonte": "OpenML-CC18", "nome_openml": nome,
                                "id_openml": did, "categoricas": categoricas})
        except Exception as e:  # noqa: BLE001
            print(f"  FALHOU {nome} (id {did}): {e}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--teste"]:
        bases_de_teste()
        sys.exit(0)
    if args == ["--cc18"]:
        baixar_cc18()
        sys.exit(0)
    alvo = [(a, 1) for a in args] if args else BASES
    falhas = []
    for nome, versao in alvo:
        try:
            baixar_openml(nome, versao)
        except Exception as e:  # noqa: BLE001
            print(f"  FALHOU {nome} (v{versao}): {e}")
            falhas.append(nome)
    if falhas:
        print("\nConferir no OpenML o nome/versão destas bases:", ", ".join(falhas))
