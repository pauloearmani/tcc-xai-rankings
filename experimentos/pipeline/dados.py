"""
Carregamento, pré-processamento e particionamento (Cap. 3, Seções 3.2 e 3.3).

Decisão de implementação: TODOS os modelos recebem a MESMA matriz pré-processada
(numéricas imputadas pela mediana e padronizadas por z-score; categóricas
imputadas pela moda e codificadas por one-hot). Padronizar não altera árvores
(elas só olham a ordem dos valores), e usar a mesma matriz garante que SHAP e
LIME vejam exatamente as mesmas colunas em todos os modelos.

Como o one-hot quebra uma feature categórica em várias colunas, guardamos
`grupos`: para cada feature ORIGINAL, quais colunas transformadas vieram dela.
Os rankings são sempre calculados no nível da feature original.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

import config


@dataclass
class Base:
    nome: str
    X_treino: np.ndarray
    X_val: np.ndarray
    X_teste: np.ndarray
    y_treino: np.ndarray
    y_val: np.ndarray
    y_teste: np.ndarray
    colunas: list            # nomes das colunas transformadas
    features: list           # nomes das features originais
    grupos: list             # grupos[j] = índices das colunas da feature original j
    classes: list
    caracterizacao: dict = field(default_factory=dict)


def listar_bases():
    return sorted(p.stem for p in config.PASTA_DADOS.glob("*.csv"))


def carregar(nome):
    df = pd.read_csv(config.PASTA_DADOS / f"{nome}.csv")
    with open(config.PASTA_DADOS / f"{nome}.json") as f:
        meta = json.load(f)

    df = df.dropna(subset=["alvo"])
    y_txt = df.pop("alvo").astype(str)
    X = df
    categoricas = [c for c in meta.get("categoricas", []) if c in X.columns]
    numericas = [c for c in X.columns if c not in categoricas]
    # colunas constantes não carregam informação e quebram algumas métricas
    constantes = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    categoricas = [c for c in categoricas if c not in constantes]
    numericas = [c for c in numericas if c not in constantes]
    X = X[numericas + categoricas]
    for c in categoricas:
        X[c] = X[c].astype(str)

    le = LabelEncoder()
    y = le.fit_transform(y_txt)

    # subamostra estratificada para bases muito grandes
    if config.MAX_INSTANCIAS and len(X) > config.MAX_INSTANCIAS:
        X, _, y, _ = train_test_split(
            X, y, train_size=config.MAX_INSTANCIAS, stratify=y,
            random_state=config.SEMENTE_PARTICAO)

    # treino / (validação + teste), depois validação / teste — sempre estratificado
    X_tr, X_resto, y_tr, y_resto = train_test_split(
        X, y, train_size=config.FRACAO_TREINO, stratify=y,
        random_state=config.SEMENTE_PARTICAO)
    frac_val = config.FRACAO_VALIDACAO / (config.FRACAO_VALIDACAO + config.FRACAO_TESTE)
    X_val, X_te, y_val, y_te = train_test_split(
        X_resto, y_resto, train_size=frac_val, stratify=y_resto,
        random_state=config.SEMENTE_PARTICAO)

    transformadores = []
    if numericas:
        transformadores.append(("num", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("padronizar", StandardScaler()),
        ]), numericas))
    if categoricas:
        transformadores.append(("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categoricas))
    pre = ColumnTransformer(transformadores)
    pre.fit(X_tr)                                   # estatísticas só do treino

    colunas, grupos = [], []
    for c in numericas:
        grupos.append([len(colunas)])
        colunas.append(c)
    if categoricas:
        onehot = pre.named_transformers_["cat"].named_steps["onehot"]
        for c, cats in zip(categoricas, onehot.categories_):
            grupos.append(list(range(len(colunas), len(colunas) + len(cats))))
            colunas.extend(f"{c}={v}" for v in cats)

    base = Base(
        nome=nome,
        X_treino=pre.transform(X_tr).astype(np.float64),
        X_val=pre.transform(X_val).astype(np.float64),
        X_teste=pre.transform(X_te).astype(np.float64),
        y_treino=y_tr, y_val=y_val, y_teste=y_te,
        colunas=colunas, features=numericas + categoricas, grupos=grupos,
        classes=list(le.classes_),
    )
    base.caracterizacao = caracterizar(base, X_tr, numericas, meta)
    return base


def caracterizar(base, X_tr_bruto, numericas, meta):
    """Tabela de caracterização (Cap. 3, Seção 3.2) + medida de colinearidade."""
    n_total = len(base.y_treino) + len(base.y_val) + len(base.y_teste)
    y_all = np.concatenate([base.y_treino, base.y_val, base.y_teste])
    props = np.bincount(y_all) / len(y_all)
    corr_media, corr_max = np.nan, np.nan
    if len(numericas) >= 2:
        c = X_tr_bruto[numericas].astype(float).corr().abs().values
        tri = c[np.triu_indices_from(c, k=1)]
        tri = tri[~np.isnan(tri)]
        if len(tri):
            corr_media, corr_max = float(tri.mean()), float(tri.max())
    return {
        "base": base.nome,
        "id_openml": meta.get("id_openml"),
        "n_instancias": int(n_total),
        "n_features": len(base.features),
        "n_numericas": len(numericas),
        "n_categoricas": len(base.features) - len(numericas),
        "n_colunas_pos_onehot": len(base.colunas),
        "n_classes": len(base.classes),
        "prop_classe_minoritaria": float(props.min()),
        "razao_n_por_d": float(n_total / len(base.features)),
        "corr_abs_media": corr_media,      # média de |correlação de Pearson| entre numéricas
        "corr_abs_max": corr_max,
    }
