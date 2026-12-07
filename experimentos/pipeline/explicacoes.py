"""
Geração das explicações e da fidelidade (Cap. 3, Seções 3.5 e 3.6).

Para cada modelo treinado produz, sobre as MESMAS N_EXPLICAR instâncias do teste:
  - SHAP:  TreeSHAP (RF, XGB, LGBM), LinearSHAP (LR), KernelSHAP (MLP)
  - LIME:  LimeTabularExplainer, um modelo substituto local por instância
  - COEF:  |coeficientes| (somente LR)

Convenções importantes (vão para o texto do Cap. 3/4):
  * Explicamos sempre a CLASSE PREDITA pelo modelo para aquela instância.
  * Importância global de uma feature = média, sobre as instâncias explicadas,
    do valor absoluto da atribuição (Cap. 3, Seção 3.5).
  * Feature categórica com one-hot: a atribuição da feature original é a SOMA
    das atribuições das suas colunas (para o SHAP isso é exato, pela
    aditividade dos valores de Shapley), e só depois se toma o valor absoluto.
  * Espaço de saída do SHAP: o TreeSHAP explica a margem (log-odds) no XGB e no
    LGBM e a probabilidade no RF; o LinearSHAP explica log-odds na LR; o
    KernelSHAP explica a probabilidade no MLP. Isso muda as magnitudes, não a
    definição de ranking dentro de um modelo. Registrar como limitação.

Fidelidade (responde ao comentário 4 da banca: "de onde vem a probabilidade?"):
  * LIME: R² do modelo linear local na vizinhança ponderada (exp.score) e
    |f(x) - g(x)|, onde f(x) é a probabilidade da classe predita dada pelo
    modelo e g(x) é a predição do substituto local na própria instância.
  * KernelSHAP: erro de aditividade |f(x) - (phi_0 + soma dos phi_j)|.
    TreeSHAP e LinearSHAP são exatos, então esse erro é zero por construção.
"""
import time
import warnings

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

import config


def agrupar(M, grupos):
    """(n, n_colunas) -> (n, n_features_originais), somando as colunas de cada feature."""
    return np.stack([M[:, g].sum(axis=1) for g in grupos], axis=1)


def amostra_explicar(base):
    rng = np.random.default_rng(config.SEMENTE_PARTICAO)
    n = min(config.N_EXPLICAR, len(base.X_teste))
    return np.sort(rng.choice(len(base.X_teste), n, replace=False))


def _para_classe_predita(valores, pred):
    """Normaliza a saída do SHAP para uma matriz (n, d) com a atribuição da classe predita."""
    if isinstance(valores, list):                    # versões antigas do shap
        valores = np.stack(valores, axis=-1)
    valores = np.asarray(valores)
    if valores.ndim == 3:                            # (n, d, classes)
        return valores[np.arange(len(pred)), :, pred]
    # (n, d): saída única = classe 1 (binário). Para pred==0, inverte o sinal.
    sinal = np.where(pred == 1, 1.0, -1.0)[:, None]
    return valores * sinal


def explicar_shap(nome_modelo, modelo, base, X, pred, semente):
    info = {}
    if nome_modelo in ("RF", "XGB", "LGBM"):
        exp = shap.TreeExplainer(modelo)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            valores = exp.shap_values(X, check_additivity=False)
        info["variante"] = "TreeSHAP"
    elif nome_modelo == "LR":
        masker = shap.maskers.Independent(base.X_treino, max_samples=len(base.X_treino))
        exp = shap.LinearExplainer(modelo, masker)
        valores = exp.shap_values(X)
        info["variante"] = "LinearSHAP"
    elif nome_modelo == "MLP":
        np.random.seed(semente)                      # KernelSHAP usa o RNG global do numpy
        fundo = shap.kmeans(base.X_treino, config.N_BACKGROUND_KERNEL)
        exp = shap.KernelExplainer(modelo.predict_proba, fundo)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            valores = exp.shap_values(X, nsamples=config.NSAMPLES_KERNEL, silent=True)
        info["variante"] = "KernelSHAP"
        phi = _para_classe_predita(valores, pred)
        base_val = np.asarray(exp.expected_value)[pred]
        prob = modelo.predict_proba(X)[np.arange(len(pred)), pred]
        info["erro_aditividade"] = np.abs(prob - (base_val + phi.sum(axis=1)))
    else:
        raise ValueError(nome_modelo)
    return _para_classe_predita(valores, pred), info


def explicar_lime(modelo, base, X, pred, semente, discretizar=None, colunas_categoricas=None):
    """discretizar e colunas_categoricas só mudam no lime_discretizado.py; o experimento
    principal usa config.LIME_DISCRETIZAR e trata todas as colunas como contínuas."""
    exp = LimeTabularExplainer(
        base.X_treino,
        feature_names=base.colunas,
        class_names=[str(c) for c in base.classes],
        categorical_features=colunas_categoricas,
        mode="classification",
        discretize_continuous=config.LIME_DISCRETIZAR if discretizar is None else discretizar,
        kernel_width=config.LIME_KERNEL_WIDTH,
        random_state=semente,
    )
    d = X.shape[1]
    pesos = np.zeros((len(X), d))
    r2 = np.zeros(len(X))
    erro_local = np.zeros(len(X))
    prob = modelo.predict_proba(X)
    for i in range(len(X)):
        e = exp.explain_instance(X[i], modelo.predict_proba, labels=(int(pred[i]),),
                                 num_features=d, num_samples=config.LIME_NUM_SAMPLES)
        for j, w in e.as_map()[int(pred[i])]:
            pesos[i, j] = w
        r2[i] = float(e.score)
        erro_local[i] = abs(prob[i, pred[i]] - float(np.ravel(e.local_pred)[0]))
    return pesos, {"r2_local": r2, "erro_pred_local": erro_local}


def coeficientes(modelo):
    """|coef| por coluna; em multiclasse, média sobre as classes."""
    return np.abs(np.atleast_2d(modelo.coef_)).mean(axis=0)


def explicar_tudo(nome_modelo, modelo, base, semente):
    idx = amostra_explicar(base)
    X = base.X_teste[idx]
    pred = modelo.predict(X).astype(int)
    saida = {"indices": idx, "pred": pred, "tempos": {}, "fidelidade": {}}

    t = time.time()
    phi, info = explicar_shap(nome_modelo, modelo, base, X, pred, semente)
    saida["tempos"]["SHAP"] = time.time() - t
    local = agrupar(phi, base.grupos)
    saida["SHAP"] = {"local": local, "global": np.abs(local).mean(axis=0),
                     "variante": info["variante"]}
    if "erro_aditividade" in info:
        saida["fidelidade"]["SHAP"] = {"erro_aditividade": info["erro_aditividade"]}

    t = time.time()
    pesos, fid = explicar_lime(modelo, base, X, pred, semente)
    saida["tempos"]["LIME"] = time.time() - t
    local = agrupar(pesos, base.grupos)
    saida["LIME"] = {"local": local, "global": np.abs(local).mean(axis=0)}
    saida["fidelidade"]["LIME"] = fid

    if nome_modelo == "LR":
        imp = agrupar(coeficientes(modelo)[None, :], base.grupos)[0]
        saida["COEF"] = {"global": imp}
    return saida
