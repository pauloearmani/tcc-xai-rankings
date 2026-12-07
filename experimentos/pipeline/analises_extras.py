"""
Análises complementares do Cap. 4, calculadas a partir dos resultados já salvos.

Uso (de dentro de experimentos/, depois de rodar.py e analisar.py):
    python pipeline/analises_extras.py

Gera em tabelas/:
  fid_mascara.csv        Fid+ e Fid- por base, modelo e explicador (semente 0),
                         comparados com uma seleção aleatória de features
  baseline.csv           F1 macro do classificador que sempre prevê a classe majoritária
  estabilidade.csv       concordância do ranking de um mesmo modelo entre sementes
  sensibilidade_piso.csv conclusão da H2 com pisos de desempenho de 0,60, 0,70 e 0,80
  sensibilidade_tolerancia.csv  conclusão da H2 com tolerâncias de 0,05, 0,10 e sem tolerância
  hiperparametros.csv    hiperparâmetros escolhidos na busca, por base e modelo
  colinearidade.csv      VIF médio e média dos 5 maiores VIF, por base (numéricas e todas)

Fid+ e Fid- (fidelidade por mascaramento), para cada instância explicada:
  * as k features de maior |atribuição| local são as "importantes" (k = min(5, d - 1));
  * mascarar uma feature = substituir suas colunas pela média do treino
    (0 nas numéricas padronizadas; a frequência de cada categoria nas one-hot);
  * Fid+ = p(classe predita | x) - p(classe predita | x com as k importantes mascaradas)
           -> quanto a predição cai sem as features apontadas. Maior é melhor.
  * Fid- = p(classe predita | x) - p(classe predita | x só com as k importantes)
           -> quanto a predição muda mantendo só as features apontadas. Menor é melhor.
  O mesmo cálculo com k features sorteadas serve de referência: uma explicação útil
  deve ter Fid+ maior e Fid- menor do que a escolha aleatória.

Como Fid+/Fid- precisam do modelo, cada modelo é retreinado com os mesmos
hiperparâmetros e a mesma semente (0) usados no experimento. O script confere que as
predições do modelo retreinado coincidem com as salvas (coluna concordancia_pred).
Resultados por base ficam em tabelas/fid_cache/, então dá para interromper e retomar.
"""
import itertools
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import f1_score

import config
import dados
import modelos

ARVORES = {"RF", "XGB", "LGBM"}


def mascarar(X, grupos, quais, medias):
    """Substitui as colunas das features `quais` (índices de features originais) pela média do treino."""
    Xm = X.copy()
    for j in quais:
        cols = grupos[j]
        Xm[:, cols] = medias[cols]
    return Xm


def fid_base(nome):
    pasta = config.PASTA_RESULTADOS / nome
    base = dados.carregar(nome)
    d = len(base.features)
    linhas = []
    y_maj = np.bincount(base.y_treino).argmax()
    f1_base = f1_score(base.y_teste, np.full_like(base.y_teste, y_maj), average="macro")
    if d < 2:
        return linhas, f1_base
    k = min(5, d - 1)
    medias = base.X_treino.mean(axis=0)
    rng = np.random.default_rng(0)

    for nm in config.MODELOS:
        arq = pasta / f"{nm}_s0.pkl"
        if not arq.exists():
            continue
        with open(arq, "rb") as f:
            r = pickle.load(f)
        params = dict(r["params"])
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        modelo, _ = modelos.treinar_final(nm, params, 0, base)
        X = base.X_teste[r["indices"]]
        pred = modelo.predict(X).astype(int)
        concord = float(np.mean(pred == r["pred"]))
        pred = r["pred"]
        proba = lambda Z: modelo.predict_proba(Z)[np.arange(len(pred)), pred]  # noqa: E731
        p0 = proba(X)
        aleat = [rng.choice(d, k, replace=False) for _ in range(len(X))]

        selecoes = []
        for exp in ["SHAP", "LIME"]:
            L = np.abs(r[exp]["local"])
            selecoes.append((exp, [np.argsort(-L[i], kind="stable")[:k] for i in range(len(X))]))
        selecoes.append(("aleatorio", aleat))
        for rotulo, sel in selecoes:
            if True:
                X_sem = np.vstack([mascarar(X[i:i + 1], base.grupos, sel[i], medias) for i in range(len(X))])
                fora = [np.setdiff1d(np.arange(d), sel[i]) for i in range(len(X))]
                X_so = np.vstack([mascarar(X[i:i + 1], base.grupos, fora[i], medias) for i in range(len(X))])
                linhas.append({
                    "base": nome, "modelo": nm, "selecao": rotulo, "k": k,
                    "fid_mais": float(np.mean(p0 - proba(X_sem))),
                    "fid_menos": float(np.mean(p0 - proba(X_so))),
                    "concordancia_pred": concord,
                })
    return linhas, f1_base


def estabilidade():
    """Spearman entre os rankings globais de um mesmo modelo e explicador em sementes diferentes."""
    linhas = []
    for pasta in sorted(config.PASTA_RESULTADOS.iterdir()):
        if not (pasta / "caracterizacao.json").exists():
            continue
        for nm in config.MODELOS:
            regs = {}
            for s in config.SEMENTES:
                arq = pasta / f"{nm}_s{s}.pkl"
                if arq.exists():
                    with open(arq, "rb") as f:
                        regs[s] = pickle.load(f)
            for exp in ["SHAP", "LIME"]:
                vals = []
                for a, b in itertools.combinations(sorted(regs), 2):
                    ga, gb = regs[a][exp]["global"], regs[b][exp]["global"]
                    if np.std(ga) == 0 or np.std(gb) == 0:
                        vals.append(1.0 if np.allclose(ga, gb) else np.nan)
                    else:
                        vals.append(spearmanr(ga, gb).statistic)
                if vals:
                    linhas.append({"base": pasta.name, "modelo": nm, "explicador": exp,
                                   "spearman_entre_sementes": float(np.nanmean(vals))})
    return pd.DataFrame(linhas)


def sensibilidade_piso():
    d = pd.read_csv(config.PASTA_TABELAS / "desempenho.csv")
    c = pd.read_csv(config.PASTA_TABELAS / "concordancia.csv")
    melhor = d.groupby("base").f1_media.max()
    linhas = []
    for piso in [0.60, 0.70, 0.80]:
        bases = melhor[melhor >= piso].index
        for exp in ["SHAP", "LIME"]:
            p = c[c.filtro_fidelidade & c.comparavel & c.base.isin(bases) & (c.eixo == 2)
                  & (c.explicador == exp)].copy()
            p["intra"] = p.modelo_1.isin(ARVORES) & p.modelo_2.isin(ARVORES)
            pb = p.groupby(["base", "intra"]).spearman.mean().unstack().dropna()
            if True not in pb.columns or False not in pb.columns:
                continue
            pv = wilcoxon(pb[True], pb[False]).pvalue if len(pb) >= 6 else np.nan
            linhas.append({"piso": piso, "explicador": exp, "bases_no_estudo": len(bases),
                           "bases_comparadas": len(pb), "intra_arvores": pb[True].mean(),
                           "entre_familias": pb[False].mean(), "p_wilcoxon": pv})
    return pd.DataFrame(linhas)


def _vif(X):
    """VIF de cada coluna: 1 / (1 - R²) da regressão linear da coluna sobre as demais."""
    X = X[:, X.std(axis=0) > 1e-12]
    d = X.shape[1]
    if d < 2:
        return np.array([])
    Xc = X - X.mean(axis=0)
    vif = np.empty(d)
    for j in range(d):
        y, A = Xc[:, j], np.delete(Xc, j, axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        r2 = 1 - (res @ res) / (y @ y)
        vif[j] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)
    return vif


def _resumo_vif(v, k=5):
    if len(v) == 0:
        return np.nan, np.nan
    v = np.minimum(v, 1e6)                      # VIF infinito (colinearidade exata) vira 10^6
    return float(np.mean(v)), float(np.mean(np.sort(v)[::-1][:k]))


def colinearidade(bases):
    """VIF por base, no conjunto de treino.
    _num: só as features numéricas (padronizadas).
    _todas: numéricas + categóricas; cada categórica entra com o one-hot menos uma coluna
            (a coluna omitida evita a colinearidade exata entre as colunas de uma mesma feature)."""
    linhas = []
    for nome in bases:
        base = dados.carregar(nome)
        n_num = base.caracterizacao["n_numericas"]
        X = base.X_treino
        cols_num = [g[0] for g in base.grupos[:n_num]]
        cols_todas = cols_num + [c for g in base.grupos[n_num:] for c in g[1:]]
        m_num, t_num = _resumo_vif(_vif(X[:, cols_num]))
        m_tod, t_tod = _resumo_vif(_vif(X[:, cols_todas]))
        linhas.append({"base": nome, "vif_medio_num": m_num, "vif_top5_num": t_num,
                       "vif_medio_todas": m_tod, "vif_top5_todas": t_tod})
    return pd.DataFrame(linhas)


def sensibilidade_tolerancia():
    """H2 com piso 0,60 e tolerâncias de 0,05, 0,10 e sem tolerância."""
    d = pd.read_csv(config.PASTA_TABELAS / "desempenho.csv")
    c = pd.read_csv(config.PASTA_TABELAS / "concordancia.csv")
    melhor = d.groupby("base").f1_media.max()
    d = d.join(melhor.rename("melhor"), on="base")
    validas = melhor[melhor >= config.PISO_F1].index
    linhas = []
    for tol in [0.05, 0.10, None]:
        ok = d[d.base.isin(validas) & ((d.f1_media >= d.melhor - tol) if tol is not None else True)]
        ok = set(zip(ok.base, ok.modelo))
        for exp in ["SHAP", "LIME"]:
            p = c[c.filtro_fidelidade & (c.eixo == 2) & (c.explicador == exp) & c.base.isin(validas)].copy()
            p = p[[(b, m1) in ok and (b, m2) in ok for b, m1, m2 in zip(p.base, p.modelo_1, p.modelo_2)]]
            p["intra"] = p.modelo_1.isin(ARVORES) & p.modelo_2.isin(ARVORES)
            pb = p.groupby(["base", "intra"]).spearman.mean().unstack().dropna()
            if True not in pb.columns or False not in pb.columns:
                continue
            pv = wilcoxon(pb[True], pb[False]).pvalue if len(pb) >= 6 else np.nan
            linhas.append({"tolerancia": tol if tol is not None else np.nan, "explicador": exp,
                           "modelos_comparaveis": len(ok), "bases_comparadas": len(pb),
                           "intra_arvores": pb[True].mean(), "entre_familias": pb[False].mean(),
                           "p_wilcoxon": pv})
    return pd.DataFrame(linhas)


def hiperparametros(bases):
    linhas = []
    for nome in bases:
        for nm in config.MODELOS:
            arq = config.PASTA_RESULTADOS / nome / f"busca_{nm}.json"
            if arq.exists():
                b = json.loads(arq.read_text())
                linhas.append({"base": nome, "modelo": nm, "params": json.dumps(b["melhores_params"]),
                               "f1_validacao": b.get("f1_val")})
    return pd.DataFrame(linhas)


def main():
    cache = config.PASTA_TABELAS / "fid_cache"
    cache.mkdir(parents=True, exist_ok=True)
    bases = sorted(p.name for p in config.PASTA_RESULTADOS.iterdir()
                   if (p / "caracterizacao.json").exists())
    bl = []
    for i, nome in enumerate(bases, 1):
        arq = cache / f"{nome}.csv"
        arq_bl = cache / f"{nome}_baseline.json"
        if arq.exists() and arq_bl.exists():
            bl.append(json.loads(arq_bl.read_text()))
            continue
        t = time.time()
        linhas, f1b = fid_base(nome)
        pd.DataFrame(linhas).to_csv(arq, index=False)
        reg = {"base": nome, "f1_classe_majoritaria": f1b}
        arq_bl.write_text(json.dumps(reg))
        bl.append(reg)
        print(f"[{i}/{len(bases)}] {nome}: {time.time() - t:.0f}s")

    fid = pd.concat([pd.read_csv(cache / f"{b}.csv") for b in bases
                     if (cache / f"{b}.csv").stat().st_size > 1], ignore_index=True)
    fid.to_csv(config.PASTA_TABELAS / "fid_mascara.csv", index=False)
    pd.DataFrame(bl).to_csv(config.PASTA_TABELAS / "baseline.csv", index=False)
    estabilidade().to_csv(config.PASTA_TABELAS / "estabilidade.csv", index=False)
    sensibilidade_piso().to_csv(config.PASTA_TABELAS / "sensibilidade_piso.csv", index=False)
    sensibilidade_tolerancia().to_csv(config.PASTA_TABELAS / "sensibilidade_tolerancia.csv", index=False)
    hiperparametros(bases).to_csv(config.PASTA_TABELAS / "hiperparametros.csv", index=False)
    arq_vif = config.PASTA_TABELAS / "colinearidade.csv"
    if not arq_vif.exists():                    # o VIF não depende da variante: calcula uma vez
        print("Calculando VIF das bases...")
        colinearidade(bases).to_csv(arq_vif, index=False)

    print("\nConferência: predições do modelo retreinado iguais às salvas em "
          f"{100 * fid.concordancia_pred.mean():.1f}% das instâncias")
    print("\nFid+ / Fid- médios (semente 0):")
    print(fid.groupby(["selecao"])[["fid_mais", "fid_menos"]].mean().round(3))
    print("\nTabelas salvas em", config.PASTA_TABELAS)


if __name__ == "__main__":
    main()
