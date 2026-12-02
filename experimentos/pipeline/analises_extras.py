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
            pv = wilcoxon(pb[True], pb[False]).pvalue if len(pb) >= 6 else np.nan
            linhas.append({"piso": piso, "explicador": exp, "bases_no_estudo": len(bases),
                           "bases_comparadas": len(pb), "intra_arvores": pb[True].mean(),
                           "entre_familias": pb[False].mean(), "p_wilcoxon": pv})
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

    print("\nConferência: predições do modelo retreinado iguais às salvas em "
          f"{100 * fid.concordancia_pred.mean():.1f}% das instâncias")
    print("\nFid+ / Fid- médios (semente 0):")
    print(fid.groupby(["selecao"])[["fid_mais", "fid_menos"]].mean().round(3))
    print("\nTabelas salvas em", config.PASTA_TABELAS)


if __name__ == "__main__":
    main()
