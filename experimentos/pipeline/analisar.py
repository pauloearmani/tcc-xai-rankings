"""
Agrega os resultados de todas as bases e gera tabelas e figuras (Cap. 3, Seção 3.9).

Uso (de dentro de experimentos/):
    python pipeline/analisar.py

Saídas:
  tabelas/caracterizacao.csv     tabela de caracterização das bases
  tabelas/desempenho.csv         F1/acurácia por base e modelo (média ± dp nas seeds) + filtro
  tabelas/fidelidade.csv         fidelidade das explicações (LIME e KernelSHAP)
  tabelas/concordancia.csv       TODAS as comparações (eixo, base, par, seed, métricas)
  tabelas/resumo_eixo1.csv       eixo 1 agregado: mesmo modelo, explicadores diferentes
  tabelas/resumo_eixo2.csv       eixo 2 agregado: mesmo explicador, modelos diferentes
  figuras/eixo2_heatmap_*.pdf    matrizes de concordância entre modelos
  figuras/eixo1_boxplot.pdf      SHAP x LIME por modelo
  figuras/concordancia_vs_corr.pdf   concordância x colinearidade das bases

Filtros aplicados (Cap. 3, Seções 3.4 e 3.6), parametrizados em config.py:
  * desempenho comparável: modelo entra se F1 médio >= melhor F1 da base - TOLERANCIA_F1;
    base sai se nenhum modelo atingir PISO_F1.
  * fidelidade do LIME: a importância global do LIME é recalculada usando só as
    instâncias cujo substituto local tem R² >= LIMIAR_FIDELIDADE_LIME_R2.
    A coluna `filtro_fidelidade` permite comparar com e sem o filtro.
"""
import itertools
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from concordancia import comparar  # noqa: E402

EXPLICADORES = ["SHAP", "LIME", "COEF"]


def carregar_tudo():
    regs, carac = [], []
    for pasta in sorted(config.PASTA_RESULTADOS.iterdir()):
        if not pasta.is_dir() or not (pasta / "caracterizacao.json").exists():
            continue
        carac.append(json.loads((pasta / "caracterizacao.json").read_text()))
        for arq in sorted(pasta.glob("*_s*.pkl")):
            with open(arq, "rb") as f:
                regs.append(pickle.load(f))
    return regs, pd.DataFrame(carac)


def importancias(r, filtrar):
    """Vetores globais de importância de um registro (base, modelo, seed)."""
    imp = {e: r[e]["global"] for e in EXPLICADORES if e in r}
    if filtrar and "LIME" in r:
        ok = r["fidelidade"]["LIME"]["r2_local"] >= config.LIMIAR_FIDELIDADE_LIME_R2
        imp["LIME"] = np.abs(r["LIME"]["local"][ok]).mean(axis=0) if ok.sum() >= 10 else None
    return imp


def main():
    config.PASTA_TABELAS.mkdir(exist_ok=True)
    config.PASTA_FIGURAS.mkdir(exist_ok=True)
    regs, carac = carregar_tudo()
    if not regs:
        raise SystemExit("Nenhum resultado em resultados/. Rode antes pipeline/rodar.py")
    carac.to_csv(config.PASTA_TABELAS / "caracterizacao.csv", index=False)

    # ---------------- desempenho e filtro de comparabilidade ----------------
    d = pd.DataFrame([{"base": r["base"], "modelo": r["modelo"], "semente": r["semente"],
                       **r["desempenho"]} for r in regs])
    desemp = (d.groupby(["base", "modelo"])
               .agg(f1_media=("f1_macro", "mean"), f1_dp=("f1_macro", "std"),
                    acc_media=("acuracia", "mean"), acc_dp=("acuracia", "std"))
               .reset_index())
    melhor = desemp.groupby("base")["f1_media"].transform("max")
    desemp["base_valida"] = melhor >= config.PISO_F1
    desemp["comparavel"] = desemp["base_valida"] & (desemp["f1_media"] >= melhor - config.TOLERANCIA_F1)
    desemp.to_csv(config.PASTA_TABELAS / "desempenho.csv", index=False)
    comparavel = {(a.base, a.modelo): a.comparavel for a in desemp.itertuples()}

    # ---------------- fidelidade ----------------
    fid = []
    for r in regs:
        linha = {"base": r["base"], "modelo": r["modelo"], "semente": r["semente"]}
        fl = r["fidelidade"]["LIME"]
        linha.update({"lime_r2_mediana": np.median(fl["r2_local"]),
                      "lime_frac_acima_limiar": np.mean(fl["r2_local"] >= config.LIMIAR_FIDELIDADE_LIME_R2),
                      "lime_erro_pred_mediana": np.median(fl["erro_pred_local"])})
        if "SHAP" in r["fidelidade"]:
            linha["kernelshap_erro_aditiv_max"] = float(np.max(r["fidelidade"]["SHAP"]["erro_aditividade"]))
        fid.append(linha)
    fid = pd.DataFrame(fid)
    fid.to_csv(config.PASTA_TABELAS / "fidelidade.csv", index=False)

    # ---------------- concordância: eixos 1 e 2 ----------------
    linhas = []
    por_chave = {}
    for filtrar in (False, True):
        for r in regs:
            imp = importancias(r, filtrar)
            por_chave[(filtrar, r["base"], r["modelo"], r["semente"])] = imp
            # eixo 1: mesmo modelo, explicadores diferentes
            for e1, e2 in itertools.combinations([e for e in EXPLICADORES if e in imp], 2):
                if imp[e1] is None or imp[e2] is None:
                    continue
                linhas.append({"eixo": 1, "filtro_fidelidade": filtrar, "base": r["base"],
                               "semente": r["semente"], "modelo": r["modelo"],
                               "par": f"{e1}x{e2}",
                               "comparavel": comparavel[(r["base"], r["modelo"])],
                               **comparar(imp[e1], imp[e2], config.KS_JACCARD)})
        # eixo 2: mesmo explicador, modelos diferentes (pareando pela seed)
        bases = sorted({r["base"] for r in regs})
        sementes = sorted({r["semente"] for r in regs})
        for b, s, e in itertools.product(bases, sementes, ["SHAP", "LIME"]):
            disp = [m for m in config.MODELOS if (filtrar, b, m, s) in por_chave]
            for m1, m2 in itertools.combinations(disp, 2):
                a, c = por_chave[(filtrar, b, m1, s)].get(e), por_chave[(filtrar, b, m2, s)].get(e)
                if a is None or c is None:
                    continue
                linhas.append({"eixo": 2, "filtro_fidelidade": filtrar, "base": b,
                               "semente": s, "explicador": e, "par": f"{m1}x{m2}",
                               "modelo_1": m1, "modelo_2": m2,
                               "comparavel": comparavel[(b, m1)] and comparavel[(b, m2)],
                               **comparar(a, c, config.KS_JACCARD)})
    conc = pd.DataFrame(linhas)
    conc.to_csv(config.PASTA_TABELAS / "concordancia.csv", index=False)

    metricas = ["spearman", "kendall"] + [f"jaccard@{k}" for k in config.KS_JACCARD]
    # análise principal = o que o Cap. 3 especifica: com filtro de fidelidade e só modelos comparáveis
    principal = conc[conc.filtro_fidelidade & conc.comparavel]
    # média por base primeiro (sobre as seeds), depois média ± dp entre bases
    e1 = (principal[principal.eixo == 1].groupby(["modelo", "par", "base"])[metricas].mean()
          .groupby(["modelo", "par"]).agg(["mean", "std", "count"]))
    e1.to_csv(config.PASTA_TABELAS / "resumo_eixo1.csv")
    e2 = (principal[principal.eixo == 2].groupby(["explicador", "par", "base"])[metricas].mean()
          .groupby(["explicador", "par"]).agg(["mean", "std", "count"]))
    e2.to_csv(config.PASTA_TABELAS / "resumo_eixo2.csv")

    figuras(principal, carac)
    print(f"{len(regs)} execuções, {carac.shape[0]} bases, {len(conc)} comparações.")
    print("Tabelas em", config.PASTA_TABELAS, "| Figuras em", config.PASTA_FIGURAS)
    print("\nEixo 1 (Spearman médio entre bases):")
    print(e1[("spearman", "mean")].round(3).to_string())
    print("\nEixo 2 (Spearman médio entre bases):")
    print(e2[("spearman", "mean")].round(3).to_string())


def figuras(principal, carac):
    mods = config.MODELOS
    rot = [config.ROTULOS.get(m, m) for m in mods]
    e2 = principal[principal.eixo == 2]
    for metrica in ["spearman", "jaccard@5"]:
        fig, eixos = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, exp in zip(eixos, ["SHAP", "LIME"]):
            M = np.full((len(mods), len(mods)), np.nan)
            np.fill_diagonal(M, 1.0)
            sub = e2[e2.explicador == exp].groupby(["modelo_1", "modelo_2", "base"])[metrica].mean()
            sub = sub.groupby(["modelo_1", "modelo_2"]).mean()
            for (m1, m2), v in sub.items():
                i, j = sorted((mods.index(m1), mods.index(m2)))
                M[i, j] = v                     # só a triangular superior: a inferior seria espelho
            im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(mods)), rot)
            ax.set_yticks(range(len(mods)), rot)
            for i in range(len(mods)):
                for j in range(len(mods)):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                                color="white" if M[i, j] < 0.6 else "black", fontsize=9)
            ax.set_title(exp)
        fig.colorbar(im, ax=eixos, shrink=0.8, label=metrica)
        fig.savefig(config.PASTA_FIGURAS / f"eixo2_heatmap_{metrica.replace('@', '')}.pdf",
                    bbox_inches="tight")
        plt.close(fig)

    e1 = principal[(principal.eixo == 1) & (principal.par == "SHAPxLIME")]
    if len(e1):
        por_base = e1.groupby(["modelo", "base"])["spearman"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        dados_box = [por_base[por_base.modelo == m]["spearman"].values for m in mods]
        ax.boxplot(dados_box)
        ax.set_xticks(range(1, len(mods) + 1), rot)
        ax.set_ylabel("Spearman (SHAP x LIME)")
        fig.savefig(config.PASTA_FIGURAS / "eixo1_boxplot.pdf", bbox_inches="tight")
        plt.close(fig)

    if carac["corr_abs_media"].notna().sum() >= 3:
        por_base = e2.groupby(["base", "explicador"])["spearman"].mean().reset_index()
        por_base = por_base.merge(carac[["base", "corr_abs_media"]], on="base")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for exp, mk in [("SHAP", "o"), ("LIME", "s")]:
            s = por_base[por_base.explicador == exp]
            ax.scatter(s["corr_abs_media"], s["spearman"], marker=mk, label=exp)
        ax.set_xlabel("|correlação| média entre features numéricas")
        ax.set_ylabel("Spearman médio entre modelos")
        ax.legend()
        fig.savefig(config.PASTA_FIGURAS / "concordancia_vs_corr.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
