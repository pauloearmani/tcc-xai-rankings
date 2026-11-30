"""
Gera as tabelas LaTeX e os números do Cap. 4 a partir de tabelas/*.csv.

Uso (de dentro de experimentos/), depois do analisar.py:
    python pipeline/gerar_latex.py

Saídas em tabelas/latex/:
    caracterizacao.tex, desempenho.tex, eixo1.tex, eixo2_shap.tex, eixo2_lime.tex,
    fidelidade.tex, numeros.tex (macros \\res... com os números citados no texto)

O Cap. 4 faz \\input desses arquivos. Assim, quando novas bases rodarem, basta
rodar analisar.py + gerar_latex.py e recompilar: o texto não fica com número velho.
"""
import itertools
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

import config

SAIDA = config.PASTA_TABELAS / "latex"
MODELOS = config.MODELOS
ARVORES = {"RF", "XGB", "LGBM"}


def f(x, casas=2):
    """Número com vírgula decimal; traço para ausente."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{casas}f}".replace(".", "{,}")


def esc(t):
    return str(t).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def escrever(nome, conteudo):
    (SAIDA / nome).write_text(conteudo, encoding="utf-8")


def carregar():
    carac = pd.read_csv(config.PASTA_TABELAS / "caracterizacao.csv")
    desemp = pd.read_csv(config.PASTA_TABELAS / "desempenho.csv")
    fid = pd.read_csv(config.PASTA_TABELAS / "fidelidade.csv")
    conc = pd.read_csv(config.PASTA_TABELAS / "concordancia.csv")
    principal = conc[conc.filtro_fidelidade & conc.comparavel]
    return carac, desemp, fid, conc, principal


def tab_caracterizacao(carac):
    c = carac.sort_values("n_instancias")
    linhas = []
    for r in c.itertuples():
        nome = re.sub(r"([a-z])([A-Z])", r"\1\\allowbreak{}\2", str(r.base))
        nome = esc(nome).replace("\\_", "\\_\\allowbreak{}").replace("-", "-\\allowbreak{}")
        linhas.append(
            f"{nome} & {int(r.n_instancias)} & {int(r.n_numericas)} & {int(r.n_categoricas)} & "
            f"{int(r.n_classes)} & {f(100 * r.prop_classe_minoritaria, 0)} & {f(r.corr_abs_media)} \\\\")
    cab = r"Base & Inst. & Num. & Cat. & Classes & Min. (\%) & $|r|$ \\"
    escrever("caracterizacao.tex", "\n".join([
        r"{\small\setlength{\LTcapwidth}{\textwidth}",
        r"\begin{longtable}{>{\raggedright\arraybackslash}p{5.6cm} r r r r r r}",
        r"\caption{Caracterização das bases utilizadas. Inst.: número de instâncias; Num. e Cat.: número de \textit{features} numéricas e categóricas; Min.: proporção da classe minoritária; $|r|$: correlação de Pearson absoluta média entre as \textit{features} numéricas (traço quando há menos de duas).}\label{tab:caracterizacao} \\",
        r"\hline", cab, r"\hline \endfirsthead",
        r"\hline " + cab + r" \hline \endhead",
        r"\hline \endfoot",
        *linhas,
        r"\end{longtable}", r"}", r"\vspace{-1.5em}", r"\fonte{Elaborada pelo autor.}", ""]))


def tab_desempenho(desemp):
    linhas = []
    for base, g in desemp.groupby("base"):
        cel = []
        for m in MODELOS:
            r = g[g.modelo == m]
            if r.empty:
                cel.append("--")
                continue
            r = r.iloc[0]
            txt = f(r.f1_media)
            cel.append(txt if r.comparavel else txt + "$^{*}$")
        linhas.append(f"{esc(base)} & " + " & ".join(cel) + r" \\")
    escrever("desempenho.tex", "\n".join([
        r"\begin{longtable}{l " + "r " * len(MODELOS) + "}",
        r"\caption{\textit{F1-score} macro no teste, média das cinco sementes. O asterisco indica modelo fora do critério de desempenho comparável.}\label{tab:desempenho} \\",
        r"\hline",
        "Base & " + " & ".join(MODELOS) + r" \\",
        r"\hline \endfirsthead",
        r"\hline Base & " + " & ".join(MODELOS) + r" \\ \hline \endhead",
        r"\hline \endfoot",
        *linhas,
        r"\end{longtable}", r"\vspace{-1.5em}", r"\fonte{Elaborada pelo autor.}", ""]))


def matriz_eixo2(principal, explicador):
    e2 = principal[(principal.eixo == 2) & (principal.explicador == explicador)]
    por_base = e2.groupby(["modelo_1", "modelo_2", "base"])[["spearman", "jaccard@5"]].mean()
    media = por_base.groupby(["modelo_1", "modelo_2"]).mean()
    nbases = por_base.groupby(["modelo_1", "modelo_2"]).size()

    def val(m1, m2, col):
        for a, b in ((m1, m2), (m2, m1)):
            if (a, b) in media.index:
                return media.loc[(a, b), col]
        return np.nan

    linhas = []
    for i, m1 in enumerate(MODELOS):
        cel = []
        for j, m2 in enumerate(MODELOS):
            if i == j:
                cel.append("--")
            elif j > i:
                cel.append(f(val(m1, m2, "spearman")))
            else:
                cel.append(f(val(m1, m2, "jaccard@5")))
        linhas.append(f"{m1} & " + " & ".join(cel) + r" \\")
    escrever(f"eixo2_{explicador.lower()}.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        rf"\caption{{Eixo 2 com {explicador}: concordância entre pares de modelos, média entre bases. Acima da diagonal, Spearman; abaixo, Jaccard@5.}}\label{{tab:eixo2-{explicador.lower()}}}",
        r"\begin{tabular}{l " + "c " * len(MODELOS) + "}", r"\hline",
        " & " + " & ".join(MODELOS) + r" \\", r"\hline", *linhas, r"\hline",
        r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))
    return nbases


def tab_eixo1(principal):
    e1 = principal[principal.eixo == 1]
    por_base = e1.groupby(["modelo", "par", "base"])[["spearman", "kendall", "jaccard@5"]].mean()
    g = por_base.groupby(["modelo", "par"])
    media, dp, n = g.mean(), g.std(), g.size()
    nomes = {"SHAPxLIME": "SHAP $\\times$ LIME", "SHAPxCOEF": "SHAP $\\times$ coef.",
             "LIMExCOEF": "LIME $\\times$ coef."}
    linhas = []
    for (m, p) in media.index:
        linhas.append(
            f"{m} & {nomes.get(p, p)} & {f(media.loc[(m, p), 'spearman'])} ({f(dp.loc[(m, p), 'spearman'])}) & "
            f"{f(media.loc[(m, p), 'kendall'])} & {f(media.loc[(m, p), 'jaccard@5'])} & {int(n.loc[(m, p)])} \\\\")
    escrever("eixo1.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Eixo 1: concordância entre explicadores para um mesmo modelo, média entre bases (desvio-padrão entre parênteses).}\label{tab:eixo1}",
        r"\begin{tabular}{l l c c c c}", r"\hline",
        r"Modelo & Par & Spearman & Kendall & Jaccard@5 & Bases \\", r"\hline", *linhas, r"\hline",
        r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def tab_fidelidade(fid, conc):
    g = fid.groupby(["base", "modelo"])[["lime_r2_mediana", "lime_frac_acima_limiar"]].mean()
    linhas = []
    for m in MODELOS:
        sub = g.xs(m, level="modelo") if m in g.index.get_level_values("modelo") else None
        if sub is None:
            continue
        excl = int(((sub.lime_frac_acima_limiar * config.N_EXPLICAR) < 10).sum())
        linhas.append(f"{m} & {f(sub.lime_r2_mediana.median())} & {f(100 * sub.lime_frac_acima_limiar.mean(), 0)} & {excl} de {len(sub)} \\\\")
    escrever("fidelidade.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        rf"\caption{{Fidelidade do LIME por modelo: mediana entre bases do $R^2$ local mediano, percentual médio de instâncias com $R^2 \geq {f(config.LIMIAR_FIDELIDADE_LIME_R2, 1)}$ e bases em que a explicação foi descartada.}}\label{{tab:fidelidade}}",
        r"\begin{tabular}{l c c c}", r"\hline",
        r"Modelo & $R^2$ mediano & Instâncias acima do limiar (\%) & Bases descartadas \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def numeros(carac, desemp, principal, conc=None):
    """Macros com os números que o texto cita, e os testes das hipóteses."""
    mac = {}
    mac["NBases"] = str(carac.shape[0])
    validas = desemp[desemp.base_valida].base.nunique()
    mac["NBasesValidas"] = str(validas)
    mac["NExcluidosDesempenho"] = str(int((~desemp.comparavel & desemp.base_valida).sum()))

    # H1: SHAP x LIME no mesmo modelo
    e1 = principal[(principal.eixo == 1) & (principal.par == "SHAPxLIME")]
    pb = e1.groupby(["base", "modelo"])[["spearman", "jaccard@5"]].mean()
    mac["HUmSpearman"] = f(pb.spearman.mean())
    mac["HUmFracJaccardMenorUm"] = f(100 * (pb["jaccard@5"].dropna() < 1).mean(), 0)

    # Eixo 1 x presença de features categóricas (bases com e sem categóricas)
    pb = e1.groupby("base").spearman.mean().rename("conc").reset_index()
    pb = pb.merge(carac[["base", "n_categoricas"]], on="base")
    com, sem = pb[pb.n_categoricas > 0].conc, pb[pb.n_categoricas == 0].conc
    mac["CatComSpearman"], mac["CatSemSpearman"] = f(com.mean()), f(sem.mean())
    mac["CatComN"], mac["CatSemN"] = str(len(com)), str(len(sem))
    if len(com) >= 3 and len(sem) >= 3:
        p = mannwhitneyu(com, sem).pvalue
        mac["CatP"] = "= " + f(p, 3) if p >= 0.001 else "< 0{,}001"
    else:
        mac["CatP"] = "--"

    # Sensibilidade ao filtro de fidelidade (eixo 2, média geral)
    if conc is not None:
        for exp in ["SHAP", "LIME"]:
            for filtro, nome in [(True, "Com"), (False, "Sem")]:
                q = conc[(conc.filtro_fidelidade == filtro) & conc.comparavel & (conc.eixo == 2) & (conc.explicador == exp)]
                mac[f"Sens{exp}{nome}Filtro"] = f(q.groupby("base").spearman.mean().mean())

    # H2: intra-classe (pares de árvores) x entre classes, pareado por base
    for exp in ["SHAP", "LIME"]:
        e2 = principal[(principal.eixo == 2) & (principal.explicador == exp)].copy()
        e2["intra"] = e2.modelo_1.isin(ARVORES) & e2.modelo_2.isin(ARVORES)
        pb = e2.groupby(["base", "intra"]).spearman.mean().unstack()
        pb = pb.dropna()
        mac[f"HDois{exp}Intra"] = f(pb[True].mean()) if len(pb) else "--"
        mac[f"HDois{exp}Entre"] = f(pb[False].mean()) if len(pb) else "--"
        mac[f"HDois{exp}N"] = str(len(pb))
        if len(pb) >= 6:
            p = wilcoxon(pb[True], pb[False]).pvalue
            mac[f"HDois{exp}P"] = "= " + f(p, 3) if p >= 0.001 else "< 0{,}001"
        else:
            mac[f"HDois{exp}P"] = "--"

    # H3: concordância média entre modelos x correlação média entre features
    for exp in ["SHAP", "LIME"]:
        e2 = principal[(principal.eixo == 2) & (principal.explicador == exp)]
        pb = e2.groupby("base").spearman.mean().rename("conc").reset_index()
        pb = pb.merge(carac[["base", "corr_abs_media"]], on="base").dropna()
        if len(pb) >= 6:
            r = spearmanr(pb.corr_abs_media, pb.conc)
            mac[f"HTres{exp}Rho"] = f(r.statistic).replace("-", "$-$")
            mac[f"HTres{exp}P"] = "= " + f(r.pvalue, 3) if r.pvalue >= 0.001 else "< 0{,}001"
        else:
            mac[f"HTres{exp}Rho"], mac[f"HTres{exp}P"] = "--", "--"
        mac[f"HTres{exp}N"] = str(len(pb))

    linhas = [f"\\newcommand{{\\res{k}}}{{{v}}}" for k, v in mac.items()]
    escrever("numeros.tex", "\n".join(linhas) + "\n")
    return mac


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    carac, desemp, fid, conc, principal = carregar()
    tab_caracterizacao(carac)
    tab_desempenho(desemp)
    tab_eixo1(principal)
    matriz_eixo2(principal, "SHAP")
    matriz_eixo2(principal, "LIME")
    tab_fidelidade(fid, conc)
    mac = numeros(carac, desemp, principal, conc)
    print("Arquivos em", SAIDA)
    for k, v in mac.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
