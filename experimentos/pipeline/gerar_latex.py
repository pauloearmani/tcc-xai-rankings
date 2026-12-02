"""
Gera as tabelas LaTeX e os números do Cap. 4 a partir de tabelas/*.csv.

Uso (de dentro de experimentos/), depois do analisar.py:
    python pipeline/gerar_latex.py

Saídas em tabelas/latex/:
    caracterizacao.tex, desempenho.tex, eixo1.tex, eixo2_shap.tex, eixo2_lime.tex,
    fidelidade.tex, numeros.tex (macros \\res... com os números citados no texto)
    e, se analises_extras.py já tiver rodado: visao_geral.tex, fid_mascara.tex,
    estabilidade.tex, sensibilidade_piso.tex, estudo_caso.tex

O Cap. 4 faz \\input desses arquivos. Assim, quando novas bases rodarem, basta
rodar analisar.py + gerar_latex.py e recompilar: o texto não fica com número velho.
"""
import itertools
import json
import pickle
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.model_selection import ParameterGrid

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


def tab_desempenho(desemp, bl=None):
    maj = dict(zip(bl.base, bl.f1_classe_majoritaria)) if bl is not None else None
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
        if maj is not None:
            cel.append(f(maj.get(base, np.nan)))
        linhas.append(f"{esc(base)} & " + " & ".join(cel) + r" \\")
    cols = MODELOS + (["Maj."] if maj is not None else [])
    leg = (" A coluna Maj. traz o \\textit{F1} macro de um classificador que prediz sempre a classe majoritária do treino."
           if maj is not None else "")
    escrever("desempenho.tex", "\n".join([
        r"{\small\setlength{\LTcapwidth}{\textwidth}",
        r"\begin{longtable}{l " + "r " * len(cols) + "}",
        r"\caption{\textit{F1-score} macro no teste, média das cinco sementes. O asterisco indica modelo fora do critério de desempenho comparável." + leg + r"}\label{tab:desempenho} \\",
        r"\hline",
        "Base & " + " & ".join(cols) + r" \\",
        r"\hline \endfirsthead",
        r"\hline Base & " + " & ".join(cols) + r" \\ \hline \endhead",
        r"\hline \endfoot",
        *linhas,
        r"\end{longtable}", r"}", r"\vspace{-1.5em}", r"\fonte{Elaborada pelo autor.}", ""]))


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
        # H2 sem o filtro de fidelidade
        q = conc[~conc.filtro_fidelidade & conc.comparavel & (conc.eixo == 2) & (conc.explicador == "LIME")].copy()
        q["intra"] = q.modelo_1.isin(ARVORES) & q.modelo_2.isin(ARVORES)
        pb = q.groupby(["base", "intra"]).spearman.mean().unstack().dropna()
        mac["SensLIMESemFiltroIntra"] = f(pb[True].mean())
        mac["SensLIMESemFiltroEntre"] = f(pb[False].mean())
        mac["SensLIMESemFiltroN"] = str(len(pb))
        mac["SensLIMESemFiltroP"] = valor_p(wilcoxon(pb[True], pb[False]).pvalue) if len(pb) >= 6 else "--"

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

    return mac


def inteiro(n):
    return f"{int(n):,}".replace(",", ".")


def valor_p(p):
    if p is None or np.isnan(p):
        return "--"
    return "= " + f(p, 3) if p >= 0.001 else "< 0{,}001"


def ler_extra(nome):
    arq = config.PASTA_TABELAS / nome
    return pd.read_csv(arq) if arq.exists() else None


def tab_visao_geral(carac, desemp, conc, principal, mac):
    """Volume do experimento, contado a partir dos arquivos gerados."""
    n_bases = carac.shape[0]
    n_grade = sum(len(ParameterGrid(g)) for g in config.GRADES.values())
    pkls = [p for p in config.PASTA_RESULTADOS.glob("*/*_s*.pkl")]
    n_exec = len(pkls)
    # a Regressão Logística é determinística: treinada uma vez por base (as sementes variam o LIME)
    n_treinados = sum(1 for p in pkls if not (p.name.startswith("LR_") and not p.name.endswith("_s0.pkl")))
    n_expl = n_exec * config.N_EXPLICAR * 2
    linhas = [
        ("Bases de dados", inteiro(n_bases)),
        ("Bases que atingiram o piso de desempenho", mac["NBasesValidas"]),
        ("Modelos de classificação", str(len(MODELOS))),
        ("Sementes por combinação de base e modelo", str(len(config.SEMENTES))),
        ("Configurações de hiperparâmetros avaliadas na busca", inteiro(n_grade * n_bases)),
        ("Modelos finais treinados", inteiro(n_treinados)),
        ("Combinações de base, modelo e semente explicadas", inteiro(n_exec)),
        ("Explicações locais geradas (SHAP e LIME)", inteiro(n_expl)),
        ("Comparações entre \\textit{rankings} calculadas", inteiro(len(conc))),
        ("Comparações na análise principal", inteiro(len(principal))),
    ]
    mac["NGrade"] = inteiro(n_grade * n_bases)
    mac["NTreinados"] = inteiro(n_treinados)
    mac["NExec"] = inteiro(n_exec)
    mac["NExplicacoes"] = inteiro(n_expl)
    mac["NComparacoes"] = inteiro(len(conc))
    mac["NComparacoesPrincipal"] = inteiro(len(principal))
    escrever("visao_geral.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Volume do experimento.}\label{tab:visao-geral}",
        r"\begin{tabular}{l r}", r"\hline", r"Item & Quantidade \\", r"\hline",
        *[f"{a} & {b} \\\\" for a, b in linhas], r"\hline",
        r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def tab_fid_mascara(fid, desemp, fidl, mac):
    """Fid+ e Fid- por modelo e seleção de features, nas bases que atingiram o piso."""
    validas = set(desemp[desemp.base_valida].base)
    fid = fid[fid.base.isin(validas)]
    g = fid.groupby(["modelo", "selecao"])[["fid_mais", "fid_menos"]].mean()
    sels = ["SHAP", "LIME", "aleatorio"]
    linhas = []
    for m in MODELOS:
        if m not in g.index.get_level_values(0):
            continue
        cel = [f(g.loc[(m, s), "fid_mais"]) for s in sels] + [f(g.loc[(m, s), "fid_menos"]) for s in sels]
        linhas.append(f"{m} & " + " & ".join(cel) + r" \\")
    tot = fid.groupby("selecao")[["fid_mais", "fid_menos"]].mean()
    linhas.append(r"\hline Média & " + " & ".join(
        [f(tot.loc[s, "fid_mais"]) for s in sels] + [f(tot.loc[s, "fid_menos"]) for s in sels]) + r" \\")
    escrever("fid_mascara.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Fidelidade por mascaramento, média entre bases (semente 0): Fidelidade$+$ (maior é melhor) e Fidelidade$-$ (menor é melhor) quando as $k$ \textit{features} removidas ou mantidas são as indicadas pelo SHAP, pelo LIME ou sorteadas.}\label{tab:fid-mascara}",
        r"\begin{tabular}{l c c c c c c}", r"\hline",
        r" & \multicolumn{3}{c}{Fidelidade$+$} & \multicolumn{3}{c}{Fidelidade$-$} \\",
        r"Modelo & SHAP & LIME & Aleat. & SHAP & LIME & Aleat. \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))

    pv = fid.pivot_table(index=["base", "modelo"], columns="selecao", values=["fid_mais", "fid_menos"])
    for s, nome in [("SHAP", "SHAP"), ("LIME", "LIME"), ("aleatorio", "Aleat")]:
        mac[f"FidMais{nome}"] = f(tot.loc[s, "fid_mais"])
        mac[f"FidMenos{nome}"] = f(tot.loc[s, "fid_menos"])
    mac["FidN"] = str(len(pv))
    mac["FidNBases"] = str(fid.base.nunique())
    mac["FidConcordancia"] = f(100 * fid.concordancia_pred.mean(), 0)
    for e in ["SHAP", "LIME"]:
        mac[f"FidFrac{e}MaisAleat"] = f(100 * (pv.fid_mais[e] > pv.fid_mais.aleatorio).mean(), 0)
        mac[f"FidFrac{e}MenosAleat"] = f(100 * (pv.fid_menos[e] < pv.fid_menos.aleatorio).mean(), 0)
    mac["FidFracSHAPMaisLIME"] = f(100 * (pv.fid_mais.SHAP > pv.fid_mais.LIME).mean(), 0)
    mac["FidFracSHAPMenosLIME"] = f(100 * (pv.fid_menos.SHAP < pv.fid_menos.LIME).mean(), 0)
    mac["FidPMais"] = valor_p(wilcoxon(pv.fid_mais.SHAP, pv.fid_mais.LIME).pvalue)
    mac["FidPMenos"] = valor_p(wilcoxon(pv.fid_menos.SHAP, pv.fid_menos.LIME).pvalue)

    # LIME nas explicações que o filtro de R2 descarta (semente 0)
    s0 = fidl[fidl.semente == 0].set_index(["base", "modelo"])
    desc = s0[s0.lime_frac_acima_limiar * config.N_EXPLICAR < 10].index
    q = pv.loc[pv.index.intersection(desc)]
    mac["FidDescN"] = str(len(q))
    if len(q):
        mac["FidDescLIMEMais"] = f(q.fid_mais.LIME.mean())
        mac["FidDescAleatMais"] = f(q.fid_mais.aleatorio.mean())
        mac["FidDescFracLIMEMaisAleat"] = f(100 * (q.fid_mais.LIME > q.fid_mais.aleatorio).mean(), 0)


def tab_estabilidade(est, desemp, mac):
    """Spearman entre sementes, para modelos comparáveis em bases válidas."""
    ok = desemp[desemp.base_valida & desemp.comparavel][["base", "modelo"]]
    est = est.merge(ok, on=["base", "modelo"])
    g = est.groupby(["modelo", "explicador"]).spearman_entre_sementes
    media, dp = g.mean(), g.std()
    linhas = []
    for m in MODELOS:
        cel = []
        for e in ["SHAP", "LIME"]:
            if (m, e) in media.index:
                cel.append(f"{f(media.loc[(m, e)])} ({f(dp.loc[(m, e)])})")
            else:
                cel.append("--")
        linhas.append(f"{m} & " + " & ".join(cel) + r" \\")
    escrever("estabilidade.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Estabilidade entre sementes: correlação de Spearman entre os \textit{rankings} globais de um mesmo modelo e explicador obtidos com sementes diferentes, média entre bases (desvio-padrão entre parênteses).}\label{tab:estabilidade}",
        r"\begin{tabular}{l c c}", r"\hline", r"Modelo & SHAP & LIME \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))
    nlr = est[est.modelo != "LR"]
    for e in ["SHAP", "LIME"]:
        mac[f"Estab{e}"] = f(nlr[nlr.explicador == e].spearman_entre_sementes.mean())
        arv = est[est.modelo.isin(ARVORES) & (est.explicador == e)]
        mac[f"Estab{e}Arvores"] = f(arv.spearman_entre_sementes.mean())
    mlp = est[(est.modelo == "MLP")]
    for e in ["SHAP", "LIME"]:
        mac[f"Estab{e}MLP"] = f(mlp[mlp.explicador == e].spearman_entre_sementes.mean())


def tab_sensibilidade_piso(sens, mac):
    linhas = []
    for r in sens.itertuples():
        pv = valor_p(r.p_wilcoxon).replace("= ", "")
        linhas.append(f"{f(r.piso)} & {r.explicador} & {int(r.bases_comparadas)} & {f(r.intra_arvores)} & "
                      f"{f(r.entre_familias)} & ${pv}$" + r" \\")
    escrever("sensibilidade_piso.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Sensibilidade da Hipótese~2 ao piso de desempenho: Spearman médio entre pares de modelos de árvores (intra) e entre pares de famílias diferentes (entre), e valor $p$ do teste de Wilcoxon pareado por base.}\label{tab:sens-piso}",
        r"\begin{tabular}{c c c c c c}", r"\hline",
        r"Piso & Explicador & Bases & Intra & Entre & $p$ \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))
    mac["SensPisoMaxP"] = valor_p(sens.p_wilcoxon.max())
    mac["SensPisoMinBases"] = str(int(sens.bases_comparadas.min()))


def estudo_caso(base, desemp, principal, fidl, mac, k=5):
    """Top-k do SHAP de cada modelo numa base, média dos rankings globais entre sementes."""
    pasta = config.PASTA_RESULTADOS / base
    feats = json.loads((pasta / "features.json").read_text())["features"]
    cols = {}
    for m in MODELOS:
        gl = []
        for s in config.SEMENTES:
            arq = pasta / f"{m}_s{s}.pkl"
            if arq.exists():
                with open(arq, "rb") as fh:
                    gl.append(np.asarray(pickle.load(fh)["SHAP"]["global"], dtype=float))
        if gl:
            cols[m] = [feats[i] for i in np.argsort(-np.mean(gl, axis=0), kind="stable")[:k]]

    def nome(t):
        return esc(t).replace("\\_", "\\_\\allowbreak{}")

    linhas = [f"{i + 1} & " + " & ".join(nome(cols[m][i]) for m in cols) + r" \\" for i in range(k)]
    escrever("estudo_caso.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering", r"\footnotesize",
        rf"\caption{{Estudo de caso, base {esc(base)}: as {k} \textit{{features}} mais importantes segundo o SHAP para cada modelo (média das importâncias globais entre as sementes).}}\label{{tab:estudo-caso}}",
        r"\begin{tabular}{c " + r">{\raggedright\arraybackslash}p{2.45cm} " * len(cols) + "}", r"\hline",
        r"Posição & " + " & ".join(cols) + r" \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))

    d = desemp[desemp.base == base]
    mac["CasoBase"] = esc(base)
    mac["CasoNFeatures"] = str(len(feats))
    mac["CasoFUmMin"], mac["CasoFUmMax"] = f(d.f1_media.min()), f(d.f1_media.max())
    top1 = {m: c[0] for m, c in cols.items()}
    mac["CasoTopComum"] = str(len(set.intersection(*[set(c) for c in cols.values()])))
    e2 = principal[(principal.eixo == 2) & (principal.explicador == "SHAP") & (principal.base == base)]
    pares = e2.groupby(["modelo_1", "modelo_2"]).spearman.mean()
    for (a, b), v in pares.items():
        mac[f"Caso{a}{b}"] = f(v)
    s0 = fidl[(fidl.base == base)].groupby("modelo").lime_frac_acima_limiar.mean()
    mac["CasoLIMEDescartados"] = str(int((s0 * config.N_EXPLICAR < 10).sum()))
    return cols, top1, pares


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    carac, desemp, fid, conc, principal = carregar()
    tab_caracterizacao(carac)
    tab_eixo1(principal)
    matriz_eixo2(principal, "SHAP")
    matriz_eixo2(principal, "LIME")
    tab_fidelidade(fid, conc)
    bl = ler_extra("baseline.csv")
    tab_desempenho(desemp, bl)
    mac = numeros(carac, desemp, principal, conc)
    tab_visao_geral(carac, desemp, conc, principal, mac)
    fidm = ler_extra("fid_mascara.csv")
    if fidm is not None:
        tab_fid_mascara(fidm, desemp, fid, mac)
    est = ler_extra("estabilidade.csv")
    if est is not None:
        tab_estabilidade(est, desemp, mac)
    sens = ler_extra("sensibilidade_piso.csv")
    if sens is not None:
        tab_sensibilidade_piso(sens, mac)
    if (config.PASTA_RESULTADOS / "credit-g").exists():
        cols, _, pares = estudo_caso("credit-g", desemp, principal, fid, mac)
        print("Estudo de caso:", cols)
        print(pares.round(2))
    if bl is not None:
        b = bl.merge(desemp.groupby("base").f1_media.max().rename("melhor").reset_index(), on="base")
        b = b[b.base.isin(desemp[desemp.base_valida].base)]
        mac["BaselineMedia"] = f(b.f1_classe_majoritaria.mean())
        mac["MelhorMedia"] = f(b.melhor.mean())
        mac["BaselineMinGanho"] = f((b.melhor - b.f1_classe_majoritaria).min())
    # versões com ponto decimal, para o Abstract
    for k in ["HDoisSHAPIntra", "HDoisSHAPEntre", "EstabSHAPArvores", "FidMaisSHAP", "FidMaisLIME", "FidMaisAleat"]:
        if k in mac:
            mac[k + "EN"] = mac[k].replace("{,}", ".")
    linhas = [f"\\newcommand{{\\res{k}}}{{{v}}}" for k, v in mac.items()]
    escrever("numeros.tex", "\n".join(linhas) + "\n")
    print("Arquivos em", SAIDA)
    for k, v in mac.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
