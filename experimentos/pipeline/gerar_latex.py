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

_N_EXPL = {}


def n_explicadas():
    """Instâncias explicadas por base: N_EXPLICAR, ou o teste inteiro quando ele é menor."""
    if not _N_EXPL:
        for p in sorted(config.PASTA_RESULTADOS.glob("*/*_s0.pkl")):
            if p.parent.name not in _N_EXPL:
                with open(p, "rb") as fh:
                    _N_EXPL[p.parent.name] = len(pickle.load(fh)["indices"])
    return _N_EXPL


def n_expl_bases(bases):
    """Vetor com o número de instâncias explicadas de cada base em `bases`."""
    return np.array([n_explicadas()[b] for b in bases])

def R(m):
    """Sigla do modelo nas tabelas (RL para a Regressão Logística)."""
    return config.ROTULOS.get(m, m)
ARVORES = {"RF", "XGB", "LGBM"}


def f(x, casas=2):
    """Número com vírgula decimal; traço para ausente."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    t = f"{x:.{casas}f}".replace(".", "{,}")
    if t.startswith("-"):
        t = "$-$" + t[1:] if t.strip("-0{,}") else t[1:]   # sinal de menos tipográfico; "-0,00" vira "0,00"
    return t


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


def nome_base(b):
    """Nome da base com pontos de quebra (nomes longos não estouram a coluna)."""
    nome = re.sub(r"([a-z])([A-Z])", r"\1\\allowbreak{}\2", str(b))
    return esc(nome).replace("\\_", "\\_\\allowbreak{}").replace("-", "-\\allowbreak{}")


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
    cols = [R(m) for m in MODELOS] + (["Maj."] if maj is not None else [])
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
        linhas.append(f"{R(m1)} & " + " & ".join(cel) + r" \\")
    escrever(f"eixo2_{explicador.lower()}.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        rf"\caption{{Eixo 2 com {explicador}: concordância entre pares de modelos, média entre bases. Acima da diagonal, Spearman; abaixo, Jaccard@5.}}\label{{tab:eixo2-{explicador.lower()}}}",
        r"\begin{tabular}{l " + "c " * len(MODELOS) + "}", r"\hline",
        " & " + " & ".join(R(m) for m in MODELOS) + r" \\", r"\hline", *linhas, r"\hline",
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
    for (m, p) in sorted(media.index, key=lambda t: (MODELOS.index(t[0]), t[1])):
        linhas.append(
            f"{R(m)} & {nomes.get(p, p)} & {f(media.loc[(m, p), 'spearman'])} ({f(dp.loc[(m, p), 'spearman'])}) & "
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
        excl = int(((sub.lime_frac_acima_limiar * n_expl_bases(sub.index)) < 10).sum())
        linhas.append(f"{R(m)} & {f(sub.lime_r2_mediana.median())} & {f(100 * sub.lime_frac_acima_limiar.mean(), 0)} & {excl} de {len(sub)} \\\\")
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
            mac[f"HTres{exp}Rho"] = f(r.statistic)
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


def holm(ps):
    """Valores p ajustados pelo método de Holm (controle do erro por família)."""
    ps = np.asarray(ps, dtype=float)
    adj, atual = np.empty(len(ps)), 0.0
    for r, i in enumerate(np.argsort(ps)):
        atual = max(atual, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = atual
    return adj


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
    # todas as execuções de uma base explicam as mesmas instâncias (menos de 100 quando o teste é menor)
    n_expl = sum(n_explicadas()[p.parent.name] for p in pkls) * 2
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
        linhas.append(f"{R(m)} & " + " & ".join(cel) + r" \\")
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
    # Fid+ SHAP x LIME por modelo: o viés de definição (remoção pela média) pesa na RL e no MLP,
    # não no TreeSHAP; a vantagem nas árvores indica que ela não vem só disso.
    dif, parv = {}, []
    for m in MODELOS:
        q = pv["fid_mais"].xs(m, level="modelo")[["SHAP", "LIME"]].dropna()
        dif[m] = (q.SHAP - q.LIME).mean()
        if m in ("RF", "XGB", "LGBM"):
            parv.append(wilcoxon(q.SHAP, q.LIME).pvalue)
    arv = [dif[m] for m in ("RF", "XGB", "LGBM")]
    mac["FidDifArvMin"], mac["FidDifArvMax"] = f(min(arv)), f(max(arv))
    mac["FidPArvMax"] = f(np.ceil(max(parv) * 1000) / 1000, 3)
    mac["FidDifMLP"] = f(dif["MLP"])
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
    desc = s0[s0.lime_frac_acima_limiar * n_expl_bases(s0.index.get_level_values("base")) < 10].index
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
        linhas.append(f"{R(m)} & " + " & ".join(cel) + r" \\")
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


def coef_categoricas(conc, carac, mac):
    """Concordância dos coeficientes da RL com SHAP e LIME, separando as bases
    só com features numéricas das bases com features categóricas (one-hot)."""
    q = conc[(conc.eixo == 1) & conc.comparavel & ~conc.filtro_fidelidade & (conc.modelo == "LR")]
    cat = carac.set_index("base").n_categoricas > 0
    for par, nome in [("SHAPxCOEF", "SHAP"), ("LIMExCOEF", "LIME")]:
        g = q[q.par == par].groupby("base").spearman.mean()
        c = cat.reindex(g.index).fillna(False).astype(bool)
        mac[f"Coef{nome}Num"] = f(g[~c].mean())
        mac[f"Coef{nome}Cat"] = f(g[c].mean())
        mac[f"Coef{nome}P"] = valor_p(mannwhitneyu(g[c], g[~c]).pvalue)
        mac["CoefNBasesNum"], mac["CoefNBasesCat"] = str(int((~c).sum())), str(int(c.sum()))


def mlp_parada(pa, desemp, mac):
    """MLP com e sem parada antecipada (mlp_parada_antecipada.py), com hiperparâmetros
    escolhidos de novo com parada antecipada. Comparação interna: as duas versões
    foram treinadas no mesmo ambiente."""
    pa = pa.set_index("base")
    dif = pa.f1_com_rebusca - pa.f1_sem
    mac["PAPiora"] = str(int((dif < -0.01).sum()))
    mac["PAIgual"] = str(int((dif.abs() <= 0.01).sum()))
    mac["PAMelhora"] = str(int((dif > 0.01).sum()))
    mac["PANBases"] = str(len(pa))
    mac["PADifMedia"] = f(-dif.mean())
    mac["PAP"] = valor_p(wilcoxon(pa.f1_com_rebusca, pa.f1_sem).pvalue)
    r = spearmanr(pa.n_treino, dif)
    mac["PARho"], mac["PARhoP"] = f(r.statistic), valor_p(r.pvalue)
    valida = desemp.groupby("base").base_valida.first()
    outros = desemp[desemp.modelo != "MLP"].groupby("base").f1_media.max()
    v = pa[valida.reindex(pa.index).fillna(False).astype(bool)]
    sem = desemp[desemp.modelo == "MLP"].set_index("base").comparavel.reindex(v.index)
    com = v.f1_com_rebusca >= np.maximum(outros.reindex(v.index), v.f1_com_rebusca) - config.TOLERANCIA_F1
    mac["PABasesValidas"] = str(len(v))
    mac["PACompSem"], mac["PACompCom"] = str(int(sem.sum())), str(int(com.sum()))
    if "credit-g" in pa.index:
        mac["PACreditCom"] = f(pa.loc["credit-g", "f1_com_rebusca"])
        mac["PACreditSem"] = f(pa.loc["credit-g", "f1_sem"])


def tab_jaccard_k(principal, mac):
    """Jaccard@k para k = 3, 5 e 10: eixo 1 (SHAP x LIME) e eixo 2 (árvores entre si x
    famílias diferentes), média entre bases, com Wilcoxon pareado por base no eixo 2."""
    arv = {"RF", "XGB", "LGBM"}
    ks = [f"jaccard@{k}" for k in config.KS_JACCARD]
    e1 = principal[(principal.eixo == 1) & (principal.par == "SHAPxLIME")]
    e2 = principal[principal.eixo == 2].copy()
    e2["tipo"] = ["intra" if (a in arv and b in arv) else "entre" for a, b in zip(e2.modelo_1, e2.modelo_2)]
    linhas, n_bases, ps = [], {}, []
    cel = []
    for j in ks:
        s = e1.groupby("base")[j].mean().dropna()
        cel.append(f"{f(s.mean())} ({len(s)})")
    linhas.append(r"SHAP $\times$ LIME, mesmo modelo & " + " & ".join(cel) + r" \\")
    for ex in ["SHAP", "LIME"]:
        q = {j: e2[e2.explicador == ex].groupby(["base", "tipo"])[j].mean().unstack().dropna() for j in ks}
        for tipo, rot in [("intra", "árvores entre si"), ("entre", "famílias diferentes")]:
            linhas.append(f"{ex}, {rot} & " + " & ".join(f"{f(q[j][tipo].mean())} ({len(q[j])})" for j in ks) + r" \\")
        ps += [wilcoxon(q[j].intra, q[j].entre).pvalue for j in ks]
    mac["JacKPMax"] = f(np.ceil(max(ps) * 1000) / 1000, 3)
    escrever("jaccard_k.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Concordância no topo do \textit{ranking} para diferentes tamanhos de topo: Jaccard@$k$ médio entre bases, com o número de bases entre parênteses. A primeira linha compara SHAP e LIME no mesmo modelo (Eixo~1); as demais comparam pares de modelos de árvores com pares de famílias diferentes (Eixo~2). O índice não é calculado quando $k$ é maior ou igual ao número de \textit{features} da base.}\label{tab:jaccard-k}",
        r"\begin{tabular}{l c c c}", r"\hline",
        r"Comparação & $k = 3$ & $k = 5$ & $k = 10$ \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def tab_cat_por_modelo(principal, carac, mac):
    """SHAP x LIME por modelo, bases só numéricas x bases com categóricas
    (Mann-Whitney por modelo, Holm nos cinco testes)."""
    e1 = principal[(principal.eixo == 1) & (principal.par == "SHAPxLIME")]
    cat = carac.set_index("base").n_categoricas > 0
    res = {}
    for m in MODELOS:
        g = e1[e1.modelo == m].groupby("base").spearman.mean()
        c = cat.reindex(g.index).fillna(False).astype(bool)
        res[m] = (g[~c].mean(), int((~c).sum()), g[c].mean(), int(c.sum()), mannwhitneyu(g[c], g[~c]).pvalue)
    ph = dict(zip(MODELOS, holm([res[m][4] for m in MODELOS])))
    pfmt = lambda v: "$" + valor_p(v).replace("= ", "") + "$"
    linhas = [f"{R(m)} & {f(res[m][0])} ({res[m][1]}) & {f(res[m][2])} ({res[m][3]}) & {pfmt(res[m][4])} & {pfmt(ph[m])} \\\\"
              for m in MODELOS]
    for m in MODELOS:
        mac[f"CatMod{R(m)}Sem"], mac[f"CatMod{R(m)}Com"] = f(res[m][0]), f(res[m][2])
        mac[f"CatMod{R(m)}PHolm"] = valor_p(ph[m])
        mac[f"CatMod{R(m)}NCom"] = str(res[m][3])
    escrever("cat_por_modelo.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Concordância entre SHAP e LIME (Spearman médio entre bases) por modelo, nas bases apenas com \textit{features} numéricas e nas bases com \textit{features} categóricas, com o número de bases entre parênteses. Valor $p$ do teste de Mann-Whitney e valor $p$ corrigido pelo método de Holm para os cinco testes.}\label{tab:cat-por-modelo}",
        r"\begin{tabular}{l c c c c}", r"\hline",
        r"Modelo & Só numéricas & Com categóricas & $p$ & $p$ Holm \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def fid_padrao(fid, carac, mac):
    """Padrão das explicações do LIME descartadas pelo filtro de R2, por base (5 modelos):
    bases com e sem categóricas (Mann-Whitney) e características da base (Spearman, Holm)."""
    g = fid.groupby(["base", "modelo"]).lime_frac_acima_limiar.mean().reset_index()
    g["desc"] = g.lime_frac_acima_limiar * n_expl_bases(g.base) < 10
    pb = g.groupby("base").desc.sum().to_frame().join(carac.set_index("base"))
    cat = pb.n_categoricas > 0
    mac["FidPadSem"], mac["FidPadCom"] = f(pb.desc[~cat].mean(), 1), f(pb.desc[cat].mean(), 1)
    mac["FidPadCatP"] = valor_p(mannwhitneyu(pb.desc[cat], pb.desc[~cat]).pvalue)
    cols = ["prop_classe_minoritaria", "n_features", "n_instancias", "n_classes"]
    rs = [spearmanr(pb[c], pb.desc) for c in cols]
    ph = holm([r.pvalue for r in rs])
    mac["FidPadRho"] = f(rs[0].statistic)
    mac["FidPadPHolm"] = valor_p(ph[0])


def xgb_lgbm(principal, mac):
    """Pares de árvores no eixo 2, nas bases em que os três pares têm explicação,
    com SHAP e com LIME (o LIME explica a probabilidade nos cinco modelos)."""
    e2 = principal[principal.eixo == 2].assign(par=lambda d: d.modelo_1 + "x" + d.modelo_2)
    for ex in ["SHAP", "LIME"]:
        w = e2[e2.explicador == ex].groupby(["base", "par"]).spearman.mean().unstack()
        w = w[["XGBxLGBM", "RFxLGBM", "RFxXGB"]].dropna()
        mac[f"XL{ex}N"] = str(len(w))
        for par in w.columns:
            mac[f"XL{ex}{par.replace('x', '')}"] = f(w[par].mean())


def piso_excluidas(desemp, carac, mac):
    """Bases excluídas pelo piso de F1: quantas, quantas multiclasse, quantas com classe minoritária < 10%."""
    v = desemp.groupby("base").base_valida.first()
    k = carac.set_index("base").reindex(v.index)
    ex = k[~v]
    mac["PisoExcl"] = str(len(ex))
    mac["PisoExclMulti"] = str(int((ex.n_classes > 2).sum()))
    mac["PisoExclMinor"] = str(int((ex.prop_classe_minoritaria < 0.10).sum()))


def h1_estabilidade(conc, desemp, est, mac):
    """H1 reformulada: concordância SHAP x LIME no mesmo modelo comparada com a
    estabilidade de cada explicador entre sementes (Wilcoxon pareado por base).
    Usa os rankings sem filtro de fidelidade dos dois lados, como na estabilidade;
    a versão com filtro entra como verificação."""
    ok = desemp[desemp.base_valida & desemp.comparavel][["base", "modelo"]]
    e = est.merge(ok, on=["base", "modelo"]).pivot_table(
        index=["base", "modelo"], columns="explicador", values="spearman_entre_sementes").reset_index()
    res = {}
    for filtro in (False, True):
        q = conc[(conc.eixo == 1) & (conc.par == "SHAPxLIME") & conc.comparavel & (conc.filtro_fidelidade == filtro)]
        sl = q.groupby(["base", "modelo"]).spearman.mean().rename("SL").reset_index()
        m = sl.merge(e, on=["base", "modelo"]).dropna()
        pb = m.groupby("base")[["SL", "SHAP", "LIME"]].mean()
        res[filtro] = (m, pb)
    m, pb = res[False]
    mac["HUmEstabN"] = str(len(pb))
    mac["HUmEstabSL"] = f(pb.SL.mean())
    for ex in ["SHAP", "LIME"]:
        mac[f"HUmEstab{ex}"] = f(pb[ex].mean())
        mac[f"HUmEstabP{ex}"] = valor_p(wilcoxon(pb.SL, pb[ex]).pvalue)
        mac[f"HUmEstabBases{ex}"] = str(int((pb.SL < pb[ex]).sum()))
    mf, pbf = res[True]
    mac["HUmEstabFiltroN"] = str(len(pbf))
    mac["HUmEstabFiltroPLIME"] = valor_p(wilcoxon(pbf.SL, pbf.LIME).pvalue)
    linhas = []
    for mod in MODELOS:
        g = m[m.modelo == mod]
        if len(g) < 2:
            continue
        p = wilcoxon(g.SL, g.LIME).pvalue
        pv = f(p, 3) if p >= 0.001 else "< 0{,}001"
        linhas.append(f"{R(mod)} & {len(g)} & {f(g.SL.mean())} & {f(g.SHAP.mean())} & {f(g.LIME.mean())} & ${pv}$ \\\\")
        if mod == "MLP":
            mac["HUmEstabMLPSL"] = f(g.SL.mean())
            mac["HUmEstabMLPLIME"] = f(g.LIME.mean())
            mac["HUmEstabMLPP"] = valor_p(p)
    escrever("h1_estabilidade.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering", r"\small",
        r"\caption{Hipótese~1: concordância entre SHAP e LIME no mesmo modelo (Spearman) e estabilidade de cada explicador entre sementes, médias entre bases. O valor $p$ é do teste de Wilcoxon pareado por base entre a concordância SHAP $\times$ LIME e a estabilidade do LIME.}\label{tab:h1-estabilidade}",
        r"\begin{tabular}{l c c c c c}", r"\hline",
        r"Modelo & Bases & SHAP $\times$ LIME & Estab. SHAP & Estab. LIME & $p$ \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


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
        r"Posição & " + " & ".join(R(m) for m in cols) + r" \\", r"\hline",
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
    mac["CasoLIMEDescartados"] = str(int((s0 * n_explicadas()[base] < 10).sum()))
    return cols, top1, pares


def tab_colinearidade(principal, carac, vif, mac):
    """H3 com outras medidas de colinearidade (VIF), além da correlação média."""
    medidas = [("corr_abs_media", r"$|r|$ médio (numéricas)", carac[["base", "corr_abs_media"]]),
               ("vif_medio_num", "VIF médio (numéricas)", vif),
               ("vif_top5_num", "Média dos 5 maiores VIF (numéricas)", vif),
               ("vif_medio_todas", "VIF médio (todas)", vif),
               ("vif_top5_todas", "Média dos 5 maiores VIF (todas)", vif)]
    res = {}
    for col, rotulo, tab in medidas:
        for exp in ["SHAP", "LIME"]:
            e2 = principal[(principal.eixo == 2) & (principal.explicador == exp)]
            pb = e2.groupby("base").spearman.mean().rename("conc").reset_index()
            pb = pb.merge(tab[["base", col]], on="base").replace([np.inf, -np.inf], np.nan).dropna()
            if len(pb) >= 6:
                r = spearmanr(pb[col], pb.conc)
                rho, pv = r.statistic, r.pvalue
            else:
                rho, pv = np.nan, np.nan
            res[(col, exp)] = (rho, pv, len(pb))
            chave = {"corr_abs_media": "Corr", "vif_medio_num": "VifMedNum", "vif_top5_num": "VifTopNum",
                     "vif_medio_todas": "VifMedTodas", "vif_top5_todas": "VifTopTodas"}[col]
            mac[f"HTres{exp}{chave}Rho"], mac[f"HTres{exp}{chave}P"], mac[f"HTres{exp}{chave}N"] = \
                f(rho), valor_p(pv), str(len(pb))
    # |r| médio: medida prevista na H3 (análise principal, sem correção).
    # VIF: análise exploratória; Holm dentro da família das quatro medidas de cada explicador,
    # e, como verificação, na família das oito (dois explicadores juntos).
    vifs = [m[0] for m in medidas[1:]]
    vn = vif["vif_medio_num"].replace([np.inf, -np.inf], np.nan).dropna()
    mac["VifMedNumMin"], mac["VifMedNumMediana"], mac["VifMedNumNBases"] = f(vn.min(), 1), f(vn.median(), 1), str(len(vn))
    ph = {}
    for exp in ["SHAP", "LIME"]:
        for col, a in zip(vifs, holm([res[(col, exp)][1] for col in vifs])):
            ph[(col, exp)] = a
    oito = holm([res[(col, exp)][1] for exp in ["SHAP", "LIME"] for col in vifs])
    mac["HTresHolmOitoMin"] = valor_p(min(oito))
    for exp in ["SHAP", "LIME"]:
        for col, chave in [("vif_medio_num", "VifMedNum"), ("vif_top5_num", "VifTopNum"),
                           ("vif_medio_todas", "VifMedTodas"), ("vif_top5_todas", "VifTopTodas")]:
            mac[f"HTres{exp}{chave}PHolm"] = valor_p(ph[(col, exp)])
    pfmt = lambda v: "$" + valor_p(v).replace("= ", "") + "$"
    linhas = []
    for col, rotulo, tab in medidas:
        cel = []
        for exp in ["SHAP", "LIME"]:
            rho, pv, n = res[(col, exp)]
            cel += [f(rho), pfmt(pv), pfmt(ph[(col, exp)]) if (col, exp) in ph else "--", str(n)]
        linhas.append(f"{rotulo} & " + " & ".join(cel) + r" \\")
    escrever("colinearidade.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Hipótese~3 com diferentes medidas de colinearidade: correlação de Spearman ($\rho$), calculada entre as bases, entre cada medida e a concordância média entre modelos, com o valor $p$ e o número de bases. O valor $\rho$ não é o VIF, que é sempre maior ou igual a 1. A primeira linha é a medida prevista na Hipótese~3; as medidas de VIF são exploratórias, e a coluna $p$ Holm traz o valor $p$ corrigido pelo método de Holm dentro das quatro medidas de cada explicador. Numéricas: apenas \textit{features} numéricas; todas: inclui as categóricas, codificadas por \textit{one-hot encoding} sem uma das colunas.}\label{tab:colinearidade}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.3cm} c c c c c c c c}", r"\hline",
        r" & \multicolumn{4}{c}{SHAP} & \multicolumn{4}{c}{LIME} \\",
        r"Medida & \shortstack{$\rho$\\(Spearman)} & $p$ & \shortstack{$p$\\Holm} & Bases & \shortstack{$\rho$\\(Spearman)} & $p$ & \shortstack{$p$\\Holm} & Bases \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))


def tab_sensibilidade_tolerancia(sens, mac):
    linhas = []
    for r in sens.itertuples():
        tol = "sem tolerância" if np.isnan(r.tolerancia) else f(r.tolerancia)
        pv = valor_p(r.p_wilcoxon).replace("= ", "")
        linhas.append(f"{tol} & {r.explicador} & {int(r.bases_comparadas)} & {f(r.intra_arvores)} & "
                      f"{f(r.entre_familias)} & ${pv}$" + r" \\")
    escrever("sensibilidade_tolerancia.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering",
        r"\caption{Sensibilidade da Hipótese~2 à tolerância de desempenho, com piso de 0,60: Spearman médio entre pares de modelos de árvores (intra) e entre pares de famílias diferentes (entre), e valor $p$ do teste de Wilcoxon pareado por base.}\label{tab:sens-tolerancia}",
        r"\begin{tabular}{c c c c c c}", r"\hline",
        r"Tolerância & Explicador & Bases & Intra & Entre & $p$ \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))
    mac["SensTolMaxP"] = valor_p(sens.p_wilcoxon.max())
    sem = sens[sens.tolerancia.isna()]
    for e in ["SHAP", "LIME"]:
        q = sem[sem.explicador == e]
        if len(q):
            mac[f"SensTolSem{e}Intra"], mac[f"SensTolSem{e}Entre"] = f(q.intra_arvores.iloc[0]), f(q.entre_familias.iloc[0])
            mac[f"SensTolSem{e}N"] = str(int(q.bases_comparadas.iloc[0]))


def _longtable(nome, colspec, caption, label, cab, linhas, pequeno=True):
    escrever(nome, "\n".join([
        (r"{\small" if pequeno else "{") + r"\setlength{\LTcapwidth}{\textwidth}",
        r"\begin{longtable}{" + colspec + "}",
        r"\caption{" + caption + r"}\label{" + label + r"} \\",
        r"\hline", cab, r"\hline \endfirsthead",
        r"\hline " + cab + r" \hline \endhead",
        r"\hline \endfoot",
        *linhas,
        r"\end{longtable}", r"}", r"\vspace{-1.5em}", r"\fonte{Elaborada pelo autor.}", ""]))


def apendice_hiperparametros(hp):
    """Hiperparâmetros escolhidos na busca, por base e modelo."""
    def txt(m, p):
        p = json.loads(p)
        if m == "LR":
            return "$C$ = " + f"{p['C']:g}".replace(".", "{,}")
        if m == "RF":
            prof = "sem limite" if p.get("max_depth") is None else str(p["max_depth"])
            return f"{prof}; {p['min_samples_leaf']}"
        if m in ("XGB",):
            return f"{p['max_depth']}; {p['learning_rate']:g}".replace(".", "{,}")
        if m == "LGBM":
            return f"{p['num_leaves']}; {p['learning_rate']:g}".replace(".", "{,}")
        if m == "MLP":
            camadas = "(" + ", ".join(str(c) for c in p["hidden_layer_sizes"]) + ")"
            alpha = {1e-4: r"$10^{-4}$", 1e-2: r"$10^{-2}$"}.get(p["alpha"], f"{p['alpha']:g}")
            return f"{camadas}; {alpha}"
        return esc(json.dumps(p))
    linhas = []
    for base, g in hp.groupby("base"):
        d = dict(zip(g.modelo, g.params))
        linhas.append(f"{nome_base(base)} & " + " & ".join(txt(m, d[m]) if m in d else "--" for m in MODELOS) + r" \\")
    cab = "Base & " + " & ".join(R(m) for m in MODELOS) + r" \\"
    _longtable("apendice_hiperparametros.tex", r">{\raggedright\arraybackslash}p{4.4cm} c c c c c",
               r"Hiperparâmetros escolhidos na busca em grade, por base e modelo. RL: inverso da regularização ($C$); RF: profundidade máxima e mínimo de instâncias por folha; XGB: profundidade máxima e taxa de aprendizado; LGBM: número máximo de folhas e taxa de aprendizado; MLP: camadas ocultas e regularização L2.",
               "tab:apendice-hiperparametros", cab, linhas)


def apendice_fidelidade(fidl, carac):
    """Percentual de instâncias com R2 do LIME acima do limiar, por base e modelo (média das sementes)."""
    g = fidl.groupby(["base", "modelo"]).lime_frac_acima_limiar.mean().unstack()
    cat = dict(zip(carac.base, carac.n_categoricas))
    linhas = []
    for base in sorted(g.index):
        cel = []
        for m in MODELOS:
            v = g.loc[base, m] if m in g.columns else np.nan
            t = f(100 * v, 0)
            cel.append(t + ("$^{\\dagger}$" if not np.isnan(v) and v * n_explicadas()[base] < 10 else ""))
        linhas.append(f"{nome_base(base)} & {int(cat.get(base, 0))} & " + " & ".join(cel) + r" \\")
    cab = "Base & Cat. & " + " & ".join(R(m) for m in MODELOS) + r" \\"
    _longtable("apendice_fidelidade.tex", r">{\raggedright\arraybackslash}p{5.0cm} c c c c c c",
               r"Percentual de instâncias em que o modelo local do LIME atingiu $R^2 \geq 0{,}5$, por base e modelo (média das cinco sementes). Cat.: número de \textit{features} categóricas. O símbolo $\dagger$ indica menos de 10 instâncias acima do limiar, limite abaixo do qual a explicação é descartada.",
               "tab:apendice-fidelidade", cab, linhas)


def apendice_eixo1(principal, carac):
    """Spearman entre SHAP e LIME por base e modelo."""
    e1 = principal[(principal.eixo == 1) & (principal.par == "SHAPxLIME")]
    g = e1.groupby(["base", "modelo"]).spearman.mean().unstack()
    cat = dict(zip(carac.base, carac.n_categoricas))
    ordem = sorted(g.index, key=lambda b: (cat.get(b, 0) > 0, b))
    linhas, grupo = [], None
    for base in ordem:
        tem = cat.get(base, 0) > 0
        if tem != grupo:
            titulo = "Bases com \\textit{features} categóricas" if tem else "Bases apenas numéricas"
            linhas.append(r"\multicolumn{" + str(len(MODELOS) + 2) + r"}{l}{\textit{" + titulo + r"}} \\")
            grupo = tem
        media = g.loc[base].mean()
        linhas.append(f"{nome_base(base)} & " + " & ".join(f(g.loc[base, m]) if m in g.columns else "--" for m in MODELOS)
                      + f" & {f(media)}" + r" \\")
    cab = "Base & " + " & ".join(R(m) for m in MODELOS) + r" & Média \\"
    _longtable("apendice_eixo1.tex", r">{\raggedright\arraybackslash}p{5.0cm} c c c c c c",
               r"Correlação de Spearman entre os \textit{rankings} do SHAP e do LIME, por base e modelo (média das sementes), separando as bases apenas numéricas das bases com \textit{features} categóricas. O traço indica modelo fora do critério de desempenho ou explicação do LIME descartada pelo filtro de fidelidade.",
               "tab:apendice-eixo1", cab, linhas)


def lime_discretizado(fid, principal, carac, mac):
    """Compara o LIME do experimento principal com o LIME com discretização (lime_discretizado.py)."""
    pasta = config.RAIZ / "tabelas_lime_disc"
    if not (pasta / "concordancia.csv").exists():
        return False
    conc_d = pd.read_csv(pasta / "concordancia.csv")
    fid_d = pd.read_csv(pasta / "fidelidade.csv")
    desemp_d = pd.read_csv(pasta / "desempenho.csv")
    princ_d = conc_d[conc_d.filtro_fidelidade & conc_d.comparavel]
    fm = {"Orig": ler_extra("fid_mascara.csv")}
    fm["Disc"] = pd.read_csv(pasta / "fid_mascara.csv") if (pasta / "fid_mascara.csv").exists() else None
    validas = set(desemp_d[desemp_d.base_valida].base)

    def resumo(fl, pr, fmask):
        g = fl.groupby(["base", "modelo"])[["lime_r2_mediana", "lime_frac_acima_limiar"]].mean()
        e1 = pr[(pr.eixo == 1) & (pr.par == "SHAPxLIME")].groupby(["base", "modelo"]).spearman.mean()
        out = {}
        for m in MODELOS:
            sub = g.xs(m, level="modelo")
            r = {"r2": sub.lime_r2_mediana.median(),
                 "desc": int(((sub.lime_frac_acima_limiar * n_expl_bases(sub.index)) < 10).sum()),
                 "n": len(sub),
                 "e1": e1.xs(m, level="modelo").mean() if m in e1.index.get_level_values("modelo") else np.nan}
            if fmask is not None:
                q = fmask[(fmask.modelo == m) & (fmask.selecao == "LIME") & fmask.base.isin(validas)]
                r["fid"] = q.fid_mais.mean()
            else:
                r["fid"] = np.nan
            out[m] = r
        return out, g, e1

    o, go, e1o = resumo(fid, principal, fm["Orig"])
    d, gd, e1d = resumo(fid_d, princ_d, fm["Disc"])
    linhas = []
    for m in MODELOS:
        linhas.append(f"{R(m)} & {f(o[m]['r2'])} & {f(d[m]['r2'])} & {o[m]['desc']} & {d[m]['desc']} & "
                      f"{f(o[m]['e1'])} & {f(d[m]['e1'])} & {f(o[m]['fid'])} & {f(d[m]['fid'])}" + r" \\")
    escrever("lime_disc.tex", "\n".join([
        r"\begin{table}[htb]", r"\centering", r"\small",
        r"\caption{LIME sem discretização (Orig.) e com discretização (Disc.), por modelo: mediana entre bases do $R^2$ local mediano, número de bases em que a explicação foi descartada pelo filtro de fidelidade, Spearman médio entre os \textit{rankings} do SHAP e do LIME e Fidelidade$+$ média do LIME.}\label{tab:lime-disc}",
        r"\begin{tabular}{l c c c c c c c c}", r"\hline",
        r" & \multicolumn{2}{c}{$R^2$ mediano} & \multicolumn{2}{c}{Bases descartadas} & \multicolumn{2}{c}{SHAP $\times$ LIME} & \multicolumn{2}{c}{Fidelidade$+$} \\",
        r"Modelo & Orig. & Disc. & Orig. & Disc. & Orig. & Disc. & Orig. & Disc. \\", r"\hline",
        *linhas, r"\hline", r"\end{tabular}", r"\fonte{Elaborada pelo autor.}", r"\end{table}", ""]))

    # números para o texto
    mac["LDDescOrig"] = str(sum(o[m]["desc"] for m in MODELOS))
    mac["LDDescDisc"] = str(sum(d[m]["desc"] for m in MODELOS))
    mac["LDCombinacoes"] = str(sum(o[m]["n"] for m in MODELOS))
    mac["LDFracAcimaOrig"] = f(100 * go.lime_frac_acima_limiar.mean(), 0)
    mac["LDFracAcimaDisc"] = f(100 * gd.lime_frac_acima_limiar.mean(), 0)
    for nome, e1 in [("Orig", e1o), ("Disc", e1d)]:
        pb = e1.groupby(["base", "modelo"]).mean()
        mac[f"LDEixoUm{nome}"] = f(pb.mean())
        pbb = e1.groupby("base").mean().rename("conc").reset_index().merge(carac[["base", "n_categoricas"]], on="base")
        com, sem = pbb[pbb.n_categoricas > 0].conc, pbb[pbb.n_categoricas == 0].conc
        mac[f"LDCatCom{nome}"], mac[f"LDCatSem{nome}"] = f(com.mean()), f(sem.mean())
        mac[f"LDCatComN{nome}"], mac[f"LDCatSemN{nome}"] = str(len(com)), str(len(sem))
        mac[f"LDCatP{nome}"] = valor_p(mannwhitneyu(com, sem).pvalue) if len(com) >= 3 and len(sem) >= 3 else "--"
    # comparação pareada, sem o filtro de fidelidade: mesmos pares (base, modelo) nas duas configurações
    conc_o = pd.read_csv(config.PASTA_TABELAS / "concordancia.csv")
    par = {}
    for nome, c in [("orig", conc_o), ("disc", conc_d)]:
        q = c[~c.filtro_fidelidade & c.comparavel & (c.eixo == 1) & (c.par == "SHAPxLIME")]
        par[nome] = q.groupby(["base", "modelo"]).spearman.mean()
    dd = pd.concat(par, axis=1).dropna().reset_index().merge(carac[["base", "n_categoricas"]], on="base")
    dd["cat"] = dd.n_categoricas > 0
    mac["LDParN"] = str(len(dd))
    for tem, nome in [(True, "Cat"), (False, "Num")]:
        q = dd[dd.cat == tem]
        mac[f"LDPar{nome}N"] = str(len(q))
        mac[f"LDPar{nome}Orig"], mac[f"LDPar{nome}Disc"] = f(q.orig.mean()), f(q.disc.mean())
        mac[f"LDPar{nome}P"] = valor_p(wilcoxon(q.orig, q.disc).pvalue) if len(q) >= 6 else "--"
    pbb = dd.groupby(["base", "cat"])[["orig", "disc"]].mean().reset_index()
    for col in ["orig", "disc"]:
        com, sem = pbb[pbb.cat][col], pbb[~pbb.cat][col]
        mac["LDParGapP" + col.capitalize()] = valor_p(mannwhitneyu(com, sem).pvalue) if len(com) >= 3 and len(sem) >= 3 else "--"

    # H2 com o LIME discretizado
    e2 = princ_d[(princ_d.eixo == 2) & (princ_d.explicador == "LIME")].copy()
    e2["intra"] = e2.modelo_1.isin(ARVORES) & e2.modelo_2.isin(ARVORES)
    pb = e2.groupby(["base", "intra"]).spearman.mean().unstack().dropna() if len(e2) else pd.DataFrame()
    if True in pb.columns and False in pb.columns:
        mac["LDHDoisIntra"], mac["LDHDoisEntre"] = f(pb[True].mean()), f(pb[False].mean())
        mac["LDHDoisN"] = str(len(pb))
        mac["LDHDoisP"] = valor_p(wilcoxon(pb[True], pb[False]).pvalue) if len(pb) >= 6 else "--"
    # Fid+ do LIME discretizado contra a escolha aleatória e contra o SHAP
    if fm["Disc"] is not None:
        q = fm["Disc"][fm["Disc"].base.isin(validas)]
        pv = q.pivot_table(index=["base", "modelo"], columns="selecao", values="fid_mais")
        mac["LDFidMaisLIME"] = f(pv.LIME.mean())
        mac["LDFidMaisSHAP"] = f(pv.SHAP.mean())
        mac["LDFidMaisAleat"] = f(pv.aleatorio.mean())
        mac["LDFidFracLIMEMaisAleat"] = f(100 * (pv.LIME > pv.aleatorio).mean(), 0)
        mac["LDFidFracSHAPMaisLIME"] = f(100 * (pv.SHAP > pv.LIME).mean(), 0)
        mac["LDFidP"] = valor_p(wilcoxon(pv.SHAP, pv.LIME).pvalue) if len(pv) >= 6 else "--"
    return True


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
    coef_categoricas(conc, carac, mac)
    tab_jaccard_k(principal, mac)
    tab_cat_por_modelo(principal, carac, mac)
    fid_padrao(fid, carac, mac)
    xgb_lgbm(principal, mac)
    piso_excluidas(desemp, carac, mac)
    pa = ler_extra("mlp_parada_antecipada.csv")
    if pa is not None:
        mlp_parada(pa, desemp, mac)
    fidm = ler_extra("fid_mascara.csv")
    if fidm is not None:
        tab_fid_mascara(fidm, desemp, fid, mac)
    est = ler_extra("estabilidade.csv")
    if est is not None:
        tab_estabilidade(est, desemp, mac)
        h1_estabilidade(conc, desemp, est, mac)
    sens = ler_extra("sensibilidade_piso.csv")
    if sens is not None:
        tab_sensibilidade_piso(sens, mac)
    vif = ler_extra("colinearidade.csv")
    if vif is not None:
        tab_colinearidade(principal, carac, vif, mac)
    st = ler_extra("sensibilidade_tolerancia.csv")
    if st is not None:
        tab_sensibilidade_tolerancia(st, mac)
    hp = ler_extra("hiperparametros.csv")
    if hp is not None:
        apendice_hiperparametros(hp)
    if lime_discretizado(fid, principal, carac, mac):
        print("Comparação com o LIME discretizado: tabelas/latex/lime_disc.tex")
    apendice_fidelidade(fid, carac)
    apendice_eixo1(principal, carac)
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
    for k in ["HDoisSHAPIntra", "HDoisSHAPEntre", "EstabSHAPArvores", "FidMaisSHAP", "FidMaisLIME", "FidMaisAleat", "HUmEstabSL"]:
        if k in mac:
            mac[k + "EN"] = mac[k].replace("{,}", ".").replace("$-$", "$-$")
    linhas = [f"\\newcommand{{\\res{k}}}{{{v}}}" for k, v in mac.items()]
    escrever("numeros.tex", "\n".join(linhas) + "\n")
    print("Arquivos em", SAIDA)
    for k, v in mac.items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
