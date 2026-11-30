"""
Métricas de concordância entre rankings de importância (Cap. 3, Seção 3.8).

Recebem dois VETORES DE IMPORTÂNCIA (uma posição por feature original) e
comparam os rankings que eles induzem:
  - Spearman rho : correlação entre os postos, ranking completo
  - Kendall tau  : (pares concordantes - discordantes) / total de pares (tau-b, trata empates)
  - Jaccard@k    : |top-k(A) ∩ top-k(B)| / |top-k(A) ∪ top-k(B)|, ignora a ordem interna
"""
import numpy as np
from scipy.stats import kendalltau, spearmanr


def top_k(importancia, k):
    # ordenação estável: em caso de empate, vence a feature de menor índice
    return set(np.argsort(-np.asarray(importancia), kind="stable")[:k])


def jaccard_k(a, b, k):
    if k >= len(a):          # com k >= nº de features o top-k é tudo: Jaccard = 1 trivial
        return np.nan
    A, B = top_k(a, k), top_k(b, k)
    return len(A & B) / len(A | B)


def comparar(a, b, ks):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = {"spearman": spearmanr(a, b).statistic, "kendall": kendalltau(a, b).statistic}
    for k in ks:
        r[f"jaccard@{k}"] = jaccard_k(a, b, k)
    return r
