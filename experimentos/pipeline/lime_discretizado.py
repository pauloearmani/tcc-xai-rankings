"""
LIME com discretização: repete o experimento trocando apenas a configuração do LIME.

Motivação: no experimento principal o LIME roda sem discretização e perturba as
colunas do one-hot como se fossem contínuas (valores fracionários que não são
nenhuma categoria). Aqui o LIME usa a configuração padrão da biblioteca:
  * discretize_continuous=True: as features numéricas são divididas em quartis e
    o modelo local usa indicadores "x está no mesmo quartil da instância";
  * as colunas do one-hot são declaradas como categóricas: o LIME sorteia 0/1 com a
    frequência observada no treino, em vez de valores fracionários.
Todo o resto é igual ao experimento principal: mesmas bases, partições, modelos
(retreinados com os mesmos hiperparâmetros e sementes), instâncias e SHAP.

Uso (de dentro de experimentos/):
    caffeinate -i python pipeline/lime_discretizado.py              # todas as bases
    python pipeline/lime_discretizado.py credit-g --seeds 0         # teste rápido
Depois, para obter as mesmas tabelas do experimento principal:
    TCC_VARIANTE=lime_disc python pipeline/analisar.py
    TCC_VARIANTE=lime_disc python pipeline/analises_extras.py

Saídas:
    resultados_lime_disc/<base>/<M>_s<seed>.pkl  (SHAP copiado do principal, LIME novo)
    tabelas_lime_disc/fid_cache/<base>.csv        (Fid+/Fid- da semente 0 com o LIME novo)
Cache por arquivo: dá para interromper (Ctrl+C) e rodar de novo que ele continua.
"""
import argparse
import json
import pickle
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

import config

if config.VARIANTE:
    sys.exit("Rode este script sem TCC_VARIANTE: ele lê o experimento principal.")

import analises_extras  # noqa: E402  (reaproveita a função de mascaramento)
import dados  # noqa: E402
import explicacoes  # noqa: E402
import modelos  # noqa: E402

ORIGEM = config.RAIZ / "resultados"
DESTINO = config.RAIZ / "resultados_lime_disc"
FID_ORIGEM = config.RAIZ / "tabelas" / "fid_cache"
FID_DESTINO = config.RAIZ / "tabelas_lime_disc" / "fid_cache"


def colunas_categoricas(base):
    """Índices das colunas do one-hot (features categóricas vêm depois das numéricas)."""
    n_num = base.caracterizacao["n_numericas"]
    return [c for g in base.grupos[n_num:] for c in g]


def fid_lime(modelo, base, X, pred, local):
    """Fid+ e Fid- com as k features de maior |peso| do LIME (mesmo cálculo do analises_extras)."""
    d = len(base.features)
    if d < 2:
        return None
    k = min(5, d - 1)
    medias = base.X_treino.mean(axis=0)
    idx = np.arange(len(pred))
    p0 = modelo.predict_proba(X)[idx, pred]
    L = np.abs(local)
    sel = [np.argsort(-L[i], kind="stable")[:k] for i in range(len(X))]
    fora = [np.setdiff1d(np.arange(d), sel[i]) for i in range(len(X))]
    X_sem = np.vstack([analises_extras.mascarar(X[i:i + 1], base.grupos, sel[i], medias) for i in range(len(X))])
    X_so = np.vstack([analises_extras.mascarar(X[i:i + 1], base.grupos, fora[i], medias) for i in range(len(X))])
    return k, float(np.mean(p0 - modelo.predict_proba(X_sem)[idx, pred])), \
        float(np.mean(p0 - modelo.predict_proba(X_so)[idx, pred]))


def rodar_base(nome, sementes):
    t0 = time.time()
    origem, destino = ORIGEM / nome, DESTINO / nome
    destino.mkdir(parents=True, exist_ok=True)
    for arq in origem.glob("*.json"):
        shutil.copy(arq, destino / arq.name)
    base = dados.carregar(nome)
    cat = colunas_categoricas(base)
    linhas_fid = []
    for nm in config.MODELOS:
        modelo_det = None
        for s in sementes:
            arq_o, arq_d = origem / f"{nm}_s{s}.pkl", destino / f"{nm}_s{s}.pkl"
            if not arq_o.exists() or arq_d.exists():
                continue
            with open(arq_o, "rb") as f:
                r = pickle.load(f)
            params = dict(r["params"])
            if "hidden_layer_sizes" in params:
                params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
            if nm in modelos.DETERMINISTICOS:
                if modelo_det is None:
                    modelo_det, _ = modelos.treinar_final(nm, params, 0, base)
                modelo = modelo_det
            else:
                modelo, _ = modelos.treinar_final(nm, params, s, base)
            X = base.X_teste[r["indices"]]
            pred = r["pred"]
            concord = float(np.mean(modelo.predict(X).astype(int) == pred))

            t = time.time()
            pesos, fid = explicacoes.explicar_lime(modelo, base, X, pred, s,
                                                   discretizar=True, colunas_categoricas=cat)
            local = explicacoes.agrupar(pesos, base.grupos)
            r["LIME"] = {"local": local, "global": np.abs(local).mean(axis=0)}
            r["fidelidade"]["LIME"] = fid
            r["tempos"]["LIME"] = time.time() - t
            r["lime_config"] = {"discretize_continuous": True, "categorical_features": "one-hot",
                                "concordancia_pred": concord}
            with open(arq_d, "wb") as f:
                pickle.dump(r, f)
            print(f"  {nm:5s} seed {s}: LIME {r['tempos']['LIME']:.1f}s  "
                  f"R2 mediano {np.median(fid['r2_local']):.2f}  predições iguais {100 * concord:.0f}%")

            if s == 0:
                res = fid_lime(modelo, base, X, pred, local)
                if res is not None:
                    k, fm, fn = res
                    linhas_fid.append({"base": nome, "modelo": nm, "selecao": "LIME", "k": k,
                                       "fid_mais": fm, "fid_menos": fn, "concordancia_pred": concord})

    # Fid: SHAP e escolha aleatória vêm do experimento principal; o LIME é o novo.
    FID_DESTINO.mkdir(parents=True, exist_ok=True)
    if linhas_fid and (FID_ORIGEM / f"{nome}.csv").exists():
        orig = pd.read_csv(FID_ORIGEM / f"{nome}.csv")
        orig = orig[orig.selecao != "LIME"]
        pd.concat([orig, pd.DataFrame(linhas_fid)], ignore_index=True).to_csv(
            FID_DESTINO / f"{nome}.csv", index=False)
        bl = FID_ORIGEM / f"{nome}_baseline.json"
        if bl.exists():
            shutil.copy(bl, FID_DESTINO / bl.name)
    print(f"=== {nome} concluída em {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=config.SEMENTES)
    a = ap.parse_args()
    bases = a.bases or sorted(p.name for p in ORIGEM.iterdir() if (p / "caracterizacao.json").exists())
    falhas = []
    for i, b in enumerate(bases, 1):
        print(f"\n[{i}/{len(bases)}] {b}")
        try:
            rodar_base(b, a.seeds)
        except KeyboardInterrupt:
            raise
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            falhas.append(b)
    if falhas:
        print("\nBases com erro (ver mensagens acima):", ", ".join(falhas))
    print("\nPróximo passo:\n  TCC_VARIANTE=lime_disc python pipeline/analisar.py\n"
          "  TCC_VARIANTE=lime_disc python pipeline/analises_extras.py")


if __name__ == "__main__":
    main()
