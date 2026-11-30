"""
Executa o experimento completo (Cap. 3, Seção 3.1), base por base.

Uso (de dentro de experimentos/):
    python pipeline/rodar.py                          # todas as bases em dados/
    python pipeline/rodar.py credit-g diabetes        # só essas
    python pipeline/rodar.py --seeds 0 --modelos LR RF   # rodada rápida de teste

CACHE: cada (base, modelo, seed) vira um arquivo em resultados/<base>/.
Se o arquivo já existe, é pulado. Então dá para interromper (Ctrl+C) e rodar de
novo que ele continua de onde parou. Para refazer algo, apague o arquivo.
"""
import argparse
import json
import pickle
import sys
import time
import traceback

import config
import dados
import explicacoes
import modelos


def rodar_base(nome, lista_modelos, sementes):
    t0 = time.time()
    base = dados.carregar(nome)
    pasta = config.PASTA_RESULTADOS / nome
    pasta.mkdir(parents=True, exist_ok=True)
    with open(pasta / "caracterizacao.json", "w") as f:
        json.dump(base.caracterizacao, f, indent=2, ensure_ascii=False)
    with open(pasta / "features.json", "w") as f:
        json.dump({"features": base.features, "colunas": base.colunas}, f,
                  indent=2, ensure_ascii=False)
    c = base.caracterizacao
    print(f"\n=== {nome}: n={c['n_instancias']} d={c['n_features']} "
          f"(colunas={c['n_colunas_pos_onehot']}) classes={c['n_classes']}")

    for nm in lista_modelos:
        arq_busca = pasta / f"busca_{nm}.json"
        if arq_busca.exists():
            busca = json.loads(arq_busca.read_text())
        else:
            t = time.time()
            params, f1_val, hist = modelos.buscar_hiperparametros(nm, base)
            busca = {"melhores_params": params, "f1_val": f1_val,
                     "historico": hist, "tempo_s": time.time() - t}
            arq_busca.write_text(json.dumps(busca, indent=2, default=str))
        params = busca["melhores_params"]
        if "hidden_layer_sizes" in params:            # JSON transforma tupla em lista
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])

        modelo_det, desemp_det = None, None
        for s in sementes:
            arq = pasta / f"{nm}_s{s}.pkl"
            if arq.exists():
                continue
            t = time.time()
            if nm in modelos.DETERMINISTICOS:
                if modelo_det is None:
                    modelo_det, desemp_det = modelos.treinar_final(nm, params, 0, base)
                modelo, desemp = modelo_det, desemp_det
            else:
                modelo, desemp = modelos.treinar_final(nm, params, s, base)
            t_treino = time.time() - t
            exp = explicacoes.explicar_tudo(nm, modelo, base, s)
            exp["tempos"]["treino"] = t_treino
            exp.update({"base": nome, "modelo": nm, "semente": s,
                        "params": params, "desempenho": desemp})
            with open(arq, "wb") as f:
                pickle.dump(exp, f)
            tt = exp["tempos"]
            print(f"  {nm:5s} seed {s}: F1={desemp['f1_macro']:.3f}  "
                  f"treino {tt['treino']:.1f}s  SHAP {tt['SHAP']:.1f}s  LIME {tt['LIME']:.1f}s")
    print(f"=== {nome} concluída em {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=config.SEMENTES)
    ap.add_argument("--modelos", nargs="*", default=config.MODELOS)
    a = ap.parse_args()
    bases = a.bases or dados.listar_bases()
    if not bases:
        sys.exit("Nenhuma base em dados/. Rode antes: python pipeline/baixar_bases.py")
    falhas = []
    for b in bases:
        try:
            rodar_base(b, a.modelos, a.seeds)
        except KeyboardInterrupt:
            raise
        except Exception:  # noqa: BLE001  uma base com problema não derruba as outras
            traceback.print_exc()
            falhas.append(b)
    if falhas:
        print("\nBases com erro (ver mensagens acima):", ", ".join(falhas))


if __name__ == "__main__":
    main()
