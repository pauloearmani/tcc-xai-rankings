"""
Configuração central do experimento (Cap. 3 da monografia).

Tudo que é ESCOLHA METODOLÓGICA fica aqui, num lugar só, para:
  1. ser fixado ANTES de rodar (exigência do Cap. 3: "espaços de busca fixados
     antes da execução e reportados integralmente");
  2. ser copiado para a monografia sem precisar caçar no código.

Os valores abaixo são os usados em todos os resultados da monografia. As análises
de sensibilidade (Cap. 4) variam o piso, a tolerância, o filtro de fidelidade e a
discretização do LIME a partir deles.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Pastas
# ---------------------------------------------------------------------------
# VARIANTE: vazio = experimento principal. "lime_disc" = resultados do
# lime_discretizado.py (LIME com discretização). Escolhida pela variável de
# ambiente TCC_VARIANTE, por exemplo:  TCC_VARIANTE=lime_disc python pipeline/analisar.py
VARIANTE = os.environ.get("TCC_VARIANTE", "")
_SUFIXO = f"_{VARIANTE}" if VARIANTE else ""

RAIZ = Path(__file__).resolve().parent.parent          # .../experimentos
PASTA_DADOS = RAIZ / "dados"                           # CSVs baixados
PASTA_RESULTADOS = RAIZ / f"resultados{_SUFIXO}"       # cache por base/modelo/seed
PASTA_TABELAS = RAIZ / f"tabelas{_SUFIXO}"             # saídas agregadas (.csv)
PASTA_FIGURAS = RAIZ / f"figuras{_SUFIXO}"             # saídas agregadas (.pdf/.png)

# ---------------------------------------------------------------------------
# Reprodutibilidade (Cap. 3, Seção 3.10)
# ---------------------------------------------------------------------------
SEMENTE_PARTICAO = 0                 # a divisão treino/val/teste é fixa
SEMENTE_BUSCA = 0                    # seed usada na busca de hiperparâmetros
SEMENTES = [0, 1, 2, 3, 4]           # 5 seeds: modelos estocásticos + LIME/KernelSHAP

# ---------------------------------------------------------------------------
# Particionamento (Cap. 3, Seção 3.3): treino / validação / teste estratificado
# ---------------------------------------------------------------------------
FRACAO_TREINO = 0.6
FRACAO_VALIDACAO = 0.2
FRACAO_TESTE = 0.2

# Bases muito grandes deixam o treino lento sem mudar a pergunta de pesquisa.
# Bases maiores são subamostradas de forma estratificada (None = base inteira).
MAX_INSTANCIAS = 20000

# ---------------------------------------------------------------------------
# Modelos e espaços de busca (Cap. 3, Seção 3.4) — Grid Search na validação
# Grades pequenas de propósito: o requisito é desempenho competitivo e
# comparável entre modelos, não o ótimo absoluto.
# ---------------------------------------------------------------------------
MODELOS = ["LR", "RF", "XGB", "LGBM", "MLP"]
# Siglas usadas nas tabelas e figuras da monografia (texto em português: RL = Regressão Logística)
ROTULOS = {"LR": "RL", "RF": "RF", "XGB": "XGB", "LGBM": "LGBM", "MLP": "MLP"}

GRADES = {
    "LR": {"C": [0.01, 0.1, 1.0, 10.0]},
    "RF": {"max_depth": [None, 10], "min_samples_leaf": [1, 5]},
    "XGB": {"max_depth": [3, 6], "learning_rate": [0.05, 0.2]},
    "LGBM": {"num_leaves": [15, 63], "learning_rate": [0.05, 0.2]},
    "MLP": {"hidden_layer_sizes": [(64,), (64, 32)], "alpha": [1e-4, 1e-2]},
}

# Métrica usada para escolher hiperparâmetros na validação
METRICA_SELECAO = "f1_macro"

# Critério de desempenho comparável (Cap. 3, Seção 3.4.1).
# Um modelo entra na análise de concordância da base se o seu F1 macro médio
# no teste estiver a no máximo TOLERANCIA_F1 do melhor modelo daquela base.
TOLERANCIA_F1 = 0.05                 # sensibilidade: 0,10 e sem tolerância
# Piso absoluto: base em que nenhum modelo passa disso sai do estudo.
PISO_F1 = 0.60                       # sensibilidade: 0,70 e 0,80

# ---------------------------------------------------------------------------
# Explicações (Cap. 3, Seção 3.5)
# ---------------------------------------------------------------------------
N_EXPLICAR = 100                     # instâncias do teste explicadas (mesmas p/ todos os modelos)
N_BACKGROUND_KERNEL = 10             # centróides k-means usados como fundo do KernelSHAP (MLP)
NSAMPLES_KERNEL = "auto"             # nº de coalizões do KernelSHAP ("auto" = 2*d + 2048)

LIME_NUM_SAMPLES = 5000              # vizinhos gerados por instância (padrão da biblioteca)
LIME_DISCRETIZAR = False             # False: pesos contínuos, comparáveis ao SHAP (variante discretizada: lime_discretizado.py)
LIME_KERNEL_WIDTH = None             # None = padrão da biblioteca: 0.75 * sqrt(nº de colunas)

# ---------------------------------------------------------------------------
# Concordância (Cap. 3, Seção 3.8)
# ---------------------------------------------------------------------------
KS_JACCARD = [3, 5, 10]

# ---------------------------------------------------------------------------
# Fidelidade (Cap. 3, Seção 3.6) — limiar de exclusão
# Para o LIME, usamos o R² do modelo substituto local (exp.score).
# O R² é registrado por instância; o filtro é aplicado na análise (analisar.py).
# ---------------------------------------------------------------------------
LIMIAR_FIDELIDADE_LIME_R2 = 0.5      # sensibilidade: análise sem o filtro
