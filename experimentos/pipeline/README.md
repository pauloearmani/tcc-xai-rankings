# Pipeline experimental da Monografia II

O código implementa o Cap. 3 (Materiais e Métodos) da monografia, seção por seção. Cada arquivo diz no topo qual seção ele implementa.

| Arquivo | O que faz | Seção do Cap. 3 |
|---|---|---|
| `config.py` | Todas as escolhas metodológicas num lugar só (seeds, grades, tamanhos, limiares) | toda |
| `baixar_bases.py` | Baixa as bases do OpenML para `dados/` | 3.2 |
| `dados.py` | Pré-processamento, divisão treino/val/teste, caracterização das bases | 3.2, 3.3 |
| `modelos.py` | 5 modelos + Grid Search na validação | 3.4 |
| `explicacoes.py` | SHAP, LIME, coeficientes e fidelidade | 3.5, 3.6 |
| `concordancia.py` | Spearman, Kendall, Jaccard@k | 3.8 |
| `rodar.py` | Executa tudo, base por base, com cache | 3.1 |
| `analisar.py` | Junta tudo em tabelas e figuras (eixos 1 e 2) | 3.7, 3.9 |
| `analises_extras.py` | Fid+/Fid-, referência trivial, estabilidade entre sementes e sensibilidade ao piso | 3.6, 3.9 |
| `gerar_latex.py` | Gera as tabelas e os números (macros `\res...`) incluídos na monografia | 3.10 |

## Como rodar no Mac

Tudo é executado de dentro da pasta `experimentos/`.

### 1. Ambiente (uma vez)

```bash
cd ~/Documents/Claude/Projects/TCC/experimentos
brew install libomp                  # XGBoost e LightGBM precisam disso no macOS
python3 --version                    # ideal: 3.10 ou mais nova
python3 -m venv .venv-pipeline
source .venv-pipeline/bin/activate
pip install -r pipeline/requirements.txt
```

Usei um ambiente novo (`.venv-pipeline`) porque o `.venv` antigo é Python 3.9 e não tem XGBoost/LightGBM.

### 2. Teste rápido (2 minutos, não precisa de internet)

```bash
python pipeline/baixar_bases.py --teste
python pipeline/rodar.py teste-wine --seeds 0
```

Se aparecer `=== teste-wine concluída`, o ambiente está pronto. Depois disso, apague `dados/teste-*` e `resultados/teste-*` para que essas bases não entrem nos resultados de verdade.

### 3. Bases reais

```bash
python pipeline/baixar_bases.py
```

O script avisa quais nomes falharam no OpenML. Esses precisam ser conferidos no site.

### 4. Fatia vertical (meta desta semana): 3 bases, todas as seeds

```bash
python pipeline/rodar.py credit-g diabetes wdbc
python pipeline/analisar.py
```

### 5. Todas as bases

```bash
caffeinate -i python pipeline/rodar.py
python pipeline/analisar.py
```

`caffeinate -i` impede o Mac de dormir no meio da execução. Se precisar interromper (Ctrl+C), é só rodar o mesmo comando de novo: o que já terminou fica salvo em `resultados/` e é pulado.

## O que sai

- `resultados/<base>/`: o cache bruto. Há um `.pkl` por (modelo, seed), mais a busca de hiperparâmetros e a caracterização da base.
- `tabelas/*.csv`: o que vai para o Cap. 4.
- `figuras/*.pdf`: as figuras do Cap. 4. Elas entram direto no LaTeX com `\includegraphics`.

## Decisões de implementação que precisam aparecer no texto

1. **Mesma matriz pré-processada para todos os modelos.** As numéricas são padronizadas (z-score) e as categóricas passam por one-hot. Para árvores a padronização não muda nada, e assim SHAP e LIME veem as mesmas colunas em todos os modelos.
2. **Feature categórica = soma das suas colunas one-hot**, antes de tirar o valor absoluto. Para o SHAP isso é exato, por causa da aditividade.
3. **Sempre se explica a classe predita** de cada instância.
4. **Importância global = média de |atribuição|** sobre 100 instâncias do teste. São as mesmas 100 instâncias para todos os modelos.
5. **Hiperparâmetros**: Grid Search escolhido pelo F1 macro na validação, com a seed 0. Depois, cada modelo é retreinado com as 5 seeds. A LR é determinística e é treinada uma vez só, mas o LIME dela roda com as 5 seeds.
6. **SHAP do MLP = KernelSHAP**, com 10 centróides k-means como fundo. O MLP do scikit-learn não tem explicador específico na biblioteca SHAP.
7. **Espaço de saída do SHAP**: margem (log-odds) para XGB, LGBM e LR; probabilidade para RF e MLP. Isso afeta magnitudes e precisa ser declarado como limitação.
8. **Fidelidade do LIME**: R² do substituto local (`exp.score`) e |f(x) − g(x)|. Responde diretamente ao comentário 4 da banca ("de onde vem a probabilidade?").
