# As features mais importantes para um modelo são as mesmas para outro?

Trabalho de Conclusão de Curso (Monografia II) em Ciência da Computação, Universidade Federal de Ouro Preto (DECOM/UFOP).

**Autor:** Paulo Eduardo Costalonga Armani
**Orientador:** Prof. Dr. Vander Luis de Souza Freitas

## Sobre o trabalho

Métodos de explicabilidade como SHAP e LIME atribuem a cada feature uma medida de importância para as predições de um modelo. Este trabalho investiga se os rankings de importância se mantêm quando o modelo muda, treinando cinco modelos de famílias diferentes (Regressão Logística, Random Forest, XGBoost, LightGBM e MLP) em 57 bases tabulares do OpenML e comparando os rankings com Spearman, Kendall e Jaccard@k.

Resultado principal: modelos da mesma família concordam sobre as features mais importantes, e modelos de famílias diferentes concordam bem menos, mesmo com desempenho preditivo comparável. O ranking de importância de um único modelo não deve ser lido como uma propriedade dos dados.

## Estrutura

```
experimentos/
  pipeline/    código do experimento (ver pipeline/README.md)
  tabelas/     resultados agregados (.csv) e tabelas LaTeX geradas
  figuras/     figuras do capítulo de resultados
monografia/    texto em LaTeX (abnTeX2) e PDF
```

## Como reproduzir

Requer Python 3.9 ou mais recente. No macOS, instale antes o `libomp` (`brew install libomp`), exigido pelo XGBoost e pelo LightGBM.

```bash
cd experimentos
python3 -m venv .venv-pipeline
source .venv-pipeline/bin/activate
pip install -r pipeline/requirements.txt

python pipeline/baixar_bases.py          # 14 bases da lista original
python pipeline/baixar_bases.py --cc18   # bases do OpenML-CC18 com até 60 features
python pipeline/rodar.py                 # treino, explicações e métricas (algumas horas)
python pipeline/analisar.py              # tabelas e figuras
python pipeline/analises_extras.py       # Fid+/Fid-, referência trivial, estabilidade, sensibilidade e VIF (~1 h)

# variante com o LIME discretizado (padrão da biblioteca), ~1 h
python pipeline/lime_discretizado.py
TCC_VARIANTE=lime_disc python pipeline/analisar.py
TCC_VARIANTE=lime_disc python pipeline/analises_extras.py

python pipeline/gerar_latex.py           # tabelas e números usados na monografia
```

Os resultados de cada base, modelo e semente são guardados em cache em `experimentos/resultados/`, então a execução pode ser interrompida e retomada.

Para compilar a monografia:

```bash
cd monografia
pdflatex Monografia.tex && bibtex Monografia && pdflatex Monografia.tex && pdflatex Monografia.tex
```

## Licença

Código sob licença MIT (ver `LICENSE`).
