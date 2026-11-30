# Previsão do valor de transferência no futebol

Projeto da disciplina SCC5977 – Aprendizado de Máquina para Séries Temporais (ICMC-USP, 2026).

## Estrutura

```
.
├── notebooks/                 análise, na ordem de execução
│   ├── 00-data_collection     coleta no Transfermarkt (partidas, transferências, valor de mercado)
│   ├── 01-data_preparation    série de partidas, convocações, transferências, valor dos elencos e das ligas, janelas e grupos de validação
│   ├── 02-feature_based_models  referências, LightGBM sem série e LightGBM sobre resumos da série
│   ├── 03-deep_models         InceptionTime e Transformer por trechos
│   ├── 04-model_comparison    comparação dos modelos, intervalos bootstrap, segmentos e corte temporal
│   ├── 05-best_model          desenho e ablação do melhor modelo
│   └── 06-site_export         modelo final, exemplos e dados da aplicação interativa
├── src/                       módulos usados pelos notebooks
│   ├── features.py            variáveis da transferência, janela de partidas, regra de elegibilidade e resumos
│   ├── networks.py            redes neurais (InceptionTime e Transformer por trechos)
│   └── fit_best_model.py      treino do LightGBM sobre resumos com todas as transferências e previsões do modelo final
├── viz/                       figuras (N_NN_nome.png, N = número do notebook), as mesmas do artigo
├── overleaf/                  artigo em LaTeX (main.tex, seções, figuras e main.pdf)
├── index.html, html/          aplicação interativa: o modelo roda no navegador a partir de html/data/
├── data/                      raw/, interim/ e processed/ (gerados pelos notebooks, fora do git)
└── requirements.txt           dependências do ambiente Python
```

As figuras são geradas pelos notebooks em `viz/`; `overleaf/sync_figures.sh`
copia-as para `overleaf/figures/`, usada pelo LaTeX.
