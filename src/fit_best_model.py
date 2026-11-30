"""Treino do LightGBM sobre resumos, o melhor modelo da comparação, com todas as vendas, para o notebook 06.

    python fit_best_model.py <raiz> <amostras.parquet> <linhas.npy> <saída.npy>

`amostras.parquet` traz, para cada leitura elegível, as 10 variáveis da venda, `mv_base` e `row`, o índice da leitura em
`linhas.npy` (as linhas da série dos últimos 20 jogos antes dela, como `sale_rows.npy`); várias leituras com
compradores diferentes podem apontar para a mesma série. A saída é o log do valor pago previsto.

O número de árvores é a mediana dos 5 grupos do notebook 02. As árvores são gravadas em
`data/interim/final_trees.json`, com os nomes das variáveis na ordem de entrada, para a página percorrê-las no
navegador. O treino roda em processo separado do notebook.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import CHANNELS, NUMERIC, POSITIONS, summaries

SEED = 7
PARAMETERS = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 50,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "seed": SEED, "num_threads": 0}


def static_matrix(frame: pd.DataFrame) -> np.ndarray:
    position = frame["position_group"].map({p: i for i, p in enumerate(POSITIONS)}).to_numpy(float)
    return np.column_stack([frame[NUMERIC].to_numpy(float), position])


def fit_and_predict(root: Path, samples: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    processed = root / "data" / "processed"
    sales = pd.read_parquet(processed / "sales.parquet")
    values = pd.read_parquet(processed / "match_series.parquet", columns=CHANNELS).to_numpy(float)
    runs = pd.read_parquet(processed / "evaluation" / "feature_runs.parquet")
    rounds = int(np.median(ast.literal_eval(runs.loc[runs["modelo"].eq("lightgbm_summaries"), "árvores"].iloc[0])))
    series_sales = summaries(values, np.load(processed / "sale_rows.npy"))
    names = NUMERIC + ["position_group"] + list(series_sales.columns)
    x = np.column_stack([static_matrix(sales), series_sales.to_numpy()])
    ratio = (sales["target"] - sales["mv_base"]).to_numpy()
    booster = lgb.train(PARAMETERS, lgb.Dataset(x, ratio, feature_name=names, categorical_feature=[len(NUMERIC)]), rounds)
    (root / "data" / "interim" / "final_trees.json").write_text(json.dumps(booster.dump_model()))
    series_samples = summaries(values, rows).to_numpy()[samples["row"].to_numpy()]
    prediction = booster.predict(np.column_stack([static_matrix(samples), series_samples]))
    print(f"lightgbm_summaries: {rounds} árvores com todas as vendas | {len(samples):,} previsões", flush=True)
    return prediction + samples["mv_base"].to_numpy()


if __name__ == "__main__":
    samples = pd.read_parquet(sys.argv[2])
    assert samples["mv_base"].notna().all(), "só leituras elegíveis, com valor de mercado"
    prediction = fit_and_predict(Path(sys.argv[1]), samples, np.load(sys.argv[3]))
    assert np.isfinite(prediction).all()
    np.save(sys.argv[4], prediction)
