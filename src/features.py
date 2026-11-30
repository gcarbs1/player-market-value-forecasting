"""Variáveis de uma venda numa data qualquer e janelas da série de jogos.

Usado pelos notebooks 01 a 06, para que as vendas e o explorável tenham exatamente as mesmas
definições. Tudo é lido estritamente antes da data *d*; o valor de mercado e o valor dos elencos e das ligas, antes de
*d* − `MV_LAG_DAYS`.

| nome | definição na data *d* |
|---|---|
| `age` | idade em anos |
| `position_group` | ataque (ATT), meio (MID) ou defesa (DEF) |
| `market_time` | a data como ano decimal (o momento do mercado) |
| `log_contract_days_known` | log de 1 + dias até o fim do contrato conhecido com o clube dono |
| `call_ups`, `call_ups_365` | convocações para qualquer seleção até *d* e nos 365 dias antes de *d* |
| `seller_squad_mv`, `buyer_squad_mv` | log de 1 + valor do elenco de quem vende e de quem compra |
| `seller_league_mv`, `buyer_league_mv` | log de 1 + valor da liga (soma dos elencos dos seus clubes) de quem vende e de quem compra |

A base do alvo em razão, `mv_base`, é o log do último valor de mercado do jogador publicado antes de *d* − 30; ela não
é uma entrada dos modelos. A janela é a dos últimos `WINDOW` = 20 jogos do jogador antes de *d*, pelos clubes em que
ele estava, e só existe com pelo menos 20 jogos antes de *d*. Uma leitura só é **elegível** quando o jogador
já tinha valor de mercado publicado antes do primeiro jogo da janela − 30 dias: assim o alvo e todos os pontos do canal
do valor de mercado estão definidos, sem preenchimento.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["minutes", "team_points", "mv"]
STATIC = ["age", "position_group", "market_time", "log_contract_days_known", "call_ups", "call_ups_365",
          "seller_squad_mv", "buyer_squad_mv", "seller_league_mv", "buyer_league_mv"]
NUMERIC = [c for c in STATIC if c != "position_group"]
POSITIONS = ["ATT", "DEF", "MID"]
POSITION_GROUPS = {"Defender": "DEF", "Midfield": "MID", "Attack": "ATT"}
WINDOW = 20
SUMMARY_STATS = ["mean", "std", "first", "last", "slope"]
MV_LAG_DAYS = 30
SQUAD_HORIZON_DAYS = 365
LABELS = {
    "minutes": "minutos disputados", "team_points": "pontos da equipe", "mv": "valor de mercado",
    "age": "idade", "position_group": "posição", "market_time": "momento do mercado",
    "log_contract_days_known": "contrato restante",
    "call_ups": "convocações", "call_ups_365": "convocações em 12 meses",
    "seller_squad_mv": "valor do elenco vendedor", "buyer_squad_mv": "valor do elenco comprador",
    "seller_league_mv": "valor da liga vendedora", "buyer_league_mv": "valor da liga compradora",
}


def as_of(dates, keys, table: pd.DataFrame, table_key: str, value: str) -> np.ndarray:
    """Último `value` de `table` para a chave, estritamente antes de cada data (NaN sem chave ou sem registro)."""

    query = pd.DataFrame({"date": pd.to_datetime(np.asarray(dates)), "key": np.asarray(keys, dtype=object)})
    query = query.dropna().reset_index()
    if query.empty:
        return np.full(len(dates), np.nan)
    right = table[[table_key, "date", value]].rename(columns={table_key: "key"}).dropna(subset=["key"])
    query["key"] = query["key"].astype(right["key"].dtype)
    found = pd.merge_asof(query.sort_values("date"), right.sort_values("date"), on="date", by="key",
                          direction="backward", allow_exact_matches=False)
    return found.set_index("index")[value].reindex(range(len(dates))).to_numpy(float)


class SaleFeatures:
    """Calcula as variáveis da venda e as janelas de qualquer jogador em qualquer data."""

    def __init__(self, series: pd.DataFrame, club_league: pd.DataFrame, call_ups: pd.DataFrame, owner: pd.DataFrame,
                 players: pd.DataFrame, market_values: pd.DataFrame, squad_value: pd.DataFrame,
                 league_value: pd.DataFrame) -> None:
        self.series = series.sort_values(["player_id", "kickoff", "game_id"], kind="mergesort").reset_index(drop=True)
        self.first_row = self.series.groupby("player_id").indices
        self.kickoffs = self.series["kickoff"].to_numpy()
        self.values = self.series[CHANNELS].to_numpy(float)
        self.club_league = club_league
        self.spell_rows, self.spell_league = club_league.groupby("club_id").indices, club_league["league_id"].to_numpy(object)
        self.spell_start, self.spell_end = club_league["start"].to_numpy(), club_league["end"].to_numpy()
        self.owner = owner.sort_values("arrival_date")
        self.players = players.drop_duplicates("player_id").set_index("player_id")
        calls = call_ups.sort_values(["player_id", "date"], kind="mergesort").reset_index(drop=True)
        self.call_rows, self.call_dates = calls.groupby("player_id").indices, calls["date"].to_numpy()
        mv = market_values.sort_values(["player_id", "date"], kind="mergesort").reset_index(drop=True)
        self.mv_rows, self.mv_dates = mv.groupby("player_id").indices, mv["date"].to_numpy()
        self.mv_logs = np.log(mv["market_value_eur"].to_numpy(float))
        self.squad_rows = squad_value.groupby("club_id").indices
        self.squad_days, self.squad_values = squad_value["day"].to_numpy(), squad_value["value"].to_numpy()
        self.league_rows = league_value.groupby("league_id").indices
        self.league_days, self.league_values = league_value["day"].to_numpy(), league_value["value"].to_numpy()

    @classmethod
    def load(cls, root: Path) -> "SaleFeatures":
        processed, raw = Path(root) / "data" / "processed", Path(root) / "data" / "raw"
        read = lambda name: pd.read_parquet(processed / f"{name}.parquet")
        players = pd.read_parquet(raw / "players.parquet")
        players["player_id"] = players["player_id"].astype("int64")
        return cls(read("match_series"), read("club_league"), read("call_ups"), read("owner"), players,
                   read("market_values"), read("squad_value"), read("league_value"))

    # Janelas -------------------------------------------------------------------------------------------------
    def window_rows(self, player_ids, dates) -> np.ndarray:
        """Linhas da série dos últimos `WINDOW` jogos antes de cada data, da mais antiga à mais recente."""

        player_ids, dates = np.asarray(player_ids), pd.to_datetime(np.asarray(dates)).to_numpy()
        rows = np.empty((len(player_ids), WINDOW), dtype=np.int32)
        for player_id, positions in pd.Series(np.arange(len(player_ids))).groupby(player_ids).indices.items():
            own = self.first_row[player_id]
            before = np.searchsorted(self.kickoffs[own], dates[positions], side="left")
            assert before.min() >= WINDOW, f"jogador {player_id} com menos de {WINDOW} jogos antes da data"
            rows[positions] = own[before[:, None] - WINDOW + np.arange(WINDOW)]
        return rows

    def eligible(self, player_ids, rows: np.ndarray) -> np.ndarray:
        """Leituras cujo jogador já tinha valor de mercado publicado antes do primeiro jogo da janela − 30 dias."""

        first_match = self.kickoffs[rows[:, 0]].astype("datetime64[D]")
        first_value = np.array([self.mv_dates[self.mv_rows[p][0]] if p in self.mv_rows else np.datetime64("NaT")
                                for p in np.asarray(player_ids)], dtype="datetime64[ns]").astype("datetime64[D]")
        cut = first_match - np.timedelta64(MV_LAG_DAYS, "D")
        return ~np.isnat(first_value) & (first_value < cut)

    def matches_before(self, player_ids, dates) -> np.ndarray:
        dates = pd.to_datetime(np.asarray(dates)).to_numpy()
        out = np.zeros(len(dates), dtype=int)
        for i, (player_id, d) in enumerate(zip(np.asarray(player_ids), dates)):
            own = self.first_row.get(player_id)
            if own is not None:
                out[i] = np.searchsorted(self.kickoffs[own], d, side="left")
        return out

    # Valor de mercado, elencos e ligas ---------------------------------------------------------------------
    def mv_base(self, player_ids, dates) -> np.ndarray:
        """Log do último valor de mercado publicado antes de d − 30 (NaN sem avaliação)."""

        cut = (pd.to_datetime(np.asarray(dates)) - pd.Timedelta(days=MV_LAG_DAYS)).to_numpy()
        out = np.full(len(cut), np.nan)
        for i, (player_id, c) in enumerate(zip(np.asarray(player_ids), cut)):
            rows = self.mv_rows.get(player_id)
            if rows is not None:
                k = np.searchsorted(self.mv_dates[rows], c, side="left")
                if k > 0:
                    out[i] = self.mv_logs[rows[k - 1]]
        return out

    def squad_mv(self, club_ids, dates) -> np.ndarray:
        """log(1 + valor do elenco) do clube em d − 30: o último degrau com dia de mudança antes do corte."""

        cut = (pd.to_datetime(np.asarray(dates)) - pd.Timedelta(days=MV_LAG_DAYS)).to_numpy()
        out = np.full(len(cut), np.nan)
        for i, (club, c) in enumerate(zip(np.asarray(club_ids, dtype="float64"), cut)):
            rows = self.squad_rows.get(int(club)) if np.isfinite(club) else None
            if rows is not None:
                k = np.searchsorted(self.squad_days[rows], c, side="left")
                out[i] = np.log1p(self.squad_values[rows[k - 1]]) if k > 0 else 0.0
        return out

    def league_of(self, club_ids, dates) -> np.ndarray:
        """Liga do clube em cada data: a do último período iniciado antes dela e ainda não encerrado (None sem liga)."""

        dates = pd.to_datetime(np.asarray(dates)).to_numpy()
        out = np.full(len(dates), None, dtype=object)
        for i, (club, d) in enumerate(zip(np.asarray(club_ids, dtype="float64"), dates)):
            rows = self.spell_rows.get(int(club)) if np.isfinite(club) else None
            if rows is not None:
                k = np.searchsorted(self.spell_start[rows], d, side="left")
                if k > 0 and d <= self.spell_end[rows[k - 1]]:
                    out[i] = self.spell_league[rows[k - 1]]
        return out

    def league_value_at(self, league_ids, cuts) -> np.ndarray:
        """log(1 + valor da liga): o último degrau com dia de mudança antes de cada data de corte (NaN sem liga)."""

        out = np.full(len(cuts), np.nan)
        for i, (league, c) in enumerate(zip(league_ids, pd.to_datetime(np.asarray(cuts)).to_numpy())):
            rows = self.league_rows.get(league)
            if rows is not None:
                k = np.searchsorted(self.league_days[rows], c, side="left")
                out[i] = np.log1p(self.league_values[rows[k - 1]]) if k > 0 else 0.0
        return out

    def league_mv(self, club_ids, dates) -> np.ndarray:
        """log(1 + valor da liga) em d − 30 da liga em que o clube estava em d − 30."""

        cuts = pd.to_datetime(np.asarray(dates)) - pd.Timedelta(days=MV_LAG_DAYS)
        return self.league_value_at(self.league_of(club_ids, cuts), cuts)

    # Lados da venda ------------------------------------------------------------------------------------------
    def call_ups_before(self, player_ids, dates) -> tuple[np.ndarray, np.ndarray]:
        dates = pd.to_datetime(np.asarray(dates)).to_numpy()
        total, recent = np.zeros(len(dates)), np.zeros(len(dates))
        year = np.timedelta64(365, "D")
        for i, (player_id, d) in enumerate(zip(np.asarray(player_ids), dates)):
            rows = self.call_rows.get(player_id)
            if rows is not None:
                own = self.call_dates[rows]
                total[i] = np.searchsorted(own, d, side="left")
                recent[i] = total[i] - np.searchsorted(own, d - year, side="left")
        return total, recent

    def player_side(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Tudo o que não depende do comprador, para cada linha (`player_id`, `date`)."""

        frame = frame.reset_index(drop=True)
        dates, ids = frame["date"], frame["player_id"].to_numpy()
        born = pd.to_datetime(frame["player_id"].map(self.players["birth_date"]), errors="coerce")
        query = frame[["player_id", "date"]].reset_index()
        found = pd.merge_asof(query.sort_values("date"), self.owner, left_on="date", right_on="arrival_date",
                              by="player_id", direction="backward", allow_exact_matches=False).set_index("index").sort_index()
        days = (found["owner_contract_until"] - dates).dt.days
        out = pd.DataFrame({
            "age": ((dates - born).dt.days / 365.25).to_numpy(),
            "position_group": frame["player_id"].map(self.players["player_position"]).map(POSITION_GROUPS).to_numpy(),
            "market_time": (dates.dt.year + (dates.dt.dayofyear - 1) / 365.25).to_numpy(),
            "log_contract_days_known": np.log1p(days.where(days > 0)).to_numpy(),
            "contract_until": found["owner_contract_until"].to_numpy(),
            "seller_club_id": found["owner_club_id"].to_numpy(float),
        })
        out["seller_league_id"] = self.league_of(out["seller_club_id"], dates)
        out["call_ups"], out["call_ups_365"] = self.call_ups_before(ids, dates)
        out["seller_squad_mv"] = self.squad_mv(out["seller_club_id"], dates)
        out["seller_league_mv"] = self.league_mv(out["seller_club_id"], dates)
        out["mv_base"] = self.mv_base(ids, dates)
        return out

    def buyer_side(self, dates, buyer_club) -> pd.DataFrame:
        """Valor do elenco e da liga de um clube comprador."""

        return pd.DataFrame({"buyer_squad_mv": self.squad_mv(buyer_club, dates),
                             "buyer_league_mv": self.league_mv(buyer_club, dates)})


def summaries(values: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    """Média, desvio, primeiro e último valor e inclinação no tempo de cada canal nos jogos da janela.

    Os resumos são arredondados em 6 casas, para que o desvio e a inclinação de uma janela constante sejam zero.
    """

    v = values[rows]
    position = np.arange(rows.shape[1]) - (rows.shape[1] - 1) / 2
    mean = v.mean(1)
    slope = (position[None, :, None] * (v - mean[:, None, :])).sum(1) / (position ** 2).sum()
    stats = {"mean": mean, "std": v.std(1), "first": v[:, 0], "last": v[:, -1], "slope": slope}
    return pd.DataFrame({f"{c}__{name}": stats[name][:, j].round(6) for j, c in enumerate(CHANNELS) for name in SUMMARY_STATS})
