"""Table-specific chart recipes for the gold dashboard.

Each recipe matches the shape of one gold table. Tables without a recipe fall back to a generic view.
"""

from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

SAMPLE_LIMIT = 20_000
EXCLUDED_METRICS = {"SEASON", "SEASON_YEAR", "RANK", "GAME_ID"}
DATE_COLUMNS = ["WINDOW_END_DATE", "GAME_DATE", "WEEK_END_DATE"]
NAME_COLUMNS = ["PLAYER_NAME", "TEAM_NAME"]


def metric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns worth plotting: no IDs, no internal metadata, no season keys."""
    return [
        c for c in df.select_dtypes("number").columns
        if not c.endswith("_ID") and not c.startswith("_") and c not in EXCLUDED_METRICS
    ]


def regular_season(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for the season type picked in the sidebar (set in session_state by app.py)."""
    season_type = st.session_state.get("season_type", "Regular Season")
    if "SEASON_TYPE" in df.columns:
        if season_type == "All":
            return df
        return df[df["SEASON_TYPE"] == season_type]
    return df


def sample(df: pd.DataFrame) -> pd.DataFrame:
    return df if len(df) <= SAMPLE_LIMIT else df.sample(SAMPLE_LIMIT, random_state=0)


def show(fig, key: str | None = None) -> None:
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch", key=key)


def top_bar(d: pd.DataFrame, name_col: str, metric: str, n: int, title: str) -> None:
    agg = d.groupby(name_col, observed=True)[metric].mean().dropna().nlargest(n).reset_index()
    fig = px.bar(agg, x=metric, y=name_col, orientation="h", title=title)
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=max(350, 26 * n))
    show(fig)


def pick_entity(df: pd.DataFrame, name_col: str, key: str) -> pd.DataFrame:
    names = sorted(df[name_col].dropna().astype(str).unique())
    default = names.index("LeBron James") if "LeBron James" in names else 0
    chosen = st.selectbox(f"{name_col}", names, index=default, key=key)
    return df[df[name_col].astype(str) == chosen]


def render_heatmap(df: pd.DataFrame, name_col: str, season_col: str, metric: str) -> None:
    """Average metric per entity and season, for the 25 entities with the most rows."""
    if not {name_col, season_col, metric} <= set(df.columns):
        return
    top = df[name_col].value_counts().nlargest(25).index
    pivot = (df[df[name_col].isin(top)]
             .groupby([name_col, season_col], observed=True)[metric].mean()
             .unstack(season_col))
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                    title=f"Average {metric} by {name_col} and season (top 25 by rows)")
    fig.update_layout(height=max(400, 22 * len(pivot)))
    show(fig)


def render_compare(df: pd.DataFrame, table: str, season: str | None = None) -> None:
    """Side-by-side comparison of 2-6 players or teams.

    df holds every season. The radar and bars use `season`; the trend chart uses all seasons.
    """
    all_seasons = df
    if season is not None and season != "All" and "SEASON" in df.columns:
        df = df[df["SEASON"].astype(str) == season]
    name_col = next((c for c in NAME_COLUMNS if c in df.columns), None)
    metrics = metric_columns(df)
    if name_col is None or not metrics:
        st.info("Comparison needs a player or team name column and numeric metrics.")
        return

    key = f"{table}-compare"
    names = sorted(df[name_col].dropna().astype(str).unique())
    most_rows = df[name_col].dropna().astype(str).value_counts().index[:2].tolist()
    chosen = st.multiselect("Players or teams (2 to 6)", names, default=most_rows,
                            max_selections=6, key=f"{key}-names")
    chosen_metrics = st.multiselect("Metrics", metrics, default=metrics[:5], key=f"{key}-metrics")
    if len(chosen) < 2 or not chosen_metrics:
        st.info("Pick at least two names and one metric.")
        return

    by_name = df.groupby(df[name_col].astype(str))[chosen_metrics].mean()
    # Percentile of each entity's average among all entities in this table (0-100)
    percentile = by_name.rank(pct=True).mul(100).loc[chosen]
    radar_df = percentile.reset_index().melt(id_vars=name_col, var_name="metric", value_name="percentile")
    bar_df = by_name.loc[chosen].reset_index().melt(id_vars=name_col, var_name="metric", value_name="average")

    col_radar, col_bars = st.columns(2)
    with col_radar:
        radar = px.line_polar(radar_df, r="percentile", theta="metric", color=name_col, line_close=True,
                              range_r=[0, 100], title="Percentile rank within this table")
        show(radar)
    with col_bars:
        bars = px.bar(bar_df, x=name_col, y="average", color=name_col, facet_col="metric", facet_col_wrap=3,
                      title="Average per metric (each panel has its own scale)")
        bars.update_yaxes(matches=None, showticklabels=True)
        bars.update_layout(showlegend=False, height=200 * ((len(chosen_metrics) + 2) // 3) + 120)
        show(bars)

    if name_col == "PLAYER_NAME" and "GAMES_PLAYED" in all_seasons.columns:
        picked = all_seasons[all_seasons[name_col].astype(str).isin(chosen)].assign(
            **{name_col: lambda d: d[name_col].astype(str)})
        career = picked.groupby(name_col, observed=True).agg(
            SEASONS_PLAYED=("SEASON", "nunique"), CAREER_GAMES=("GAMES_PLAYED", "sum")).reset_index()
        this_season = (df[df[name_col].astype(str).isin(chosen)]
                       .assign(**{name_col: lambda d: d[name_col].astype(str)})
                       .groupby(name_col, observed=True)["GAMES_PLAYED"].sum()
                       .rename("GAMES_THIS_SEASON").reset_index())
        games_table = career.merge(this_season, on=name_col, how="left")
        table_cols = [name_col, "SEASONS_PLAYED", "CAREER_GAMES"]
        if season != "All":
            table_cols.insert(1, "GAMES_THIS_SEASON")
        st.dataframe(games_table[table_cols], width="stretch", hide_index=True)
        st.caption("Seasons played and career games count regular-season rows across every season in the data.")

    date_col = next((c for c in DATE_COLUMNS if c in all_seasons.columns), None)
    if date_col or "SEASON" in all_seasons.columns:
        metric_ts = st.selectbox("Metric over time", chosen_metrics, key=f"{key}-ts")
        in_chosen = all_seasons[all_seasons[name_col].astype(str).isin(chosen)]
        if date_col:
            ts = in_chosen.dropna(subset=[date_col, metric_ts])
            fig = px.line(ts.sort_values(date_col), x=date_col, y=metric_ts, color=name_col,
                          title=f"{metric_ts} over time")
        else:
            # Season-level tables: average each name's metric within each season (traded players have one row per team)
            ts = in_chosen.groupby([name_col, "SEASON"], observed=True)[metric_ts].mean().reset_index()
            fig = px.line(ts.sort_values("SEASON"), x="SEASON", y=metric_ts, color=name_col, markers=True,
                          title=f"{metric_ts} by season, all seasons")
        show(fig)


def _league_averages(df: pd.DataFrame) -> None:
    d = regular_season(df).sort_values("SEASON")
    fig = px.line(d, x="SEASON", y=["PPG", "RPG", "APG"], markers=True,
                  title="League per-game averages by season (regular season)")
    show(fig)


def _player_season_totals(df: pd.DataFrame) -> None:
    d = regular_season(df)
    fig = px.scatter(sample(d), x="GAMES_PLAYED", y="PPG", hover_name="PLAYER_NAME",
                     title="Points per game vs games played (each point is a player-season)")
    show(fig)
    top_bar(d, "PLAYER_NAME", "PTS_TOTAL", 15, "Total points by player (top 15)")


def _player_report_cards(df: pd.DataFrame) -> None:
    """Share of players in the top 20% of the league for each stat, against a 20% benchmark."""
    d = regular_season(df)
    pct_cols = [c for c in d.columns if c.endswith("_PERCENTILE")]
    if not pct_cols:
        return
    share = pd.DataFrame({
        "stat": [c.removesuffix("_PERCENTILE") for c in pct_cols],
        "pct_top20": [(d[c].dropna() >= 80).mean() * 100 for c in pct_cols],
    })
    fig = px.bar(share, x="stat", y="pct_top20", title="Share of players in the league top 20%, by stat")
    fig.add_hline(y=20, line_dash="dash", annotation_text="Benchmark: 20%")
    fig.update_yaxes(title="% of players")
    show(fig)


def _league_leaders(df: pd.DataFrame) -> None:
    d = regular_season(df).sort_values(["STAT_CATEGORY", "RANK"])
    fig = px.bar(d, x="STAT_VALUE", y="PLAYER_NAME", facet_col="STAT_CATEGORY", facet_col_wrap=3,
                 facet_col_spacing=0.12, facet_row_spacing=0.1,
                 orientation="h", title="Season leaders by category (regular season)")
    fig.update_xaxes(matches=None, showticklabels=True)
    fig.update_yaxes(matches=None, showticklabels=True, automargin=True)
    rows = -(-d["STAT_CATEGORY"].nunique() // 3)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(height=380 * rows + 120, yaxis={"categoryorder": "total descending"})
    show(fig)


def _player_rolling(df: pd.DataFrame) -> None:
    d = pick_entity(df, "PLAYER_NAME", key="rolling-player").dropna(subset=["WINDOW_END_DATE"])
    fig = px.line(d.sort_values("WINDOW_END_DATE"), x="WINDOW_END_DATE", y="PTS_avg", color="WINDOW_SIZE",
                  title="Rolling points average by window size")
    show(fig)


def _team_rolling(df: pd.DataFrame) -> None:
    d = pick_entity(df, "TEAM_NAME", key="rolling-team").dropna(subset=["WINDOW_END_DATE"])
    fig = px.line(d.sort_values("WINDOW_END_DATE"), x="WINDOW_END_DATE", y="WIN_PCT", color="WINDOW_SIZE",
                  title="Rolling win pct by window size")
    show(fig)


RECIPES: dict[str, Callable[[pd.DataFrame], None]] = {
    "league_averages": _league_averages,
    "player_season_totals": _player_season_totals,
    "player_report_cards": _player_report_cards,
    "league_leaders": _league_leaders,
    "player_rolling_averages": _player_rolling,
    "team_rolling_averages": _team_rolling,
}


def _generic(df: pd.DataFrame, table: str) -> None:
    metrics = metric_columns(df)
    if not metrics:
        st.info("No numeric columns to chart.")
        return
    date_col = next((c for c in DATE_COLUMNS if c in df.columns), None)
    entity_col = next((c for c in NAME_COLUMNS if c in df.columns), None)
    metric = st.selectbox("Metric", metrics, index=0, key=f"{table}-metric")

    if date_col:
        trend = df.dropna(subset=[date_col, metric]).sort_values(date_col)
        if entity_col:
            top = trend.groupby(entity_col, observed=True)[metric].count().nlargest(8).index
            trend = trend[trend[entity_col].isin(top)]
        fig = px.line(sample(trend), x=date_col, y=metric, color=entity_col,
                      title=f"{metric} over time")
        show(fig)
    if entity_col:
        top_bar(df, entity_col, metric, 15, f"Average {metric} by {entity_col} (top 15)")
    if entity_col and "SEASON" in df.columns:
        render_heatmap(df, entity_col, "SEASON", metric)
    fig = px.histogram(df, x=metric, nbins=40, title=f"Distribution of {metric}")
    show(fig)


def render_charts(df: pd.DataFrame, table: str) -> None:
    short = table.removeprefix("gold_")
    recipe = RECIPES.get(short)
    if recipe is None:
        _generic(df, table)
    else:
        recipe(df)


def quality_panel(df: pd.DataFrame) -> None:
    """Missing-value chart plus automatic warnings for suspicious columns."""
    null_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing = null_pct[null_pct > 0].reset_index()
    missing.columns = ["column", "null_pct"]
    if missing.empty:
        st.success("No missing values in this table.")
    else:
        fig = px.bar(missing, x="null_pct", y="column", orientation="h",
                     title="Missing values by column (%)")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=max(300, 24 * len(missing)))
        show(fig)

    for col in df.columns:
        if col.endswith("_ABBREVIATION") and pd.api.types.is_numeric_dtype(df[col]):
            st.warning(f"`{col}` is numeric, so it probably holds team IDs rather than abbreviations.")
        if null_pct[col] > 20 and col not in {"PLAYER_NAME", "TEAM_NAME"}:
            st.warning(f"`{col}` is {null_pct[col]:.0f}% null.")
