"""Story-driven chapters for the gold dashboard.

Each chapter answers one question in order: the league, teams, players, form over time,
head-to-head comparisons, and finally whether the data itself can be trusted.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

from charts import quality_panel, render_charts, render_compare, render_heatmap, show

REGULAR = "Regular Season"

CHAPTERS = [
    "1. The league",
    "2. Teams",
    "3. Players",
    "4. Form over time",
    "5. Head to head",
    "6. Data health",
]

CHAPTER_QUESTIONS = {
    CHAPTERS[0]: "Is scoring going up or down across the league, and how does the playoff game compare?",
    CHAPTERS[1]: "Which teams improved, who is winning close games, and how do teams compare with the league average?",
    CHAPTERS[2]: "Which players changed the most, and where do they sit against the league median?",
    CHAPTERS[3]: "Who is playing well right now, measured over rolling game windows?",
    CHAPTERS[4]: "How do specific players or teams stack up side by side?",
    CHAPTERS[5]: "Can this data be trusted, and what does each table hold?",
}


def regular_season(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for the season type picked in the sidebar (set in session_state by app.py)."""
    season_type = st.session_state.get("season_type", REGULAR)
    if "SEASON_TYPE" in df.columns:
        if season_type == "All":
            return df
        return df[df["SEASON_TYPE"] == season_type]
    return df


def season_rows(df: pd.DataFrame, season: str) -> pd.DataFrame:
    if season == "All":
        return regular_season(df)
    return regular_season(df[df["SEASON"].astype(str) == season])


def previous_season(df: pd.DataFrame, season: str) -> str | None:
    if season == "All":
        return None
    seasons = sorted(df["SEASON"].dropna().astype(str).unique())
    if season not in seasons or seasons.index(season) == 0:
        return None
    return seasons[seasons.index(season) - 1]


def seasons_back(df: pd.DataFrame, season: str, n: int) -> str | None:
    """Season n steps before the given one, or None if the data doesn't go back that far."""
    if season == "All":
        return None
    seasons = sorted(df["SEASON"].dropna().astype(str).unique())
    if season not in seasons or seasons.index(season) - n < 0:
        return None
    return seasons[seasons.index(season) - n]


PLAYER_METRICS = ["PPG", "RPG", "APG", "SPG", "BPG", "TOPG", "FG_PCT", "FG3_PCT", "FT_PCT"]
ADVANCED_METRICS = ["TS_PCT", "EFG_PCT", "AST_TO", "PTS_PER_FGA"]
TEAM_METRICS = ["WIN_PCT", "PPG", "RPG", "APG", "SPG", "BPG", "TOPG", "FG_PCT", "FG3_PCT", "FT_PCT"]


def movers_chart(m: pd.DataFrame, label: str, value: str, title: str) -> None:
    """Biggest risers and fallers, one bar each, colored by direction."""
    picks = pd.concat([m.nlargest(5, value), m.nsmallest(5, value)]).drop_duplicates(label)
    fig = px.bar(picks, x=value, y=label, orientation="h", color=value,
                 color_continuous_scale="RdBu", color_continuous_midpoint=0, title=title)
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False, height=420)
    show(fig)


def chapter_league(load: Callable[[str], pd.DataFrame], season: str) -> None:
    st.header("The league")
    averages = regular_season(load("gold_league_averages")).sort_values("SEASON")
    
    if season == "All":
        # For "All" seasons, show aggregate stats
        this_season = averages.groupby(averages["SEASON_TYPE"], observed=True)[["PPG", "RPG", "APG"]].mean()
        if this_season.empty:
            st.info("No league averages for this season type.")
            return
        
        st.info("**Showing aggregated statistics across all seasons**")
        for idx, (season_type, row) in enumerate(this_season.iterrows()):
            cols = st.columns(3)
            for col, stat in zip(cols, ["PPG", "RPG", "APG"]):
                col.metric(f"{stat} per player ({season_type})", f"{row[stat]:.1f}")
        
        render_charts(averages, "gold_league_averages")
    else:
        this_season = averages[averages["SEASON"].astype(str) == season]
        if averages.empty or this_season.empty:
            st.info("No league averages for this season and season type.")
            return

        first = averages["SEASON"].iloc[0]
        base = averages.iloc[0]
        now = this_season.iloc[0]
        cols = st.columns(3)
        for col, stat in zip(cols, ["PPG", "RPG", "APG"]):
            col.metric(f"{stat} per player, {season}", f"{now[stat]:.1f}", f"{now[stat] - base[stat]:+.1f} since {first}")
        st.caption(
            f"Scoring moved from {base['PPG']:.1f} to {now['PPG']:.1f} points per player per game "
            f"between {first} and {season}. Benchmark: the first season in the data ({first}) is the baseline "
            f"for the change figures above."
        )
        three = [s for s in [seasons_back(averages, season, 2), previous_season(averages, season), season] if s]
        if len(three) > 1:
            with st.expander("Three-season comparison"):
                st.caption(
                    "League averages per player per game for each season. Benchmark: the oldest season shown; "
                    "each row is compared with it."
                )
                trio = averages[averages["SEASON"].astype(str).isin(three)][["SEASON", "PPG", "RPG", "APG", "FG_PCT"]]
                st.dataframe(trio.round(3), width="stretch", hide_index=True)

        render_charts(averages, "gold_league_averages")

        with st.expander("Regular season vs playoffs"):
            st.caption(
                "Benchmark: the regular-season line. Each season's playoff value shows how per-player production "
                "shifts in the postseason."
            )
            all_league = load("gold_league_averages")
            both_types = all_league[all_league["SEASON_TYPE"].isin([REGULAR, "Playoffs"])]
            if not both_types.empty:
                chart = both_types.melt(id_vars=["SEASON", "SEASON_TYPE"], value_vars=["PPG", "RPG", "APG"],
                                        var_name="stat", value_name="value").sort_values("SEASON")
                fig = px.line(chart, x="SEASON", y="value", color="SEASON_TYPE", facet_col="stat", markers=True,
                              title="League averages per player per game: regular season vs playoffs")
                fig.update_yaxes(matches=None, showticklabels=True)
                show(fig)

        st.subheader(f"Season leaders, {season}")
        render_charts(season_rows(load("gold_league_leaders"), season), "gold_league_leaders")


def chapter_teams(load: Callable[[str], pd.DataFrame], season: str) -> None:
    st.header("Teams")
    summary = regular_season(load("gold_team_season_summary"))
    
    if season == "All":
        # For "All" seasons, show aggregate stats
        this_season = summary
        if this_season.empty:
            st.info("No team data for this season type.")
            return
        
        st.info("**Showing aggregated statistics across all seasons**")
        career = this_season.groupby("TEAM_NAME", observed=True).agg(
            SEASONS=("SEASON", "nunique"), WINS=("WINS", "sum"), LOSSES=("LOSSES", "sum"),
            PPG=("PPG", "mean")).reset_index()
        career["WIN_PCT"] = (career["WINS"] / (career["WINS"] + career["LOSSES"])).round(3)
        st.subheader("Career records (regular season)")
        st.dataframe(career.sort_values("WIN_PCT", ascending=False).round(3), width="stretch", hide_index=True)
        
        render_heatmap(this_season, "TEAM_NAME", "SEASON", "WIN_PCT")
        return
    
    # Specific season analysis (not "All")
    this_season = summary[summary["SEASON"].astype(str) == season]
    prev = previous_season(summary, season)
    if this_season.empty:
        st.info("No team data for this season and season type.")
        return

    m = pd.DataFrame()
    if prev:
        old = summary[summary["SEASON"].astype(str) == prev][["TEAM_NAME", "WIN_PCT"]]
        m = this_season[["TEAM_NAME", "WIN_PCT"]].merge(old, on="TEAM_NAME", suffixes=("", "_prev"))
        m["change"] = m["WIN_PCT"] - m["WIN_PCT_prev"]

    if not m.empty:
        improved = int((m["change"] > 0).sum())
        declined = int((m["change"] < 0).sum())
        cols = st.columns(3)
        cols[0].metric("Teams that improved", f"{improved} of {len(m)}")
        cols[1].metric("Teams that declined", f"{declined} of {len(m)}")
        cols[2].metric("Median change in win pct", f"{m['change'].median():+.3f}")
        st.caption(
            f"Benchmark: a .500 win pct (half the games won) is the break-even line. "
            f"Improvement is measured against {prev}."
        )
        movers_chart(m, "TEAM_NAME", "change", f"Biggest win pct swings, {season} vs {prev}")
        back_t = seasons_back(summary, season, 2)
        if back_t:
            old_back = summary[summary["SEASON"].astype(str) == back_t][["TEAM_NAME", "WIN_PCT"]]
            mb = this_season[["TEAM_NAME", "WIN_PCT"]].merge(old_back, on="TEAM_NAME", suffixes=("", "_back"))
            improved_back = int((mb["WIN_PCT"] > mb["WIN_PCT_back"]).sum())
            st.caption(f"Compared with two seasons back ({back_t}): {improved_back} of {len(mb)} teams have a "
                       f"higher win pct now.")

    with st.expander(f"All teams, {season} vs {prev or 'previous'}"):
        if prev and not m.empty:
            ranked = m.sort_values("WIN_PCT", ascending=False)
            bars = ranked.melt(id_vars="TEAM_NAME", value_vars=["WIN_PCT_prev", "WIN_PCT"],
                               var_name="season", value_name="win_pct")
            bars["season"] = bars["season"].map({"WIN_PCT_prev": prev, "WIN_PCT": season})
            fig = px.bar(bars, x="TEAM_NAME", y="win_pct", color="season", barmode="group",
                         title="Win pct for every team (benchmark line: .500)")
            fig.add_hline(y=0.5, line_dash="dash", annotation_text="Benchmark .500 (break-even)")
            fig.update_layout(xaxis_tickangle=-60, height=480, xaxis_title="", yaxis_title="Win pct")
            show(fig)

    with st.expander(f"Every team vs the league average, {season}"):
        st.caption(
            "Benchmark: the average across all teams this season. Each bar is how far a team sits above (blue) "
            "or below (red) that average."
        )
        team_stats = ["WIN_PCT", "PPG", "RPG", "APG", "FG_PCT", "FG3_PCT"]
        stat = st.selectbox("Team stat", team_stats, key="team-benchmark-stat")
        bench = float(this_season[stat].mean())
        gaps = this_season[["TEAM_NAME", stat]].dropna().assign(gap=lambda d: d[stat] - bench).sort_values("gap")
        cols = st.columns(2)
        cols[0].metric(f"Teams above the {stat} average", f"{int((gaps['gap'] > 0).sum())} of {len(gaps)}")
        cols[1].metric("League average", f"{bench:.3f}")
        fig = px.bar(gaps, x="gap", y="TEAM_NAME", orientation="h", color="gap", color_continuous_scale="RdBu",
                     color_continuous_midpoint=0, title=f"{stat}: each team vs the league average")
        fig.update_layout(height=max(400, 24 * len(gaps)), coloraxis_showscale=False,
                          yaxis={"categoryorder": "total ascending"}, xaxis_title=f"Difference from {bench:.3f}")
        show(fig)

    with st.expander(f"Scoring vs winning, {season}"):
        st.caption(
            "Each dot is a team. The dashed line is the league-average points per game for this season: "
            "teams to its right score more than the typical team."
        )
        fig = px.scatter(this_season, x="PPG", y="WIN_PCT", hover_name="TEAM_NAME", color="FG_PCT",
                         color_continuous_scale="Blues", title="Points per game vs win pct, all teams")
        fig.add_vline(x=float(this_season["PPG"].mean()), line_dash="dash",
                      annotation_text="League average PPG")
        fig.add_hline(y=0.5, line_dash="dot", annotation_text=".500 benchmark")
        fig.update_layout(yaxis_title="Win pct", xaxis_title="Points per game")
        show(fig)

    games = regular_season(load("gold_team_game_summary"))
    games = games[games["SEASON_YEAR"].astype(str) == season]
    if not games.empty:
        with st.expander(f"Game margins, {season}"):
            st.caption(
                "Benchmark: the league share of games decided by 5 points or fewer (close games). "
                "Blowouts are margins of 15+ points. A margin of 0 is the break-even line in the histogram."
            )
            g = games.assign(close=games["PLUS_MINUS"].abs() <= 5, blowout=games["PLUS_MINUS"].abs() >= 15)
            league_close = float(g["close"].mean() * 100)
            league_blowout = float(g["blowout"].mean() * 100)
            cols = st.columns(2)
            cols[0].metric("League share of close games", f"{league_close:.0f}%")
            cols[1].metric("League share of blowouts", f"{league_blowout:.0f}%")

            per = (g.groupby("TEAM_NAME", observed=True).agg(games=("PLUS_MINUS", "size"), close=("close", "mean"),
                                              blowout=("blowout", "mean"), margin=("PLUS_MINUS", "mean"))
                   .reset_index())
            per = per[per["games"] >= 10].copy()
            per["close"] *= 100
            per["blowout"] *= 100
            fig = px.bar(per.sort_values("close", ascending=False), x="TEAM_NAME", y="close",
                         title="Share of games decided by 5 points or fewer, by team")
            fig.add_hline(y=league_close, line_dash="dash", annotation_text=f"Benchmark {league_close:.0f}%")
            fig.update_layout(xaxis_tickangle=-60, yaxis_title="% of games", xaxis_title="")
            show(fig)

            fig = px.scatter(per, x="blowout", y="margin", hover_name="TEAM_NAME",
                             title="Blowout share vs average margin, by team")
            fig.add_hline(y=0, line_dash="dash", annotation_text="Benchmark: even margin")
            fig.update_layout(xaxis_title="% of games decided by 15+ points", yaxis_title="Average margin")
            show(fig)

            fig = px.histogram(g, x="PLUS_MINUS", nbins=40, title=f"Game margins, all teams, {season}")
            fig.add_vline(x=0, line_dash="dash", annotation_text="Benchmark: 0")
            fig.update_layout(xaxis_title="Points margin (team score minus opponent)", yaxis_title="Team games")
            show(fig)

    with st.expander(f"Stat explorer: teams, {season} vs {prev or 'previous'}"):
        st.caption(
            "Benchmark: the average across all teams. Blue in the heatmap means above the league average, "
            "red below. The bar chart shows how the league-wide average moved since the previous season."
        )
        if prev:
            prev_t = summary[summary["SEASON"].astype(str) == prev]
            changes = []
            for s in TEAM_METRICS:
                old_avg = float(prev_t[s].mean())
                new_avg = float(this_season[s].mean())
                changes.append({"stat": s, "pct_change": (new_avg - old_avg) / abs(old_avg) * 100 if old_avg else None})
            fig = px.bar(pd.DataFrame(changes).dropna(), x="stat", y="pct_change", color="pct_change",
                         color_continuous_scale="RdBu", color_continuous_midpoint=0,
                         title=f"Change in the league-wide average, {season} vs {prev} (%)")
            fig.add_hline(y=0, line_dash="dash", annotation_text="Benchmark: no change")
            fig.update_layout(coloraxis_showscale=False, yaxis_title="% change")
            show(fig)

        base_t = this_season.set_index("TEAM_NAME")[TEAM_METRICS].dropna()
        if not base_t.empty:
            z_t = (base_t - base_t.mean()) / base_t.std()
            order = this_season.set_index("TEAM_NAME").loc[base_t.index].sort_values("WIN_PCT", ascending=False).index
            fig = px.imshow(z_t.loc[order], color_continuous_scale="RdBu", color_continuous_midpoint=0, aspect="auto",
                            title="Every team vs the league average (in standard deviations)")
            fig.update_layout(height=max(500, 24 * len(order)))
            show(fig)

    with st.expander("Win pct across seasons"):
        st.caption("Average win pct for the 25 teams with the most games in the data.")
        render_heatmap(summary, "TEAM_NAME", "SEASON", "WIN_PCT")


def chapter_players(load: Callable[[str], pd.DataFrame], season: str) -> None:
    st.header("Players")
    all_totals = load("gold_player_season_totals")
    rates = load("gold_player_season_rates")
    
    prev = None
    if season == "All":
        # For "All" seasons, show aggregate stats
        totals = regular_season(all_totals)
        if totals.empty:
            st.info("No player data for this season type.")
            return
        
        st.info("**Showing aggregated statistics across all seasons**")
        career = totals.groupby("PLAYER_NAME", observed=True).agg(
            SEASONS_PLAYED=("SEASON", "nunique"), CAREER_GAMES=("GAMES_PLAYED", "sum"),
            PTS=("PTS_TOTAL", "sum"), REB=("REB_TOTAL", "sum"), AST=("AST_TOTAL", "sum")).reset_index()
        career = career[career["CAREER_GAMES"] >= 100].copy()
        career["PPG"] = (career["PTS"] / career["CAREER_GAMES"]).round(1)
        career["RPG"] = (career["REB"] / career["CAREER_GAMES"]).round(1)
        career["APG"] = (career["AST"] / career["CAREER_GAMES"]).round(1)
        st.subheader("Career leaders (regular season, 100+ career games)")
        st.dataframe(career.nlargest(25, "PTS")[["PLAYER_NAME", "SEASONS_PLAYED", "CAREER_GAMES", "PTS", "PPG", "RPG", "APG"]],
                     width="stretch", hide_index=True)
        
        top = career.nlargest(15, "PTS")
        show(px.bar(top.sort_values("PTS"), x="PTS", y="PLAYER_NAME", orientation="h",
                    title="Career regular-season points, top 15"))
        trend = (regular_season(rates).groupby("SEASON", observed=True)["PPG"]
                 .agg(median="median", top_quartile=lambda s: s.quantile(0.75)).reset_index().sort_values("SEASON"))
        show(px.line(trend.melt(id_vars="SEASON", var_name="series", value_name="PPG"),
                     x="SEASON", y="PPG", color="series", markers=True,
                     title="Points per game by season: league median vs top quartile (20+ games)"))

    else:
        totals = season_rows(all_totals, season)
        prev = previous_season(regular_season(all_totals), season)

        m = pd.DataFrame()
        if prev and not totals.empty:
            def per_player(d: pd.DataFrame) -> pd.DataFrame:
                # Traded players appear once per team, so combine their rows
                return (d.dropna(subset=["PPG"]).groupby("PLAYER_NAME", observed=True)
                        .agg(PPG=("PPG", "mean"), GAMES=("GAMES_PLAYED", "sum")).reset_index())

            cur = per_player(totals)
            old = per_player(season_rows(all_totals, prev))
            m = cur.merge(old, on="PLAYER_NAME", suffixes=("", "_prev"))
            m = m[(m["GAMES"] >= 20) & (m["GAMES_prev"] >= 20)].copy()
            m["change"] = m["PPG"] - m["PPG_prev"]

        league = regular_season(load("gold_league_averages"))
        league_now = league[league["SEASON"].astype(str) == season]
        league_prev = league[league["SEASON"].astype(str) == prev] if prev else league.iloc[0:0]

        if not m.empty:
            cols = st.columns(3)
            cols[0].metric("Players compared (20+ games both seasons)", f"{len(m):,}")
            cols[1].metric("Players who scored more", f"{int((m['change'] > 0).sum()):,} of {len(m):,}")
            cols[2].metric("Median change in points per game", f"{m['change'].median():+.1f}")
            st.caption(
                f"Benchmark: the league average points per player per game. "
                f"Changes are measured against {prev}, for players with 20+ games in both seasons."
            )

        if not league_now.empty and not league_prev.empty:
            st.caption(
                f"League average points per player per game: {league_prev['PPG'].iloc[0]:.1f} in {prev}, "
                f"{league_now['PPG'].iloc[0]:.1f} in {season}."
            )

        if not m.empty:
            st.subheader(f"Biggest scoring changes, {season} vs {prev}")
            movers_chart(m, "PLAYER_NAME", "change", f"Change in points per game, {season} vs {prev}")

            with st.expander(f"Every player, {prev} vs {season}"):
                st.caption(
                    "Each dot is a player. Dots above the dashed diagonal scored more this season; "
                    "dots below scored less. The diagonal is the no-change benchmark."
                )
                fig = px.scatter(m, x="PPG_prev", y="PPG", hover_name="PLAYER_NAME",
                                 title=f"Points per game: {prev} (x) vs {season} (y)")
                lo = float(min(m["PPG_prev"].min(), m["PPG"].min()))
                hi = float(max(m["PPG_prev"].max(), m["PPG"].max()))
                fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="No change (benchmark)",
                                line=dict(dash="dash"))
                fig.update_layout(xaxis_title=f"PPG {prev}", yaxis_title=f"PPG {season}")
                show(fig)

        render_charts(totals, "gold_player_season_totals")

        three_seasons = [s for s in [seasons_back(regular_season(all_totals), season, 2), prev, season] if s]
        if len(three_seasons) > 1:
            with st.expander("League median player, three seasons"):
                st.caption(
                    "Median of each stat across players with 20+ games, season by season. "
                    "Benchmark: the oldest season shown."
                )
                rows = []
                for s in three_seasons:
                    p = season_rows(rates, s)
                    if not p.empty:
                        rows.append({"SEASON": s, **{k: round(float(p[k].median()), 3) for k in PLAYER_METRICS}})
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with st.expander(f"Player stat explorer, {season} vs {prev or 'previous'}"):
            st.caption(
                "Benchmark: the league median player (20+ games). The top-quartile line is the 75th percentile. "
                "Advanced metrics: TS% (true shooting, scoring efficiency including free throws), eFG% (field-goal "
                "accuracy with the 3-pointer bonus), AST/TO (assists per turnover), PTS/FGA (points per shot)."
            )
            now_p = season_rows(rates, season)
            prev_p = season_rows(rates, prev) if prev else now_p.iloc[0:0]
            if not now_p.empty:
                all_stats = PLAYER_METRICS + ADVANCED_METRICS
                stat = st.selectbox("Player stat", all_stats, key="player-explorer-stat")
                pct_like = stat in {"FG_PCT", "FG3_PCT", "FT_PCT", "TS_PCT", "EFG_PCT"}
                fmt = "{:.3f}" if pct_like else "{:.2f}" if stat in {"AST_TO", "PTS_PER_FGA"} else "{:.1f}"
                med = float(now_p[stat].median())
                q75 = float(now_p[stat].quantile(0.75))
                share_above_med = float((now_p[stat] > med).mean() * 100)
                cols = st.columns(4)
                cols[0].metric(f"League median {stat}", fmt.format(med))
                cols[1].metric("Top-quartile line (75th pct)", fmt.format(q75))
                cols[2].metric("Players above the median", f"{share_above_med:.0f}%")
                if not prev_p.empty:
                    prev_med = float(prev_p[stat].median())
                    cols[3].metric(f"League median, {prev}", fmt.format(prev_med),
                                   f"{med - prev_med:+.3f}" if pct_like else f"{med - prev_med:+.2f}")

                fig = px.histogram(now_p, x=stat, nbins=40, title=f"{stat} per player, {season}")
                fig.add_vline(x=med, line_dash="dash", annotation_text="Median (benchmark)")
                fig.add_vline(x=q75, line_dash="dot", annotation_text="Top quartile")
                fig.update_layout(yaxis_title="Number of players")
                show(fig)

                if not prev_p.empty:
                    both = now_p[["PLAYER_NAME", stat]].merge(prev_p[["PLAYER_NAME", stat]],
                                                              on="PLAYER_NAME", suffixes=("", "_prev")).dropna()
                    if not both.empty:
                        fig = px.scatter(both, x=f"{stat}_prev", y=stat, hover_name="PLAYER_NAME",
                                         title=f"{stat}: {prev} (x) vs {season} (y)")
                        lo = float(min(both[f"{stat}_prev"].min(), both[stat].min()))
                        hi = float(max(both[f"{stat}_prev"].max(), both[stat].max()))
                        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="No change (benchmark)",
                                        line=dict(dash="dash"))
                        fig.update_layout(xaxis_title=f"{stat} {prev}", yaxis_title=f"{stat} {season}")
                    show(fig)

                changes = []
                for s in all_stats:
                    old_med = float(prev_p[s].median())
                    new_med = float(now_p[s].median())
                    changes.append({"stat": s, "pct_change": (new_med - old_med) / abs(old_med) * 100 if old_med else None})
                fig = px.bar(pd.DataFrame(changes).dropna(), x="stat", y="pct_change", color="pct_change",
                             color_continuous_scale="RdBu", color_continuous_midpoint=0,
                             title=f"Change in league median, {season} vs {prev} (%)")
                fig.add_hline(y=0, line_dash="dash", annotation_text="Benchmark: no change")
                fig.update_layout(coloraxis_showscale=False, yaxis_title="% change")
                show(fig)

                base = now_p.set_index("PLAYER_NAME")[all_stats]
                z = (base - base.mean()) / base.std()
                top = base.sort_values("PPG", ascending=False).head(30).index
                fig = px.imshow(z.loc[top], color_continuous_scale="RdBu", color_continuous_midpoint=0, aspect="auto",
                                    title="Top 30 scorers: each stat vs the league average (in standard deviations)")
                fig.update_layout(height=700)
                show(fig)

    with st.expander("Position and height comparisons (data not yet available)"):
        st.info(
            "Position and height comparisons need data the gold layer doesn't carry yet:\n\n"
            "- **Position:** the 2026-27 silver game logs have a POSITION column, but every value is empty.\n"
            "- **Height and weight:** the silver bio table has only college and draft columns. The scraper "
            "requests HEIGHT and WEIGHT, but they aren't saved in silver.\n\n"
            "Once the pipeline fills these in, this section can compare each player's stats with others of the "
            "same position and height."
        )

    if season != "All":
        with st.expander(f"Longest streaks, {season}"):
            st.caption("Consecutive-game runs, such as games with a made 3-pointer or 20+ points.")
            streaks = season_rows(load("gold_player_streaks"), season)
            if streaks.empty:
                st.info("No streak data for this season.")
            else:
                longest = streaks.nlargest(10, "STREAK_LENGTH")[
                    ["PLAYER_NAME", "STREAK_TYPE", "STREAK_LENGTH", "START_DATE", "END_DATE", "AVG_PTS"]
                ]
                st.dataframe(longest, width="stretch", hide_index=True)

                st.caption(
                    "Benchmark: the league median streak length across all streak types this season. "
                    "Each type's median is compared with that benchmark and with the previous season."
                )
                now = streaks.groupby("STREAK_TYPE", observed=True)["STREAK_LENGTH"].agg(median="median", longest="max").reset_index()
                if prev:
                    prev_med = (season_rows(load("gold_player_streaks"), prev)
                                .groupby("STREAK_TYPE", observed=True)["STREAK_LENGTH"].median().rename("prev_median").reset_index())
                    now = now.merge(prev_med, on="STREAK_TYPE", how="left")
                else:
                    now["prev_median"] = None
                league_median = float(streaks["STREAK_LENGTH"].median())
                cols = st.columns(3)
                cols[0].metric("League median streak", f"{league_median:.0f} games")
                cols[1].metric("Longest streak", f"{int(streaks['STREAK_LENGTH'].max())} games")
                cols[2].metric("Avg points during streaks", f"{streaks['AVG_PTS'].mean():.1f}")
                chart = now.assign(benchmark=league_median).melt(
                    id_vars="STREAK_TYPE", value_vars=["median", "prev_median", "benchmark"],
                    var_name="series", value_name="games").dropna()
                chart["series"] = chart["series"].map({
                    "median": season, "prev_median": prev or "previous", "benchmark": "League median (benchmark)",
                })
                fig = px.bar(chart, x="STREAK_TYPE", y="games", color="series", barmode="group",
                             title="Median streak length by type, against the league benchmark")
                show(fig)

    with st.expander(f"Grades, {season}"):
        render_charts(season_rows(load("gold_player_report_cards"), season), "gold_player_report_cards")

    with st.expander(f"Elo power rankings, {season}"):
        st.caption(
            "Elo is a relative rating: only the gap between players matters, not the absolute number. "
            "Benchmark: the league-wide average Elo among players active this season."
        )
        elo_latest = load("gold_player_elo_season_latest")
        board = (season_rows(elo_latest, season) if season != "All" else elo_latest.iloc[0:0])
        board = board.dropna(subset=["PLAYER_NAME", "NEW_ELO"])
        board = board.rename(columns={"NEW_ELO": "ELO", "SEASON_ELO_CHANGE": "CHANGE"})
        board = board[board["GAMES"] >= 10].copy()
        if board.empty:
            st.info("No Elo data for this season. Elo is rated one season at a time, so pick a season.")
        else:
            bench_elo = float(board["ELO"].mean())
            cols = st.columns(2)
            cols[0].metric("League average Elo", f"{bench_elo:.0f}")
            cols[1].metric("Players rated (10+ games)", f"{len(board):,}")

            top15 = board.nlargest(15, "ELO")[["PLAYER_NAME", "ELO", "CHANGE"]]
            fig = px.bar(top15.sort_values("ELO"), x="ELO", y="PLAYER_NAME", orientation="h",
                         title=f"Top 15 players by Elo, {season}")
            fig.add_vline(x=bench_elo, line_dash="dash", annotation_text="League average (benchmark)")
            fig.update_layout(height=450, yaxis_title="")
            show(fig)

            st.caption("Biggest Elo gainers and fallers across the season (10+ games played).")
            movers_chart(board, "PLAYER_NAME", "CHANGE", f"Biggest Elo swings, {season}")

    with st.expander(f"Matchup dominance, {season}"):
        st.caption(
            "Benchmark: each player's own season average points per game (from season totals). "
            "A positive gap means they outscored their own average against that specific opponent."
        )
        splits_all = load("gold_player_splits_by_opponent")
        splits = (season_rows(splits_all, season) if season != "All" else splits_all.iloc[0:0])
        splits = splits[splits["GAMES_VS_OPPONENT"] >= 3]
        if splits.empty or totals.empty:
            st.info("Matchup data is per season. Pick a season to see it (needs 3+ games vs one opponent).")
        else:
            overall = totals[["PLAYER_NAME", "PPG"]].rename(columns={"PPG": "SEASON_PPG"})
            merged = splits.merge(overall, on="PLAYER_NAME", how="left").dropna(subset=["SEASON_PPG"])
            merged["gap"] = merged["PPG"] - merged["SEASON_PPG"]
            top_matchups = merged.nlargest(10, "gap")[
                ["PLAYER_NAME", "VS_TEAM", "GAMES_VS_OPPONENT", "PPG", "SEASON_PPG", "gap"]
            ].rename(columns={"VS_TEAM": "OPPONENT", "PPG": "PPG_VS_OPPONENT", "SEASON_PPG": "SEASON_AVG_PPG"})
            st.dataframe(top_matchups.round(1), width="stretch", hide_index=True)
            fig = px.bar(top_matchups.sort_values("gap"), x="gap", y="PLAYER_NAME", orientation="h",
                         color="OPPONENT", title="Biggest overperformance vs a specific opponent (points above season average)")
            fig.add_vline(x=0, line_dash="dash", annotation_text="Benchmark: season average")
            fig.update_layout(yaxis_title="")
            show(fig)


def chapter_form(load: Callable[[str], pd.DataFrame], season: str) -> None:
    st.header("Form over time")
    form = regular_season(load("gold_team_rolling_form"))
    if not form.empty:
        latest = form.sort_values("GAME_DATE").groupby("TEAM_NAME").tail(1)
        hot = latest.nlargest(5, "LAST_10_WIN_PCT")[
            ["TEAM_NAME", "LAST_10_WINS", "LAST_10_LOSSES", "LAST_10_PPG", "GAME_DATE"]
        ]
        st.subheader("Hottest teams right now (last 10 games)")
        st.dataframe(hot, width="stretch", hide_index=True)

    st.caption("Rolling averages across game windows. Pick a player or team to follow their trend.")
    player_tab, team_tab = st.tabs(["Players", "Teams"])
    with player_tab:
        render_charts(load("gold_player_rolling_averages"), "gold_player_rolling_averages")
    with team_tab:
        render_charts(load("gold_team_rolling_averages"), "gold_team_rolling_averages")

    if season == "All":
        st.caption("The rolling charts above already cover every season. The benchmark below compares one season's latest windows.")
        return
    st.subheader("Rolling benchmarks: where the latest windows sit")
    st.caption(
        "Each player's or team's most recent window for every window size. "
        "Benchmarks: the league median (and top-quartile line, the 75th percentile) for points, "
        "and the .500 line for team win pct."
    )
    player_latest = season_rows(load("gold_player_rolling_latest"), season)
    if not player_latest.empty:
        summary = player_latest.groupby("WINDOW_SIZE")["PTS_avg"].agg(
            median="median", top_quartile=lambda s: s.quantile(0.75)).reset_index()
        chart = summary.melt(id_vars="WINDOW_SIZE", var_name="series", value_name="points")
        fig = px.line(chart, x="WINDOW_SIZE", y="points", color="series", markers=True,
                      title="Points per game across window sizes: league median vs top quartile")
        fig.update_layout(xaxis_title="Window size (games)", yaxis_title="Points per game")
        show(fig)

    team_latest = season_rows(load("gold_team_rolling_latest"), season)
    if not team_latest.empty:
        share = team_latest.groupby("WINDOW_SIZE")["WIN_PCT"].agg(
            pct_above=lambda s: (s > 0.5).mean() * 100).reset_index()
        fig = px.bar(share, x="WINDOW_SIZE", y="pct_above",
                     title="Share of teams above .500 in their latest window, by window size")
        fig.add_hline(y=50, line_dash="dash", annotation_text="Benchmark: 50% (.500 break-even)")
        fig.update_layout(xaxis_title="Window size (games)", yaxis_title="% of teams")
        show(fig)

    with st.expander("Weekly pulse: the most recent calendar week"):
        st.caption(
            "Uses calendar weeks rather than game windows. Benchmarks: league median points per player, "
            "and the .500 win pct line for teams."
        )
        team_weekly = load("gold_team_weekly_stats")
        team_weekly = team_weekly[team_weekly["SEASON_TYPE"] == st.session_state.get("season_type", "Regular Season")]
        if not team_weekly.empty:
            latest_week = team_weekly.sort_values("WEEK_END_DATE").iloc[-1][["SEASON", "WEEK_NUMBER"]]
            wk = team_weekly[(team_weekly["SEASON"] == latest_week["SEASON"]) &
                             (team_weekly["WEEK_NUMBER"] == latest_week["WEEK_NUMBER"])]
            if not wk.empty:
                st.markdown(f"**Week {int(latest_week['WEEK_NUMBER'])}, {int(latest_week['SEASON'])} season**")
                fig = px.bar(wk.sort_values("WIN_PCT", ascending=False), x="TEAM_NAME", y="WIN_PCT",
                             title="Team win pct this week")
                fig.add_hline(y=0.5, line_dash="dash", annotation_text="Benchmark: .500")
                fig.update_layout(xaxis_tickangle=-60, xaxis_title="", yaxis_title="Win pct")
                show(fig)

        player_weekly = load("gold_player_weekly_stats")
        player_weekly = player_weekly[player_weekly["SEASON_TYPE"] ==
                                      st.session_state.get("season_type", "Regular Season")]
        if not player_weekly.empty:
            latest_pw = player_weekly.sort_values("WEEK_END_DATE").iloc[-1][["SEASON", "WEEK_NUMBER"]]
            wkp = player_weekly[(player_weekly["SEASON"] == latest_pw["SEASON"]) &
                                (player_weekly["WEEK_NUMBER"] == latest_pw["WEEK_NUMBER"])].dropna(subset=["PTS_avg"])
            if not wkp.empty:
                bench = float(wkp["PTS_avg"].median())
                top10 = wkp.nlargest(10, "PTS_avg")[["PLAYER_NAME", "PTS_avg", "REB_avg", "AST_avg", "GAMES_IN_WEEK"]]
                st.markdown(f"**Top scorers, week {int(latest_pw['WEEK_NUMBER'])}, {int(latest_pw['SEASON'])} "
                           f"(league median {bench:.1f} pts)**")
                fig = px.bar(top10.sort_values("PTS_avg"), x="PTS_avg", y="PLAYER_NAME", orientation="h",
                             title="Points per game this week")
                fig.add_vline(x=bench, line_dash="dash", annotation_text="League median (benchmark)")
                fig.update_layout(yaxis_title="")
                show(fig)


def chapter_head_to_head(load: Callable[[str], pd.DataFrame], season: str) -> None:
    st.header("Head to head")
    kind = st.radio("Compare", ["Players", "Teams"], horizontal=True, key="h2h-kind")
    if kind == "Players":
        render_compare(regular_season(load("gold_player_season_totals")), "gold_player_season_totals", season)
    else:
        render_compare(regular_season(load("gold_team_season_summary")), "gold_team_season_summary", season)


def chapter_health(load: Callable[[str], pd.DataFrame], gold_dir: Path, notes: dict[str, str]) -> None:
    st.header("Data health")
    rows = []
    for path in sorted(gold_dir.glob("*/data.parquet")):
        meta = pq.ParquetFile(path).metadata
        name = path.parent.name
        rows.append({"table": name, "rows": meta.num_rows, "columns": meta.num_columns,
                     "what it holds": notes.get(name, "")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    tables = [r["table"] for r in rows]
    choice = st.selectbox("Inspect a table", tables, key="health-table")
    df = load(choice)
    quality_panel(df)

    with st.expander(f"Preview and export: {choice}"):
        st.write(f"Showing the first 500 of {len(df):,} rows.")
        st.dataframe(df.head(500), width="stretch", hide_index=True)
        if len(df) <= 200_000:
            st.download_button("Download full table as CSV", df.to_csv(index=False).encode("utf-8"),
                               file_name=f"{choice}.csv", mime="text/csv")
        else:
            st.caption(f"CSV download is disabled above 200,000 rows ({len(df):,} rows here). "
                      "Use the table's own chapter to filter first.")


def story_summary(load: Callable[[str], pd.DataFrame], season: str) -> list[str]:
    """Headline findings for the selected season and season type, precomputed by gold_load.py."""
    story = load("gold_dashboard_story")
    if story.empty:
        return []
    rows = story[(story["SEASON"].astype(str) == season)
                 & (story["SEASON_TYPE"] == st.session_state.get("season_type", REGULAR))]
    return rows.sort_values("LINE_ORDER")["TEXT"].tolist()


CHAPTER_FUNCTIONS = {
    CHAPTERS[0]: chapter_league,
    CHAPTERS[1]: chapter_teams,
    CHAPTERS[2]: chapter_players,
    CHAPTERS[3]: chapter_form,
    CHAPTERS[4]: chapter_head_to_head,
}
