"""Streamlit dashboard for the gold layer.

Run from the project root:
    streamlit run dashboard/app.py

Set GOLD_DIR to point at a different gold directory (e.g. on the Pi).
"""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chapters import CHAPTER_FUNCTIONS, CHAPTER_QUESTIONS, CHAPTERS, chapter_health, story_summary  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _gold_has_tables(path: Path) -> bool:
    return path.is_dir() and any(path.glob("*/data.parquet"))


@st.cache_resource(ttl="24h", show_spinner="Downloading gold data...")
def download_gold(url: str) -> str:
    """Fetch a gold tarball (e.g. a GitHub release asset) and unpack it. Returns the gold folder path.

    Cached for 24 hours so the app picks up each new release without a reboot.
    """
    import tarfile
    import tempfile
    import urllib.request

    target = Path(tempfile.mkdtemp(prefix="nba_gold_"))
    archive = target / "gold.tar.gz"
    urllib.request.urlretrieve(url, archive)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target, filter="data")
    archive.unlink()
    return str(target / "gold")


def resolve_gold_dir() -> Path:
    """Local gold folder if present, otherwise the release tarball named in GOLD_RELEASE_URL."""
    local = Path(os.environ.get("GOLD_DIR", PROJECT_DIR / "gold"))
    if _gold_has_tables(local):
        return local
    url = os.environ.get("GOLD_RELEASE_URL")
    if not url:
        try:
            url = st.secrets.get("GOLD_RELEASE_URL")
        except Exception:
            url = None
    if url:
        return Path(download_gold(url))
    return local


GOLD_DIR = resolve_gold_dir()

TABLE_NOTES = {
    "gold_league_averages": "League-wide per-game averages for each season.",
    "gold_dashboard_story": "Headline story findings per season and season type, one row per finding.",
    "gold_league_leaders": "Top 10 players per stat category, per season.",
    "gold_player_elo_ratings": "Elo rating after every player game (995k rows).",
    "gold_player_elo_season_latest": "Starting, final, and change in Elo per player-season.",
    "gold_player_rolling_latest": "Most recent rolling window per player, window size, and season.",
    "gold_player_season_rates": "Per-game, shooting, and advanced rates per player-season (20+ games).",
    "gold_player_report_cards": "Percentile grades per player-season.",
    "gold_player_rolling_averages": "Player stat averages over rolling game windows.",
    "gold_player_rolling_weeks": "Player stats over rolling 2- and 3-week windows.",
    "gold_player_season_totals": "Season totals and per-game averages per player.",
    "gold_player_splits_by_opponent": "Player stats against each opponent.",
    "gold_player_streaks": "Consecutive-game streaks (scoring, etc.) per player.",
    "gold_player_weekly_stats": "Player stats per calendar week.",
    "gold_team_game_summary": "One row per team per game.",
    "gold_team_form_latest": "Last-10-game form for each team as of its final game per season.",
    "gold_team_rolling_averages": "Team stat averages over rolling game windows.",
    "gold_team_rolling_form": "Team last-10-game form.",
    "gold_team_rolling_latest": "Most recent rolling window per team, window size, and season.",
    "gold_team_rolling_weeks": "Team stats over rolling 2- and 3-week windows.",
    "gold_team_season_summary": "Season record and per-game stats per team.",
    "gold_team_season_totals": "Season totals per team.",
    "gold_team_standings": "Season standings per team.",
    "gold_team_weekly_stats": "Team stats per calendar week.",
}


@st.cache_data(show_spinner="Loading table...")
def list_tables(gold_dir: str) -> list[str]:
    return sorted(p.parent.name for p in Path(gold_dir).glob("*/data.parquet"))


def shrink(df: pd.DataFrame) -> pd.DataFrame:
    """Use smaller dtypes so large tables fit in the Streamlit Cloud memory limit."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if df[col].nunique(dropna=False) < len(df) / 2:
            df[col] = df[col].astype("category")
    return df


# The rolling tables are too wide for Streamlit Cloud's memory limit; these are the only columns the dashboard reads.
ROLLING_COLUMNS = {
    "gold_player_rolling_averages": ["SEASON", "SEASON_TYPE", "PLAYER_NAME", "WINDOW_SIZE", "WINDOW_END_DATE", "PTS_avg"],
    "gold_team_rolling_averages": ["SEASON", "SEASON_TYPE", "TEAM_NAME", "WINDOW_SIZE", "WINDOW_END_DATE", "WIN_PCT"],
}


@st.cache_resource(show_spinner="Loading table...")
def load_table(gold_dir: str, table: str) -> pd.DataFrame:
    columns = ROLLING_COLUMNS.get(table)
    return shrink(pd.read_parquet(Path(gold_dir) / table / "data.parquet", columns=columns))


def main() -> None:
    st.set_page_config(page_title="NBA Gold Dashboard", layout="wide")
    st.title("NBA Gold Dashboard")

    tables = list_tables(str(GOLD_DIR))
    if not tables:
        st.error(f"No gold tables found in {GOLD_DIR}. Run `python src/gold_load.py` first.")
        return

    def load(table: str) -> pd.DataFrame:
        return load_table(str(GOLD_DIR), table)

    season_types = sorted(load("gold_player_season_totals")["SEASON_TYPE"].dropna().astype(str).unique())
    season_types = ["All"] + list(season_types)
    default_type = season_types.index("Regular Season") if "Regular Season" in season_types else 0
    with st.sidebar:
        st.header("Story")
        chapter = st.radio("Chapter", CHAPTERS, label_visibility="collapsed")
        st.divider()
        season_type = st.selectbox("Season type", season_types, index=default_type)
        st.session_state["season_type"] = season_type

    base = load("gold_league_averages")
    # Get seasons for the selected season type, or all seasons if "All" is selected
    if season_type == "All":
        seasons = sorted(base["SEASON"].dropna().astype(str).unique(), reverse=True)
    else:
        seasons = sorted(base[base["SEASON_TYPE"] == season_type]["SEASON"].dropna().astype(str).unique(), reverse=True)
    seasons = ["All"] + list(seasons)
    if not seasons or seasons == ["All"]:
        st.warning(f"No seasons for {season_type}.")
        return
    with st.sidebar:
        season = st.selectbox("Season", seasons, index=1 if len(seasons) > 1 else 0,
                              help="Compared with the season before it where a chapter shows changes.")
        st.caption(f"Source: {GOLD_DIR}")

    if chapter == CHAPTERS[-1]:
        st.caption(CHAPTER_QUESTIONS[chapter])
        chapter_health(load, GOLD_DIR, TABLE_NOTES)
    else:
        findings = story_summary(load, season)
        if findings:
            with st.container(border=True):
                st.markdown("**The story so far**")
                for line in findings:
                    st.markdown(f"- {line}")
        st.info(f"**Question:** {CHAPTER_QUESTIONS[chapter]}")
        CHAPTER_FUNCTIONS[chapter](load, season)


main()
