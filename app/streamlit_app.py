"""Streamlit demo for the sequential recommender.

Imports src/recommend.py directly (rather than calling the FastAPI
service over HTTP) -- simpler for a local single-process demo since
there's no need to run a separate API server first. If you prefer the
HTTP path, swap RecommenderService calls below for `requests.get(...)`
against app/api.py; the response shape is identical.

Layout: pick a user_id + k + model on the left; recent interaction
history on one side, top-k recommendations on the other. A toggle shows
GRU vs SVD side by side, which is the strongest live-demo moment.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import load_config
from src.recommend import RecommenderService


@st.cache_resource
def get_service() -> RecommenderService:
    return RecommenderService(load_config())


def recs_to_df(recs) -> pd.DataFrame:
    return pd.DataFrame([{"Item ID": r.item_id, "Title": r.title, "Score": round(r.score, 3)} for r in recs])


st.set_page_config(page_title="Sequential Recommender", layout="wide")
st.title("🎬 Sequential Recommendation System")
st.caption(
    "MovieLens 100k · SVD collaborative filtering vs. GRU next-item sequential model · "
    "cold-start handled via popularity fallback"
)

with st.spinner("Loading models and artifacts..."):
    service = get_service()

known_users = service.known_user_ids()

with st.sidebar:
    st.header("Controls")
    user_id = st.number_input(
        "User ID",
        min_value=min(known_users),
        max_value=max(known_users) + 50,  # allow entering an unknown id to demo cold-start
        value=known_users[0],
        step=1,
        help="Enter an id above the known range to see the cold-start popularity fallback.",
    )
    k = st.slider("Top-K", min_value=1, max_value=20, value=10)
    model = st.radio("Model", options=["gru", "svd", "popularity"], index=0)
    side_by_side = st.toggle("Show GRU vs SVD side by side", value=False)
    submitted = st.button("Get recommendations", type="primary")

if submitted:
    is_cold = service.is_cold_start(int(user_id))
    if is_cold:
        st.warning(
            f"User {user_id} is unrecognized or below the minimum interaction "
            "threshold — routed to the **popularity** cold-start fallback."
        )

    history_col, recs_col = st.columns([1, 2])

    with history_col:
        st.subheader("Recent interaction history")
        history = service.get_user_history(int(user_id), limit=10)
        if history:
            st.dataframe(pd.DataFrame(history).rename(columns={"item_id": "Item ID", "title": "Title"}),
                         hide_index=True, use_container_width=True)
        else:
            st.info("No interaction history for this user (unknown user).")

    with recs_col:
        if side_by_side:
            st.subheader("GRU vs SVD — side by side")
            gru_col, svd_col = st.columns(2)
            with gru_col:
                st.markdown("**GRU (sequential)**")
                gru_result = service.recommend(int(user_id), k=k, model="gru")
                st.dataframe(recs_to_df(gru_result["recommendations"]), hide_index=True, use_container_width=True)
            with svd_col:
                st.markdown("**SVD (collaborative filtering)**")
                svd_result = service.recommend(int(user_id), k=k, model="svd")
                st.dataframe(recs_to_df(svd_result["recommendations"]), hide_index=True, use_container_width=True)
        else:
            st.subheader(f"Top-{k} recommendations ({model})")
            result = service.recommend(int(user_id), k=k, model=model)
            st.dataframe(recs_to_df(result["recommendations"]), hide_index=True, use_container_width=True)
else:
    st.info("Set a user id and model in the sidebar, then click **Get recommendations**.")
