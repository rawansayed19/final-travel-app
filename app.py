# Smart Travel Destination Recommendation System (Streamlit app)
# Run locally:  streamlit run app.py
# Needs travel_dataset.csv in the same folder as this file.

from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

DATA_PATH = Path(__file__).parent / "travel_dataset.csv"

# ---------------------------------------------------------------
# 1) Settings
# ---------------------------------------------------------------
BUDGET_OPTIONS = ["Low", "Medium", "High"]
DURATION_OPTIONS = {"3 days": 3, "1 week": 7, "2 weeks": 14, "1 month": 30}
WEATHER_OPTIONS = ["Hot", "Moderate", "Cold"]
ACTIVITY_OPTIONS = ["Beach", "Adventure", "History", "Nightlife",
                    "Nature", "Shopping", "Hiking"]
MONTH_OPTIONS = ["Any", "January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"]
GROUP_OPTIONS = ["Any", "Solo", "Couple", "Family", "Group"]

BUDGET_LEVEL = {"low": 1, "medium": 2, "high": 3}
# Max total trip cost (USD) accepted for each budget level
TRIP_CAPS = {"low": 800, "medium": 2500, "high": 6000}
# Typical daily cost per budget level (used only as a tie-breaker)
TYPICAL_COST = {"low": 70, "medium": 175, "high": 425}
# Dataset climate -> weather option shown in the UI
WEATHER_MAP = {"Tropical": "hot", "Desert": "hot", "Temperate": "moderate",
               "Mediterranean": "moderate", "Cold": "cold"}
# UI activity -> feature column
ACT_COLS = {"beach": "a_beach", "adventure": "a_adventure", "history": "a_historic",
            "nightlife": "a_nightlife", "nature": "a_nature",
            "shopping": "a_shopping", "hiking": "a_hiking"}

# Importance of each factor (month and group only count when chosen)
DEFAULT_WEIGHTS = {"budget": 30, "activities": 30, "weather": 20,
                   "duration": 20, "month": 10, "group": 10}
WEIGHT_LABELS = {"budget": "Budget fit", "activities": "Activities",
                 "weather": "Weather", "duration": "Trip cost for duration",
                 "month": "Travel month", "group": "Group type"}
SCORE_COLS = {"budget": "budget_s", "activities": "act_s", "weather": "weather_s",
              "duration": "duration_s", "month": "month_s", "group": "group_s"}

# One fixed, realistic climate per city
CITY_CLIMATE = {
    "Amsterdam, Netherlands": "Temperate", "Athens, Greece": "Mediterranean",
    "Auckland, New Zealand": "Temperate", "Bali, Indonesia": "Tropical",
    "Bangkok, Thailand": "Tropical", "Barcelona, Spain": "Mediterranean",
    "Budapest, Hungary": "Temperate", "Buenos Aires, Argentina": "Temperate",
    "Cairo, Egypt": "Desert", "Cape Town, South Africa": "Mediterranean",
    "Cartagena, Colombia": "Tropical", "Chefchaouen, Morocco": "Mediterranean",
    "Chicago, USA": "Cold", "Copenhagen, Denmark": "Temperate",
    "Cusco, Peru": "Temperate", "Dubrovnik, Croatia": "Mediterranean",
    "Edinburgh, Scotland": "Temperate", "Fiji, Fiji": "Tropical",
    "Gizeh, Egypt": "Desert", "Goa, India": "Tropical",
    "Hobart, Australia": "Temperate", "Hoi An, Vietnam": "Tropical",
    "Kathmandu, Nepal": "Temperate", "Kigali, Rwanda": "Temperate",
    "Kyoto, Japan": "Temperate", "Lima, Peru": "Temperate",
    "Lisbon, Portugal": "Mediterranean", "Los Angeles, USA": "Mediterranean",
    "Luang Prabang, Laos": "Tropical", "Malé, Maldives": "Tropical",
    "Marrakesh, Morocco": "Desert", "Medellín, Colombia": "Temperate",
    "Melbourne, Australia": "Temperate", "Mexico City, Mexico": "Temperate",
    "Miami, USA": "Tropical", "Montevideo, Uruguay": "Temperate",
    "Montreal, Canada": "Cold", "Nairobi, Kenya": "Temperate",
    "New York, USA": "Temperate", "Paris, France": "Temperate",
    "Perth, Australia": "Mediterranean", "Prague, Czechia": "Temperate",
    "Quebec City, Canada": "Cold", "Queenstown, New Zealand": "Temperate",
    "Quito, Ecuador": "Temperate", "Reykjavik, Iceland": "Cold",
    "Rio de Janeiro, Brazil": "Tropical", "Rome, Italy": "Mediterranean",
    "San Francisco, USA": "Mediterranean", "Santiago, Chile": "Mediterranean",
    "Seoul, South Korea": "Temperate", "Seychelles, Seychelles": "Tropical",
    "Siem Reap, Cambodia": "Tropical", "Singapore, Singapore": "Tropical",
    "Sydney, Australia": "Temperate", "Tahiti, French Polynesia": "Tropical",
    "Taipei, Taiwan": "Tropical", "Tulum, Mexico": "Tropical",
    "Vancouver, Canada": "Temperate", "Zanzibar City, Tanzania": "Tropical",
}


# ---------------------------------------------------------------
# 2) Data loading and preparation
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].str.strip()
    data["budget_level"] = data["budget"].map({"$": 1, "$$": 2, "$$$": 3})
    data["climate"] = data["name"].map(CITY_CLIMATE).fillna(data["climate"])
    data["weather"] = data["climate"].map(WEATHER_MAP)

    # The original description text still contains the old random climate word
    # (e.g. "Reykjavik ... mediterranean vibes"), so rebuild it from the fixed climate
    data["description"] = (
        data["name"] + " blends " + data["vibe"].str.lower() + " and "
        + data["climate"].str.lower() + " vibes—great for "
        + data["group_size"].str.lower() + " trips. Expect "
        + data["activities"] + ". Best in " + data["best_months"] + "."
    )
    data["months_list"] = data["best_months"].apply(
        lambda s: [m.strip() for m in str(s).split(",")])

    # Activity features: the vibe column + words searched in the activities text
    acts = pd.get_dummies(data["vibe"].str.lower(), prefix="a").astype(float)
    text = data["activities"].str.lower()
    acts["a_shopping"] = text.str.contains("shopping").astype(float)
    acts["a_hiking"] = text.str.contains("hiking").astype(float)
    for col in ACT_COLS.values():
        if col not in acts:
            acts[col] = 0.0
    return data, acts


df, acts = load_data()


# ---------------------------------------------------------------
# 3) Recommendation model (Weighted Scoring)
# ---------------------------------------------------------------
def max_points(month="Any", group="Any"):
    """Share of the 100 points each factor can give (month/group ignored when 'Any')."""
    w = dict(DEFAULT_WEIGHTS)
    if month == "Any":
        w["month"] = 0
    if group == "Any":
        w["group"] = 0
    total = sum(w.values())
    return {k: 100 * v / total for k, v in w.items()}


def recommend(budget, duration, activities, weather, month="Any", group="Any", top_n=5):
    """Return the top_n destinations as a DataFrame with a match percentage."""
    bl = budget.lower()
    days = DURATION_OPTIONS[duration]
    maxp = max_points(month, group)
    result = df.copy()

    # Budget: 1 if same level, 0.5 if one level away, otherwise 0
    diff = (result["budget_level"] - BUDGET_LEVEL[bl]).abs()
    result["budget_s"] = (1 - diff * 0.5).clip(lower=0)

    # Duration: total trip cost must stay under the cap of the chosen budget
    total_cost = result["typical_cost_per_day_usd"] * days
    result["duration_s"] = (TRIP_CAPS[bl] / total_cost).clip(upper=1)

    # Weather: exact match with the chosen weather
    result["weather_s"] = (result["weather"] == weather.lower()).astype(float)

    # Activities: 1 if any chosen activity matches this destination
    hit = pd.Series(False, index=result.index)
    for act in activities:
        hit |= acts[ACT_COLS[act.lower()]] == 1
    result["act_s"] = hit.astype(float)

    # Month: 1 if the chosen month is one of the destination's best months
    if month == "Any":
        result["month_s"] = 0.0
    else:
        result["month_s"] = result["months_list"].apply(lambda ms: float(month in ms))

    # Group: 1 if the row is made for the chosen group type
    if group == "Any":
        result["group_s"] = 0.0
    else:
        result["group_s"] = (result["group_size"] == group).astype(float)

    # Points of each factor = its share of the 100 points x its score (0 to 1)
    for k, col in SCORE_COLS.items():
        result[f"pts_{k}"] = maxp[k] * result[col]
    result["match_pct"] = sum(result[f"pts_{k}"] for k in SCORE_COLS).round(1)

    # Tie-breaker: daily cost close to the typical cost of the chosen budget
    closeness = (1 - (result["typical_cost_per_day_usd"] - TYPICAL_COST[bl]).abs()
                 / TYPICAL_COST[bl]).clip(lower=0)
    result["rank_score"] = result["match_pct"] + 0.1 * closeness

    # The dataset has several rows per destination: keep the best one
    result = result.sort_values("rank_score", ascending=False).drop_duplicates("name")
    result["days"] = days
    result["trip_cost"] = result["typical_cost_per_day_usd"] * days
    result["matched"] = [
        [x for x in activities if acts.loc[i, ACT_COLS[x.lower()]] == 1]
        for i in result.index
    ]
    return result.head(top_n)


def make_csv(results, maxp):
    """CSV with the top results and the points of every factor."""
    cols = ["name", "match_pct", "climate", "vibe", "group_size", "best_months",
            "typical_cost_per_day_usd", "days", "trip_cost"]
    out = results[cols].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    for k in SCORE_COLS:
        if maxp[k] > 0:
            out[WEIGHT_LABELS[k] + " (pts)"] = results[f"pts_{k}"].round(1).values
    # utf-8-sig so Excel shows names like "Malé" correctly
    return out.to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------------
# 4) Destination information (short text + photo from Wikipedia)
# ---------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
# Wikipedia page titles for names that do not match the dataset name directly
WIKI_TITLES = {
    "Gizeh, Egypt": "Giza", "Malé, Maldives": "Malé",
    "Perth, Australia": "Perth, Western Australia", "Fiji, Fiji": "Fiji",
    "Tahiti, French Polynesia": "Tahiti", "Singapore, Singapore": "Singapore",
    "Seychelles, Seychelles": "Seychelles", "Zanzibar City, Tanzania": "Zanzibar City",
    "Hoi An, Vietnam": "Hội An", "Reykjavik, Iceland": "Reykjavík",
    "Cartagena, Colombia": "Cartagena, Colombia", "Santiago, Chile": "Santiago",
    "Medellín, Colombia": "Medellín", "Bali, Indonesia": "Bali",
}


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def fetch_info(name):
    """Look the destination up on Wikipedia. Raises LookupError when nothing is found
    (so failed lookups are never cached)."""
    city = name.split(",")[0].strip()
    headers = {"User-Agent": "SmartTravelRecommender/1.0 (student project)"}
    for title in [WIKI_TITLES.get(name), city, name]:
        if not title:
            continue
        try:
            resp = requests.get(WIKI_API + quote(title.replace(" ", "_"), safe=""),
                                headers=headers, timeout=5)
            if resp.status_code != 200:
                continue
            data = resp.json()
            if data.get("type") == "disambiguation" or not data.get("extract"):
                continue
            return {
                "text": data["extract"],
                "image": (data.get("thumbnail") or {}).get("source"),
                "url": ((data.get("content_urls") or {}).get("desktop") or {}).get("page"),
            }
        except Exception:
            continue
    raise LookupError(name)


def destination_info(name):
    try:
        return fetch_info(name)
    except Exception:
        return None


def shorten(text, limit=450):
    """Cut a long text at the end of a sentence."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[:cut.rfind(". ") + 1] if ". " in cut else cut.rstrip() + "..."


# ---------------------------------------------------------------
# 5) Form state (so "Clear all" can reset everything)
# ---------------------------------------------------------------
DEFAULTS = {"f_budget": "Medium", "f_duration": "1 week", "f_weather": "Moderate",
            "f_activities": ["History"], "f_month": "Any", "f_group": "Any"}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def clear_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.pop("query", None)


# ---------------------------------------------------------------
# 6) User interface
# ---------------------------------------------------------------
st.set_page_config(page_title="Smart Travel Recommender", page_icon="🌍")
# Background: aurora sky image (change BACKGROUND_URL to use any other image)
BACKGROUND_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b9/Virmalised_17.03.15_-_Aurora_Borealis_17.03.15_%288%29_copy.jpg/1920px-Virmalised_17.03.15_-_Aurora_Borealis_17.03.15_%288%29_copy.jpg"

st.markdown(f"""
<style>
.stApp {{
    color-scheme: light;
    background-image:
        linear-gradient(rgba(5, 10, 30, 0.35), rgba(5, 10, 30, 0.35)),
        url("{BACKGROUND_URL}"),
        linear-gradient(160deg, #0b1d3a 0%, #0f5c5a 45%, #3a1c71 100%);
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}
/* Content panel: ~70% white so the background photo shows through, with a soft blur */
.block-container {{
    background: rgba(255, 255, 255, 0.70);
    -webkit-backdrop-filter: blur(6px);
    backdrop-filter: blur(6px);
    border-radius: 18px;
    padding: 2rem 2.5rem !important;
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
}}
/* Dropdowns: no blinking text cursor and a normal pointer, so they do not look typeable */
[data-baseweb="select"] input {{ caret-color: transparent !important; cursor: pointer !important; }}
[data-baseweb="select"] * {{ cursor: pointer; }}
</style>
""", unsafe_allow_html=True)
st.title("🌍 Smart Travel Destination Recommender")
st.write("Tell us about your trip and we will suggest the destinations that fit you best.")

# Daily cost range of each budget level, taken from the dataset itself
ranges = df.groupby("budget_level")["typical_cost_per_day_usd"].agg(["min", "max"])
budget_help = " | ".join(
    f"{name}: ${int(ranges.loc[lvl, 'min'])}-{int(ranges.loc[lvl, 'max'])} per day"
    for name, lvl in zip(["Low", "Medium", "High"], [1, 2, 3])
)

with st.form("preferences"):
    c1, c2 = st.columns(2)
    c1.selectbox("Budget", BUDGET_OPTIONS, key="f_budget", help=budget_help)
    c2.selectbox("Trip duration", list(DURATION_OPTIONS), key="f_duration")
    c1.selectbox("Preferred weather", WEATHER_OPTIONS, key="f_weather",
                 help="Hot: tropical and desert. Moderate: temperate and "
                      "Mediterranean. Cold: cold climates.")
    c2.multiselect("What do you love to do? (one or more)", ACTIVITY_OPTIONS,
                   key="f_activities")
    c1.selectbox("Travel month", MONTH_OPTIONS, key="f_month",
                 help="Destinations where this month is one of the best "
                      "months get extra points. Choose Any to ignore it.")
    c2.selectbox("Who is travelling?", GROUP_OPTIONS, key="f_group",
                 help="Choose Any to ignore the group type.")
    b1, b2, _ = st.columns([2, 1, 3])
    submitted = b1.form_submit_button("Find my destinations", type="primary")
    b2.form_submit_button("Clear all", on_click=clear_all)

if submitted:
    chosen = st.session_state["f_activities"] or []
    if not chosen:
        st.session_state.pop("query", None)
        st.warning("Please choose at least one activity.")
    else:
        # Saved so the results stay on screen after pressing a download button
        st.session_state["query"] = dict(
            budget=st.session_state["f_budget"],
            duration=st.session_state["f_duration"],
            activities=list(chosen),
            weather=st.session_state["f_weather"],
            month=st.session_state["f_month"],
            group=st.session_state["f_group"])

query = st.session_state.get("query")
if query:
    results = recommend(**query)
    maxp = max_points(query["month"], query["group"])
    active = [k for k in SCORE_COLS if maxp[k] > 0]

    summary = (f"{query['budget']} budget | {query['duration']} | "
               f"{query['weather']} weather | {', '.join(query['activities'])}")
    if query["month"] != "Any":
        summary += f" | {query['month']}"
    if query["group"] != "Any":
        summary += f" | {query['group']}"

    st.subheader("Top recommendations")
    st.caption(summary)
    st.caption("These results are for your last search. Press “Find my destinations” "
               "again after changing your choices.")

    for rank, (_, r) in enumerate(results.iterrows(), 1):
        stars = round(r["match_pct"] / 20)
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"### {rank}. {r['name']}")
            parts = []
            if r["matched"]:
                parts.append("Matches: " + ", ".join(r["matched"]))
            parts.append(f"{r['climate']} climate")
            left.caption(" | ".join(parts))
            right.markdown(f"**{r['match_pct']:.0f}% match**")
            right.markdown("★" * stars + "☆" * (5 - stars))
            st.progress(min(r["match_pct"] / 100, 1.0))
            st.markdown(
                f"**Estimated trip cost:** about ${int(r['trip_cost']):,} "
                f"for {int(r['days'])} days (${int(r['typical_cost_per_day_usd'])}/day)"
            )
            with st.expander("About this destination"):
                info = destination_info(r["name"])
                if info:
                    if info["image"]:
                        st.image(info["image"], width=320)
                    st.write(shorten(info["text"]))
                    st.caption("Source: Wikipedia")
                else:
                    st.write("No description could be loaded for this destination right now.")
                st.link_button(
                    "More photos",
                    "https://www.google.com/search?tbm=isch&q=" + quote(r["name"] + " travel"))
            with st.expander("Why this score?"):
                for k in active:
                    st.progress(
                        min(r[f"pts_{k}"] / maxp[k], 1.0),
                        text=f"{WEIGHT_LABELS[k]}: {r[f'pts_{k}']:.1f} / {maxp[k]:.1f}")
            with st.expander("Details"):
                st.write(r["description"])
                st.write(f"**Trip style:** {r['vibe']}  |  **Best for:** {r['group_size']}")
                st.write(f"**Best months:** {r['best_months']}")
                st.write(f"**Things to do:** {r['activities']}")

    # Charts: compare the top destinations
    st.subheader("Compare the results")
    short_names = results["name"].str.split(",").str[0].values

    st.caption("Where each match score comes from (points out of 100)")
    breakdown = pd.DataFrame(
        {WEIGHT_LABELS[k]: results[f"pts_{k}"].values for k in active},
        index=short_names)
    st.bar_chart(breakdown)

    st.caption("Estimated trip cost (USD)")
    st.bar_chart(pd.Series(results["trip_cost"].values, index=short_names))

    st.download_button("⬇️ Download results (CSV)", make_csv(results, maxp),
                       file_name="top_destinations.csv", mime="text/csv")

with st.expander("How the recommendation score works"):
    st.write(
        "Every destination gets a score out of 100 built from budget fit (30%), "
        "matching activities (30%), weather (20%) and trip cost for your duration "
        "(20%). If you choose a travel month or a group type, they also count "
        "(10% each) and the other weights shrink proportionally. Destinations with "
        "the same score are ordered by how close their daily cost is to the typical "
        "cost of your budget."
    )
