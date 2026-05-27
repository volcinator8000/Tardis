import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Theming
# ---------------------------------------------------------------------------
st.set_page_config(page_title="TARDIS: Train Delay Predictor", page_icon="", layout="wide")
sns.set_theme(style="whitegrid")

FEATURE_COLUMNS = [
    "Departure station encoded",
    "Arrival station encoded",
    "Year",
    "Month",
    "Average journey time",
    "Number of scheduled trains",
    "Average delay of all trains at departure",
]

MODEL_FILES = {
    "Random Forest": "model.joblib",
    "HistGradientBoosting": "model2.joblib",
    "XGBoost": "model3.joblib",
}

CAUSE_COLS = [
    "Pct delay due to external causes",
    "Pct delay due to infrastructure",
    "Pct delay due to traffic management",
    "Pct delay due to rolling stock",
    "Pct delay due to station management and equipment reuse",
    "Pct delay due to passenger handling (crowding, disabled persons, connections)",
]
CAUSE_LABELS = [
    "External",
    "Infrastructure",
    "Traffic mgmt",
    "Rolling stock",
    "Station mgmt",
    "Passenger handling",
]

# ---------------------------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m", errors="coerce")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Average delay of all trains at arrival"] = df[
        "Average delay of all trains at arrival"
    ].clip(lower=0)
    return df

def _model_mtimes():
    return tuple(
        os.path.getmtime(p) if os.path.exists(p) else 0 for p in MODEL_FILES.values()
    )

@st.cache_resource(hash_funcs={tuple: lambda t: t})
def load_models(_mtimes):
    loaded = {}
    for name, path in MODEL_FILES.items():
        if pd.io.common.file_exists(path):
            loaded[name] = joblib.load(path)
    return loaded

df = load_data()
try:
    available_models = load_models(_mtimes=_model_mtimes())
    models_loaded = bool(available_models)
except Exception as exc:
    st.error(f"Could not load models: {exc}")
    models_loaded = False
    available_models = {}

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("TARDIS Menu")
view = st.sidebar.radio("Navigation", ["Data & Graphs", "Delay Predictor"])

# ===========================================================================
# VIEW 1: DATA & GRAPHS
# ===========================================================================
if view == "Data & Graphs":
    st.title("Network Analysis & EDA")
    st.markdown("Explore historical train performance and delay distributions across the SNCF network.")

    # Filters (Only show on EDA page)
    st.sidebar.header("Filters")
    all_dep = sorted(df["Departure station"].dropna().unique())
    all_arr = sorted(df["Arrival station"].dropna().unique())
    years = sorted(df["Year"].dropna().unique().astype(int))

    sel_dep = st.sidebar.multiselect("Departure station", all_dep, default=[])
    sel_arr = st.sidebar.multiselect("Arrival station", all_arr, default=[])
    sel_years = st.sidebar.select_slider(
        "Year range",
        options=years,
        value=(int(min(years)), int(max(years))),
    )

    df_f = df.copy()
    if sel_dep:
        df_f = df_f[df_f["Departure station"].isin(sel_dep)]
    if sel_arr:
        df_f = df_f[df_f["Arrival station"].isin(sel_arr)]
    df_f = df_f[df_f["Year"].between(sel_years[0], sel_years[1])]

    # 1. Summary statistics
    st.header("Network Summary Statistics")
    c1, c2, c3, c4 = st.columns(4)
    avg_delay = df_f["Average delay of all trains at arrival"].mean()
    total_trains = df_f["Number of scheduled trains"].sum()
    total_cancelled = df_f["Number of cancelled trains"].sum()
    cancel_rate = total_cancelled / total_trains * 100 if total_trains > 0 else 0

    c1.metric("Avg Arrival Delay", f"{avg_delay:.2f} min")
    c2.metric("Total Scheduled Trains", f"{total_trains:,.0f}")
    c3.metric("Total Cancelled Trains", f"{total_cancelled:,.0f}")
    c4.metric("Cancellation Rate", f"{cancel_rate:.2f}%")
    st.divider()

    # 2. Delay distribution + monthly trend
    st.header("Delay Distribution Analysis")
    col_a, col_b = st.columns(2)

    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(
            df_f["Average delay of all trains at arrival"].dropna(),
            bins=50, kde=True, ax=ax, color="royalblue",
        )
        ax.set_xlim(0, 30)
        ax.set_title("Arrival Delay Distribution (minutes)")
        ax.set_xlabel("Delay (min)")
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        st.pyplot(fig)

    with col_b:
        monthly = df_f.groupby("Date")["Average delay of all trains at arrival"].mean().dropna()
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        monthly.plot(ax=ax2, color="steelblue", linewidth=2)
        ax2.set_title("Mean Arrival Delay Over Time")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Avg delay (min)")
        plt.tight_layout()
        st.pyplot(fig2)
    st.divider()

    # 3. Station-level comparative analysis
    st.header("Station-Level Analysis")
    col_c, col_d = st.columns(2)

    with col_c:
        top_n = st.slider("Number of top delayed stations to show", 5, 20, 10)
        top_dep = (
            df_f.groupby("Departure station")["Average delay of all trains at arrival"]
            .mean().nlargest(top_n).sort_values()
        )
        fig3, ax3 = plt.subplots(figsize=(6, top_n * 0.4 + 1))
        ax3.barh(top_dep.index, top_dep.values, color="salmon")
        ax3.set_title(f"Top {top_n} Departure Stations by Avg Delay")
        ax3.set_xlabel("Avg delay (min)")
        plt.tight_layout()
        st.pyplot(fig3)

    with col_d:
        monthly_box = df_f[["Month", "Average delay of all trains at arrival"]].dropna()
        fig4, ax4 = plt.subplots(figsize=(6, top_n * 0.4 + 1))
        sns.boxplot(
            data=monthly_box, x="Month", y="Average delay of all trains at arrival",
            showfliers=False, palette="Blues", ax=ax4,
        )
        ax4.set_title("Delay Distribution by Month")
        ax4.set_xlabel("Month")
        ax4.set_ylabel("Avg delay (min)")
        plt.tight_layout()
        st.pyplot(fig4)
    st.divider()

    # 4. Correlation heatmap + delay causes
    st.header("Correlations & Delay Causes")
    col_e, col_f = st.columns(2)

    with col_e:
        corr_cols = [
            "Average journey time", "Number of scheduled trains", "Number of cancelled trains",
            "Average delay of all trains at departure", "Average delay of all trains at arrival",
            "Number of trains delayed > 15min", "Number of trains delayed > 30min",
        ]
        corr = df_f[corr_cols].corr()
        short = ["Journey time", "Scheduled", "Cancelled", "Dep delay", "Arr delay", ">15 min", ">30 min"]
        corr.columns = short
        corr.index = short
        fig5, ax5 = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax5,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
        )
        ax5.set_title("Correlation Matrix")
        plt.tight_layout()
        st.pyplot(fig5)

    with col_f:
        cause_means = df_f[CAUSE_COLS].mean()
        fig6, ax6 = plt.subplots(figsize=(6, 5))
        ax6.barh(CAUSE_LABELS, cause_means.values, color="coral")
        ax6.set_xlabel("Average % contribution")
        ax6.set_title("Breakdown of Delay Causes")
        ax6.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig6)

# ===========================================================================
# VIEW 2: DELAY PREDICTOR
# ===========================================================================
elif view == "Delay Predictor":
    st.title("Journey Delay Predictor")
    st.markdown("Enter journey details below to predict the expected arrival delay using our machine learning models.")

    if models_loaded:
        with st.form("prediction_form"):
            st.subheader("Train & Journey Details")
            c1, c2 = st.columns(2)
            with c1:
                dep_station = st.selectbox("Departure Station", sorted(df["Departure station"].dropna().unique()))
                arr_station = st.selectbox("Arrival Station", sorted(df["Arrival station"].dropna().unique()))
                year = st.selectbox("Year", [2024, 2025, 2026])
                month = st.slider("Month", 1, 12, 6)
            with c2:
                journey_time = st.number_input("Average Journey Time (minutes)", min_value=10, max_value=600, value=120)
                scheduled_trains = st.number_input("Scheduled Trains (monthly route volume)", min_value=1, max_value=1000, value=100)
                dep_delay = st.number_input("Average Departure Delay (minutes)", min_value=0.0, max_value=60.0, value=3.0, step=0.5)
            submitted = st.form_submit_button("🚀 Predict Expected Delay", use_container_width=True)

        if submitted:
            st.markdown("### Model Predictions")
            # Create columns dynamically based on how many models are loaded
            model_cols = st.columns(len(available_models))
            # Dictionary to store successful predictions for feature importance
            successful_preds = {}

            for idx, (m_name, m_data) in enumerate(available_models.items()):
                try:
                    le_dep = m_data["le_dep"]
                    le_arr = m_data["le_arr"]
                    model = m_data["model"]

                    dep_encoded = le_dep.transform([dep_station])[0]
                    arr_encoded = le_arr.transform([arr_station])[0]
                    input_features = pd.DataFrame(
                        [[dep_encoded, arr_encoded, year, month, journey_time, scheduled_trains, dep_delay]],
                        columns=FEATURE_COLUMNS,
                    )
                    prediction = model.predict(input_features)[0]
                    successful_preds[m_name] = model
                    model_cols[idx].metric(label=f"{m_name}", value=f"{prediction:.2f} min")
                except ValueError:
                    model_cols[idx].error(f"Encoding Error: Station not in {m_name} training set.")
                except Exception as e:
                    model_cols[idx].error(f"Error evaluating {m_name}")

            # Show feature importance for the first successfully loaded model that supports it
            st.divider()
            st.subheader("Feature Impact Insight")
            st.markdown("The chart below shows which variables our models prioritize when calculating your delay.")
            importance_plotted = False
            for m_name, model in successful_preds.items():
                if hasattr(model, "feature_importances_") and not importance_plotted:
                    importances = model.feature_importances_
                    feat_names = ["Departure station", "Arrival station", "Year", "Month", "Journey time", "Scheduled trains", "Departure delay"]
                    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values("Importance")
                    fig7, ax7 = plt.subplots(figsize=(8, 3))
                    ax7.barh(fi_df["Feature"], fi_df["Importance"], color="mediumseagreen")
                    ax7.set_xlabel("Importance score")
                    ax7.set_title(f"Feature Importance ({m_name})")
                    plt.tight_layout()
                    st.pyplot(fig7)
                    importance_plotted = True
            if not importance_plotted:
                st.info("Feature importance extraction is not natively supported for the active models.")
            # --- NEW R² SCORE SECTION ---
            st.divider()
            st.subheader("🎯 Baseline Model Performance")
            st.markdown("For context, here is the baseline variance in delay times that each model is able to explain (R² score) based on the test data:")
            r2_cols = st.columns(3)
            r2_cols[0].metric(label="Random Forest R²", value="0.52")
            r2_cols[1].metric(label="HistGradientBoosting R²", value="0.55")
            r2_cols[2].metric(label="XGBoost R²", value="0.56")
    else:
        st.error("No trained models found. Please run the notebook training scripts first.")
