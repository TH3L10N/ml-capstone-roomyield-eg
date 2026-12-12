from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from supabase import create_client, Client

# 1. Page configuration
st.set_page_config(
    page_title="RoomYield EG — Hotel Cancellation Intelligence",
    page_icon="🏨",
    layout="wide",
)

# 2. Paths (works both locally and on Streamlit Community Cloud)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
CLUSTER_PATH = BASE_DIR / "models" / "cluster_pipeline.joblib"

# 3. Behavioral segment metadata (exact match with project.ipynb K-Means clusters)
CLUSTER_INFO = {
    0: {
        "name": "Short-Stay Standard Travelers",
        "action": "Send automated WhatsApp confirmation 72 hours before check-in.",
    },
    1: {
        "name": "Early-Bird Long-Lead Planners",
        "action": "Request a 25% partial deposit 30 days prior or offer a free room-upgrade lock-in.",
    },
    2: {
        "name": "High-Value Engaged Families (VIP)",
        "action": "Prioritize VIP welcome call and offer direct-booking loyalty perks (free airport pickup).",
    },
    3: {
        "name": "Serial Cancelers (Extreme Risk)",
        "action": "Require a 100% non-refundable prepayment immediately or apply controlled overbooking.",
    },
}

CLUSTER_FEATURES = [
    "lead_time",
    "total_nights",
    "total_guests",
    "adr",
    "total_of_special_requests",
    "previous_cancellations",
]

MONTH_TO_WEEK = {
    "January": 3, "February": 7, "March": 11, "April": 16,
    "May": 20, "June": 24, "July": 29, "August": 33,
    "September": 37, "October": 42, "November": 46, "December": 50,
}


# 4. Load trained pipelines once and cache in memory
@st.cache_resource
def load_models():
    cancel_model = joblib.load(MODEL_PATH)
    cluster_model = joblib.load(CLUSTER_PATH)
    return cancel_model, cluster_model


# 5. Initialize Supabase client safely from .streamlit/secrets.toml
@st.cache_resource
def init_supabase() -> Client | None:
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]
        return create_client(url, key)
    except Exception:
        return None


def save_prediction(supabase: Client | None, record: dict) -> bool:
    if supabase is None:
        return False
    try:
        supabase.table("booking_predictions").insert(record).execute()
        return True
    except Exception as e:
        st.warning(f"Could not save to Supabase: {e}")
        return False


def fetch_history(supabase: Client | None, limit: int = 50) -> pd.DataFrame:
    if supabase is None:
        return pd.DataFrame()
    try:
        res = (
            supabase.table("booking_predictions")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return pd.DataFrame(res.data)
    except Exception:
        return pd.DataFrame()


# 6. Feature engineering helper (matches Cell 12 of project.ipynb exactly)
def prepare_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    if "meal" in df.columns:
        df["meal"] = df["meal"].replace("Undefined", "SC")
    df["children"] = df["children"].fillna(0)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    if "has_agent" not in df.columns:
        if "agent" in df.columns:
            df["has_agent"] = df["agent"].notna().astype(int)
        else:
            df["has_agent"] = (df["market_segment"].isin(["Online TA", "Offline TA/TO"])).astype(int)
    df["prev_cancel_ratio"] = df["previous_cancellations"] / (
        df["previous_cancellations"] + df["previous_bookings_not_canceled"] + 1
    )
    return df


def classify_risk(prob: float) -> tuple[str, str]:
    if prob >= 0.65:
        return "High Risk", "🔴"
    if prob >= 0.35:
        return "Medium Risk", "🟡"
    return "Low Risk", "🟢"

    # 7. Load models & database connection
cancel_model, cluster_model = load_models()
supabase = init_supabase()

# 8. App Header
st.title("🏨 RoomYield EG — Hotel Cancellation Intelligence")
st.caption(
    "Predict booking cancellations before check-in, segment guest behavior, "
    "and protect Net RevPAR for independent Egyptian hotels."
)

tab1, tab2, tab3 = st.tabs(
    [
        "🎯 Single Booking Prediction",
        "📂 Batch CSV Scoring",
        "📊 History & Business Impact",
    ]
)

# ================= TAB 1: SINGLE PREDICTION =================
with tab1:
    st.subheader("Score a Single Booking")
    with st.form("single_booking_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            hotel = st.selectbox("Hotel Type", ["City Hotel", "Resort Hotel"])
            lead_time = st.number_input("Lead Time (days before arrival)", 0, 500, 60)
            arrival_date_month = st.selectbox(
                "Arrival Month", list(MONTH_TO_WEEK.keys()), index=6
            )
            stays_in_week_nights = st.number_input("Week Nights (Mon-Fri)", 0, 30, 2)
            stays_in_weekend_nights = st.number_input("Weekend Nights (Sat-Sun)", 0, 14, 1)

        with col2:
            adults = st.number_input("Adults", 1, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            adr = st.number_input(
                "Average Daily Rate — ADR (EUR model scale)", 10.0, 500.0, 110.0, step=5.0
            )
            deposit_type = st.selectbox(
                "Deposit Type", ["No Deposit", "Non Refund", "Refundable"]
            )
            meal = st.selectbox("Meal Plan", ["BB", "HB", "FB", "SC"])

        with col3:
            market_segment = st.selectbox(
                "Market Segment",
                ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"],
            )
            customer_type = st.selectbox(
                "Customer Type", ["Transient", "Transient-Party", "Contract", "Group"]
            )
            country = st.selectbox(
                "Guest Country (ISO-3)",
                ["EGY", "PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "NLD", "USA", "Other"],
            )
            previous_cancellations = st.number_input("Previous Cancellations", 0, 30, 0)
            total_of_special_requests = st.number_input("Special Requests", 0, 5, 0)
            required_car_parking_spaces = st.number_input("Car Parking Spaces", 0, 3, 0)

        submitted = st.form_submit_button("Predict Cancellation Risk", use_container_width=True)

    if submitted:
        dist_channel = (
            "Direct"
            if market_segment == "Direct"
            else ("Corporate" if market_segment == "Corporate" else "TA/TO")
        )

        input_df = pd.DataFrame(
            [
                {
                    "hotel": hotel,
                    "lead_time": lead_time,
                    "arrival_date_month": arrival_date_month,
                    "arrival_date_week_number": MONTH_TO_WEEK[arrival_date_month],
                    "arrival_date_day_of_month": 15,
                    "stays_in_weekend_nights": stays_in_weekend_nights,
                    "stays_in_week_nights": stays_in_week_nights,
                    "adults": adults,
                    "children": children,
                    "babies": 0,
                    "meal": meal,
                    "country": country,
                    "market_segment": market_segment,
                    "distribution_channel": dist_channel,
                    "is_repeated_guest": 0,
                    "previous_cancellations": previous_cancellations,
                    "previous_bookings_not_canceled": 0,
                    "reserved_room_type": "A",
                    "booking_changes": 0,
                    "deposit_type": deposit_type,
                    "days_in_waiting_list": 0,
                    "customer_type": customer_type,
                    "adr": adr,
                    "required_car_parking_spaces": required_car_parking_spaces,
                    "total_of_special_requests": total_of_special_requests,
                }
            ]
        )

        df_feat = prepare_features(input_df)
        prob = float(cancel_model.predict_proba(df_feat)[0, 1])
        cluster_id = int(cluster_model.predict(df_feat[CLUSTER_FEATURES])[0])

        risk_level, icon = classify_risk(prob)
        seg = CLUSTER_INFO[cluster_id]

        m1, m2, m3 = st.columns(3)
        m1.metric("Cancellation Probability", f"{prob * 100:.1f}%")
        m2.metric("Risk Tier", f"{icon} {risk_level}")
        m3.metric("Guest Segment", seg["name"])

        st.info(f"**Recommended Hotel Action:** {seg['action']}")

        saved = save_prediction(
            supabase,
            {
                "hotel": hotel,
                "lead_time": int(lead_time),
                "total_nights": int(df_feat["total_nights"].iloc[0]),
                "total_guests": int(df_feat["total_guests"].iloc[0]),
                "adr": float(adr),
                "deposit_type": deposit_type,
                "market_segment": market_segment,
                "cancel_probability": round(prob, 4),
                "risk_level": risk_level,
                "guest_segment": seg["name"],
                "recommended_action": seg["action"],
            },
        )
        if saved:
            st.success("Prediction logged to Supabase (`booking_predictions`).")

# ================= TAB 2: BATCH CSV SCORING =================
with tab2:
    st.subheader("Batch Score Bookings from PMS Export (CSV)")
    uploaded = st.file_uploader(
        "Upload a CSV file following the hotel_bookings.csv schema", type=["csv"]
    )
    if uploaded is not None:
        raw_batch = pd.read_csv(uploaded)
        drop_cols = [
            "is_canceled",
            "reservation_status",
            "reservation_status_date",
            "assigned_room_type",
            "company",
            "arrival_date_year",
        ]
        df_batch = prepare_features(raw_batch.drop(columns=[c for c in drop_cols if c in raw_batch.columns]))
        if "agent" in df_batch.columns:
            df_batch = df_batch.drop(columns=["agent"])

        try:
            probs = cancel_model.predict_proba(df_batch)[:, 1]
            clusters = cluster_model.predict(df_batch[CLUSTER_FEATURES])

            out = raw_batch.copy()
            out["cancel_probability"] = np.round(probs, 4)
            out["risk_level"] = [classify_risk(p)[0] for p in probs]
            out["guest_segment"] = [CLUSTER_INFO[int(c)]["name"] for c in clusters]
            out["recommended_action"] = [CLUSTER_INFO[int(c)]["action"] for c in clusters]

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Bookings Scored", f"{len(out):,}")
            b2.metric("High-Risk Bookings", f"{(out['risk_level'] == 'High Risk').sum():,}")
            b3.metric("Avg Cancellation Risk", f"{probs.mean() * 100:.1f}%")

            st.dataframe(out.head(25), use_container_width=True)
            st.download_button(
                label="Download Scored CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="roomyield_scored_bookings.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Could not score CSV. Verify required columns exist. Details: {e}")

# ================= TAB 3: HISTORY & BUSINESS IMPACT =================
with tab3:
    st.subheader("Live Prediction Log (Supabase)")
    history_df = fetch_history(supabase)
    if not history_df.empty:
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("No predictions logged yet (or Supabase secrets not configured). Submit a booking in Tab 1.")

    st.subheader("Estimated Annual Business Impact (Mid-Sized Egyptian Hotel — Estimate)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test ROC-AUC", "0.9529", "Recall: 85.1%")
    k2.metric("Bookings Rescued / Yr", "946", "Estimate (30% rate)")
    k3.metric("Net Annual Value", "EGP 5,979,023", "After EGP 72k SaaS")
    k4.metric("Estimated ROI", "83.0x", "Cost: EGP 571,701")

    with st.expander("Model Scope & Honest Limitations"):
        st.markdown(
            "- **Training Baseline**: Tuned `XGBoost` pipeline trained on 119,208 cleaned records from the public "
            "Hotel Booking Demand dataset (2015–2017, CC BY 4.0) with strict leak-free preprocessing.\n"
            "- **Known Dataset Quirk**: `deposit_type = Non Refund` carries unusually high weight in the Portuguese "
            "dataset due to historical group/OTA block cancellations. Egyptian hotel deployments calibrate decision "
            "thresholds using the `actual_status` feedback loop stored in Supabase.\n"
            "- **Financial Figures**: All EGP revenue and ROI figures are clearly labeled **Estimates** for a "
            "10,000-booking/year independent hotel (avg booking value EGP 7,000, intervention cost EGP 150)."
        )

        