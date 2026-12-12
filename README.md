# RoomYield EG — AI Hotel Booking Cancellation Prediction & Guest Segmentation

**Protecting Net Room Revenue (Net RevPAR) for Independent Egyptian Hotels**

[![Live App](https://img.shields.io/badge/Streamlit_Cloud-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://ml-capstone-roomyield-eg-fsgr5tnessxbzclvpaae2p.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-Tuned_XGBoost_%2B_K--Means-0f4c5c)](notebooks/project.ipynb)
[![Database](https://img.shields.io/badge/Database-Supabase_PostgreSQL-3ECF8E?logo=supabase&logoColor=white)](app/app.py)
[![Dataset License](https://img.shields.io/badge/Dataset_License-CC_BY_4.0-c87d28)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

> نظام ذكاء اصطناعي للتنبؤ بإلغاء الحجوزات الفندقية وتقسيم النزلاء — مصمم للفنادق المستقلة في القاهرة والبحر الأحمر لتحديد الحجوزات عالية خطر الإلغاء مبكراً وتوجيه فريق الحجوزات بالإجراء الأنسب قبل موعد الوصول.

---

## Executive Overview & Business Problem

Egypt's hospitality sector generated **$16.70B in tourism revenue** across **19.0M arrivals in 2025** (with peak coastal occupancy exceeding **90%**), yet independent 3- to 5-star hotels lose perishable room inventory daily due to unpredictable Online Travel Agency (OTA) cancellations (**21.8%** OTA cancellation rate vs. **10.6%** direct) alongside **15%–30%+** OTA commissions. Currently, reservation teams rely on manual Excel guesswork or expensive USD enterprise suites built for global chains.

**RoomYield EG** helps Revenue and Reservations Managers at independent Egyptian hotels protect **Net RevPAR** by predicting each booking's cancellation probability (`is_canceled`) at booking time and matching every guest to a tailored retention action:

- **Live Web App:** [RoomYield EG on Streamlit Cloud](https://ml-capstone-roomyield-eg-fsgr5tnessxbzclvpaae2p.streamlit.app/)
- **Project Deliverables (`reports/`):**
  - [Research Report & Idea Card (PDF)](reports/AbdElRahman_Amr_Research_Report.pdf)
  - [Business Report (PDF)](reports/AbdElRahman_Amr_Business_Report.pdf)
  - [Technical Report (PDF)](reports/AbdElRahman_Amr_Technical_Report.pdf)
  - [Pitch Deck (PDF)](reports/AbdElRahman_Amr_Pitch.pdf)

---

## ML Approach & Strict Leakage Prevention

RoomYield EG combines two complementary machine learning pipelines inside a live Streamlit Cloud web application backed by **Supabase PostgreSQL**:

1. **Supervised Cancellation Prediction (`models/model.joblib`):** A single end-to-end `scikit-learn` `Pipeline` (`ColumnTransformer` + tuned `XGBClassifier`) trained on 29 booking-time features to rank pre-arrival cancellation risk.
2. **Behavioral Guest Segmentation (`models/cluster_pipeline.joblib`):** An unsupervised `SimpleImputer` + `StandardScaler` + `K-Means (k=4)` pipeline (visualized via 2D `PCA`, 46.1% explained variance) that groups reservations into four actionable hospitality playbooks.
3. **Zero Data Leakage Design:** Dropped post-outcome and check-in leakage columns (`reservation_status`, `reservation_status_date`, `assigned_room_type`), extreme sparsity (`company`, 94.31% missing), raw `agent` IDs (replaced with binary `has_agent`), and historical year (`arrival_date_year`) **before** the 80/20 stratified train/test split (`RANDOM_STATE = 42`). All imputers, scalers, and encoders fit strictly inside each cross-validation fold.

---

## Key Verified Performance Metrics

Evaluated strictly once on the untouched 20% stratified holdout test set (**23,842 bookings**: 15,002 stays, 8,840 cancellations; `RANDOM_STATE = 42`; threshold `0.50`):

| Model | 5-Fold CV ROC-AUC | Holdout Test ROC-AUC | F1-Score | Precision | Recall | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Tuned)** | **0.9493** | **0.9529** | **0.8388** | **0.8274** | **0.8506** | **427.8s (60 fits)** |
| XGBoost (Default) | 0.9432 ± 0.0014 | — | 0.8177 | 0.8474 | 0.7901 | 33.4s |
| Random Forest | 0.9390 ± 0.0015 | — | 0.7986 | 0.8742 | 0.7350 | 64.1s |
| LightGBM | 0.9384 ± 0.0013 | — | 0.8064 | 0.8462 | 0.7703 | 20.5s |
| Logistic Regression | 0.8876 ± 0.0011 | — | 0.7120 | 0.8081 | 0.6363 | 27.0s |
| Dummy Baseline | 0.5000 ± 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 5.3s |

- **Holdout Confusion Matrix:** `TN = 13,434` | `FP = 1,568` | `FN = 1,321` | `TP = 7,519` (Accuracy **88.0%**, Specificity **89.5%**).

---

## Behavioral Guest Segments (`K-Means k=4` + `PCA`)

| Segment | Train Bookings | Cancel Rate | Mean Lead Time | Mean ADR (EUR) | Recommended Hotel Playbook |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C0: Short-Stay Standard** | 47,133 | 31% | 46.94 days | €83.50 | Automated WhatsApp confirmation reminder 72h before arrival |
| **C1: Early-Bird Long-Lead** | 23,505 | 55% | 245.84 days | €87.26 | Request 25% partial deposit 30 days prior or offer upgrade lock-in |
| **C2: VIP Engaged Families** | 24,585 | 30% | 77.09 days | €151.54 | Personal VIP welcome call + direct-booking perks (avoid rigid penalties) |
| **C3: Serial Cancelers** | 143 | 85% | 192.88 days | €61.56 | Require 100% upfront prepayment or apply controlled overbooking |

---

## Estimated Annual Business Impact (Mid-Sized Egyptian Hotel)

All financial figures below are illustrative **Estimates** modeled for a representative independent Egyptian hotel (`10,000` annual bookings, `37.08%` baseline cancellation rate, `EGP 7,000` average booking value, `EGP 150` outreach cost per flagged booking, `30%` rescue conversion, `EGP 72,000/year` Pro SaaS plan):

- **Targeted Outreach Cost:** **EGP 571,701** vs. **EGP 1,500,000** blanket calling (**-62%** outreach cost reduction)
- **Bookings Rescued:** **946 bookings/year** (**EGP 6,622,725** gross protected room revenue)
- **Net Annual Value (after EGP 72k SaaS):** **EGP 5,979,023** (**83.0× estimated ROI**, payback **< 1 week** / 11 rescued bookings)
- **Conservative Stress Test (10% rescue rate):** Still delivers **> EGP 1.5M** net annual value (**> 21× ROI**)

---

## Repository Structure

```text
ml-capstone-roomyield-eg/
├── app/
│   └── app.py                                   # Streamlit Cloud app (single + batch CSV scoring & Supabase logging)
├── data/
│   └── .gitkeep                                 # Place hotel_bookings.csv here locally (raw CSV excluded via .gitignore)
├── models/
│   ├── model.joblib                             # Tuned XGBoost leak-free sklearn Pipeline (6.15 MB)
│   └── cluster_pipeline.joblib                  # K-Means (k=4) + StandardScaler segmentation pipeline
├── notebooks/
│   └── project.ipynb                            # End-to-end 10-point audit, CV ladder, tuning, K-Means & ROI
├── reports/
│   ├── AbdElRahman_Amr_Research_Report.pdf      # Deep Research report + Idea Card on page 1
│   ├── AbdElRahman_Amr_Business_Report.pdf      # 12-section commercial & investor brief
│   ├── AbdElRahman_Amr_Technical_Report.pdf     # 10-section ML architecture, error analysis & reproducibility
│   └── AbdElRahman_Amr_Pitch.pdf                # Commercial & technical pitch deck
├── requirements.txt
└── README.md
```

---

## Quick Start (How to Run Locally)

1. **Clone the repository and install dependencies:**

   ```bash
   git clone https://github.com/TH3L10N/ml-capstone-roomyield-eg.git
   cd ml-capstone-roomyield-eg
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Supabase credentials (optional — app runs cleanly in offline scoring mode if omitted):**
   Create `.streamlit/secrets.toml` (excluded from Git via `.gitignore`):

   ```toml
   SUPABASE_URL = "https://your-project-id.supabase.co"
   SUPABASE_KEY = "your-anon-public-key"
   ```

3. **Launch the Streamlit web application:**

   ```bash
   streamlit run app/app.py
   ```

4. **Reproduce the ML notebook (`RANDOM_STATE = 42`):**
   Download `hotel_bookings.csv` from the [Hotel Booking Demand dataset on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) into `data/hotel_bookings.csv`, then open `notebooks/project.ipynb` and run **Restart & Run All**.

---

## Dataset & Attribution

- **Baseline Dataset:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) — Nuno Antonio, Ana de Almeida, and Luis Nunes (*Data in Brief*, 2019; **119,390 rows × 32 columns**; real anonymized PMS records; License: **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**).
- **Domain-Shift & Calibration Note:** Baseline weights are trained on 2015–2017 Portuguese hotel records (EUR); Supabase logs every scored booking with an `actual_status` field designed for periodic local retraining on verified Egyptian PMS check-in outcomes.

**Author:** AbdElRahman Amr
