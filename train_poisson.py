import pandas as pd
import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
TRAIN_FILE = f"{DATA_DIR}/2022_2026_stat_data.csv"
PRED_FILE  = f"{DATA_DIR}/2026FIFA.csv"
OUTPUT_FILE = f"{DATA_DIR}/2026FIFA_predicted.csv"

FEATURES = [
    "home_fifa_rank",
    "away_fifa_rank",
    "rank_diff",
    "home_rank_change",
    "away_rank_change",
]

# ── 1. Load & clean training data ────────────────────────────────────────────
train = pd.read_csv(TRAIN_FILE)
train.columns = train.columns.str.strip()          # remove accidental spaces

# Drop rows that have no match stats (e.g. 2026 placeholders in training set)
train = train.dropna(subset=FEATURES + ["home_goals", "away_goals"])

X_train = train[FEATURES]
y_home  = train["home_goals"].astype(int)
y_away  = train["away_goals"].astype(int)

print(f"Training rows used: {len(train)}")

# ── 2. Build Poisson pipelines (scale → Poisson) ─────────────────────────────
def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("poisson", PoissonRegressor(alpha=1.0, max_iter=300)),
    ])

model_home = make_pipeline()
model_away = make_pipeline()

model_home.fit(X_train, y_home)
model_away.fit(X_train, y_away)

# ── 3. In-sample evaluation ───────────────────────────────────────────────────
pred_home_train = model_home.predict(X_train)
pred_away_train = model_away.predict(X_train)

print("\n=== In-sample metrics (training data) ===")
print(f"Home goals  MAE : {mean_absolute_error(y_home, pred_home_train):.3f}")
print(f"Home goals  RMSE: {np.sqrt(mean_squared_error(y_home, pred_home_train)):.3f}")
print(f"Away goals  MAE : {mean_absolute_error(y_away, pred_away_train):.3f}")
print(f"Away goals  RMSE: {np.sqrt(mean_squared_error(y_away, pred_away_train)):.3f}")

# ── 4. Load prediction file & predict ────────────────────────────────────────
pred_df = pd.read_csv(PRED_FILE)
pred_df.columns = pred_df.columns.str.strip()

X_pred = pred_df[FEATURES]

predicted_home = model_home.predict(X_pred)
predicted_away = model_away.predict(X_pred)

# Round to nearest integer (expected goals → discrete score)
pred_df["pred_goal_home_team"] = np.round(predicted_home).astype(int)
pred_df["pred_goal_away_team"] = np.round(predicted_away).astype(int)

# Keep actual goals where already known, fill missing with prediction
pred_df["goal_home_team"] = pred_df["goal_home_team"].combine_first(
    pd.Series(predicted_home, index=pred_df.index)
)
pred_df["goal_away_team"] = pred_df["goal_away_team"].combine_first(
    pd.Series(predicted_away, index=pred_df.index)
)

# ── 5. Save results ───────────────────────────────────────────────────────────
pred_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nPredictions saved to: {OUTPUT_FILE}")

# ── 6. Preview ────────────────────────────────────────────────────────────────
display_cols = ["match_id", "home_team", "away_team",
                "pred_goal_home_team", "pred_goal_away_team"]
print("\n=== Predicted scores (all 72 matches) ===")
print(pred_df[display_cols].to_string(index=False))

## check result
# import pandas as pd
# df_result = pd.read_csv('data\\2026FIFA_predicted.csv')