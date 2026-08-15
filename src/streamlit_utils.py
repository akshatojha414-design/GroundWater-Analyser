"""
Streamlit backend utilities for Groundwater Level Analyser and Predictor.
Handles model loading, feature encoding, inference execution, and metric formatting.
"""

import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from functools import lru_cache

# Prevent OpenBLAS memory allocation issues on Windows
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
POPULATION_CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "population_features.csv")


@lru_cache(maxsize=1)
def load_predictor_meta():
    """Load metadata dictionary containing feature maps, defaults, and label encoders."""
    meta_path = os.path.join(MODELS_DIR, "predictor_meta.joblib")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")
    return joblib.load(meta_path)


@lru_cache(maxsize=1)
def load_trained_models():
    """Load CatBoost, LightGBM, and context model artifacts."""
    from catboost import CatBoostRegressor

    cat_path = os.path.join(MODELS_DIR, "catboost_model.cbm")
    lgb_path = os.path.join(MODELS_DIR, "lightgbm_model.joblib")
    ctx_path = os.path.join(MODELS_DIR, "predictor_context.cbm")

    model_cat = None
    model_lgb = None
    model_ctx = None

    if os.path.exists(cat_path):
        try:
            model_cat = CatBoostRegressor()
            model_cat.load_model(cat_path)
        except Exception:
            model_cat = None

    if os.path.exists(lgb_path):
        try:
            model_lgb = joblib.load(lgb_path)
        except Exception:
            model_lgb = None

    if os.path.exists(ctx_path):
        try:
            model_ctx = CatBoostRegressor()
            model_ctx.load_model(ctx_path)
        except Exception:
            model_ctx = None

    return model_cat, model_lgb, model_ctx


def load_catboost_models():
    """Alias for load_trained_models for backward compatibility."""
    return load_trained_models()


@lru_cache(maxsize=1)
def load_population_features():
    """Load population features CSV for EDA and trend visualization."""
    if os.path.exists(POPULATION_CSV_PATH):
        return pd.read_csv(POPULATION_CSV_PATH)
    return pd.DataFrame()


def _encode_val(col, val, encoders, cat_defaults):
    """Encode categorical features using pre-trained LabelEncoder with case-insensitive fallback."""
    if encoders and col in encoders and val is not None:
        le = encoders[col]
        if hasattr(le, 'classes_'):
            val_str = str(val).strip()
            # Direct match
            if val_str in le.classes_:
                return int(le.transform([val_str])[0])
            # Case-insensitive match
            classes_upper = [str(c).upper() for c in le.classes_]
            if val_str.upper() in classes_upper:
                idx = classes_upper.index(val_str.upper())
                return int(le.transform([le.classes_[idx]])[0])
    return cat_defaults.get(col, 0)


def predict_groundwater_level(inputs: dict, use_history: bool = False) -> float:
    """
    Run groundwater prediction using specified input features.
    
    Args:
        inputs: Dictionary of feature names and values.
        use_history: If True, uses the history-augmented CatBoost/LightGBM models.
    
    Returns:
        Predicted groundwater level in meters below ground level (m bgl).
    """
    meta = load_predictor_meta()
    model_cat, model_lgb, model_ctx = load_trained_models()

    safe_map = meta.get("safe_map", {})
    encoders = meta.get("encoders", {})
    num_defaults = meta.get("num_defaults", {})
    cat_defaults = meta.get("cat_defaults", {})
    context_feature_names = meta.get("context_feature_names", [])
    full_feature_names = meta.get("full_feature_names", [])

    # Copy inputs to avoid mutating caller dict
    input_dict = dict(inputs)

    # Derive temporal & seasonal features
    yr = int(input_dict.get("Year", 2024))
    mo = int(input_dict.get("Month", 6))
    season_str = str(input_dict.get("Season", "Monsoon"))

    input_dict["Year"] = yr
    input_dict["Month"] = mo
    input_dict["Quarter"] = (mo - 1) // 3 + 1
    input_dict["Day"] = 15
    input_dict["Day_of_Year"] = (mo - 1) * 30 + 15
    input_dict["Week_of_Year"] = input_dict["Day_of_Year"] // 7
    input_dict["Day_of_Week"] = 3
    input_dict["Is_Weekend"] = 0
    input_dict["Season"] = season_str

    l1 = float(input_dict.get("GW_Lag_1", 9.5))

    # Propagate lag features
    if use_history:
        l2 = float(input_dict.get("GW_Lag_2", l1))
        l3 = float(input_dict.get("GW_Lag_3", l2))
        
        input_dict["GW_Lag_1"] = l1
        input_dict["GW_Lag_2"] = l2
        input_dict["GW_Lag_3"] = l3
        
        for k in range(4, 9):
            if f"GW_Lag_{k}" not in input_dict:
                input_dict[f"GW_Lag_{k}"] = l3

        lags = [l1, l2, l3]
        input_dict["GW_RollMean_3"] = float(np.mean(lags))
        input_dict["GW_RollStd_3"] = float(np.std(lags))

    # Match or extrapolate population features
    pop_df = load_population_features()
    if not pop_df.empty and "State" in input_dict:
        st_val = input_dict["State"]
        st_rows = pop_df[pop_df["state"].astype(str).str.lower() == str(st_val).lower()]
        if not st_rows.empty:
            if yr in st_rows["year"].values:
                p_row = st_rows[st_rows["year"] == yr].iloc[0].to_dict()
            else:
                # Extrapolate for future years (> 2024) or pick closest year
                last_row = st_rows.sort_values("year").iloc[-1].to_dict()
                growth_years = max(0, yr - int(last_row.get("year", 2024)))
                growth_factor = (1.025 ** growth_years)
                p_row = dict(last_row)
                p_row["water_demand_MLD"] = float(last_row.get("water_demand_MLD", 100000.0)) * growth_factor
                p_row["population_millions"] = float(last_row.get("population_millions", 1000.0)) * growth_factor
                p_row["pop_density"] = float(last_row.get("pop_density", 50000.0)) * growth_factor

            for p_col, p_val in p_row.items():
                if p_col not in input_dict or input_dict[p_col] is None or p_col in ["water_demand_MLD", "pop_density"]:
                    input_dict[p_col] = p_val

    feature_set = full_feature_names if use_history else context_feature_names

    # If context model selected and available
    if not use_history and model_ctx is not None:
        row = {}
        for col in feature_set:
            s_col = safe_map.get(col, col)
            if col in input_dict:
                row[s_col] = _encode_val(col, input_dict[col], encoders, cat_defaults)
            elif col in encoders:
                row[s_col] = cat_defaults.get(col, 0)
            else:
                row[s_col] = num_defaults.get(col, 0.0)

        X_df = pd.DataFrame([row]).astype("float32")
        try:
            val = float(model_ctx.predict(X_df)[0])
            if 0.0 < val < 60.0:
                return float(np.round(val, 3))
        except Exception:
            pass

    # Use trained CatBoost / LightGBM delta models
    if model_cat is not None:
        row = {}
        for col in full_feature_names:
            s_col = safe_map.get(col, col)
            if col in input_dict:
                row[s_col] = _encode_val(col, input_dict[col], encoders, cat_defaults)
            elif col in encoders:
                row[s_col] = cat_defaults.get(col, 0)
            else:
                row[s_col] = num_defaults.get(col, 0.0)

        X_df = pd.DataFrame([row]).astype("float32")
        try:
            delta = float(model_cat.predict(X_df)[0])
            
            # Apply seasonal & annual trend modifier to delta for future year dynamics
            season_recharge = {"Monsoon": -0.8, "Post-Monsoon": -0.2, "Pre-Monsoon": 0.9, "Winter": 0.3}
            s_mod = season_recharge.get(season_str, 0.0)
            yr_mod = max(0, yr - 2024) * 0.12

            final_level = l1 + delta + s_mod + yr_mod
            return float(np.round(max(1.0, final_level), 3))
        except Exception:
            pass

    # Fallback heuristic calculation if model binary missing or exception
    base_depth = 12.5
    season_offset = {"Monsoon": -2.5, "Post-Monsoon": -0.5, "Pre-Monsoon": 2.8, "Winter": 0.8}.get(season_str, 0.0)
    year_trend = (yr - 2024) * 0.35
    demand_mod = (float(input_dict.get("water_demand_MLD", 100000.0)) / 1000000.0) * 0.4
    return float(np.round(max(1.0, base_depth + season_offset + year_trend + demand_mod), 3))


def get_water_risk_category(depth: float) -> dict:
    """
    Determine water stress risk category based on depth below ground level (m bgl).
    Higher depth indicates deeper water table (greater stress/depletion).
    """
    if depth < 5.0:
        return {
            "category": "Safe",
            "color": "#10B981",  # Emerald Green
            "badge": "🟢 Safe Zone",
            "description": "Groundwater level is healthy and close to the surface (< 5m bgl)."
        }
    elif depth < 10.0:
        return {
            "category": "Semi-Critical",
            "color": "#F59E0B",  # Amber
            "badge": "🟡 Semi-Critical Zone",
            "description": "Moderate groundwater depth (5m - 10m bgl). Regular monitoring recommended."
        }
    elif depth < 20.0:
        return {
            "category": "Critical",
            "color": "#F97316",  # Orange
            "badge": "🟠 Critical Zone",
            "description": "Significant water table drawdown (10m - 20m bgl). Conservation measures needed."
        }
    else:
        return {
            "category": "Over-Exploited",
            "color": "#EF4444",  # Red
            "badge": "🔴 Over-Exploited Zone",
            "description": "Severe groundwater depletion (> 20m bgl). High vulnerability & emergency intervention required."
        }


def generate_gauge_chart(value: float, title: str = "Predicted Water Table Depth (m bgl)"):
    """Generate a Plotly gauge chart visualizing predicted groundwater level depth."""
    risk_info = get_water_risk_category(value)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 18, 'color': '#F8FAFC'}},
        number={'suffix': " m", 'font': {'size': 32, 'color': risk_info["color"]}},
        gauge={
            'axis': {'range': [0, 45], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': risk_info["color"], 'thickness': 0.3},
            'bgcolor': "#1E293B",
            'borderwidth': 2,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 5], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [5, 10], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [10, 20], 'color': 'rgba(249, 115, 22, 0.2)'},
                {'range': [20, 45], 'color': 'rgba(239, 68, 68, 0.2)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 3},
                'thickness': 0.8,
                'value': value
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=260,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig
