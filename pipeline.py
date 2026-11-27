"""
AI-Driven Personalization and Customer Retention System in Beauty and Wellness
=============================================================================
Module: Week 3 - Data Cleaning, Preprocessing & Feature Engineering Pipeline
Author: AI & Data Science Engineering Team
Project: AI-Driven Personalization and Customer Retention System in Beauty and Wellness

This production-grade pipeline addresses messy, real-world beauty & wellness data.
It cleans catalog & user engagement records to directly empower:
  1. Personalization: Skin profile matching, allergen filtering, and active ingredient vectorization.
  2. Customer Retention: Product depletion velocity estimation, churn risk tagging, and price sensitivity index.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest

# =====================================================================
# 1. RAW DATA GENERATOR (BEAUTY CATALOG & RETENTION SIGNALS)
# =====================================================================

def generate_beauty_retention_data(n_samples: int = 150, random_state: int = 42) -> pd.DataFrame:
    """
    Simulates raw beauty e-commerce data containing product specs and customer retention signals.
    """
    np.random.seed(random_state)
    
    brands = [
        "L'Oréal Paris", "loreal paris", "LOREAL", "The Ordinary", "THE ORDINARY",
        "CeraVe", "cerave dermatological", "Drunk Elephant", "Glossier", "La Roche-Posay",
        "Kiehl's Since 1851", "Kiehls", "Paula's Choice", "Neutrogena", "Estée Lauder"
    ]
    
    product_categories = ["Serum", "Cleanser", "Moisturizer", "Sunscreen SPF 50", "Eye Cream", "Toner", "Face Mask"]
    
    raw_volumes = [
        "30 ml", "30ml", "1.0 fl oz", "1.7 FL. OZ.", "50 mL", "50ml", "100ml", "3.4 fl. oz",
        "15 ml", "0.5 oz", "200 ml", "6.7 fl oz", "Sample - 5ml", "N/A", "Unknown", None, ""
    ]
    
    ingredient_pools = [
        "Water/Aqua/Eau, Glycerin, Niacinamide (5%), Hyaluronic Acid, Phenoxyethanol, Fragrance (Parfum).",
        "Aqua, Cetearyl Alcohol, Ceramide NP, Ceramide AP, Ceramide EOP, Phytosphingosine, Cholesterol.",
        "Squalane, Retinol (0.5%), Caprylic/Capric Triglyceride, BHT, Rosa Canina Fruit Oil.",
        "AQUA / WATER, GLYCERIN, DIMETHICONE, ALCOHOL DENAT., PEG-8, SALICYLIC ACID (2%), PARFUM / FRAGRANCE.",
        "Centella Asiatica Extract, Madecassoside, Butylene Glycol, 1,2-Hexanediol, Panthenol (Vitamin B5).",
        "Ascorbic Acid (15%), Ethoxydiglycol, Tocopherol (Vitamin E), Ferulic Acid, Triethanolamine.",
        "Zinc Oxide (12%), Titanium Dioxide (4%), Cyclopentasiloxane, Dimethicone Crosspolymer, Iron Oxides."
    ]
    
    concerns_pool = [
        "Acne, Blemishes", "Anti-Aging, Fine Lines", "Hydration, Dryness",
        "Brightening, Dark Spots", "Sensitivity, Redness", "Sun Protection, UV Damage"
    ]
    
    records = []
    for i in range(n_samples):
        brand = np.random.choice(brands)
        cat = np.random.choice(product_categories)
        vol = np.random.choice(raw_volumes)
        ingr = np.random.choice(ingredient_pools) if np.random.rand() > 0.10 else None
        
        base_prices = {
            "Serum": 38.0, "Cleanser": 18.0, "Moisturizer": 28.0, "Sunscreen SPF 50": 24.0,
            "Eye Cream": 45.0, "Toner": 22.0, "Face Mask": 15.0
        }
        price = round(max(5.0, base_prices[cat] + np.random.normal(0, 12)), 2)
        
        # Outlier injections
        if i == 7: price = 1480.00    # Extreme luxury anomaly
        elif i == 14: price = -12.00   # Negative data entry error
        elif i == 22: price = None     # Missing price
        
        # Ratings & Retention Signals
        rating = round(np.random.uniform(2.0, 5.0), 1)
        if np.random.rand() < 0.08: rating = None
        elif i == 19: rating = 7.0     # Impossible rating outside [1.0, 5.0]
        
        reviews = int(np.random.exponential(scale=400))
        if i == 35: reviews = 210000   # Viral bot/hype outlier
        
        # Customer Retention & Re-engagement indicators
        # Days since last customer purchase:
        days_since_last_purchase = int(np.random.uniform(5, 180)) if np.random.rand() > 0.05 else None
        # Repeat purchase frequency (number of reorders)
        reorder_count = int(np.random.poisson(lam=1.8))
        
        records.append({
            "product_id": f"PRD_{10000 + i}",
            "brand_name": brand,
            "product_title": f"{brand} {cat} Advanced Formula",
            "product_category": cat,
            "volume_raw": vol,
            "price_usd": price,
            "star_rating": rating,
            "review_count": reviews,
            "skin_type": np.random.choice(["All", "Oily", "Dry", "Combination", "Sensitive", None]),
            "skin_concerns": np.random.choice(concerns_pool),
            "ingredient_list": ingr,
            "days_since_last_purchase": days_since_last_purchase,
            "reorder_count": reorder_count,
            "retail_channel": np.random.choice(["Sephora", "Ulta", "DTC Portal", "Amazon Beauty"])
        })
        
    df = pd.DataFrame(records)
    # Append redundant duplicate rows
    df = pd.concat([df, df.iloc[[3, 11, 28]].copy()], ignore_index=True)
    return df


# =====================================================================
# 2. CUSTOM SCIKIT-LEARN TRANSFORMERS
# =====================================================================

class BrandCanonicalizer(BaseEstimator, TransformerMixin):
    """Normalizes noisy, inconsistently cased, and misspelled brand names."""
    def __init__(self, brand_col: str = "brand_name"):
        self.brand_col = brand_col
        self.brand_registry = {
            r"(?i)^l'?oreal.*": "L'Oréal Paris",
            r"(?i)^the ordinary.*": "The Ordinary",
            r"(?i)^cerave.*": "CeraVe",
            r"(?i)^drunk elephant.*": "Drunk Elephant",
            r"(?i)^glossier.*": "Glossier",
            r"(?i)^la roche[\s\-]posay.*": "La Roche-Posay",
            r"(?i)^kiehl'?s.*": "Kiehl's",
            r"(?i)^paula'?s choice.*": "Paula's Choice",
            r"(?i)^neutrogena.*": "Neutrogena",
            r"(?i)^est[eé]e lauder.*": "Estée Lauder"
        }
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
        
    def _map_brand(self, val: Union[str, float]) -> str:
        if pd.isna(val) or not isinstance(val, str):
            return "Unknown Brand"
        clean = val.strip()
        for pattern, canonical in self.brand_registry.items():
            if re.match(pattern, clean):
                return canonical
        return clean.title()

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        if self.brand_col in X_out.columns:
            X_out[self.brand_col] = X_out[self.brand_col].apply(self._map_brand)
        return X_out


class VolumeStandardizer(BaseEstimator, TransformerMixin):
    """Converts fluid ounces and grams into standardized milliliters (ml)."""
    def __init__(self, raw_col: str = "volume_raw", output_col: str = "volume_ml"):
        self.raw_col = raw_col
        self.output_col = output_col
        self.FL_OZ_TO_ML = 29.5735
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
        
    def _parse(self, val: Union[str, float, None]) -> float:
        if pd.isna(val): return np.nan
        s = str(val).lower().strip()
        if s in ["n/a", "unknown", "none", "", "sample - 5ml"]:
            # If sample string has digits, try to extract, otherwise NaN
            if "5ml" in s: return 5.0
            return np.nan
            
        oz_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:fl\.?\s*oz\.?|fluid\s*ounces?|oz\.?)", s)
        if oz_match:
            return round(float(oz_match.group(1)) * self.FL_OZ_TO_ML, 2)
            
        ml_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:ml|milliliters?)", s)
        if ml_match:
            return round(float(ml_match.group(1)), 2)
            
        g_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|gm|grams?)", s)
        if g_match:
            return round(float(g_match.group(1)), 2)
            
        return np.nan

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        if self.raw_col in X_out.columns:
            parsed = X_out[self.raw_col].apply(self._parse)
            # Enforce physical domain boundary (2ml to 1000ml)
            X_out[self.output_col] = parsed.apply(lambda v: v if (pd.isna(v) or (2.0 <= v <= 1000.0)) else np.nan)
        return X_out


class PersonalizationINCIParser(BaseEstimator, TransformerMixin):
    """
    Parses chemical INCI ingredient lists and engineers clinical flags for personalization:
    - Allergy prevention: has_fragrance (essential oils, parfum)
    - Anti-aging active: has_retinoids
    - Barrier repair: has_ceramides
    - Exfoliation: has_acids_aha_bha
    - Formula complexity: ingredient_count
    """
    def __init__(self, ingredient_col: str = "ingredient_list"):
        self.ingredient_col = ingredient_col
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
        
    def _parse_ingredients(self, text: Union[str, float, None]) -> List[str]:
        if pd.isna(text) or not isinstance(text, str):
            return []
        # Strip marketing headers
        cleaned = re.sub(r"^(active ingredients?|inactive ingredients?|ingredients?|formula):\s*", "", text, flags=re.IGNORECASE)
        # Strip percentages e.g. (5%)
        cleaned = re.sub(r"\(\s*\d+(?:\.\d+)?\s*%\s*\)", "", cleaned)
        # Unify water aliases
        cleaned = re.sub(r"(water/aqua/eau|aqua/water/eau|aqua / water)", "aqua", cleaned, flags=re.IGNORECASE)
        # Split tokens preserving internal parentheses
        tokens = [t.strip().lower() for t in re.split(r",\s*(?![^()]*\))", cleaned) if t.strip()]
        return [re.sub(r"[\.]$", "", t) for t in tokens if len(t) > 1]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        if self.ingredient_col in X_out.columns:
            tks = X_out[self.ingredient_col].apply(self._parse_ingredients)
            X_out["parsed_ingredients"] = tks
            X_out["ingredient_count"] = tks.apply(len)
            
            # Personalization Indicators
            X_out["has_fragrance_allergen"] = tks.apply(
                lambda lst: int(any("fragrance" in x or "parfum" in x or "linalool" in x or "limonene" in x for x in lst))
            )
            X_out["has_ceramides"] = tks.apply(lambda lst: int(any("ceramide" in x for x in lst)))
            X_out["has_retinoids"] = tks.apply(lambda lst: int(any("retinol" in x or "retinoid" in x for x in lst)))
            X_out["has_acids_aha_bha"] = tks.apply(
                lambda lst: int(any("salicylic acid" in x or "glycolic acid" in x or "lactic acid" in x for x in lst))
            )
        return X_out


class CategoryConditionedImputer(BaseEstimator, TransformerMixin):
    """
    Performs category-conditioned median imputation to avoid cross-category distortion.
    Also logs binary missingness indicators to capture MNAR signals.
    """
    def __init__(self, category_col: str = "product_category"):
        self.category_col = category_col
        self.category_medians_: Dict[str, Dict[str, float]] = {}
        self.global_medians_: Dict[str, float] = {}
        self.impute_targets = ["volume_ml", "price_usd", "star_rating", "days_since_last_purchase"]
        
    def fit(self, X: pd.DataFrame, y=None):
        for col in self.impute_targets:
            if col in X.columns:
                self.global_medians_[col] = float(X[col].median(skipna=True))
                self.category_medians_[col] = X.groupby(self.category_col)[col].median().to_dict()
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        for col in self.impute_targets:
            if col in X_out.columns:
                # Retain MNAR missingness indicator
                X_out[f"{col}_was_missing"] = X_out[col].isna().astype(int)
                
                def fill_val(row):
                    val = row[col]
                    if not pd.isna(val): return val
                    cat = row.get(self.category_col, None)
                    return self.category_medians_.get(col, {}).get(cat, self.global_medians_.get(col, 0.0))
                    
                X_out[col] = X_out.apply(fill_val, axis=1)
        return X_out


class RetentionAndOutlierHandler(BaseEstimator, TransformerMixin):
    """
    Handles domain outliers and engineers retention metrics:
    - Clamps ratings to [1.0, 5.0]
    - Asymmetric 3.0x IQR Winsorization on price
    - Isolation Forest multivariate anomaly detection
    - Computes Product Depletion Velocity (Estimated days to run out)
    - Computes Customer Churn Vulnerability Score
    """
    def __init__(self, contamination: float = 0.03):
        self.contamination = contamination
        self.bounds_: Dict[str, Tuple[float, float]] = {}
        self.iso_forest_ = IsolationForest(contamination=self.contamination, random_state=42)
        
    def fit(self, X: pd.DataFrame, y=None):
        if "price_usd" in X.columns:
            q1, q3 = X["price_usd"].quantile(0.25), X["price_usd"].quantile(0.75)
            iqr = q3 - q1
            self.bounds_["price_usd"] = (max(3.0, q1 - 1.5 * iqr), q3 + 3.0 * iqr)
            
        features_if = [c for c in ["price_usd", "volume_ml", "star_rating", "review_count"] if c in X.columns]
        if features_if:
            self.iso_forest_.fit(X[features_if].fillna(0))
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        
        # 1. Hard Domain Clamps
        if "star_rating" in X_out.columns:
            X_out["star_rating"] = X_out["star_rating"].clip(lower=1.0, upper=5.0)
            
        if "price_usd" in X_out.columns:
            low, high = self.bounds_.get("price_usd", (3.0, 350.0))
            X_out["is_price_outlier"] = ((X_out["price_usd"] < low) | (X_out["price_usd"] > high)).astype(int)
            X_out["price_usd_capped"] = X_out["price_usd"].clip(lower=low, upper=high)
            
        # 2. Multivariate Anomaly via Isolation Forest
        features_if = [c for c in ["price_usd", "volume_ml", "star_rating", "review_count"] if c in X_out.columns]
        if features_if:
            preds = self.iso_forest_.predict(X_out[features_if].fillna(0))
            X_out["is_multivariate_anomaly"] = (preds == -1).astype(int)
            
        # 3. Retention Feature Engineering:
        # A) Standardized Price Per Milliliter ($/ml)
        if "price_usd_capped" in X_out.columns and "volume_ml" in X_out.columns:
            safe_vol = X_out["volume_ml"].replace(0, np.nan)
            X_out["price_per_ml"] = (X_out["price_usd_capped"] / safe_vol).round(3)
            
        # B) Product Depletion Velocity:
        # Standard daily usage rate: ~0.5 ml/day for serums/creams, ~2.0 ml/day for cleansers/toners
        if "volume_ml" in X_out.columns:
            daily_use_rate = X_out["product_category"].map({
                "Serum": 0.5, "Eye Cream": 0.3, "Moisturizer": 1.0,
                "Cleanser": 2.5, "Toner": 2.0, "Sunscreen SPF 50": 1.5, "Face Mask": 0.8
            }).fillna(1.0)
            X_out["estimated_days_to_depletion"] = (X_out["volume_ml"] / daily_use_rate).round(0)
            
        # C) Customer Replenishment & Churn Risk:
        # If days_since_last_purchase > estimated_days_to_depletion, customer has run out without reordering -> High Churn Risk!
        if "days_since_last_purchase" in X_out.columns and "estimated_days_to_depletion" in X_out.columns:
            X_out["is_depleted_without_reorder"] = (
                X_out["days_since_last_purchase"] > (X_out["estimated_days_to_depletion"] + 14)
            ).astype(int)
            
        return X_out


# =====================================================================
# 3. END-TO-END MASTER PIPELINE
# =====================================================================

class PersonalizationAndRetentionPipeline:
    """
    Master Preprocessing Pipeline for the AI-Driven Personalization & Retention System.
    """
    def __init__(self):
        self.pipeline = Pipeline([
            ("brand_canonicalizer", BrandCanonicalizer(brand_col="brand_name")),
            ("volume_standardizer", VolumeStandardizer(raw_col="volume_raw", output_col="volume_ml")),
            ("inci_parser", PersonalizationINCIParser(ingredient_col="ingredient_list")),
            ("conditioned_imputer", CategoryConditionedImputer(category_col="product_category")),
            ("retention_outlier", RetentionAndOutlierHandler(contamination=0.04))
        ])
        self.scaler = RobustScaler()
        self.ml_features = ["price_usd_capped", "volume_ml", "price_per_ml", "star_rating", "ingredient_count", "estimated_days_to_depletion"]

    def fit_transform(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        # Deduplication on composite keys
        initial_len = len(raw_df)
        df_dedup = raw_df.drop_duplicates(subset=["brand_name", "product_title", "volume_raw"], keep="first").copy()
        print(f"[Deduplication] Removed {initial_len - len(df_dedup)} duplicate rows.")
        
        # Apply Transformation Pipeline
        cleaned_df = self.pipeline.fit_transform(df_dedup)
        
        # Log Transformations for heavy-tailed metrics
        cleaned_df["log_review_count"] = np.log1p(cleaned_df["review_count"].fillna(0))
        cleaned_df["log_price"] = np.log1p(cleaned_df["price_usd_capped"].fillna(0))
        
        # Scaled Feature Matrix for ML Recommender & Churn Models
        scaled_matrix = self.scaler.fit_transform(cleaned_df[self.ml_features].fillna(0))
        return cleaned_df, scaled_matrix


if __name__ == "__main__":
    print("=" * 80)
    print("AI-DRIVEN PERSONALIZATION & CUSTOMER RETENTION SYSTEM IN BEAUTY & WELLNESS")
    print("Week 3: Data Cleaning, Preprocessing & Feature Pipeline Execution")
    print("=" * 80)
    
    # 1. Generate Raw Synthetic Data
    raw_df = generate_beauty_retention_data(n_samples=160, random_state=42)
    print(f"\n[Raw Dataset Ingested]: {len(raw_df)} records")
    
    # 2. Run Pipeline
    pipeline = PersonalizationAndRetentionPipeline()
    clean_df, feature_matrix = pipeline.fit_transform(raw_df)
    
    print(f"\n[Cleaned Dataset Completed]: {len(clean_df)} records across {clean_df.shape[1]} columns")
    print("\nSample Processed Records (Personalization & Retention Features):")
    sample_cols = [
        "brand_name", "product_category", "volume_ml", "price_usd_capped", 
        "price_per_ml", "has_fragrance_allergen", "estimated_days_to_depletion", "is_depleted_without_reorder"
    ]
    print(clean_df[sample_cols].head(5).to_string())
    print("\n[Pipeline Audit Summary]:")
    print(f"Price Outliers Detected & Capped:           {clean_df['is_price_outlier'].sum()}")
    print(f"Multivariate Anomalies Flagged:             {clean_df['is_multivariate_anomaly'].sum()}")
    print(f"Sensitive Fragrance Allergens Flagged:      {clean_df['has_fragrance_allergen'].sum()}")
    print(f"Customers at Replenishment Churn Risk:      {clean_df['is_depleted_without_reorder'].sum()}")
    print("=" * 80)
