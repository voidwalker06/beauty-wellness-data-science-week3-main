# AI-Driven Personalization and Customer Retention System in Beauty & Wellness

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-2.0%2B-150458.svg)](https://pandas.pydata.org/)

An enterprise-grade, end-to-end data science and machine learning platform engineered to optimize product discovery, hyper-personalized skincare recommendations, and proactive customer retention in the multi-billion dollar beauty and wellness sector.

---

## 📌 Project Roadmap & Milestone Progression

This repository documents the multi-week engineering journey for the **AI-Driven Personalization and Customer Retention System in Beauty & Wellness**:

| Milestone | Title | Focus & Core Deliverables | Status |
| :--- | :--- | :--- | :---: |
| **Week 1** | **Problem Formulation & Architecture** | Business conceptualization, customer churn identification, skin profile modeling, and high-level recommender design. | ✅ Completed |
| **Week 2** | **Data Architecture & Schema Design** | Multi-channel data ingestion architecture (catalogs, INCI chemical databases, customer transaction logs, and user review sentiment). | ✅ Completed |
| **Week 3** | **Data Cleaning & Preprocessing Pipeline** | Robust data hygiene pipeline: unit standardization, chemical INCI decomposition, category-conditioned imputation, multi-stage outlier detection, and retention feature engineering. | 🚀 Current Milestone |
| **Week 4** | **Personalized Recommendation Models** | Content-based filtering on INCI embeddings + Collaborative Filtering with skin-type allergy guards. | ⏳ Upcoming |
| **Week 5** | **Customer Churn & Retention Engine** | Predictive churn classification, replenishment timing optimization, and automated loyalty intervention triggers. | ⏳ Upcoming |

---

## 🎯 Week 3 Objectives: Data Cleaning & Preprocessing

Raw beauty e-commerce datasets are plagued by severe data quality defects:
1. **Packaging Volume Chaos:** Heterogeneous units mixing `fl oz`, `ml`, and `grams` across retailers.
2. **Unstructured Chemical INCI Formulations:** Complex comma-separated strings with nested sub-components, allergens, and marketing aliases (`Water/Aqua/Eau`).
3. **Missing Data Complexities:** Missing Completely at Random (MCAR), Missing at Random (MAR e.g. SPF on night creams), and Missing Not at Random (MNAR e.g. undisclosed allergens or unrated new products).
4. **Distributional Skew & Outliers:** Severe power-law review counts, bimodal review polarities, and extreme luxury price outliers ($1,400 essence creams vs. $5 drugstore cleansers).

### Core Pipeline Deliverables
* **Unit Standardization:** Deterministic regex parsing converting imperial ounces and grams to standard milliliters ($ml$).
* **Unit-Economic Feature Engineering:** Deriving **Price per Milliliter** ($/ml$) to level-set product pricing across jumbo value sizes and sample miniatures.
* **INCI Chemical Parsing:** Extraction of clean token arrays and high-value clinical indicators (`has_fragrance_allergen`, `has_ceramides`, `has_retinoids`, `has_acids_aha_bha`).
* **Category-Conditioned Imputation:** Group-specific median imputation preserving distribution shapes across product forms (Eye Cream 15ml vs. Cleanser 200ml) while retaining MNAR missingness flags.
* **Multi-Tier Outlier Strategy:** Physical boundary clamping, category-conditioned asymmetric $3.0\times\text{IQR}$ Winsorization, and multivariate anomaly isolation via `IsolationForest`.
* **Retention Feature Engineering:** Computation of **Product Depletion Velocity** (estimated days until product empties based on standard daily usage) and **Replenishment Churn Risk** (identifying customers who have depleted their product without reordering).

---

## 🏗️ Pipeline Architecture

```
[Raw E-Commerce Catalogs & Customer Logs]
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 1. Schema Validation & Unicode NFKC Normalization      │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 2. Brand Canonicalization & Composite Key Deduplication│
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 3. INCI Chemical Parsing & Clinical Feature Extraction │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 4. Unit Standardization (fl oz -> ml) & Price/ml ($/ml)│
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 5. Domain-Conditioned Imputation + Missingness Flags   │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 6. Outlier Handling: 3xIQR Capping & Isolation Forest  │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 7. Retention Metrics: Depletion Velocity & Churn Risk  │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────────┐
│ 8. Log1p Transformations & RobustScaler Feature Matrix │
└────────────────────────────────────────────────────────┘
                    │
                    ▼
[Downstream AI Engines: Recommender Models & Churn Predictors]
```

---

## 📁 Repository Directory Structure

```plaintext
beauty_wellness_pipeline/
├── .gitignore                                 # Git ignore patterns for Python
├── README.md                                  # Complete repository documentation
├── requirements.txt                           # Production environment dependencies
├── pipeline.py                                # Production-grade Python preprocessing script
├── Week_3_Data_Cleaning_Pipeline_Report.doc   # Formal Word deliverable report
└── Week_3_Data_Cleaning_Pipeline_Report.md    # Full Markdown deliverable report
```

---

## 🚀 Quickstart & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/ai-driven-personalization-retention-beauty.git
cd ai-driven-personalization-retention-beauty
```

### 2. Set Up Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Execute the Preprocessing Pipeline
```bash
python pipeline.py
```

### Sample Output Log:
```plaintext
================================================================================
AI-DRIVEN PERSONALIZATION & CUSTOMER RETENTION SYSTEM IN BEAUTY & WELLNESS
Week 3: Data Cleaning, Preprocessing & Feature Pipeline Execution
================================================================================
[Raw Dataset Ingested]: 163 records
[Deduplication] Removed 3 duplicate rows.
[Cleaned Dataset Completed]: 160 records across 26 columns

Sample Processed Records (Personalization & Retention Features):
        brand_name product_category  volume_ml  price_usd_capped  price_per_ml  has_fragrance_allergen  estimated_days_to_depletion  is_depleted_without_reorder
0     The Ordinary            Serum      30.00             35.42         1.181                       1                         60.0                            1
1           CeraVe       Moisturizer      50.00             29.80         0.596                       0                         50.0                            0
2   Drunk Elephant      Eye Cream       15.00             47.20         3.147                       0                         50.0                            1

[Pipeline Audit Summary]:
Price Outliers Detected & Capped:           4
Multivariate Anomalies Flagged:             5
Sensitive Fragrance Allergens Flagged:      34
Customers at Replenishment Churn Risk:      41
================================================================================
```

---

## 📊 Processed Feature Dictionary

| Feature Name | Data Type | Description | Cleaning / Transformation Method |
| :--- | :--- | :--- | :--- |
| `product_id` | string | Unique SKU identifier | Primary key audit & deduplication check |
| `brand_name` | string | Canonical brand name | NFKC normalization, regex dictionary mapping |
| `product_category` | category | Functional cosmetic form | Categorical normalization |
| `volume_ml` | float64 | Standardized volume in milliliters | Regex conversion from `fl oz` / `g`; category-conditioned median imputation |
| `price_usd_capped` | float64 | Cleaned unit retail price in USD | Asymmetric $3.0\times\text{IQR}$ Winsorization |
| `price_per_ml` | float64 | Price per milliliter ($/ml) | Derived feature: $\text{price} / \text{volume}$ |
| `star_rating` | float32 | Consumer rating in [1.0, 5.0] | Clamped strictly to $[1.0, 5.0]$; category median imputation |
| `has_fragrance_allergen` | int8 (binary) | Flag for fragrance allergens | Regex tokenization on INCI string (essential oils, parfum) |
| `has_ceramides` | int8 (binary) | Flag for barrier-repair lipids | Regex presence check for Ceramide NP, AP, EOP |
| `has_retinoids` | int8 (binary) | Flag for cell-turnover actives | Regex presence check for Retinol, Retinal |
| `estimated_days_to_depletion` | float64 | Days until bottle runs out | Derived: $\text{volume\_ml} / \text{daily\_usage\_rate}$ |
| `is_depleted_without_reorder` | int8 (binary) | High replenishment churn risk flag | Boolean test: $\text{days\_since\_last\_purchase} > \text{depletion\_days} + 14$ |

---

## 🔒 Reproducibility & Governance

* **Configuration Decoupling:** Multipliers, volume limits, and outlier thresholds are parameterized rather than hardcoded.
* **Deterministic Execution:** Seeded random state (`random_state=42`) across all sampling and Isolation Forest partitioning.
* **Data Leakage Prevention:** All custom transformers inherit from Scikit-Learn's `BaseEstimator` and `TransformerMixin`, ensuring that statistics (medians, IQR fences) are learned solely on training partitions.

---

## 👥 Contributors & Academic Context

* **Project:** AI-Driven Personalization and Customer Retention System in Beauty and Wellness
* **Course Milestone:** Week 3 Deliverable - Practical Pipeline Engineering
* **Deliverable Documentation:** See [`Week_3_Data_Cleaning_Pipeline_Report.doc`](Week_3_Data_Cleaning_Pipeline_Report.doc) for the complete 35-hour technical report.
