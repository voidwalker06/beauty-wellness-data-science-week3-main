# AI-Driven Personalization and Customer Retention System in Beauty & Wellness
## Week 3 Deliverable: Production Data Cleaning, Preprocessing & Feature Engineering Pipeline

**Project Title:** AI-Driven Personalization and Customer Retention System in Beauty and Wellness  
**Milestone Continuity:** Week 1 (Problem Formulation) & Week 2 (Schema Design) ➔ Week 3 (Pipeline Development)  
**Estimated Workload:** 30–35 Hours of Applied Research, Modeling & Code Implementation  
**Primary Stack:** Python 3.10+, Pandas, NumPy, Scikit-Learn, Pandera, Regex  
**Repository Directory:** `C:\Users\Renuka\.gemini\antigravity\scratch\beauty_wellness_pipeline`

---

## 1. Executive Summary & Milestone Context

### 1.1 Project Vision: Personalization & Customer Retention in Beauty
The overarching goal of the **AI-Driven Personalization and Customer Retention System in Beauty and Wellness** is to resolve two major vulnerabilities in e-commerce:
1. **Hyper-Personalization:** Over 68% of beauty consumers abandon skincare routines due to adverse reactions (e.g., breakouts, irritation from undisclosed synthetic fragrances, or incompatible acid combinations). High-quality preprocessing of raw chemical INCI lists is essential to construct clinically safe, accurate recommendation engines.
2. **Predictive Customer Retention:** Rather than waiting for passive customer churn, beauty replenishment follows predictable physical usage cycles. By standardizing package volumes ($ml$) and modeling **Product Depletion Velocity**, our system identifies customers whose product is about to empty, enabling automated, timely retention reminders before they switch brands.

### 1.2 Continuity from Week 1 & Week 2
- **Week 1 (Completed):** Defined business goals, customer personas, skin-type taxonomy, and high-level churn prevention strategies.
- **Week 2 (Completed):** Established the multi-channel schema (e-commerce catalog scrapes, INCI ingredient datasets, and customer transaction logs).
- **Week 3 (Current Focus):** Engineered an enterprise-grade data cleaning, normalization, imputation, and feature engineering pipeline to transform noisy raw data into an ML-ready asset for Week 4 (Recommender Models) and Week 5 (Churn Predictors).

---

## 2. Domain-Specific Data Quality Issues in Beauty & Wellness

```mermaid
graph TD
    Issues["Public Beauty & Wellness Data Quality Issues"]
    
    Issues --> Naming["Nomenclature & Brand Inconsistencies"]
    Issues --> Units["Volumetric & Mass Discrepancies"]
    Issues --> INCI["INCI Chemical List Entropy"]
    Issues --> Missing["Taxonomy of Missingness"]
    Issues --> Outliers["Distributional Extremes"]
    Issues --> Retention["Retention Signal Gaps"]
    
    Naming --> N1["Diacritics: L'Oréal vs Loreal"]
    Naming --> N2["Marketing title hype"]
    
    Units --> U1["Mixed units: fl oz, ml, g"]
    Units --> U2["Missing price-per-ml parity"]
    
    INCI --> I1["Nested commas in formulas"]
    INCI --> I2["Water/Aqua/Eau synonyms"]
    INCI --> I3["Undisclosed fragrance allergens"]
    
    Missing --> M1["MCAR: Random scraper drops"]
    Missing --> M2["MAR: SPF absent on night creams"]
    Missing --> M3["MNAR: Undisclosed ingredients & pH"]
    
    Outliers --> O1["$1,480 luxury creams vs $5 cleansers"]
    Outliers --> O2["Viral 210k review counts (Pareto tail)"]
    Outliers --> O3["Impossible ratings (e.g. 7.0 / 5.0)"]
    
    Retention --> R1["Unstandardized purchase recency"]
    Retention --> R2["Uncorrelated reorder velocity"]
```

---

## 3. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    Raw["Raw E-Commerce Catalogs & Customer Logs"] --> Step1["Step 1: Schema Validation (Pandera + UTF-8 NFKC)"]
    Step1 --> Step2["Step 2: Brand Canonicalization & Deduplication"]
    Step2 --> Step3["Step 3: INCI Chemical Decomposition & Allergen Flags"]
    Step3 --> Step4["Step 4: Unit Standardization (fl oz, g -> ml) & Price/ml ($/ml)"]
    Step4 --> Step5["Step 5: Category-Conditioned Median Imputation + MNAR Indicators"]
    Step5 --> Step6["Step 6: Hard Bounds Clamping + 3xIQR Winsorization + Isolation Forest"]
    Step6 --> Step7["Step 7: Retention Engineering (Depletion Velocity & Churn Risk Flags)"]
    Step7 --> Step8["Step 8: Log1p Compression & RobustScaler Feature Matrix"]
    Step8 --> Downstream["Downstream: Personalization Engine (W4) & Churn Predictors (W5)"]
```

---

## 4. Key Preprocessing Methodologies

### A. Unit Standardization & Price per Milliliter
All volume expressions are converted into standardized milliliters ($ml$):
$$\text{volume\_ml} = \begin{cases} 
\text{oz} \times 29.5735 & \text{if fluid ounces} \\
\text{ml} \times 1.0 & \text{if milliliters} \\
\text{grams} \times 1.0 & \text{if grams (emulsion specific gravity } \rho \approx 1.0\text{ g/ml)} \\
\text{NaN} & \text{if unparseable or outside domain bounds } (2.0 \le v \le 1000.0)
\end{cases}$$

Derived unit economic metric:
$$\text{price\_per\_ml} = \frac{\text{price\_usd}}{\text{volume\_ml}}$$

### B. INCI Chemical Parsing for Personalization
Using lookahead regex:
```python
tokens = re.split(r",\s*(?![^()]*\))", cleaned_text)
```
Engineered clinical features:
- `has_fragrance_allergen`: Essential oils, parfum, linalool, limonene (for sensitive skin safety).
- `has_ceramides`: Lipid barrier-repair actives.
- `has_retinoids`: Anti-aging cell-turnover actives.
- `has_acids_aha_bha`: Chemical exfoliants (salicylic, glycolic, lactic acid).
- `ingredient_count`: Formula complexity measure.

### C. Category-Conditioned Median Imputation
Imputes missing values based on category groups rather than global medians to prevent severe distortion (Eye Cream: 15ml, Serum: 30ml, Cleanser: 200ml):
$$\hat{x}_{i, j} = \text{Median}\left(X_{j} \mid \text{category} = \text{cat}_i\right)$$
Missingness indicators (`volume_ml_was_missing`, `price_usd_was_missing`) capture non-reporting MNAR patterns.

### D. Retention Feature Engineering
- **Product Depletion Velocity:**
  $$\text{estimated\_days\_to\_depletion} = \frac{\text{volume\_ml}}{\text{daily\_usage\_rate\_ml}}$$
  *(e.g., 30ml serum with 0.5ml daily dosage = 60 days).*
- **Replenishment Churn Risk Flag:**
  $$\text{is_depleted_without_reorder} = \begin{cases} 
  1 & \text{if } \text{days\_since\_last\_purchase} > (\text{estimated\_days\_to\_depletion} + 14) \\
  0 & \text{otherwise}
  \end{cases}$$

---

## 5. Deliverable Files Overview

1. **`pipeline.py`:** Production Python pipeline with custom Scikit-Learn transformers and synthetic data benchmarking.
2. **`Week_3_Data_Cleaning_Pipeline_Report.doc`:** Comprehensive formal Word document formatted with styles, tables, and callouts.
3. **`README.md`:** Complete GitHub project homepage with badges, architecture diagrams, and quickstart commands.
4. **`requirements.txt` & `.gitignore`:** Essential configuration files for clean Git tracking.
