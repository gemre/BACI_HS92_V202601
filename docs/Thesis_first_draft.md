# Testing for Spillover Effects in International Trade Network Formation

## Abstract
This thesis investigates whether spillover effects shape the formation of international trade links. I define spillover as excess transitivity in the global trade network: if country A trades with B and B trades with C, is A-C trade more likely than expected under a degree-preserving null model. I use BACI HS92 bilateral trade data for 1995-2024 and construct yearly country-country networks from product-level trade flows. The empirical strategy combines configuration-model simulations, staged homophily-constrained null models, sectoral decompositions, directed and weighted network extensions, and dynamic panel logit models of link formation.

The baseline null comparison shows very large and highly significant excess transitivity in all years. However, this excess disappears once homophily controls (continent, income group, and subregion) are imposed in the null model. Dynamic models further show that link persistence is strong, but common-neighbor effects are weak and slightly negative at one-year lag. Adding lagged bilateral trade intensity substantially improves model fit and reduces the binary persistence coefficient, indicating that intensity persistence dominates topology-based spillover. The results imply that observed clustering in global trade is primarily driven by country similarity and bilateral relationship depth rather than autonomous network triangle closure.

## Statement of Originality
This is a working draft prepared for thesis development. Replace this section with your institution's required wording before submission.

## Contents
1. Introduction
2. Literature Review / Theoretical Background
3. Model and Method
4. Data
5. Empirical Analysis / Results
6. Conclusion
A. Additional Tables
B. Additional Figures
C. Additional Derivations / Technical Material

---

# Chapter 1: Introduction

Global trade networks have become denser and more interconnected over the past three decades, yet the mechanisms behind link formation remain debated. One candidate mechanism is spillover: trade links may propagate through network neighborhoods, generating triangle closure and cluster formation beyond what country-level connectedness alone would imply. Distinguishing genuine spillover from compositional effects is important for both theory and policy. If network propagation is strong, market-entry and trade agreement effects may diffuse through third-country channels. If apparent clustering is instead explained by homophily (countries with similar characteristics trading disproportionately with each other), policy conclusions differ.

This thesis studies whether spillover effects are present in international trade network formation between 1995 and 2024.

## 1.1 Background and Motivation
The rise of global value chains, regional trade agreements, and digital coordination has reshaped bilateral trade relations. Network methods provide a way to test whether these changes create endogenous reinforcement in link formation. Prior descriptive evidence often reports high clustering in trade graphs, but clustering alone is not proof of spillover because countries differ in degree, geography, and development status.

## 1.2 Research Question
Main question: Do international trade links exhibit spillover effects beyond degree-preserving and homophily-preserving null expectations?

Sub-questions:
1. Does observed transitivity exceed a degree-preserving random benchmark?
2. Does excess transitivity remain after controlling for homophily?
3. Is spillover heterogeneous across sectors and over time?
4. Are dynamic link-formation patterns consistent with common-neighbor spillover?
5. Does trade intensity (weights) change the interpretation of persistence and spillover?

## 1.3 Contribution
This thesis contributes in four ways:
1. It combines static null-model inference with dynamic panel link-formation models in a single framework.
2. It introduces staged homophily-constrained null models to separate topology-driven spillover from compositional sorting.
3. It documents sectoral and temporal heterogeneity in surprise-based link metrics.
4. It shows how weighted dynamics alter conclusions about persistence in trade links.

## 1.4 Structure of the Thesis
Chapter 2 reviews relevant literature and identifies the research gap. Chapter 3 presents the conceptual framework and methods. Chapter 4 describes data and variable construction. Chapter 5 reports baseline results, robustness checks, and interpretation. Chapter 6 concludes with implications, limitations, and directions for future research.

---

# Chapter 2: Literature Review / Theoretical Background

Trade network studies emphasize that international exchange is structured, not random. Countries differ by market size, geography, institutions, and political alignment. These differences generate network patterns that can resemble spillover even if links form independently conditional on observable similarity.

Three literature strands motivate this thesis:
1. Network topology and clustering in international trade.
2. Homophily and assortative matching in bilateral exchange.
3. Dynamic persistence in trade relationships.

The first strand documents dense cores, clustering, and persistent hubs. The second shows that geographic proximity, development similarity, and institutional alignment strongly shape link probability and trade intensity. The third establishes strong bilateral persistence over time, consistent with sunk costs, fixed relationship capital, and informational frictions.

## 2.1 Core Literature
The conceptual baseline is that high clustering can arise from at least three mechanisms:
1. Degree heterogeneity (high-degree nodes mechanically generate triangles).
2. Homophily (similar nodes co-locate in network space).
3. Genuine spillover (neighbors increase probability of new ties).

This thesis operationalizes mechanism separation by progressively tightening null models and by estimating dynamic formation equations with lagged topology and lagged intensity terms.

## 2.2 Research Gap
Existing empirical work often stops at documenting excess clustering relative to simple randomization or estimating reduced-form persistence models. Fewer studies test whether excess clustering survives homophily-constrained rewiring across a long global panel with sectoral decomposition and weighted dynamics. This thesis addresses that gap by integrating all these elements on BACI HS92 data from 1995-2024.

---

# Chapter 3: Model and Method

## 3.1 Conceptual Framework
Let countries be nodes and bilateral trade relations be edges in yearly graphs G_t. Spillover is interpreted as endogenous network closure: conditional on baseline structure, common neighbors should increase the probability of link formation.

I test this claim in two layers:
1. Static layer: compare observed transitivity/clustering to null distributions from rewired networks.
2. Dynamic layer: estimate year-to-year link formation with lagged tie status, lagged common neighbors, and degree/strength controls.

## 3.2 Model Specification
### Static null-model metrics
For each year t, define:
- Observed transitivity: T_obs,t
- Null mean transitivity from simulations: E_null[T_t]
- Gap: Delta T_t = T_obs,t - E_null[T_t]

Similarly for triangle counts and clustering.

### Dynamic binary formation model
For dyad (i,j) in year t:

logit(P(link_{ij,t}=1)) = alpha_t + beta_1 link_{ij,t-1} + beta_2 CN_{ij,t-1} + beta_3 deg_{i,t-1} + beta_4 deg_{j,t-1} + e_{ij,t}

where alpha_t are year fixed effects and CN is common-neighbor count.

### Extended dynamic models
1. T-2 robustness: add link_{ij,t-2}, CN_{ij,t-2}, and lagged degree terms.
2. Weighted extension: add log(1+weight_{ij,t-1}) and node strength terms.

## 3.3 Estimation / Analytical Strategy
The estimation strategy proceeds in sequence:
1. Build yearly undirected binary networks from BACI country-pair trade incidence.
2. Compute observed topology statistics.
3. Simulate degree-preserving null graphs and compute one-sided p-values.
4. Re-run under staged homophily constraints.
5. Construct dyadic panel for dynamic formation models.
6. Estimate logit models with year fixed effects and dyad-clustered standard errors.
7. Compare specifications using AIC and coefficient stability.

## 3.4 Hypotheses
H1: Observed trade networks have higher transitivity than degree-preserving null networks.

H2: If genuine spillover exists, transitivity gaps remain positive after homophily controls.

H3: In dynamic models, common-neighbor terms should be positive if spillover drives formation.

H4: Lagged bilateral intensity should improve fit and absorb part of binary persistence.

---

# Chapter 4: Data

## 4.1 Data Source
The analysis uses BACI HS92 V202601 bilateral trade data for years 1995-2024. Country metadata and product classifications are merged from companion country and product code files.

Coverage:
- Years: 1995-2024
- Countries: approximately 234
- Unique country pairs in panel context: 36,719
- Dyad-year observations in dynamic FE sample: 718,519

## 4.2 Variables
### Network outcomes
1. Binary link indicator: whether pair i-j trades in year t.
2. Weighted link value: bilateral trade intensity (log1p transformed in dynamics).
3. Graph-level metrics: transitivity, triangle counts, clustering.
4. Directed metrics: reciprocity and directed clustering variants.

### Explanatory variables in dynamics
1. link_tm1, link_tm2
2. common_neighbors_tm1, common_neighbors_tm2
3. degree_i_tm1, degree_j_tm1 and t-2 variants
4. weight_tm1_log1p
5. strength_i_tm1_log1p, strength_j_tm1_log1p

### Homophily controls in constrained nulls
1. Continent
2. Income group
3. Subregion
4. WTO membership
5. PTA bloc
6. Political regime category

## 4.3 Data Cleaning and Processing
Main preprocessing steps:
1. Standardize country and product codes.
2. Aggregate product-level flows to dyad-year link indicators and weights.
3. Harmonize country metadata across years.
4. Build yearly graph objects and simulation-ready edge lists.
5. Construct panel features from lagged network statistics.
6. Export intermediate tables for reproducibility.

## 4.4 Descriptive Statistics
Key descriptive patterns:
1. Link prevalence in dynamic sample is high (mean link_t approximately 0.681).
2. The network becomes denser through the 2000s, with mild contraction around global shocks.
3. Weighted concentration declines over time (strength Gini trend downward), indicating broader participation in trade intensity.

---

# Chapter 5: Empirical Analysis / Results

## 5.1 Main Results
### 5.1.1 Baseline null-model evidence
Observed transitivity strongly exceeds degree-preserving null means in every year.

Examples:
- 1995: observed 0.67 vs null 0.46 (z = 70.49, p = 0.0099)
- 2008: observed 0.81 vs null 0.53 (z = 145.40, p = 0.0099)
- 2024: observed 0.78 vs null 0.52 (z = 108.99, p = 0.0099)

At this stage, H1 is strongly supported.

### 5.1.2 Staged homophily nulls
After imposing homophily constraints, transitivity gaps collapse to near zero and often become slightly negative. Under continent + income group + subregion constraints and richer variants including WTO/PTA/regime, p-values are high (for example 0.61 to 0.97 in shown rows), indicating no residual excess beyond constrained null expectations.

This result rejects H2 and implies that baseline excess clustering is largely compositional.

### 5.1.3 Dynamic formation (t-1 model)
From the FE logit model (n = 718,519):
- link_tm1 OR = 10.01 (p approximately 0)
- common_neighbors_tm1 OR = 0.993 (p < 1e-60)
- degree_i_tm1 OR = 1.031, degree_j_tm1 OR = 1.031 (both highly significant)
- AIC = 390,437

The immediate common-neighbor effect is negative conditional on persistence and degree.

### 5.1.4 T-2 robustness
Including second lags improves fit substantially:
- AIC improves to 369,046
- link_tm1 OR decreases to 5.89
- link_tm2 OR = 4.62
- common_neighbors_tm1 OR = 0.986
- common_neighbors_tm2 OR = 1.011

The sign switch at t-2 suggests delayed and small facilitation, but not strong immediate closure.

### 5.1.5 Weighted dynamic extension
Adding lagged bilateral intensity yields the best fit:
- AIC = 362,716 (largest improvement)
- link_tm1 OR declines to 2.53
- weight_tm1_log1p OR = 1.455
- strength_i_tm1_log1p OR = 0.957
- strength_j_tm1_log1p OR = 0.951
- common_neighbors_tm1 OR = 0.991

This indicates that much of apparent binary persistence is intensity persistence.

## 5.2 Interpretation
The combined evidence implies that apparent spillover in raw topology is mostly explained by who trades with whom (homophily) and by how strongly they traded before (relationship depth). Network triangle closure has limited independent explanatory power once these factors are controlled.

## 5.3 Robustness Checks
Robustness dimensions covered in the analysis:
1. Multi-year null simulations over full 1995-2024 horizon.
2. Staged homophily-preserving null variants.
3. Sector-level decomposition of surprise metrics.
4. Directed network extension with reciprocity benchmarks.
5. Weighted network statistics and weighted dynamic regression.
6. Alternative lag structure (t-1 vs t-1 plus t-2).

Overall, the central conclusion is stable across specifications.

## 5.4 Discussion
Two implications follow. First, policy narratives based on "network contagion" in trade should be tempered: much observed clustering can emerge without autonomous spillover. Second, persistence operates primarily through bilateral intensity and relationship capital, aligning with models of sunk costs and partner-specific learning.

Sectoral heterogeneity remains important. Some product groups exhibit stronger surprise patterns than others, and binary vs weighted rankings diverge. This suggests that connectivity and value concentration capture different margins of integration.

---

# Chapter 6: Conclusion

## 6.1 Summary of Findings
This thesis tested for spillover effects in global trade network formation from 1995 to 2024.

Main findings:
1. Relative to degree-preserving null models, observed transitivity is far higher in every year.
2. Once homophily constraints are added, transitivity excess disappears.
3. Dynamic models show strong link persistence but weak/negative immediate common-neighbor effects.
4. Lagged trade intensity is a major predictor and absorbs much of binary persistence.

The evidence therefore points to homophily and intensity persistence as the dominant mechanisms, with limited residual support for independent topology-driven spillover.

## 6.2 Implications
### Academic implications
The results highlight the need to separate degree effects, homophily, and dynamic persistence before interpreting clustering as spillover.

### Policy implications
Trade facilitation efforts may be more effective when focused on bilateral relationship deepening and structural compatibility rather than relying on indirect neighborhood propagation.

## 6.3 Limitations
1. The network is built from observed trade outcomes and does not separately model policy endogeneity.
2. Null models cannot encode every friction (for example language, colonial ties, logistics quality) unless explicitly added.
3. Dynamic logit specifications may still omit latent dyad-specific shocks beyond included controls.

## 6.4 Future Research
1. Incorporate gravity-style dyad covariates directly into dynamic formation.
2. Estimate causal responses around specific agreement introductions using event-study designs.
3. Extend to product-level multilayer networks to test cross-sector spillovers.
4. Compare BACI-based inference with firm-level customs data where available.

---

# Chapter A: Additional Tables

Planned additions:
1. Full yearly baseline transitivity and triangle table (1995-2024).
2. Staged homophily gap table by year and control layer.
3. Full dynamic FE coefficient tables with clustered standard errors.

# Chapter B: Additional Figures

Planned additions:
1. Observed vs null transitivity over time.
2. Null distribution histograms for selected years.
3. Intra vs inter surprise-gap trends.
4. Weighted clustering and reciprocity trend charts.

# Chapter C: Additional Derivations / Technical Material

Planned additions:
1. Null-model rewiring algorithm description.
2. Construction of pair-level surprise metrics.
3. Dynamic panel feature engineering details.
4. Sensitivity checks for alternative threshold definitions.
