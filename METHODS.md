# DJDR-FGU | Statistical and computational specification

## Design and target

Each decision concerns one module, presentation and day. A registration is active if its registration date is at most t and withdrawal is absent or after t. The outcome is subsequent recorded withdrawal. Quarantine missing registration dates, inconsistent outcome records and invalid time ranges. The retrospective eligibility filter uses outcome consistency only for data auditing. Eligible registration events on days 0 through t enter the replay. Days are 28, 56 and 84. Each decision starts from its simulated watermarks, with no propagation of previous refresh actions.

2014J uses 2013B and 2013J for development. 2014B uses 2013B, omitting 2014B registrations whose students also occur in 2014J. All development records for reserved test identities are excluded within each protocol. Split historical students into predictor training, calibration, diagnostic selection, threshold determination, scheduler training and scheduler validation in proportions 40/10/5/5/25/15 percent. Diagnostic selection reports performance only. The five partitions share a test roster per cohort. The cohorts come from one institution and have been examined in previous work.

Feeds 0–4 are forumng, oucontent, resource/url, remaining VLE clicks and first non-banked non-exam submission per assessment. These are logical partitions. Independent lags are discrete uniform on 1–14 days. Common lags use a single draw. Mixed lags independently reset each independent lag to zero with probability 0.5. Scenario seed 701 is keyed by role, module, presentation, day, regime and repetition, shared across policies and split seeds. Delays and prices are simulated. The regime is assumed known for validation routing.

The frozen L2 logistic model (C=0.1) uses day, log1p previous attempts, log1p credits, and six features per feed. These are log1p cumulative volume and active days, log1p visible volume and active days in [t−13,t], log1p days since last event (last day −1 if absent), and the log1p volume difference between that window and [t−27,t−14]. Events beyond the watermark are unavailable. Each feed feature is centered and divided by its population SD floored at 0.5 within the current role and batch at its watermark. The resulting design is standardized from training rows. Logistic calibration (C=10) acts on the logit. No module dummy enters the predictor. The active roster is assumed observable.

## 1. Decision loss and interaction order

Let F be all five feeds, S the refreshed subset, and a_i(S) the alert under the same frozen model and rule as a_i(F). For batch size n,

    r(S) = Σ_i 1[a_i(S) ≠ a_i(F)] / n
    DDR = 100 Σ_batches n r(S) / Σ_batches n
    G(S) = r(∅) − r(S)
    q(U) = Σ_{V⊆U} (−1)^(|U|−|V|) G(V)
    G_k(S) = Σ_{∅≠U⊆S, |U|≤k} q(U).

G(∅)=0. The code checks the complete inverse on all 32 subsets. Separate multioutput ExtraTrees models per alert rule learn the 31 signed coefficients from history, weighting by n (48 trees, minimum leaf 8, feature fraction 0.8). The fitted forest is identical across order ablations within a rule. The experiment isolates truncation at scoring, not the training benefit of multitask learning. Orders above the cardinality of S vanish exactly. Test the pair term at unit budget 2 and the cubic term at 3. No general scalability claim follows from enumerating five feeds.

## 2. Uncertainty and joint scheduling

For each tree h reconstruct g_h(S) using that tree's joint coefficients. For H trees,

    μ(S) = Σ_h g_h(S)/H
    σ(S) = sqrt(Σ_h (g_h(S)−μ(S))² / H)
    score(S) = μ(S) − λσ(S).

The ensemble spread preserves within-tree coefficient dependence. It is a heuristic uncertainty proxy, without interval coverage guarantees. The reference λ is 0.5. Sensitivity uses 0, 0.25, 0.5 and 1 before drift routing. Context includes age, freshness, day, cached contributions, visible activity and cached probability summaries. Counterfactual full outcomes are used only to train on history and evaluate on held-out registrations. The offline replay constructs all outcomes in memory, but the planner accepts only observable inputs and frozen parameters.

## 3. Shift and reproducibility of alerts

For each day fit medians m_j and median absolute deviations MAD_j in scheduler training on twelve visible summaries (five mean log volumes, five recent activity proportions, mean and SD of cached probability).

    D(x) = mean_j min(6, |x_j−m_j| / max(1.4826 MAD_j, 0.05)).

Use oldest when a module was unseen in scheduler training or D exceeds its historical 95th percentile. Evaluate percentiles 90/95/99 separately at λ=0.5. This is a distribution-shift flag, not proof of a change in the outcome mechanism. Attribute overlap to novelty first. A further validation screen accepts this routing only when the validation advantage of robust over oldest exceeds one paired Monte Carlo SE plus 1e−10 pp for that rule, day, cost, budget and regime. Otherwise choose oldest. This screen is a heuristic. Its test contrast is separate.

If k_i of R delay draws alert registration i, the rate of disagreement between two distinct draws is

    Flip = mean_i [2 k_i (R−k_i) / (R(R−1))].

This measures repeatability at the same day. Changes across calendar days also reflect changing active rosters.

## 4. Resource limits and operational capacity

Enumerate all S contained in stale feeds satisfying Σ_{j∈S} c_j ≤ B, including ∅. Unit budgets range from 0 to 5. Other price vectors are (1,2,1,2,3) and 1+lag_j/14 with budgets 2,4,6. Pick the highest score rounded to 12 decimals, then lowest cost, smallest size and lexicographic order. Refresh all stale feeds if affordable for active scheduling policies. Oldest maximizes total selected age. The no-refresh baseline always selects ∅. The oracle minimizes realized loss under budget. Full refresh is unconstrained. Mean cost is per batch. Latency is a warmed single-batch planning benchmark with context and flags available, excluding I/O, feature extraction, monitoring and actual refresh. Shared timings in timing.csv repeat across budgets and must not be summed.

The fixed threshold is the next representable float above the (floor(αn)+1)-th largest historical threshold-set probability. It targets α=0.20 on that set only. Top-K selects floor(αn) per module using a fixed seeded priority for ties, even if risks are low. It allocates registration slots, not unique students or a central cross-module pool. The capacity contrast reuses fixed-rule refresh actions and changes only alert selection. Joint Top-K also refits the scheduling target. Each rule uses its own full reference.

## Inference

Day 56, independent lags, unit prices. For each paired contrast, d_sr is baseline DDR minus alternative DDR in percentage points, or 100 times alternative minus baseline F1 for split s and draw r. F1 = 2TP/(2TP+FP+FN). Summary F1 pools counts within split. Tests use per-draw F1. The test unit is a matched vector of delays covering all test modules. Average across fitted splits before estimating uncertainty.

    d_r = mean_s d_sr
    SE = sample_SD(d_r)/sqrt(R)
    CI = mean_r d_r ± t_(0.975,R−1) SE
    p = 2 Pr[T_(R−1) ≥ |mean_r d_r|/SE].

The paired t approximation assumes independent draw vectors and an approximately normal sampling mean, conditional on fitted models and rosters. Default R=30. No p-values below 20 draws. SE below 1e−12 is treated as constant, with no t interval or p-value. The Holm family has 12 contrasts per cohort, 24 slots by default, including constant slots conservatively retained as trailing ones. For sorted valid p-values report min(1,max_{j≤i} (m−j+1)p_(j)). Intervals are pointwise. Failure to reject does not establish equivalence.

For DDR, also take 5,000 crossed bootstrap replicates, resampling student IDs with all registrations together and independently resampling whole delay vectors with replacement, preserving pairing across all fitted splits. Use the resampled registration count as denominator and report percentile limits 2.5% and 97.5%. Alerts are held fixed without refitting, renormalizing or reranking. These are conditional sensitivity intervals. Split SD is descriptive. Neither uncertainty estimate establishes cross-institution validity. Additional parameter grids and other days are descriptive, with no best-test-setting selection.

Full-snapshot diagnostic metrics include AUROC, average precision, Brier = mean((p−y)²) and ECE10 = Σ_b n_b |mean_b(p)−mean_b(y)|/n for ten equal-width probability bins, with empty bins contributing zero. Calibration counts are supplied per split. Do not treat the five rosters as five independent samples. No outcome of an actual intervention is observed.
