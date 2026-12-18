# Smart Cleaner experiment design

## Purpose

Help students explain which features they kept, compare models fairly and reproduce a result. Fraud detection illustrates binary classification with rare positives. The same workflow supports other CSV and Excel data, including regression. Keep the local React and FastAPI application, existing English labels, training split diagnostics and optional cleaning export. Deployment, tuning, notebook generation and automated model promotion are outside this change.

## Approaches

We discussed three options. Extending Preprocessing would keep navigation short but mix column decisions with model evaluation. A fully automated run would minimize clicks but make it harder to demonstrate each method. This design follows the recommended two tabs discussed before the go-ahead. They add navigation but make it easy to change one decision and compare experiments.

    Import → EDA → Preprocessing → Data Science → Machine Learning → Export
    Data Science      Review category order · Choose a selector · Preview features
    Machine Learning  Choose models · Run cross-validation · Compare scores

The following defaults are design proposals. The teacher's intended use of log.txt is unconfirmed.

## Data Science

Share encoding choices with Preprocessing. The current ordinal encoder sorts text alphabetically, which can put High before Low. Provide an editable ordered list with codes starting at zero. Require confirmation for an ordinal mapping and show it in preview and the Excel report. Preserve numeric scale values when users choose the existing numeric option. Consecutive integer codes alone cannot establish a meaningful order.

Offer an explicit Groq action per eligible categorical predictor. Preview the payload first. Send only the column name and distinct nonmissing training labels, capped at 50 labels. Exclude identifiers, free text, the target and dropped columns. Use a backend environment key and configurable model defaulting to openai/gpt-oss-20b. Treat labels as data. Request strict JSON containing ordinal, nominal or uncertain status, ordered labels and a short explanation. Validate ordinal results as an exact permutation without duplicates. Nominal and uncertain results leave the existing choice available for review. Missing credentials, malformed responses and timeouts leave manual editing available. Never call Groq during training.

Persist approved order separately from rule choices. Preserve typed values via local label IDs. Restrict each fitted mapping to labels observed during fit, retaining relative order. Encode unseen labels and unresolved missing values as −1. Keep a synthetic missing category outside the order. Editing the column treatment invalidates incompatible approvals.

In supervised mode, offer all features by default and three alternatives on transformed predictors. Show generated names alongside source columns. Offer a positive feature count k, defaulting to half the available columns rounded up, capped at available width per fit.

| Family | Method | What students see |
| --- | --- | --- |
| Filter | SelectKBest with classification or regression F statistics | Scores and retained features |
| Wrapper | RFE with logistic or linear regression | Elimination ranks and retained features |
| Embedded | SelectFromModel with a seeded random forest and a top k limit, threshold negative infinity | Importances and retained features |

Preview on the full training split for explanation. Exclude the target. Show actual counts and report unusable inputs, including empty matrices, nonnumeric predictors and nonfinite values, with the affected columns. Unsupervised sessions retain ordering and export. Disable supervised selection and ML with an explanation.

## Machine Learning

Run one selection configuration per comparison. To compare methods, change the selector and repeat with the same seed and folds. Keep completed comparisons in session memory even when MLflow is offline. Group comparable runs by dataset, target, split indices, preprocessing, positive class and model settings. Only the selector and its settings may vary in this view. The active Data Science choice controls export.

Track automatic versus explicit scaling separately from the displayed option. Initialize scaling as automatic. A manual selection pins the option even when it matches today's recommendation. A Use recommendation control restores automatic mode. Carry that flag through preview, comparison, tracking and export. Keep other preprocessing choices fixed while learning their parameters afresh.

Use the existing task inference with a supervised override at configuration before splitting. Binary numeric labels such as is_fraud qualify for classification. Offer Decision Tree, Random Forest, XGBoost and KNN for both tasks. Add Logistic Regression for classification and Linear Regression for regression. Allow one or multiple models per run. Expose neighbor count, tree depth and ensemble size where applicable. Use library defaults otherwise, seed 42 when supported and record resolved parameters. Map classifier labels reversibly to contiguous integers where required.

Keep the existing quick EDA baseline separate. Compare on the same shuffled training folds for all requested models. Default to five folds, stratified for classification and ordinary KFold for regression. Accept 2–10 folds. Reduce to the smallest class count or feasible sample count with a visible explanation. Require two classes and two viable folds, and at least two validation observations per regression fold for R². Warn that random splits can share clients across folds and do not measure future performance.

Start each fold from the original training rows. Freeze user decisions including the approved semantic order. Refit column pipelines, constant removal, selector and estimator on the fold's training portion. Align the target after any training row removal and retain every validation row. Use the same transformation logic as apply_all with validation in place of test. Resolve automatic scaling within each fit. Standardize inputs for linear RFE and distance or regularized linear models using training statistics. Keep this extra scaling internal to the estimator or selector. Never reuse preview selections or exported data in validation. Report a failed configuration if a fold loses a class, has too few neighbors or cannot fit. Keep other models running and omit incomplete models from rankings.

For binary classification show the positive label, defaulting to 1 for 0/1 and requiring selection otherwise. Use a 0.5 positive probability threshold. Rank by mean F2, which gives recall greater weight. Show precision, recall, F1, F2, ROC AUC and trapezoidal precision-recall AUC. Use probabilities for curves. Flag undefined precision and use zero for undefined classification ratios. For multiclass use predicted classes and macro averages, with one-vs-rest curves. For regression rank by lowest RMSE and show MAE and R². Show each fold, mean and population standard deviation, plus selection frequency. Identify the split strategy and seed. Keep the held-out 20% untouched by model comparison. This release reports cross-validation only.

## Tracking, session state and export

Use persistent local MLflow tracking with SQLite metadata and a local artifact directory outside version control. Record one run per model, dataset fingerprint, task, target, positive class, seed, preprocessing choices, selector, model parameters, durations, fold and aggregate metrics, selected feature names per fold, versions and sanitized failures. Keep raw rows, API keys and prompts out of tracking. List prior runs for the same dataset in the ML tab, distinguishing different targets, folds and metrics. Link results to run IDs. If tracking fails, show an untracked status and keep computed results.

Treat log.txt as a downloadable UTF-8 session history with timestamps, actions, model settings, selection counts, metrics, run IDs and sanitized failures. Include it in the ZIP after experimentation. Keep train.csv, test.csv and report.xlsx. When selection is enabled, refit the selector on all transformed training data and apply that mask to both files, preserving the target. Record the final selected columns and method in Excel separately from fold results. Allow cleaning export without any ML run.

Extend the session API for ordinal advice, selection preview, starting a comparison, polling results and reading history. Run one comparison at a time in a local background worker with a frozen configuration. Keep the interface responsive and show model and fold progress. Reject stale responses using a session revision and configuration fingerprint. Changes to preprocessing, order or selection invalidate dependent previews, results and downloads. Model settings only invalidate the current comparison. Reconfiguration resets downstream state. Retain prior MLflow history across restarts.

## Review criteria and implementation choices

A student can correct an ordinal suggestion, compare all three methods against all features on identical folds, identify which fraud label F2 measures, and trace scores to a run and log. A regression dataset exposes the appropriate models and metrics. Validation-only categories map to unknown, and changing held-out values cannot change fitted selectors or CV scores for a fixed split. Exported columns agree across files and with the report. Missing Groq access and unavailable tracking leave local cleaning usable.

The builder chooses route names, request schemas, component boundaries, polling interval, package pins and visual styling consistent with the existing app. Document local startup, optional Groq configuration, tracking storage and log location.
