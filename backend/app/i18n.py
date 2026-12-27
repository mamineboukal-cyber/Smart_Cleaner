"""All user-facing text for Smart Cleaner (English).

Every label, recommendation reason, trade-off line, warning and report header
lives in ``MESSAGES``. Code never hardcodes user-facing strings: it calls
``t(key, **values)``. Keys starting with ``ui.`` are served to the frontend
through ``GET /labels``.
"""

MESSAGES: dict[str, str] = {
    # A "<key>_one" entry is the singular form, used by the frontend when n == 1.
    # --- UI: tabs ---
    "ui.tab.import": "Import",
    "ui.tab.eda": "Dashboard",
    "ui.dash.dark": "Dark mode",
    "ui.dash.light": "Light mode",
    "ui.dash.choose": "Select a value",
    "ui.dash.preview": "Preview dataset summary",
    "ui.dash.attached": "Summary attached · review",
    "ui.dash.share": "Share this summary with Groq once",
    "ui.dash.runs": "Compare runs",
    "ui.dash.run": "Run",
    "ui.dash.offline": "Some saved runs may be unavailable.",
    "ui.dash.empty": "Train a model or run Pearson selection to see validation scores here.",
    "ui.dash.delta": "Run 1 minus run 2 · {metric} {delta}",
    "ui.dash.different": "Metrics, folds or positive classes differ. Compare these results separately.",
    "ui.dash.complete": "Training cells filled",
    "ui.dash.missing": "Columns with gaps",
    "ui.dash.overview": "Overview",
    "ui.dash.columns": "Column stats",
    "ui.dash.distributions": "Distributions",
    "ui.dash.correlation": "Correlation",
    "ui.dash.search": "Find a column",
    "ui.dash.only": "Missing values only",
    "ui.dash.noMatches": "No columns match these filters.",
    "ui.dash.clean": "All training cells have values.",
    "ui.tab.preprocessing": "Clean",
    "ui.tab.export": "Export",
    "ui.tab.science": "Features",
    "ui.flow.features": "Feature engineering & selection",
    "ui.flow.evaluate": "Evaluation",
    "ui.flow.predict": "Prediction",
    "ui.flow.scores": "Scores & curves",
    "ui.flow.useWinner": "Predict with winner",
    "ui.flow.metrics": "The first row is the saved winner. The ranking shows the fold mean and standard deviation. Other metrics pool out-of-fold predictions. Multiclass scores use macro averages.",
    "ui.flow.axes": "False positive rate (horizontal) and true positive rate (vertical)",
    "ui.flow.legacy": "Retrain this model to see detailed validation metrics.",
    "ui.flow.next": "Continue →",
    "ui.flow.preview": "Preview features",
    "ui.flow.score": "Score or rank",
    "ui.flow.kept": "Kept",
    "ui.flow.previewHelp": "Preview uses the training split. Each fold repeats the selection. Pearson keeps whole source columns and their encoded outputs.",
    "ui.flow.train": "Continue to training →",
    "ui.flow.cleanFirst": "Clean first",
    "ui.flow.cleanHint": "Review and apply cleaning in Clean to continue.",
    "ui.flow.prepare": "Prepare export",
    "ui.ml.status": "Ordinal encoding · Pearson",
    "ui.ml.title": "Pearson feature selection",
    "ui.ml.help": "Compare three models down to three predictors. Each fold learns its own ranking and preprocessing. Classification uses stratified folds. Regression uses shuffled folds.",
    "ui.ml.binary": "Choose a supervised target on import to compare models.",
    "ui.rule.selection": "Feature selection",
    "ui.ml.model": "Model",
    "ui.train.title": "Training",
    "ui.train.status": "Models & tuning",
    "ui.train.xgb": "XGBoost",
    "ui.train.extra": "Extra Trees",
    "ui.train.ada": "AdaBoost",
    "ui.train.gradient": "Gradient Boosting",
    "ui.train.svm": "SVM",
    "ui.train.bayes": "Gaussian Naive Bayes",
    "ui.train.pearson": "Pearson",
    "ui.train.help": "Use the settings from Clean. Feature selection and preprocessing are fitted separately in each fold. The best configuration is refit on training rows and saved locally.",
    "ui.train.models": "Algorithms",
    "ui.train.balancing": "Class balancing",
    "ui.train.noneBalancing": "Off (original distribution)",
    "ui.train.smote": "SMOTE · numeric only",
    "ui.train.smotenc": "SMOTENC · numeric and categorical",
    "ui.train.balanceHelp": "Synthetic rows are added only to training data after feature selection. Validation scores use the original class distribution.",
    "ui.train.synthetic": "{method} · Synthetic rows added during final training: {count}",
    "ui.train.tree": "Decision tree",
    "ui.train.forest": "Random forest",
    "ui.train.linear": "Linear regression",
    "ui.train.logistic": "Logistic regression",
    "ui.train.knn": "K-nearest neighbors",
    "ui.train.depth": "Maximum depth",
    "ui.train.trees": "Trees",
    "ui.train.neighbors": "Neighbors",
    "ui.train.regularization": "Inverse regularization (C)",
    "ui.train.intercept": "Fit intercept",
    "ui.train.tune": "Test two settings per algorithm",
    "ui.train.derived": "Create numeric features",
    "ui.train.add": "Add feature",
    "ui.train.remove": "Remove",
    "ui.train.name": "New column name",
    "ui.train.operation": "Operation",
    "ui.train.left": "First column",
    "ui.train.right": "Second column",
    "ui.train.selection": "Feature selection",
    "ui.train.all": "Keep all",
    "ui.train.filter": "Filter by F-score",
    "ui.train.wrapper": "Recursive elimination",
    "ui.train.embedded": "Forest importance",
    "ui.train.k": "Columns to keep",
    "ui.train.start": "Train and save best",
    "ui.train.saved": "Saved models",
    "ui.train.empty": "No models saved yet. Import a supervised dataset to train one.",
    "ui.train.predict": "Predict",
    "ui.train.output": "Prediction",
    "ui.train.parameters": "Settings",
    "ui.train.validation": "Cross-validation results",
    "ui.train.inputs": "Enter the original values. The saved model applies the same transformations.",
    "ui.train.reload": "Refresh",
    "ui.train.local": "Saved locally. MLflow unavailable.",
    "ui.train.target": "Target",
    "ui.ml.lower": "Lower is better",
    "ui.ml.higher": "Higher is better",
    "ui.ml.matrix": "Confusion matrix across validation folds",
    "ui.ml.axes": "Actual / predicted",
    "ui.ml.stability": "{model} · folds selecting each feature at k = {k}",
    "ui.ml.history": "MLflow history",
    "ui.ml.refresh": "Load runs",
    "ui.ml.no_runs": "No Pearson runs for this dataset yet.",
    "ui.ml.task": "Prediction task",
    "ui.ml.auto": "Detect automatically",
    "ui.ml.classification": "Classification",
    "ui.ml.regression": "Regression",
    "ui.chat.title": "Groq assistant",
    "ui.guide.target": "Prediction target",
    "ui.guide.example": "e.g. {value}",
    "ui.guide.range": "Training range",
    "ui.guide.rmse": "Typical error in target units. Large errors weigh more. Lower is better.",
    "ui.guide.f2": "Recall matters more than precision. Higher is better.",
    "ui.guide.mean": "Baseline · training mean",
    "ui.guide.majority": "Baseline · most common class",
    "ui.guide.equal": "Matches the baseline.",
    "ui.guide.better": "Model beats baseline by {value}.",
    "ui.guide.worse": "Model trails baseline by {value}.",
    "ui.guide.legacy": "Retrain to calculate a baseline and input ranges.",
    "ui.guide.technical": "Technical details",
    "ui.guide.new": "New prediction",
    "ui.guide.review": "Enter original values or open Groq to generate an example. Training ranges are guides.",
    "ui.guide.saved": "Best model saved and tracked.",
    "ui.guide.preview": "Review model details",
    "ui.guide.share": "Attach model to my next question",
    "ui.guide.consent": "Generate sends input names, types, ranges, choice counts and model scores to Groq. Your entries and category labels stay local.",
    "ui.guide.generate": "Generate example",
    "ui.guide.generating": "Generating…",
    "ui.guide.synthetic": "Example · review before filling",
    "ui.guide.fill": "Fill prediction form",
    "ui.guide.replace": "Replaces current entries. You choose when to predict.",
    "ui.guide.retry": "Wait for the current prediction to finish.",
    "ui.guide.attached": "Model attached for one question",
    "ui.guide.large": "This model is too large for chat context.",
    "ui.guide.model": "Active model",
    "ui.guide.question": "Explain the score and baseline for this model.",
    "ui.chat.clear": "Clear",
    "ui.chat.welcome": "How can I help?",
    "ui.chat.about": "Ask about cleaning, encoding or interpreting model scores.",
    "ui.chat.q1": "How do I handle missing values?",
    "ui.chat.q2": "When is a column ordinal?",
    "ui.chat.q3": "What does F2 tell me?",
    "ui.chat.ask": "Ask Groq…",
    "ui.chat.send": "Send message",
    "ui.chat.privacy": "Groq receives recent messages or your question with the optional summary. No raw rows are attached.",
    "ui.chat.you": "You",
    "ui.chat.wait": "Groq is thinking…",
    "ui.ml.positive": "Positive class",
    "ui.ml.folds": "Folds",
    "ui.ml.run": "Compare models",
    "ui.ml.wait": "Running…",
    "ui.ml.best": "{model} · best mean {metric} {score} across {folds} folds",
    "ui.ml.download": "Download log.txt",
    "ui.ml.tracked": "MLflow run {id}",
    "ui.ml.offline": "MLflow unavailable. Download the log to keep these results.",
    "ui.ml.k": "Features",
    "ui.ml.removed": "Removed",
    "ui.ml.order": "Ordinal encoding",
    "ui.ml.share": "Ask Groq only if you can share the column name and all displayed labels. Review the order from lowest to highest before confirming.",
    "ui.ml.ask": "Ask Groq",
    "ui.ml.confirm": "Confirm ordinal order",
    "ui.ml.nominal": "Use one-hot encoding",
    "ui.ml.confirmed": "Order confirmed",
    "ui.ml.up": "Move {label} up",
    "ui.ml.down": "Move {label} down",
    "ui.ml.column": "Column",
    "ui.ml.use": "Train with winning feature count",
    "ui.ml.subset": "Winning inputs · preprocessing refit on training rows",
    "ui.ml.clear": "Clear feature selection",
    "ui.other": "Other",
    # --- UI: app shell and steps ---
    "ui.app.title": "Smart Cleaner",
    "ui.app.subtitle": "Data workspace",
    "ui.app.steps": "Workflow steps",
    "ui.step.locked": "Analyse a file on the Import step first.",
    "ui.step.no_file": "No file yet",
    "ui.step.rows": "{n} rows",
    "ui.step.split": "{train} train, {test} test",
    "ui.step.findings": "{n} findings",
    "ui.step.findings_one": "{n} finding",
    "ui.step.applied": "Applied",
    "ui.step.not_applied": "Prepare files",
    "ui.error.network": "The server could not be reached. Start the backend on port 8000, then try again.",
    "ui.error.title": "Something went wrong",
    "ui.dismiss": "Dismiss",
    "ui.missing_value": "–",
    # --- UI: Import tab ---
    "ui.import.heading": "Import your dataset",
    "ui.import.file": "Dataset file",
    "ui.import.file_help": "CSV or Excel (.xlsx). Separators and decimal commas are detected automatically.",
    "ui.import.drop_title": "Drag and drop your file here",
    "ui.import.drop_formats": ".csv · .txt · .xlsx · .xls",
    "ui.import.drop_browse": "Browse files",
    "ui.import.drop_release": "Release to upload",
    "ui.import.replace": "Replace file",
    "ui.import.uploading": "Reading the file…",
    "ui.import.sheet": "Sheet",
    "ui.import.sheet_help": "This workbook has several sheets. The analysis uses the one selected here.",
    "ui.import.summary": "{rows} rows and {columns} columns",
    "ui.import.mode": "Learning mode",
    "ui.mode.supervised": "Supervised",
    "ui.mode.supervised_help": "Predict a target column. Classification targets get a stratified split.",
    "ui.mode.unsupervised": "Unsupervised",
    "ui.mode.unsupervised_help": "No target column. The data gets a plain random split.",
    "ui.import.target": "Target column",
    "ui.import.target_placeholder": "Select the column to predict",
    "ui.import.target_tag": "Target",
    "ui.import.types": "Column types",
    "ui.import.types_help": "Inferred from the data. Correct a type here if it is wrong; the analysis uses your choice.",
    "ui.import.column": "Column",
    "ui.import.inferred": "Inferred",
    "ui.import.type": "Type used",
    "ui.import.analyse": "Analyse",
    "ui.import.analysing": "Analysing…",
    "ui.import.need_target": "Select a target column to analyse in supervised mode.",
    "ui.workspace": "Workflow",
    "ui.local": "Local workspace",
    "ui.import.demo": "Try sample data",
    "ui.import.sample": "Customer churn",
    "ui.import.description": "120 synthetic records · 6 columns",
    "ui.import.empty": "Start with a file, then choose how to prepare it.",
    # --- UI: shared vocabulary ---
    "ui.type.numeric": "Numeric",
    "ui.type.categorical": "Categorical",
    "ui.type.datetime": "Date/time",
    "ui.task.classification": "Classification",
    "ui.task.regression": "Regression",
    "ui.task.none": "None (unsupervised)",
    "ui.severity.info": "Info",
    "ui.severity.warning": "Warning",
    "ui.severity.error": "Error",
    "ui.rule.duplicates": "Duplicate rows",
    "ui.rule.constant": "Constant or near-constant",
    "ui.rule.id_like": "Identifier-like",
    "ui.rule.free_text": "Free text",
    "ui.rule.datetime": "Date/time",
    "ui.rule.missing": "Missing values",
    "ui.rule.missing_indicator": "Missing-value indicator",
    "ui.rule.outliers": "Outliers",
    "ui.rule.skewness": "Skewness",
    "ui.rule.encoding": "Encoding",
    "ui.rule.scaling": "Scaling",
    "ui.rule.correlation": "High correlation",
    "ui.rule.imbalance": "Class imbalance",
    "ui.rule.analysis_failed": "Analysis failed",
    "ui.option.none": "None",
    "ui.option.keep": "Keep",
    "ui.option.drop_column": "Drop column",
    "ui.option.drop_rows": "Drop rows (train only)",
    "ui.option.mean": "Mean",
    "ui.option.median": "Median",
    "ui.option.mode": "Mode",
    "ui.option.constant": "Constant (0)",
    "ui.option.constant_missing": "Category \"Missing\"",
    "ui.option.cap": "Cap at IQR fences",
    "ui.option.log1p": "log1p",
    "ui.option.yeo_johnson": "Yeo-Johnson",
    "ui.option.sqrt": "Square root",
    "ui.option.onehot": "One-hot",
    "ui.option.ordinal": "Ordinal",
    "ui.option.frequency": "Frequency",
    "ui.option.standard": "StandardScaler",
    "ui.option.minmax": "MinMaxScaler",
    "ui.option.robust": "RobustScaler",
    "ui.option.extract": "Extract date/time parts",
    "ui.option.remove": "Remove",
    "ui.option.class_weight_balanced": "class_weight=\"balanced\"",
    "ui.option.add_indicator": "Add a was_missing column",
    "ui.option.as_numeric": "Keep as numeric",
    "ui.stat.missing_pct": "Missing %",
    "ui.stat.n_unique": "Unique",
    "ui.stat.mean": "Mean",
    "ui.stat.std": "Std",
    "ui.stat.min": "Min",
    "ui.stat.max": "Max",
    "ui.stat.skewness": "Skewness",
    "ui.stat.outlier_pct": "Outlier %",
    "ui.stat.top_freq_pct": "Top value %",
    "ui.stat.mean_length": "Mean length",
    "ui.split.stratified": "Stratified 80/20",
    "ui.split.random": "Random 80/20",
    "ui.chart.rows": "Rows",
    "ui.chart.r": "Pearson r",
    "ui.chart.empty": "No values to plot.",
    "ui.chart.hour_of_day": "Hour of day",
    "ui.chart.near_unique": (
        "{n_unique} distinct values ({unique_pct}% of non-empty rows): almost every value is different, "
        "so a chart of the most frequent values would show nothing useful."
    ),
    # --- UI: EDA tab ---
    "ui.eda.heading": "Dataset dashboard",
    "ui.eda.intro": (
        "Every figure here is computed on the train split (80%), the same rows the transformations "
        "will be fitted on. Duplicates were removed before the split."
    ),
    "ui.eda.dataset": "Dataset",
    "ui.eda.file": "File",
    "ui.eda.task": "Task",
    "ui.eda.split": "Split",
    "ui.eda.train": "Train rows",
    "ui.eda.test": "Test rows",
    "ui.eda.duplicates": "Duplicate rows removed",
    "ui.eda.target_missing": "Rows without a target removed",
    "ui.eda.class_ratio": "Smallest / largest class",
    "ui.eda.class_counts": "Class counts (train)",
    "ui.eda.stats": "Column statistics",
    "ui.eda.stats_help": "Select a column header to sort. Highlighted cells have missing values.",
    "ui.eda.column": "Column",
    "ui.eda.type": "Type",
    "ui.eda.distributions": "Distributions",
    "ui.eda.distributions_help": (
        "Numeric columns: histogram with up to 30 bins. Times of day: rows per hour. Other columns: "
        "the most frequent values, with the rest grouped as Other, or a note when almost every value "
        "is unique."
    ),
    "ui.eda.correlation": "Correlation between numeric columns",
    "ui.eda.correlation_help": (
        "Pearson r on the train split, target excluded. Blue is negative, red is positive, grey is "
        "no linear relation. Pairs above |r| = 0.95 are flagged on the Preprocessing step."
    ),
    # --- UI: Preprocessing tab ---
    "ui.prep.heading": "Preprocessing & cleaning",
    "ui.prep.intro": (
        "For each column: what was detected on the train split, the recommended step with the numbers "
        "behind it, and every alternative. Apply cleaning before selecting features. Training refits "
        "the chosen steps in each fold to prevent leakage."
    ),
    "ui.prep.reset": "Reset to recommendations",
    "ui.prep.dataset_findings": "Dataset-level findings",
    "ui.prep.columns": "Columns",
    "ui.prep.only_warnings": "Only columns with warnings",
    "ui.prep.no_match": "No column has a warning.",
    "ui.prep.n_findings": "{n} findings",
    "ui.prep.n_findings_one": "{n} finding",
    "ui.prep.no_findings_short": "No findings",
    "ui.prep.changed": "Changed",
    "ui.prep.no_anomaly": "No anomaly detected. This column passes through unchanged.",
    "ui.prep.recommendation": "Recommendation:",
    "ui.prep.recommended": "Recommended",
    "ui.prep.your_choice": "Your choice for {rule}",
    "ui.prep.scaling_updated": (
        "Recomputed by the last preview on this column after your earlier choices (scaling runs last)."
    ),
    "ui.prep.preview_title": "Before and after",
    "ui.prep.preview_help": "Runs this column's chosen steps in pipeline order, fitted on the train split.",
    "ui.prep.preview": "Preview",
    "ui.prep.previewing": "Computing…",
    "ui.prep.preview_stale": "Your choices changed since this preview. Preview again to update it.",
    "ui.prep.before": "Before (raw train)",
    "ui.prep.after": "After",
    "ui.prep.before_short": "Before",
    "ui.prep.after_short": "After",
    "ui.prep.after_column": "Output column",
    "ui.prep.after_many": "This step outputs {n} columns. Pick one above to inspect it.",
    "ui.prep.dropped": "The column is dropped, so there is nothing to show after.",
    "ui.prep.rows_dropped_one": "{n} train row is dropped by your choices. Test rows are kept and transformed.",
    "ui.prep.rows_dropped": "{n} train rows are dropped by your choices. Test rows are kept and transformed.",
    "ui.prep.stat": "Statistic",
    # --- UI: Export tab ---
    "ui.export.heading": "Export prepared data",
    "ui.export.leakage_note": (
        "Every transformer (imputer, outlier fences, power transform, encoder, scaler) is fitted on the "
        "train split only, then applied to train and test. Row drops affect train only, so the test "
        "set still reflects real data."
    ),
    "ui.export.summary": "Your choices",
    "ui.export.recommended": "Following the recommendation",
    "ui.export.changed": "Changed to another option",
    "ui.export.none": "Set to none",
    "ui.export.dropped": "Columns to drop",
    "ui.export.dropped_list": "Dropped:",
    "ui.export.apply": "Apply cleaning & transformations",
    "ui.export.applying": "Applying…",
    "ui.export.download": "Download zip",
    "ui.export.apply_first": "Prepare the selected features to download your files.",
    "ui.export.result": "Result",
    "ui.export.n_train": "Train rows",
    "ui.export.n_test": "Test rows",
    "ui.export.n_columns_out": "Feature columns out",
    "ui.export.rows_dropped": "Train rows dropped",
    "ui.export.contents": (
        "The zip holds train.csv, test.csv and report.xlsx (dataset summary, one row per feature with "
        "its statistics, recommendation and applied option, and the correlated pairs)."
    ),
    "ui.export.column": "Column",
    "ui.export.steps": "Applied steps",
    "ui.eda.no_correlation": "There are fewer than two numeric columns, so there is no correlation matrix.",
    # --- Reasons (rule.recommendation) ---
    "reason.constant.drop_column": (
        "{n_unique} distinct value(s); the most frequent covers {top_freq_pct}% of rows "
        "(threshold: {threshold}%). The column carries almost no information."
    ),
    "reason.id_like.drop_column": (
        "{ratio_pct}% of values are unique (threshold: {threshold}%). The column identifies rows "
        "rather than describing them, so a model would memorise it."
    ),
    "reason.free_text.drop_column": (
        "{n_unique} distinct values (threshold: > {min_unique}) with a mean length of {mean_length} "
        "characters (threshold: > {min_length}). This looks like free text, which needs NLP rather "
        "than cleaning; it is not processed."
    ),
    "reason.encoding.as_numeric": (
        "{n_unique} distinct integers covering every value from {min} to {max}: an ordered scale. "
        "One-hot would split it into {n_unique} unrelated columns and lose the order (for the model, "
        "{max} would be no closer to {max_minus_one} than to {min}), so the values are kept as numbers."
    ),
    "reason.missing_indicator.add_indicator": (
        "{missing_pct}% of values are missing (threshold: > {threshold}%). Imputation makes them look "
        "like real values (a number filled with the mean then scaled becomes exactly 0; a category "
        "filled with the mode becomes the most common one), so the model cannot tell them apart. "
        "A 0/1 column '{indicator}' keeps that information."
    ),
    "reason.missing_indicator.none": (
        "Only {missing_pct}% of values are missing (threshold: > {threshold}%): a '{indicator}' "
        "column would be 0 in almost every row. Add it if missingness itself may be a signal."
    ),
    "reason.datetime.extract": (
        "The column holds dates. A raw timestamp is not usable by most models, but its calendar "
        "parts (year, month, day, day of week) are."
    ),
    "reason.datetime.extract_time": (
        "The column holds times of day with no date. A raw time string is not usable by most "
        "models, but its hour and minute are, so those two parts are extracted."
    ),
    "reason.datetime.drop_column": (
        "{parse_pct}% of values parse as dates (between {low}% and {high}%): possible date with an "
        "inconsistent format. No extraction is attempted."
    ),
    "reason.missing.drop_column": (
        "{missing_pct}% of values are missing (threshold: > {threshold}%). With more than half "
        "the values missing, any imputed value would be mostly invented."
    ),
    "reason.missing.median": (
        "{missing_pct}% of values are missing and |skewness| = {abs_skew} > {threshold}. The mean "
        "is pulled by the long tail, so the median is the more typical value."
    ),
    "reason.missing.mean": (
        "{missing_pct}% of values are missing and |skewness| = {abs_skew} <= {threshold}. The "
        "distribution is roughly symmetric, so the mean is a fair fill-in."
    ),
    "reason.missing.mode": (
        "{missing_pct}% of values are missing. The most frequent category is the least surprising "
        "fill-in; use the constant \"Missing\" if missingness itself may carry meaning."
    ),
    "reason.outliers.signal": (
        "Among outlier rows the rarest class makes up {outlier_rate}% versus {overall_rate}% overall "
        "(at least {ratio}x). The outliers carry signal, not noise, so they are kept."
    ),
    "reason.outliers.cap": (
        "{outlier_pct}% of values fall outside the Tukey fences [{lower}, {upper}] (Q1 - 1.5*IQR, "
        "Q3 + 1.5*IQR), at most {threshold}%. Capping them at the fences limits their pull."
    ),
    "reason.outliers.heavy_tail": (
        "{outlier_pct}% of values fall outside the Tukey fences (above {threshold}%). At that share "
        "the \"outliers\" are part of the real distribution (heavy tail); robust scaling handles them."
    ),
    "reason.skewness.log1p": (
        "Skewness = {skewness} (|skew| > {threshold}: highly skewed) and min = {min} >= 0, "
        "so log1p can compress the long tail."
    ),
    "reason.skewness.yeo_johnson": (
        "Skewness = {skewness} (|skew| > {threshold}: highly skewed) but min = {min} < 0; log1p "
        "only works on non-negative values, so Yeo-Johnson is used."
    ),
    "reason.encoding.onehot": (
        "{n_unique} categories (<= {threshold}): one-hot encoding adds one binary column per "
        "category without implying an order."
    ),
    "reason.encoding.frequency": (
        "{n_unique} categories (> {threshold}): one-hot would add too many sparse columns, so "
        "frequency encoding keeps a single column, fitted on train counts."
    ),
    "reason.scaling.robust": (
        "{outlier_pct}% of values are outliers (> {threshold}%). RobustScaler uses the median and "
        "IQR, which stay stable when that many values are extreme."
    ),
    "reason.scaling.standard": (
        "{outlier_pct}% of values are outliers (<= {threshold}%). Standardising to mean 0, std 1 "
        "is the default."
    ),
    "reason.duplicates.remove": (
        "{n_duplicates} exact duplicate row(s) ({duplicate_pct}% of the file). A duplicated row "
        "could land in both train and test, which leaks test answers into training."
    ),
    "reason.correlation.drop_column": (
        "'{drop}' and '{keep}' have |Pearson r| = {r} (threshold: > {threshold}). They carry almost "
        "the same information; '{drop}' is dropped (more missing values, or later column on a tie)."
    ),
    "reason.imbalance.class_weight_balanced": (
        "Smallest / largest class = {ratio} (threshold: < {threshold}; smallest class: '{smallest}'). "
        "Class weights are a recommendation only. To generate synthetic training rows, "
        "choose SMOTE or SMOTENC under Training → Class balancing."
    ),
    "reason.imbalance.none": (
        "Smallest / largest class = {ratio} (>= {threshold}; smallest class: '{smallest}'). "
        "The classes are balanced enough."
    ),
    "reason.analysis_failed": (
        "The analysis of this column failed ({error}). No transformation is recommended; the rest "
        "of the dataset was analysed normally."
    ),
    # --- Trade-offs (one per option) ---
    "tradeoff.keep": "Keeps the column unchanged; the model sees it as-is.",
    "tradeoff.drop_column": "Removes the column; any information it holds is lost.",
    "tradeoff.extract": "Replaces the date with year, month, day and day-of-week columns.",
    "tradeoff.extract_time": "Replaces the time with hour and minute columns.",
    "tradeoff.none": "Leaves the column untouched by this step.",
    "tradeoff.mean": "Fills gaps with the train mean; sensitive to long tails and extreme values.",
    "tradeoff.median": "Fills gaps with the train median; robust to extreme values.",
    "tradeoff.mode": "Fills gaps with the most frequent train value; can over-represent that value.",
    "tradeoff.constant": "Fills gaps with 0; simple, but 0 may be a misleading value.",
    "tradeoff.constant_missing": "Fills gaps with the category \"Missing\", so missingness becomes a signal.",
    "tradeoff.add_indicator": (
        "Adds a 0/1 column marking the rows that were missing, so the model can tell imputed "
        "values from real ones; one more column."
    ),
    "tradeoff.drop_rows": (
        "Removes the affected rows (missing value or outlier) from the train split only; test rows are kept "
        "(and still transformed) so the evaluation stays honest."
    ),
    "tradeoff.cap": "Clips values to the train fences; keeps every row but flattens the extremes.",
    "tradeoff.log1p": "Applies log(1 + x); strongly compresses a right tail, needs x >= 0.",
    "tradeoff.yeo_johnson": "Power transform fitted on train; works with negative values, harder to interpret.",
    "tradeoff.sqrt": "Applies the square root; a milder compression than log1p, needs x >= 0.",
    "tradeoff.as_numeric": (
        "Keeps the integers as one numeric column; the order and the spacing are kept, and an unseen "
        "value (e.g. 11) stays meaningful, but equal steps are assumed to mean equal differences."
    ),
    "tradeoff.onehot": "One binary column per category; no false order, but many columns if categories are many.",
    "tradeoff.ordinal": "One integer per category; compact, but implies an order that may not exist.",
    "tradeoff.frequency": "Replaces each category by its train frequency; one column, but equal-frequency categories collide.",
    "tradeoff.standard": "Mean 0, std 1 (train); sensitive to extreme values.",
    "tradeoff.minmax": "Rescales to [0, 1] (train min/max); one extreme value squashes the rest.",
    "tradeoff.robust": "Centres on the median and divides by the IQR (train); stable with outliers.",
    "tradeoff.remove": (
        "Duplicates are removed before the train/test split (otherwise one copy could be in each), "
        "so this step is not optional."
    ),
    "tradeoff.class_weight_balanced": (
        "Recorded for the model: use class_weight=\"balanced\". No rows are added or removed."
    ),
    # --- Excel report ---
    "report.sheet.dataset": "Dataset",
    "report.sheet.features": "Features",
    "report.sheet.correlations": "Correlations",
    "report.dataset.label": "Item",
    "report.dataset.value": "Value",
    "report.dataset.file": "File",
    "report.dataset.sheet": "Sheet",
    "report.dataset.mode": "Learning mode",
    "report.dataset.target": "Target",
    "report.dataset.task": "Task",
    "report.dataset.rows_raw": "Rows (raw)",
    "report.dataset.duplicates": "Duplicate rows removed",
    "report.dataset.target_missing": "Rows with missing target removed",
    "report.dataset.split": "Split method",
    "report.dataset.train_size": "Train size",
    "report.dataset.test_size": "Test size",
    "report.dataset.rows_dropped": "Train rows dropped",
    "report.dataset.constant_dropped": "Constant columns dropped",
    "report.constant_from": "{column} (from {source})",
    "report.dataset.baseline_auc": "Baseline ROC AUC (CV on train)",
    "report.dataset.warnings": "Warnings",
    "report.dataset.class_counts": "Class counts (train)",
    "report.dataset.class_ratio": "Smallest / largest class",
    "report.dataset.imbalance": "Imbalance recommendation",
    "report.split.stratified": "Stratified 80/20",
    "report.split.random": "Random 80/20",
    "report.features.column": "Column",
    "report.features.type": "Type",
    "report.features.missing_pct": "Missing %",
    "report.features.n_unique": "Unique values",
    "report.features.mean": "Mean",
    "report.features.std": "Std",
    "report.features.min": "Min",
    "report.features.max": "Max",
    "report.features.skewness": "Skewness",
    "report.features.outlier_pct": "Outlier %",
    "report.features.anomalies": "Anomalies detected",
    "report.features.recommendations": "Recommendations (with reasons)",
    "report.features.alternatives": "Alternatives",
    "report.features.applied": "Applied",
    "report.features.match": "Matches recommendation",
    "report.features.constant_dropped": "dropped (constant on train): {columns}",
    "report.correlations.column_a": "Column A",
    "report.correlations.column_b": "Column B",
    "report.correlations.r": "Pearson r",
    "report.correlations.dropped": "Dropped column",
    # --- Warnings ---
    "warning.stratify_fallback": (
        "Class '{cls}' has only {count} row(s), so a stratified split is impossible; "
        "a plain random split was used instead."
    ),
    "warning.baseline_auc_low": (
        "A quick baseline ({model}, cross-validated on the train split only) reaches a "
        "ROC AUC of {auc} (threshold: {threshold}; 0.5 is random guessing). The features carry little "
        "or no signal about '{target}': check the target and the data before training a model. "
        "The export still works."
    ),
    "warning.test_minority_small": (
        "The test split has only {count} row(s) of class '{cls}' (threshold: {threshold}). Test "
        "metrics for that class will be very noisy: one row changes its recall by {step} points. "
        "Prefer cross-validation, or collect more data."
    ),
    "warning.mixed_date_formats": "Column '{column}' mixes date formats: {found}. {resolution}",
    "warning.mixed_dates.repaired": (
        "The {count} values already stored as dates are all at midnight with a day of 12 or less, while every other "
        "value is dd/mm/yyyy text with a day above 12: Excel read day-first text (01/07/2025) as "
        "month-first (7 January). Day and month were swapped back in those {count} values "
        "(01/07/2025 is 1 July), then the whole column was read day-first."
    ),
    "warning.mixed_dates.parsed": (
        "Each value was read in its own format (yyyy-mm-dd as year-month-day, numeric dates as {order}); "
        "values in no date format count as missing. No value was changed: check that this is right."
    ),
    "warning.mixed_dates.order.dmy": "day-first",
    "warning.mixed_dates.order.mdy": "month-first",
    "format.date.cell": "date cells",
    "format.date.iso": "yyyy-mm-dd text",
    "format.date.dmy": "dd/mm/yyyy text",
    "format.date.mdy": "mm/dd/yyyy text",
    "format.date.other": "values in no date format",
    # --- Errors ---
    "error.unreadable_file": "The file could not be read. Upload a CSV or Excel (.xlsx) file.",
    "error.unknown_sheet": "Sheet '{sheet}' does not exist in this workbook.",
    "error.empty_file": "The file contains no data.",
    "error.invalid_target": "Supervised learning needs a target column that exists in the file.",
    "error.invalid_type": "Unknown column type: {type}. Use numeric, categorical or datetime.",
    "error.unknown_column": "Column '{column}' cannot be previewed.",
    "error.unknown_session": "This session does not exist (the server may have restarted). Upload the file again.",
    "error.not_configured": "Configure the learning mode first.",
    "error.not_applied": "Apply the transformations before exporting.",
}


def t(key: str, **kw) -> str:
    """Return the message for ``key`` with ``{placeholders}`` filled in.

    Raises ``KeyError`` for unknown keys so missing text is caught by tests
    rather than shown to the user as a raw key.
    """
    return MESSAGES[key].format(**kw)


def ui_labels() -> dict[str, str]:
    """All frontend labels (keys starting with ``ui.``)."""
    return {k: v for k, v in MESSAGES.items() if k.startswith("ui.")}
