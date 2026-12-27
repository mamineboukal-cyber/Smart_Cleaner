# Pearson selection and ordinal encoding

Import a supervised dataset and choose the target. For the bank example, use the original CSV, select `is_fraud`, and set `score_risque_client` to numeric. In **Clean**, drop identifiers such as `client_id` and `transaction_id`, review date extraction and category encoding, then apply cleaning.

Open **Features**. Choose positive class `1`, five folds, and **Compare models**. Download `log.txt` or select **Train with winning feature count**. Training repeats the ranking within each fold using that count. Choose your algorithms and balancing settings independently. Export uses the final training ranking and selected cleaning settings. Model-specific scaling and synthetic rows stay internal to training.

For multiclass classification the search uses macro F2 and ranks by maximum absolute one-vs-rest correlation. For regression it minimizes mean RMSE using shuffled K-fold validation. Select the prediction task on import to override automatic detection.

## Interpreting the results

Smart Cleaner reserves 20% of rows for testing. On the remaining rows it uses shuffled stratified folds with seed 42. The fold count is capped at the minority class count. The same folds serve every model and subset size.

Each fold fits the chosen cleaning steps on its training rows. The highest absolute correlation among encoded outputs represents their source column. Pearson keeps those outputs together. Constant predictors score zero. Ties preserve input order.

The search compares a balanced random forest with 100 trees, a balanced decision tree and distance-weighted KNN with up to five neighbors and standardized inputs. For classification it selects the highest mean validation F2, favoring fewer columns on ties. The log shows each fold ranking and a separate full-training ranking for export. These scores measure model selection performance. The held-out rows remain unused.

## Local services

Select **Load runs** to retrieve saved Pearson summaries for the uploaded dataset. MLflow records iterations, parameters and artifacts under `data/experiments`. From the project root with the backend environment active, run `mlflow ui --backend-store-uri sqlite:///data/experiments/runs.db`.

For optional ordinal advice, copy `backend/.env.example` to `backend/.env` if missing and set `GROQ_API_KEY`. Environment variables take precedence. This ignored file stores plain text. **Ask Groq** sends the selected column name and distinct training labels to Groq. Review and confirm the order before use. Manual ordering works without a key.

Open **Groq** from any tab. By default Send includes up to eleven recent chat messages. Expand **Preview dataset summary** to review training statistics for up to 16 columns and five recent validation results. Opting in sends only that snapshot and your next question. The assistant excludes that exchange from subsequent requests. Closing the panel cancels unsent consent. Row values and category lists are excluded from this summary. The separate ordinal advice action shares labels as described above.

Use **Dashboard → Compare runs** to inspect saved results for the current dataset and target. The score difference is shown only for matching metrics, fold counts and, for binary F2, positive classes. Review feature sets and preprocessing before interpreting differences.
