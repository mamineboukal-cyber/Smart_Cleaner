# Pearson selection and ordinal encoding

Import a supervised dataset and choose the target. For the bank example, use the original CSV, select `is_fraud`, and set `score_risque_client` to numeric. Keep all eleven predictors for the baseline. The experiment automatically excludes `client_id` and `transaction_id`.

Open **Data science & ML**. Choose positive class `1`, five folds, and **Compare models**. Download `log.txt` or use **Use winning columns for export** to refit the winning preprocessing on all training rows. The export uses the same encoded column order for both partitions, including standardization for KNN. Clear the selection to use manual cleaning instead.

For multiclass classification the search uses macro F2 and ranks by maximum absolute one-vs-rest correlation. For regression it minimizes mean RMSE using shuffled K-fold validation. Select the prediction task on import to override automatic detection.

## Interpreting the results

Smart Cleaner reserves 20% of rows for testing. On the remaining rows it uses shuffled stratified folds with seed 42. The fold count is capped at the minority class count. The same folds serve every model and subset size.

Each fold learns numeric medians, one-hot categories and absolute Pearson rankings from its training rows. Missing nominal labels become Unknown. The bank fields `date` and `heure` represent weekday and hour. The largest absolute indicator correlation represents each nominal column. Constant predictors score zero. Ties preserve input order.

The search compares a balanced random forest with 100 trees, a balanced decision tree and distance-weighted KNN with up to five neighbors and standardized inputs. For classification it selects the highest mean validation F2, favoring fewer columns on ties. The log shows each fold ranking and a separate full-training ranking for export. These scores measure model selection performance. The held-out rows remain unused.

## Local services

Select **Load runs** to retrieve saved Pearson summaries for the uploaded dataset. MLflow records iterations, parameters and artifacts under `data/experiments`. From the project root with the backend environment active, run `mlflow ui --backend-store-uri sqlite:///data/experiments/runs.db`.

For optional ordinal advice, copy `backend/.env.example` to `backend/.env` if missing and set `GROQ_API_KEY`. Environment variables take precedence. This ignored file stores plain text. **Ask Groq** sends the selected column name and distinct training labels to Groq. Review and confirm the order before use. Manual ordering works without a key.

Open **Groq** from any tab. By default Send includes up to eleven recent chat messages. Expand **Preview dataset summary** to review training statistics for up to 16 columns and five recent validation results. Opting in sends only that snapshot and your next question. The assistant excludes that exchange from subsequent requests. Closing the panel cancels unsent consent. Row values and category lists are excluded from this summary. The separate ordinal advice action shares labels as described above.

Use **Dashboard → Compare runs** to inspect saved results for the current dataset and target. The score difference is shown only for matching metrics, fold counts and, for binary F2, positive classes. Review feature sets and preprocessing before interpreting differences.
