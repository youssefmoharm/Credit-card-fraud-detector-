# Original script (kept for reference)

`final_ml_original.py` is the first version of this project. It is no longer used: `app.py` and the `fraudguard/` package replace it. Known problems that the rewrite fixes:

- `main()` was never called under `streamlit run`, so the app rendered a blank page.
- Undersampling ran on the whole dataset before the train/test split, so models were tested on a tiny 50/50 sample and the reported precision was far higher than on real data.
- The feature-importance chart could never appear (`hasattr` was called on a dict).
- Accounts were stored in `users.json` with unsalted SHA-256 hashes.
