"""FraudGuard: credit card fraud detection with honest, imbalance-aware evaluation."""
from fraudguard.data import load_table, make_synthetic_transactions, validate_dataset
from fraudguard.pipeline import TrainingConfig, train_and_evaluate

__all__ = [
    "TrainingConfig",
    "load_table",
    "make_synthetic_transactions",
    "train_and_evaluate",
    "validate_dataset",
]
