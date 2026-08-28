"""
Model Training & Benchmarking Script.
Generates the dataset and trains all 6 ML classifiers, saving the best pipeline.
"""

from src.dataset import get_or_create_dataset
from src.models import train_and_benchmark

if __name__ == "__main__":
    print("=== Training CardioCare AI CAD Models ===")
    df = get_or_create_dataset(force_generate=True)
    print(f"Dataset generated: {df.shape[0]} patients, {df.shape[1]} variables.")
    results, best_name, _ = train_and_benchmark(df, save_best=True)
    print(f"\nBest Architecture: {best_name}")
    print(f"Accuracy: {results[best_name]['accuracy'] * 100:.2f}% | Test ROC-AUC: {results[best_name]['roc_auc']}")
    print("Models successfully saved to models/ directory!")
