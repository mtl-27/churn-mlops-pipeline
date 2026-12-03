
from src.config import CUSTOM_MODEL_FILE
from src.data_loader import load_raw_data
from src.preprocessing import (
    prepare_churn_dataset,
    split_features_target,
    train_test_split_data,
)
from src.schema import validate_custom_feature_columns
from src.train import build_model_pipeline, save_custom_model


def main():
    print("=" * 60)
    print("Training Custom Churn Model - 22 Features")
    print("=" * 60)

    # Load and prepare data
    raw_df = load_raw_data()
    processed_df = prepare_churn_dataset(raw_df)

    X, y = split_features_target(processed_df)

    # Keep test data separate
    X_train, _, y_train, _ = train_test_split_data(X, y)
    validate_custom_feature_columns(X_train.columns)

    # Build and train the reduced model
    model = build_model_pipeline(X_train)

    print("\nTraining model...")
    model.fit(X_train, y_train)

    save_custom_model(model)

    print("\nTraining completed.")
    print("Model saved to:", CUSTOM_MODEL_FILE)
    print("Input feature count:", len(model.feature_names_in_))
    print("Training rows:", len(X_train))


if __name__ == "__main__":
    main()
