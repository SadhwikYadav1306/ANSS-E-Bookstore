"""
AI Model Training Engine for Quantum Event Prediction
Supports both Random Forest and Deep Neural Networks
"""

import numpy as np
import pandas as pd
import os
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns
from config import QUANTUM_DOMAINS, MODEL_CONFIG, DATA_CONFIG, PATHS


class QuantumModelTrainer:
    """Train AI models for quantum event prediction"""

    def __init__(self, model_type='random_forest'):
        """
        Initialize trainer
        Args:
            model_type: 'random_forest' or 'neural_network'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.metrics = {}

    def load_data(self, data_path='data/quantum_combined.csv'):
        """Load and prepare quantum dataset"""
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)

        # Encode domain labels
        df['domain_encoded'] = self.label_encoder.fit_transform(df['domain'])

        # Separate features and targets
        exclude_cols = ['domain']

        # Find target column (varies by domain in combined dataset)
        target_cols = [col for col in df.columns if col not in exclude_cols
                      and col not in ['domain_encoded']
                      and col not in self._get_all_features()]

        if not target_cols:
            # Use first target from config as default
            target_col = list(QUANTUM_DOMAINS.values())[0]['target']
        else:
            target_col = target_cols[0]

        # For combined dataset, use all possible feature columns
        feature_cols = [col for col in df.columns
                       if col not in ['domain', target_col] + target_cols]

        X = df[feature_cols].values
        y = df[feature_cols[-1]].values if target_col not in df.columns else df[target_col].values

        # Handle case where we have multiple targets
        if len(target_cols) > 1:
            # Create unified target by averaging (for demonstration)
            y = df[target_cols].mean(axis=1).values

        self.feature_names = feature_cols

        print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y

    def _get_all_features(self):
        """Get all possible feature names from all domains"""
        all_features = set()
        for domain_config in QUANTUM_DOMAINS.values():
            all_features.update(domain_config['features'])
        return list(all_features)

    def prepare_data(self, X, y, test_size=0.2):
        """Split and scale data"""
        print("Preparing data...")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=DATA_CONFIG['random_state']
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"Training set: {X_train_scaled.shape[0]} samples")
        print(f"Test set: {X_test_scaled.shape[0]} samples")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def build_random_forest(self, task='regression'):
        """Build Random Forest model"""
        print("Building Random Forest model...")

        if task == 'regression':
            self.model = RandomForestRegressor(
                n_estimators=MODEL_CONFIG['random_forest']['n_estimators'],
                max_depth=MODEL_CONFIG['random_forest']['max_depth'],
                min_samples_split=MODEL_CONFIG['random_forest']['min_samples_split'],
                random_state=MODEL_CONFIG['random_forest']['random_state'],
                n_jobs=-1
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=MODEL_CONFIG['random_forest']['n_estimators'],
                max_depth=MODEL_CONFIG['random_forest']['max_depth'],
                min_samples_split=MODEL_CONFIG['random_forest']['min_samples_split'],
                random_state=MODEL_CONFIG['random_forest']['random_state'],
                n_jobs=-1
            )

        return self.model

    def build_neural_network(self, input_dim, task='regression'):
        """Build Deep Neural Network with TensorFlow"""
        print("Building Neural Network model...")

        model = keras.Sequential()

        # Input layer
        model.add(layers.Dense(
            MODEL_CONFIG['neural_network']['hidden_layers'][0],
            activation=MODEL_CONFIG['neural_network']['activation'],
            input_dim=input_dim
        ))
        model.add(layers.Dropout(0.3))

        # Hidden layers
        for units in MODEL_CONFIG['neural_network']['hidden_layers'][1:]:
            model.add(layers.Dense(units, activation=MODEL_CONFIG['neural_network']['activation']))
            model.add(layers.Dropout(0.2))

        # Output layer
        if task == 'regression':
            model.add(layers.Dense(1, activation='sigmoid'))  # Output 0-1 for probability
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=MODEL_CONFIG['neural_network']['learning_rate']),
                loss='mse',
                metrics=['mae', 'mse']
            )
        else:
            model.add(layers.Dense(1, activation='sigmoid'))
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=MODEL_CONFIG['neural_network']['learning_rate']),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )

        self.model = model
        return model

    def train(self, X_train, y_train, X_test, y_test, task='regression'):
        """Train the model"""
        print(f"\nTraining {self.model_type} model...")

        if self.model_type == 'random_forest':
            # Train Random Forest
            self.model.fit(X_train, y_train)

            # Predictions
            y_pred_train = self.model.predict(X_train)
            y_pred_test = self.model.predict(X_test)

            # Metrics
            if task == 'regression':
                self.metrics = {
                    'train_mse': mean_squared_error(y_train, y_pred_train),
                    'test_mse': mean_squared_error(y_test, y_pred_test),
                    'train_mae': mean_absolute_error(y_train, y_pred_train),
                    'test_mae': mean_absolute_error(y_test, y_pred_test),
                    'train_r2': r2_score(y_train, y_pred_train),
                    'test_r2': r2_score(y_test, y_pred_test)
                }
            else:
                self.metrics = {
                    'train_accuracy': accuracy_score(y_train, (y_pred_train > 0.5).astype(int)),
                    'test_accuracy': accuracy_score(y_test, (y_pred_test > 0.5).astype(int))
                }

        else:  # neural_network
            # Train Neural Network
            history = self.model.fit(
                X_train, y_train,
                epochs=MODEL_CONFIG['neural_network']['epochs'],
                batch_size=MODEL_CONFIG['neural_network']['batch_size'],
                validation_data=(X_test, y_test),
                verbose=1
            )

            # Evaluate
            train_loss, train_mae, train_mse = self.model.evaluate(X_train, y_train, verbose=0)
            test_loss, test_mae, test_mse = self.model.evaluate(X_test, y_test, verbose=0)

            self.metrics = {
                'train_loss': train_loss,
                'test_loss': test_loss,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_mse': train_mse,
                'test_mse': test_mse,
                'history': history.history
            }

            # Calculate R2
            y_pred_test = self.model.predict(X_test, verbose=0).flatten()
            self.metrics['test_r2'] = r2_score(y_test, y_pred_test)

        return self.metrics

    def evaluate_and_visualize(self, X_test, y_test):
        """Generate evaluation metrics and visualizations"""
        print("\nEvaluating model performance...")

        # Predictions
        if self.model_type == 'neural_network':
            y_pred = self.model.predict(X_test, verbose=0).flatten()
        else:
            y_pred = self.model.predict(X_test)

        # Create visualizations directory
        os.makedirs(PATHS['visualizations_dir'], exist_ok=True)

        # Plot 1: Prediction vs Actual
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Quantum Event Prediction: Actual vs Predicted')
        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['visualizations_dir'], 'prediction_vs_actual.png'))
        plt.close()

        # Plot 2: Residuals
        residuals = y_test - y_pred
        plt.figure(figsize=(10, 6))
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['visualizations_dir'], 'residuals.png'))
        plt.close()

        # Plot 3: Feature Importance (Random Forest only)
        if self.model_type == 'random_forest':
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]  # Top 10 features

            plt.figure(figsize=(10, 6))
            plt.bar(range(len(indices)), importances[indices])
            plt.xticks(range(len(indices)), [self.feature_names[i] for i in indices], rotation=45, ha='right')
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.title('Top 10 Feature Importances')
            plt.tight_layout()
            plt.savefig(os.path.join(PATHS['visualizations_dir'], 'feature_importance.png'))
            plt.close()

        # Plot 4: Training History (Neural Network only)
        if self.model_type == 'neural_network' and 'history' in self.metrics:
            history = self.metrics['history']

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

            # Loss
            ax1.plot(history['loss'], label='Train Loss')
            ax1.plot(history['val_loss'], label='Validation Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training History - Loss')
            ax1.legend()

            # MAE
            ax2.plot(history['mae'], label='Train MAE')
            ax2.plot(history['val_mae'], label='Validation MAE')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('MAE')
            ax2.set_title('Training History - MAE')
            ax2.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(PATHS['visualizations_dir'], 'training_history.png'))
            plt.close()

        print(f"Visualizations saved to {PATHS['visualizations_dir']}/")

        return y_pred

    def save_model(self, model_name='quantum_model'):
        """Save trained model and artifacts"""
        os.makedirs(PATHS['models_dir'], exist_ok=True)

        if self.model_type == 'random_forest':
            # Save Random Forest with joblib
            model_path = os.path.join(PATHS['models_dir'], f'{model_name}.pkl')
            joblib.dump(self.model, model_path)
        else:
            # Save Neural Network
            model_path = os.path.join(PATHS['models_dir'], f'{model_name}.h5')
            self.model.save(model_path)

        # Save scaler
        scaler_path = os.path.join(PATHS['models_dir'], 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)

        # Save label encoder
        encoder_path = os.path.join(PATHS['models_dir'], 'label_encoder.pkl')
        joblib.dump(self.label_encoder, encoder_path)

        # Save feature names
        features_path = os.path.join(PATHS['models_dir'], 'feature_names.json')
        with open(features_path, 'w') as f:
            json.dump(self.feature_names, f)

        # Save metrics
        metrics_path = os.path.join(PATHS['models_dir'], 'metrics.json')
        # Remove non-serializable items
        save_metrics = {k: v for k, v in self.metrics.items() if k != 'history'}
        with open(metrics_path, 'w') as f:
            json.dump(save_metrics, f, indent=2)

        print(f"\nModel saved: {model_path}")
        print(f"Scaler saved: {scaler_path}")
        print(f"Metrics saved: {metrics_path}")

        return model_path

    def display_metrics(self):
        """Display training metrics"""
        print("\n" + "=" * 80)
        print("MODEL PERFORMANCE METRICS")
        print("=" * 80)

        for key, value in self.metrics.items():
            if key != 'history':
                print(f"{key}: {value:.6f}")

        print("=" * 80)


def main():
    """Main training pipeline"""
    print("=" * 80)
    print("QUANTUM EVENT PREDICTION - MODEL TRAINING")
    print("=" * 80)

    # Train both models
    for model_type in ['random_forest', 'neural_network']:
        print(f"\n{'='*80}")
        print(f"Training {model_type.upper().replace('_', ' ')} MODEL")
        print(f"{'='*80}\n")

        # Initialize trainer
        trainer = QuantumModelTrainer(model_type=model_type)

        # Load data
        X, y = trainer.load_data()

        # Prepare data
        X_train, X_test, y_train, y_test = trainer.prepare_data(X, y)

        # Build model
        if model_type == 'random_forest':
            trainer.build_random_forest(task='regression')
        else:
            trainer.build_neural_network(input_dim=X_train.shape[1], task='regression')

        # Train model
        trainer.train(X_train, y_train, X_test, y_test, task='regression')

        # Display metrics
        trainer.display_metrics()

        # Evaluate and visualize
        trainer.evaluate_and_visualize(X_test, y_test)

        # Save model
        trainer.save_model(model_name=f'quantum_{model_type}')

    print("\n" + "=" * 80)
    print("Training complete! Models saved successfully.")
    print("=" * 80)


if __name__ == "__main__":
    main()
