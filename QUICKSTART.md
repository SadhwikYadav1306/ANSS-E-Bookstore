# Quick Start Guide - AI for Predicting Quantum Events

Get your quantum prediction system running in under 10 minutes!

## Prerequisites

- Python 3.8+ installed
- 2GB free disk space
- Internet connection for package downloads

## Installation (5 minutes)

### Step 1: Setup Environment

```bash
# Navigate to project directory
cd /path/to/quantum-event-predictor

# Run automated setup
chmod +x setup.sh
./setup.sh
```

The setup script will:
- Create virtual environment
- Install all dependencies
- Verify installations

### Alternative Manual Setup

```bash
# Create virtual environment
python3 -m venv venv

# Activate environment
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage (3 minutes)

### Step 2: Generate Quantum Datasets

```bash
python generate_data.py
```

**Expected output:**
```
================================================================================
QUANTUM EVENT DATASET GENERATOR
================================================================================
Generating quantum event datasets...
  Generating Semiconductors data...
  Generating Medicine data...
  ... (8 more domains)

Saved combined dataset: data/quantum_combined.csv (2500 records)
```

**Time:** ~10 seconds

### Step 3: Train AI Models

```bash
python train_model.py
```

**Expected output:**
```
================================================================================
QUANTUM EVENT PREDICTION - MODEL TRAINING
================================================================================

Training RANDOM FOREST MODEL
Data loaded: 2500 samples, 9 features
Training set: 2000 samples
Test set: 500 samples

Training random_forest model...
Model Performance:
  test_r2: 0.883421
  test_mae: 0.082105
  test_mse: 0.012847

Training NEURAL NETWORK MODEL
Epoch 1/100 ... loss: 0.0245 - val_loss: 0.0198
...
Epoch 100/100 ... loss: 0.0089 - val_loss: 0.0091

Model Performance:
  test_r2: 0.891234
  test_mae: 0.078234
```

**Time:** 2-5 minutes

### Step 4: Launch Dashboard

```bash
streamlit run app.py
```

**Expected output:**
```
You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.1.x:8501
```

**Time:** Instant

## Using the Dashboard

### 1. Select Domain
In the sidebar, choose from 10 quantum domains:
- Semiconductors
- Medicine
- Cybersecurity
- Finance
- Material Science
- Renewable Energy
- Healthcare
- Space
- Climate
- Quantum Computing

### 2. Set Parameters
Adjust quantum parameters using sliders:
- Energy Level (eV)
- Temperature (K)
- Voltage (V)
- Decoherence Time (ns)
- And more...

### 3. Choose Model
Select AI model:
- Random Forest (fast, interpretable)
- Neural Network (deep learning)

### 4. Predict
Click "🔮 Predict Quantum Event" button

### 5. View Results
See:
- Prediction value (0-1 scale)
- Confidence score (%)
- Outcome (SUCCESS/FAILURE)
- Interactive visualizations

## Example Workflow

### Predicting Quantum Tunneling in Semiconductors

```
1. Open http://localhost:8501
2. Select "Semiconductors" from sidebar
3. Set parameters:
   - Energy Level: 2.5 eV
   - Temperature: 77.0 K
   - Voltage: 5.0 V
   - Tunneling Rate: 150 ns
   - Electron Spin: 0.5
   - Decoherence Time: 100 ns
   - Wave Probability: 0.7
   - Quantum Well Depth: 3.0 eV
4. Choose "Random Forest"
5. Click "Predict"
6. View results:
   - Prediction: 0.8542
   - Confidence: 91.3%
   - Outcome: SUCCESS ✅
```

## Testing Each Module

### Test Data Generator
```bash
python generate_data.py
ls -lh data/
# Should see 11 CSV files
```

### Test Model Trainer
```bash
python train_model.py
ls -lh models/ visualizations/
# Should see model files and plots
```

### Test Report Generator
```bash
python report_generator.py
ls -lh reports/
# Should see test PDF and CSV
```

### Test Dashboard
```bash
streamlit run app.py
# Open browser to http://localhost:8501
# Try making a prediction
```

### Test Jupyter Notebook
```bash
jupyter notebook quantum_visualizer.ipynb
# Run all cells
```

## Common Issues & Solutions

### Issue: "command not found: python"
**Solution:**
```bash
# Use python3 instead
python3 generate_data.py
```

### Issue: "Module not found"
**Solution:**
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### Issue: "Permission denied" for setup.sh
**Solution:**
```bash
chmod +x setup.sh
./setup.sh
```

### Issue: Streamlit port already in use
**Solution:**
```bash
streamlit run app.py --server.port 8502
```

### Issue: Models not found in dashboard
**Solution:**
```bash
# Train models first
python train_model.py
# Then launch dashboard
streamlit run app.py
```

## Performance Tips

### Faster Training
Edit `config.py`:
```python
MODEL_CONFIG = {
    "random_forest": {
        "n_estimators": 100,  # Reduce from 200
        ...
    },
    "neural_network": {
        "epochs": 50,  # Reduce from 100
        ...
    }
}
```

### More Data
Edit `config.py`:
```python
DATA_CONFIG = {
    "records_per_domain": 500,  # Increase from 250
    ...
}
```

### GPU Acceleration (TensorFlow)
```bash
# Install GPU version
pip uninstall tensorflow
pip install tensorflow-gpu==2.15.0
```

## Next Steps

### 1. Explore Different Domains
Try predictions across all 10 domains to see how quantum events differ.

### 2. Experiment with Parameters
Adjust parameters to understand their impact on predictions.

### 3. Compare Models
Use both Random Forest and Neural Network to compare results.

### 4. Generate Reports
Use the report generator to document your predictions.

### 5. Analyze with Jupyter
Open `quantum_visualizer.ipynb` for deep data analysis.

### 6. Customize Configuration
Edit `config.py` to adjust model parameters and settings.

## API Usage (Advanced)

### Using Models Programmatically

```python
import joblib
import numpy as np
from tensorflow import keras

# Load Random Forest
rf_model = joblib.load('models/quantum_random_forest.pkl')
scaler = joblib.load('models/scaler.pkl')

# Prepare features
features = np.array([[2.5, 77.0, 5.0, 150.0, 0.5, 100.0, 0.7, 3.0]])
features_scaled = scaler.transform(features)

# Predict
prediction = rf_model.predict(features_scaled)
print(f"Prediction: {prediction[0]:.4f}")

# Load Neural Network
nn_model = keras.models.load_model('models/quantum_neural_network.h5')
prediction = nn_model.predict(features_scaled, verbose=0)
print(f"NN Prediction: {prediction[0][0]:.4f}")
```

### Batch Predictions

```python
import pandas as pd

# Load test data
test_data = pd.read_csv('data/quantum_combined.csv').head(100)

# Extract features
feature_cols = [col for col in test_data.columns if col not in ['domain']]
X = test_data[feature_cols].values

# Scale and predict
X_scaled = scaler.transform(X)
predictions = rf_model.predict(X_scaled)

# Save results
results = pd.DataFrame({
    'domain': test_data['domain'],
    'prediction': predictions
})
results.to_csv('batch_predictions.csv', index=False)
```

## Docker Deployment (Optional)

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN python generate_data.py
RUN python train_model.py

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

Build and run:
```bash
docker build -t quantum-predictor .
docker run -p 8501:8501 quantum-predictor
```

## Google Colab Setup

```python
# Upload files to Colab
from google.colab import files
# Upload all .py files

# Install dependencies
!pip install -r requirements.txt

# Generate data
!python generate_data.py

# Train models
!python train_model.py

# Launch Streamlit with ngrok
!pip install pyngrok
from pyngrok import ngrok

# Start Streamlit
!streamlit run app.py &

# Create public URL
public_url = ngrok.connect(8501)
print(f"Streamlit URL: {public_url}")
```

## Checklist

Before running the system:
- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] setup.sh executed successfully

After data generation:
- [ ] `data/` folder created
- [ ] 11 CSV files present
- [ ] Combined dataset has 2,500 rows

After model training:
- [ ] `models/` folder created
- [ ] 6 files in models/ directory
- [ ] `visualizations/` folder has 4 PNG files
- [ ] Metrics show R² > 0.85

Dashboard verification:
- [ ] Opens at http://localhost:8501
- [ ] All 10 domains selectable
- [ ] Parameters adjustable
- [ ] Predictions working
- [ ] Visualizations rendering

## Support

Need help?
- Check `README.md` for detailed guide
- Review `WORKFLOW.md` for architecture
- See `PROJECT_SUMMARY.md` for overview
- Open GitHub issues for bugs

## Summary

**Total Time to Setup**: ~8 minutes
- Installation: 5 minutes
- Data generation: 10 seconds
- Model training: 2-5 minutes
- Dashboard launch: Instant

**You're ready to predict quantum events!** 🚀⚛️

---

**Quick Command Reference:**
```bash
# Complete setup
./setup.sh && source venv/bin/activate

# Run everything
python generate_data.py && python train_model.py && streamlit run app.py

# Check status
ls data/ models/ visualizations/

# Reset (if needed)
rm -rf data/ models/ visualizations/ reports/
```

Happy quantum predicting! 🎯
