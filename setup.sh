#!/bin/bash
# Setup script for Quantum Event Prediction System

echo "=========================================="
echo "Quantum Event Prediction System - Setup"
echo "=========================================="

# Check Python version
echo ""
echo "Checking Python installation..."
python3 --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "Then run the following commands:"
echo "  python generate_data.py    # Generate datasets"
echo "  python train_model.py      # Train models"
echo "  streamlit run app.py       # Launch dashboard"
echo ""
