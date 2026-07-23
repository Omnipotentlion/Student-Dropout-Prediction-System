# Student Dropout Prediction System

A machine learning project that predicts student dropout risk using a balanced pipeline and interactive dashboard.

## Project Overview

This project analyzes college student data to identify and predict dropout risk using machine learning classification models. It includes data preprocessing, model training with balanced sampling, and an interactive web-based dashboard for visualization.

## Files

- **run_balanced_pipeline_and_dashboard.py** - Main script to run the ML pipeline and generate the dashboard
- **create_dashboard.py** - Dashboard creation module
- **college_students_dropout_data.xlsx** - Original student dataset
- **student_master_with_predictions_balanced.csv** - Processed data with model predictions
- **dropout_model_balanced.joblib** - Trained machine learning model
- **student_dropout_dashboard_model_balanced.html** - Interactive dashboard visualization
- **index.html** - Dashboard homepage

## Requirements

- Python 3.8+
- pandas
- scikit-learn
- joblib
- plotly/dash (for dashboard)

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/Student-Dropout-Prediction-System.git
   cd Student-Dropout-Prediction-System
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main pipeline and dashboard:
```bash
python run_balanced_pipeline_and_dashboard.py
```

View the interactive dashboard:
```bash
python -m http.server 8000
```

Then open `https://dropout-insight-dash.lovable.app` in your browser.

## Features

- Balanced machine learning pipeline for improved model performance
- Data preprocessing and feature engineering
- Interactive web-based dashboard for predictions
- Model persistence using joblib
- CSV export of predictions

## Model Performance

The system uses a balanced classification approach to handle class imbalance in dropout predictions.

## License

MIT License

## Contact

For questions or issues, please open an issue in the repository.
