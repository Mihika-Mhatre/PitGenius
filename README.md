# PitGenius

A full-fledged Python application that mimics what a real Formula 1 race engineer sees on the pit wall, powered by four machine learning models trained with the `fastai` library on real F1 data pulled via the `FastF1` package.

## Features

- **Race Outcome Predictor**: Predicts podium probability and finishing positions
- **Pit Strategy Simulator**: Models tire degradation and optimal pit windows
- **Telemetry Analyzer**: Classifies driving styles from telemetry traces
- **Spotter Cam**: Identifies teams/drivers from livery/helmet images

## Tech Stack

- Python 3.10/3.11
- `fastai` - ML model training
- `fastf1` - F1 data source
- `streamlit` - Dashboard UI
- `pandas`, `numpy`, `matplotlib`, `Pillow` - Data processing

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
pitgenius/
├── data/
│   ├── raw/                    # FastF1 cache (auto-populated)
│   ├── processed/              # cleaned feature tables (parquet)
│   └── images/
│       ├── telemetry/          # generated corner plots
│       └── livery/             # scraped helmet/livery images
├── src/
│   ├── data_pipeline.py        # FastF1 data fetching
│   ├── features.py             # Feature engineering
│   ├── telemetry_to_image.py   # Convert telemetry to images
│   ├── train_outcome_model.py  # Train race outcome predictor
│   ├── train_strategy_model.py # Train pit strategy model
│   ├── train_style_classifier.py # Train driving style classifier
│   ├── train_livery_classifier.py # Train livery spotter
│   ├── generate_sample_liveries.py # Generate sample livery images
│   └── inference.py             # Load models for inference
├── models/                     # saved fastai learners
│   ├── lr_curves/             # Learning rate finder plots
│   └── loss_curves/           # Training loss curves
├── app/
│   └── dashboard.py            # Streamlit dashboard
├── exports/                    # Generated report cards
└── requirements.txt
```

## Usage

### Phase 1: Data Pipeline

Fetch F1 data from 2024 season onwards:

```bash
python src/data_pipeline.py --season 2024 --incremental
```

### Phase 2: Train Livery Classifier

Generate sample livery images and train the classifier:

```bash
python src/generate_sample_liveries.py --samples 20
python src/train_livery_classifier.py --epochs 10
```

### Phase 3: Train Tabular Models

Train the race outcome and strategy models:

```bash
python src/train_outcome_model.py --epochs 10
python src/train_strategy_model.py --epochs 15
```

### Phase 4: Train Telemetry Classifier

Convert telemetry to images and train the style classifier:

```bash
python src/telemetry_to_image.py
python src/train_style_classifier.py --epochs 12
```

### Phase 5: Run Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run app/dashboard.py
```

## Data Pipeline Features

- **Incremental updates**: Only fetches sessions not already cached
- **Parquet storage**: Efficient data storage with versioning
- **Data quality layer**: Automatically flags and excludes suspicious laps
- **Fallback API**: Uses OpenF1 API if FastF1 fails

## Model Training

All models use fastai's high-level APIs:
- `tabular_learner` for regression/classification on tabular data
- `vision_learner` for image classification with transfer learning
- Automatic learning rate finding (`learn.lr_find()`)
- Loss curve logging for reproducibility

## Dashboard

The Streamlit dashboard features:
- **Timing Tower**: Live-updating race positions and sector times
- **Strategy**: Stint visualization and pit window simulator
- **Telemetry**: Driver comparison with time-series traces
- **Race Browser**: Historical data explorer
- **Spotter Cam**: Livery/helmet image classification

## License

Not affiliated with Formula 1 or FOM. Data via FastF1.
