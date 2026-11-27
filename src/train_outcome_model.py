"""
Train Model A: Race Outcome Predictor
fastai tabular_learner for predicting podium probability / finishing position.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import logging
import json

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
LR_CURVES_DIR = MODELS_DIR / 'lr_curves'
LOSS_CURVES_DIR = MODELS_DIR / 'loss_curves'
MODEL_REGISTRY = MODELS_DIR / 'model_registry.json'

# Create directories
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LR_CURVES_DIR.mkdir(parents=True, exist_ok=True)
LOSS_CURVES_DIR.mkdir(parents=True, exist_ok=True)


def train_outcome_model(
    data_path: Optional[Path] = None,
    epochs: int = 10,
    lr: Optional[float] = None
):
    """
    Train the race outcome predictor using fastai tabular_learner.
    
    Args:
        data_path: Path to processed feature data. If None, loads from default location
        epochs: Number of training epochs
        lr: Learning rate. If None, uses lr_find() to determine optimal rate
    """
    try:
        from fastai.tabular.all import (
            TabularDataLoaders, TabularPandas, Categorify, FillMissing,
            tabular_learner, accuracy, mse, Learner
        )
        import matplotlib.pyplot as plt
        
        logger.info("Starting race outcome model training...")
        
        # Load data
        if data_path is None:
            from data_pipeline import PitGeniusDataPipeline
            pipeline = PitGeniusDataPipeline()
            data = pipeline.load_processed_data()
            
            if 'laps' not in data or len(data['laps']) == 0:
                logger.error("No lap data found. Run data pipeline first.")
                return
            
            from features import FeatureEngineer
            engineer = FeatureEngineer()
            df = engineer.create_race_outcome_features(data['laps'])
        else:
            df = pd.read_parquet(data_path)
        
        if len(df) == 0:
            logger.error("No features available for training")
            return
        
        logger.info(f"Training with {len(df)} samples")
        
        # Define categorical and continuous variables
        cat_names = ['Driver', 'Team', 'EventName']
        cont_names = [
            'Season', 'Round', 'GridPosition', 'TotalLaps', 'PitStops',
            'AvgLapTime', 'BestLapTime', 'LapTimeStd',
            'AvgSector1Time', 'BestSector1Time',
            'AvgSector2Time', 'BestSector2Time',
            'AvgSector3Time', 'BestSector3Time',
            'SoftLaps', 'MediumLaps', 'HardLaps',
            'StartPosition', 'EndPosition', 'PositionGain'
        ]
        
        # Filter to available columns
        cat_names = [c for c in cat_names if c in df.columns]
        cont_names = [c for c in cont_names if c in df.columns]
        
        # Create target: podium probability (1 if position <= 3, else 0)
        if 'Position' in df.columns:
            df['Podium'] = (df['Position'] <= 3).astype(int)
            y_names = ['Podium']
        else:
            logger.error("Position column required for training")
            return
        
        # Split into train/validation
        train_idx = df.sample(frac=0.8, random_state=42).index
        valid_idx = df.drop(train_idx).index
        
        # Create TabularPandas
        procs = [Categorify, FillMissing]
        
        to = TabularPandas(
            df,
            procs=procs,
            cat_names=cat_names,
            cont_names=cont_names,
            y_names=y_names,
            splits=(list(train_idx), list(valid_idx))
        )
        
        # Create dataloaders
        dls = to.dataloaders(bs=64)
        
        # Create learner
        learn = tabular_learner(
            dls,
            layers=[200, 100],
            metrics=accuracy
        )
        
        logger.info("Learner created")
        
        # Learning rate finder
        logger.info("Running learning rate finder...")
        lr_find_result = learn.lr_find(suggest_funcs=(valley, slide))
        
        # Save LR curve
        lr_curve_path = LR_CURVES_DIR / 'outcome_model_lr_curve.png'
        plt.savefig(lr_curve_path)
        plt.close()
        logger.info(f"LR curve saved to {lr_curve_path}")
        
        # Determine learning rate
        if lr is None:
            lr = lr_find_result.valley
        logger.info(f"Using learning rate: {lr}")
        
        # Train model
        logger.info(f"Training for {epochs} epochs...")
        learn.fit_one_cycle(epochs, lr)
        
        # Save loss curve
        loss_curve_path = LOSS_CURVES_DIR / 'outcome_model_loss_curve.png'
        learn.recorder.plot_loss()
        plt.savefig(loss_curve_path)
        plt.close()
        logger.info(f"Loss curve saved to {loss_curve_path}")
        
        # Export model
        model_path = MODELS_DIR / 'outcome_model.pkl'
        learn.export(model_path)
        logger.info(f"Model exported to {model_path}")
        
        # Update model registry
        _update_registry(
            model_name='outcome_model',
            model_path=str(model_path),
            seasons=df['Season'].unique().tolist(),
            rounds=df['Round'].unique().tolist(),
            validation_metric=learn.validate()[1],  # accuracy
            model_type='tabular_learner'
        )
        
        logger.info("Race outcome model training complete!")
        
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Install fastai with: pip install fastai")
    except Exception as e:
        logger.error(f"Error training outcome model: {e}")
        import traceback
        traceback.print_exc()


def _update_registry(
    model_name: str,
    model_path: str,
    seasons: list,
    rounds: list,
    validation_metric: float,
    model_type: str
):
    """Update the model registry with training metadata."""
    registry = {}
    
    if MODEL_REGISTRY.exists():
        with open(MODEL_REGISTRY, 'r') as f:
            registry = json.load(f)
    
    import fastai
    import torch
    
    registry[model_name] = {
        'file_path': model_path,
        'training_date': pd.Timestamp.now().isoformat(),
        'seasons': seasons,
        'rounds': rounds,
        'validation_metric': float(validation_metric),
        'fastai_version': fastai.__version__,
        'pytorch_version': torch.__version__,
        'model_type': model_type
    }
    
    with open(MODEL_REGISTRY, 'w') as f:
        json.dump(registry, f, indent=2)
    
    logger.info(f"Model registry updated: {model_name}")


def main():
    """Main entry point for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Race Outcome Predictor')
    parser.add_argument('--data', type=str, default=None, help='Path to training data')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    
    args = parser.parse_args()
    
    data_path = Path(args.data) if args.data else None
    train_outcome_model(data_path, args.epochs, args.lr)


if __name__ == '__main__':
    main()
