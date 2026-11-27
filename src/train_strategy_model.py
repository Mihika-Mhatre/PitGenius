"""
Train Model B: Pit Strategy / Tire Degradation Model
fastai tabular_learner regression for predicting lap time delta.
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


def train_strategy_model(
    data_path: Optional[Path] = None,
    epochs: int = 15,
    lr: Optional[float] = None
):
    """
    Train the pit strategy model using fastai tabular_learner.
    
    Args:
        data_path: Path to processed feature data. If None, loads from default location
        epochs: Number of training epochs
        lr: Learning rate. If None, uses lr_find() to determine optimal rate
    """
    try:
        from fastai.tabular.all import (
            TabularDataLoaders, TabularPandas, Categorify, FillMissing,
            tabular_learner, mse, mae, Learner
        )
        import matplotlib.pyplot as plt
        
        logger.info("Starting strategy model training...")
        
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
            df = engineer.create_strategy_features(
                data['laps'], 
                data.get('weather')
            )
        else:
            df = pd.read_parquet(data_path)
        
        if len(df) == 0:
            logger.error("No features available for training")
            return
        
        # Clean data - remove rows with missing target
        df = df[df['LapTime'].notna()].copy()
        df = df[df['LapTimeDelta'].notna() | (df['LapTimeDelta'].isna() & df['LapNumber'] == 1)]
        
        # Fill missing lap time deltas for first laps
        df['LapTimeDelta'] = df['LapTimeDelta'].fillna(0)
        
        logger.info(f"Training with {len(df)} samples")
        
        # Define categorical and continuous variables
        cat_names = ['Driver', 'Team', 'Compound', 'EventName']
        cont_names = [
            'Season', 'Round', 'LapNumber', 'TireAge', 'Stint',
            'TrackTemp', 'AirTemp', 'Humidity', 'WindSpeed'
        ]
        
        # Filter to available columns
        cat_names = [c for c in cat_names if c in df.columns]
        cont_names = [c for c in cont_names if c in df.columns]
        
        # Target: lap time delta
        y_names = ['LapTimeDelta']
        
        # Split into train/validation by race (temporal split)
        unique_races = df[['Season', 'Round']].drop_duplicates().sort_values(['Season', 'Round'])
        train_races = unique_races.iloc[:int(len(unique_races) * 0.8)]
        valid_races = unique_races.iloc[int(len(unique_races) * 0.8):]
        
        train_idx = df.merge(train_races, on=['Season', 'Round'], how='inner').index
        valid_idx = df.merge(valid_races, on=['Season', 'Round'], how='inner').index
        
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
        dls = to.dataloaders(bs=128)
        
        # Create learner for regression
        learn = tabular_learner(
            dls,
            layers=[300, 150, 75],
            metrics=[mae],
            y_range=(-2, 2)  # Lap time delta typically within +/- 2 seconds
        )
        
        logger.info("Learner created")
        
        # Learning rate finder
        logger.info("Running learning rate finder...")
        lr_find_result = learn.lr_find(suggest_funcs=(valley, slide))
        
        # Save LR curve
        lr_curve_path = LR_CURVES_DIR / 'strategy_model_lr_curve.png'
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
        loss_curve_path = LOSS_CURVES_DIR / 'strategy_model_loss_curve.png'
        learn.recorder.plot_loss()
        plt.savefig(loss_curve_path)
        plt.close()
        logger.info(f"Loss curve saved to {loss_curve_path}")
        
        # Export model
        model_path = MODELS_DIR / 'strategy_model.pkl'
        learn.export(model_path)
        logger.info(f"Model exported to {model_path}")
        
        # Update model registry
        _update_registry(
            model_name='strategy_model',
            model_path=str(model_path),
            seasons=df['Season'].unique().tolist(),
            rounds=df['Round'].unique().tolist(),
            validation_metric=learn.validate()[1],  # MAE
            model_type='tabular_learner'
        )
        
        logger.info("Strategy model training complete!")
        
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Install fastai with: pip install fastai")
    except Exception as e:
        logger.error(f"Error training strategy model: {e}")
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
    
    parser = argparse.ArgumentParser(description='Train Pit Strategy Model')
    parser.add_argument('--data', type=str, default=None, help='Path to training data')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    
    args = parser.parse_args()
    
    data_path = Path(args.data) if args.data else None
    train_strategy_model(data_path, args.epochs, args.lr)


if __name__ == '__main__':
    main()
