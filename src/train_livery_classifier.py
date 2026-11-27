"""
Train Model D: Livery/Helmet Spotter
fastai vision_learner for identifying team/driver from livery images.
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
IMAGES_DIR = BASE_DIR / 'data' / 'images' / 'livery'
LR_CURVES_DIR = MODELS_DIR / 'lr_curves'
LOSS_CURVES_DIR = MODELS_DIR / 'loss_curves'
MODEL_REGISTRY = MODELS_DIR / 'model_registry.json'


def train_livery_classifier(
    images_dir: Optional[Path] = None,
    epochs: int = 10,
    lr: Optional[float] = None,
    arch: str = 'resnet18'
):
    """
    Train the livery/helmet classifier using fastai vision_learner.
    
    Args:
        images_dir: Path to livery images organized by class folders. If None, uses default location
        epochs: Number of training epochs
        lr: Learning rate. If None, uses lr_find() to determine optimal rate
        arch: Architecture to use (resnet18, resnet34, etc.)
    """
    try:
        from fastai.vision.all import (
            ImageDataLoaders, vision_learner, accuracy,
            resnet18, resnet34, Learner
        )
        import matplotlib.pyplot as plt
        
        logger.info("Starting livery classifier training...")
        
        # Determine images directory
        if images_dir is None:
            images_dir = IMAGES_DIR
        
        if not images_dir.exists():
            logger.error(f"Images directory not found: {images_dir}")
            logger.error("Generate sample livery images first using generate_sample_liveries.py")
            return
        
        # Check for class subdirectories
        class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
        if len(class_dirs) == 0:
            logger.error("No class subdirectories found. Images should be organized as:")
            logger.error(f"  {images_dir}/")
            logger.error("    red_bull/")
            logger.error("    ferrari/")
            logger.error("    mercedes/")
            logger.error("    ...")
            return
        
        logger.info(f"Found {len(class_dirs)} classes: {[d.name for d in class_dirs]}")
        
        # Count images
        total_images = sum(len(list(d.glob('*.png'))) + len(list(d.glob('*.jpg'))) for d in class_dirs)
        logger.info(f"Total images: {total_images}")
        
        if total_images == 0:
            logger.error("No images found in class directories")
            return
        
        # Create ImageDataLoaders from folder structure
        dls = ImageDataLoaders.from_folder(
            images_dir,
            train='.',
            valid_pct=0.2,
            seed=42,
            item_tfms=None,
            batch_tfms=None,
            bs=16
        )
        
        logger.info(f"Classes: {dls.vocab}")
        logger.info(f"Training samples: {len(dls.train_ds)}")
        logger.info(f"Validation samples: {len(dls.valid_ds)}")
        
        # Select architecture
        arch_fn = resnet18 if arch == 'resnet18' else resnet34
        
        # Create learner
        learn = vision_learner(
            dls,
            arch_fn,
            metrics=accuracy
        )
        
        logger.info("Learner created")
        
        # Learning rate finder
        logger.info("Running learning rate finder...")
        lr_find_result = learn.lr_find(suggest_funcs=(valley, slide))
        
        # Save LR curve
        lr_curve_path = LR_CURVES_DIR / 'livery_classifier_lr_curve.png'
        plt.savefig(lr_curve_path)
        plt.close()
        logger.info(f"LR curve saved to {lr_curve_path}")
        
        # Determine learning rate
        if lr is None:
            lr = lr_find_result.valley
        logger.info(f"Using learning rate: {lr}")
        
        # Train model
        logger.info(f"Training for {epochs} epochs...")
        learn.fine_tune(epochs, lr)
        
        # Save loss curve
        loss_curve_path = LOSS_CURVES_DIR / 'livery_classifier_loss_curve.png'
        learn.recorder.plot_loss()
        plt.savefig(loss_curve_path)
        plt.close()
        logger.info(f"Loss curve saved to {loss_curve_path}")
        
        # Export model
        model_path = MODELS_DIR / 'livery_classifier.pkl'
        learn.export(model_path)
        logger.info(f"Model exported to {model_path}")
        
        # Update model registry
        _update_registry(
            model_name='livery_classifier',
            model_path=str(model_path),
            seasons=[],  # Not season-specific
            rounds=[],
            validation_metric=learn.validate()[1],  # accuracy
            model_type='vision_learner'
        )
        
        logger.info("Livery classifier training complete!")
        
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Install fastai with: pip install fastai")
    except Exception as e:
        logger.error(f"Error training livery classifier: {e}")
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
    
    parser = argparse.ArgumentParser(description='Train Livery Classifier')
    parser.add_argument('--images', type=str, default=None, help='Path to training images')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--arch', type=str, default='resnet18', help='Architecture (resnet18, resnet34)')
    
    args = parser.parse_args()
    
    images_dir = Path(args.images) if args.images else None
    train_livery_classifier(images_dir, args.epochs, args.lr, args.arch)


if __name__ == '__main__':
    main()
