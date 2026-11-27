"""
Train Model C: Driving Style Classifier
fastai vision_learner for classifying corner execution from telemetry images.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List
import logging
import json

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
IMAGES_DIR = BASE_DIR / 'data' / 'images' / 'telemetry'
LR_CURVES_DIR = MODELS_DIR / 'lr_curves'
LOSS_CURVES_DIR = MODELS_DIR / 'loss_curves'
MODEL_REGISTRY = MODELS_DIR / 'model_registry.json'


def train_style_classifier(
    images_dir: Optional[Path] = None,
    epochs: int = 12,
    lr: Optional[float] = None,
    arch: str = 'resnet18'
):
    """
    Train the driving style classifier using fastai vision_learner.
    
    Args:
        images_dir: Path to telemetry images. If None, uses default location
        epochs: Number of training epochs
        lr: Learning rate. If None, uses lr_find() to determine optimal rate
        arch: Architecture to use (resnet18, resnet34, etc.)
    """
    try:
        from fastai.vision.all import (
            ImageDataLoaders, vision_learner, error_rate,
            resnet18, resnet34, Learner
        )
        import matplotlib.pyplot as plt
        
        logger.info("Starting driving style classifier training...")
        
        # Determine images directory
        if images_dir is None:
            images_dir = IMAGES_DIR
        
        if not images_dir.exists():
            logger.error(f"Images directory not found: {images_dir}")
            logger.error("Generate telemetry images first using telemetry_to_image.py")
            return
        
        # Check for images
        image_files = list(images_dir.glob('*.png'))
        if len(image_files) == 0:
            logger.error("No images found in directory")
            return
        
        logger.info(f"Found {len(image_files)} images")
        
        # For this classifier, we'll create synthetic labels based on driver
        # In a real scenario, these would be manually labeled or derived from expert analysis
        # Labels: 'Aggressive', 'Smooth', 'Balanced'
        
        # Create a labels file based on driver characteristics
        labels_file = images_dir.parent / 'style_labels.csv'
        if not labels_file.exists():
            logger.info("Creating synthetic style labels based on driver...")
            _create_synthetic_labels(image_files, labels_file)
        
        # Load labels
        labels_df = pd.read_csv(labels_file)
        
        # Create DataLoaders from folder structure with labels
        # We need to organize images into class folders
        _organize_images_by_class(images_dir, labels_df)
        
        organized_dir = images_dir.parent / 'telemetry_organized'
        
        # Create ImageDataLoaders
        dls = ImageDataLoaders.from_folder(
            organized_dir,
            train='.',
            valid_pct=0.2,
            seed=42,
            item_tfms=None,
            batch_tfms=None,
            bs=32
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
            metrics=error_rate
        )
        
        logger.info("Learner created")
        
        # Learning rate finder
        logger.info("Running learning rate finder...")
        lr_find_result = learn.lr_find(suggest_funcs=(valley, slide))
        
        # Save LR curve
        lr_curve_path = LR_CURVES_DIR / 'style_classifier_lr_curve.png'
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
        loss_curve_path = LOSS_CURVES_DIR / 'style_classifier_loss_curve.png'
        learn.recorder.plot_loss()
        plt.savefig(loss_curve_path)
        plt.close()
        logger.info(f"Loss curve saved to {loss_curve_path}")
        
        # Export model
        model_path = MODELS_DIR / 'style_classifier.pkl'
        learn.export(model_path)
        logger.info(f"Model exported to {model_path}")
        
        # Update model registry
        _update_registry(
            model_name='style_classifier',
            model_path=str(model_path),
            seasons=[],  # Not season-specific
            rounds=[],
            validation_metric=learn.validate()[1],  # error_rate
            model_type='vision_learner'
        )
        
        logger.info("Driving style classifier training complete!")
        
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Install fastai with: pip install fastai")
    except Exception as e:
        logger.error(f"Error training style classifier: {e}")
        import traceback
        traceback.print_exc()


def _create_synthetic_labels(image_files: List[Path], labels_file: Path):
    """
    Create synthetic style labels based on driver.
    
    This is a placeholder - in production, labels should come from:
    - Expert analysis of telemetry
    - Driver feedback
    - Performance metrics
    """
    # Driver style mapping (simplified for demonstration)
    driver_styles = {
        'VER': 'Aggressive',
        'HAM': 'Smooth',
        'NOR': 'Balanced',
        'LEC': 'Smooth',
        'PER': 'Aggressive',
        'RUS': 'Balanced',
        'PIA': 'Balanced',
        'SAI': 'Smooth',
        'ALO': 'Smooth',
        'BOT': 'Balanced',
    }
    
    labels = []
    for img_path in image_files:
        # Extract driver code from filename
        filename = img_path.stem
        parts = filename.split('_')
        driver_code = parts[0] if parts else 'UNK'
        
        # Assign style
        style = driver_styles.get(driver_code, 'Balanced')
        labels.append({'image': str(img_path.name), 'style': style})
    
    labels_df = pd.DataFrame(labels)
    labels_df.to_csv(labels_file, index=False)
    logger.info(f"Created labels file with {len(labels_df)} entries")


def _organize_images_by_class(source_dir: Path, labels_df: pd.DataFrame):
    """Organize images into class-specific folders for fastai."""
    target_dir = source_dir.parent / 'telemetry_organized'
    target_dir.mkdir(exist_ok=True)
    
    # Create class folders
    for style in labels_df['style'].unique():
        (target_dir / style).mkdir(exist_ok=True)
    
    # Copy images to class folders
    import shutil
    for _, row in labels_df.iterrows():
        src = source_dir / row['image']
        dst = target_dir / row['style'] / row['image']
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
    
    logger.info(f"Organized images into {target_dir}")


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
    
    parser = argparse.ArgumentParser(description='Train Driving Style Classifier')
    parser.add_argument('--images', type=str, default=None, help='Path to training images')
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--arch', type=str, default='resnet18', help='Architecture (resnet18, resnet34)')
    
    args = parser.parse_args()
    
    images_dir = Path(args.images) if args.images else None
    train_style_classifier(images_dir, args.epochs, args.lr, args.arch)


if __name__ == '__main__':
    main()
