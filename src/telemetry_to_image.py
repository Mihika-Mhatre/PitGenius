"""
Convert telemetry traces to images for the driving style classifier.
Creates visual representations of corner execution patterns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

# Set matplotlib style for dark theme
plt.style.use('dark_background')

BASE_DIR = Path(__file__).parent.parent
IMAGES_DIR = BASE_DIR / 'data' / 'images' / 'telemetry'


class TelemetryToImage:
    """Converts telemetry data to plot images for vision model training."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize telemetry to image converter.
        
        Args:
            output_dir: Directory to save generated images. Defaults to data/images/telemetry/
        """
        self.output_dir = output_dir or IMAGES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_corner_plot(
        self, 
        telemetry: pd.DataFrame, 
        driver: str,
        lap_number: int,
        corner_num: Optional[int] = None
    ) -> Path:
        """
        Create a multi-channel telemetry plot for a single lap.
        
        The plot shows:
        - Speed trace
        - Throttle trace
        - Brake trace
        - Gear trace
        - Steering angle
        
        Args:
            telemetry: DataFrame with telemetry channels
            driver: Driver identifier
            lap_number: Lap number
            corner_num: Optional corner number to focus on
        
        Returns:
            Path to saved image file
        """
        fig, axes = plt.subplots(5, 1, figsize=(10, 8), sharex=True)
        fig.suptitle(f'{driver} - Lap {lap_number}', fontsize=10, color='white')
        
        # Distance on x-axis
        if 'Distance' in telemetry.columns:
            x = telemetry['Distance']
        else:
            x = range(len(telemetry))
        
        # Speed trace
        if 'Speed' in telemetry.columns:
            axes[0].plot(x, telemetry['Speed'], color='#00d2be', linewidth=1.5)
            axes[0].set_ylabel('Speed (km/h)', fontsize=8, color='#e8e8e8')
            axes[0].grid(True, alpha=0.2, color='#2a2a2a')
        
        # Throttle trace
        if 'Throttle' in telemetry.columns:
            axes[1].plot(x, telemetry['Throttle'], color='#2ecc71', linewidth=1.5)
            axes[1].set_ylabel('Throttle %', fontsize=8, color='#e8e8e8')
            axes[1].set_ylim([0, 100])
            axes[1].grid(True, alpha=0.2, color='#2a2a2a')
        
        # Brake trace
        if 'Brake' in telemetry.columns:
            axes[2].plot(x, telemetry['Brake'], color='#e8002d', linewidth=1.5)
            axes[2].set_ylabel('Brake', fontsize=8, color='#e8e8e8')
            axes[2].set_ylim([0, 1])
            axes[2].grid(True, alpha=0.2, color='#2a2a2a')
        
        # Gear trace
        if 'nGear' in telemetry.columns:
            axes[3].plot(x, telemetry['nGear'], color='#f1c40f', linewidth=1.5)
            axes[3].set_ylabel('Gear', fontsize=8, color='#e8e8e8')
            axes[3].grid(True, alpha=0.2, color='#2a2a2a')
        
        # Steering angle
        if 'Steering' in telemetry.columns:
            axes[4].plot(x, telemetry['Steering'], color='#9b59b6', linewidth=1.5)
            axes[4].set_ylabel('Steering', fontsize=8, color='#e8e8e8')
            axes[4].set_xlabel('Distance (m)', fontsize=8, color='#e8e8e8')
            axes[4].grid(True, alpha=0.2, color='#2a2a2a')
        
        # Remove tick labels for cleaner look
        for ax in axes:
            ax.tick_params(axis='both', colors='#666666', labelsize=7)
        
        plt.tight_layout()
        
        # Save image
        filename = f"{driver}_lap{lap_number}"
        if corner_num:
            filename += f"_corner{corner_num}"
        filename += ".png"
        
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=100, facecolor='#0a0a0a', edgecolor='none')
        plt.close()
        
        return filepath
    
    def create_speed_trace_plot(
        self,
        telemetry: pd.DataFrame,
        driver: str,
        lap_number: int
    ) -> Path:
        """
        Create a focused speed trace plot for corner analysis.
        
        Args:
            telemetry: DataFrame with telemetry data
            driver: Driver identifier
            lap_number: Lap number
        
        Returns:
            Path to saved image file
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
        
        if 'Distance' in telemetry.columns:
            x = telemetry['Distance']
        else:
            x = range(len(telemetry))
        
        if 'Speed' in telemetry.columns:
            ax.plot(x, telemetry['Speed'], color='#00d2be', linewidth=2)
            ax.fill_between(x, 0, telemetry['Speed'], color='#00d2be', alpha=0.2)
        
        ax.set_title(f'{driver} - Lap {lap_number} Speed Trace', fontsize=10, color='white')
        ax.set_ylabel('Speed (km/h)', fontsize=8, color='#e8e8e8')
        ax.set_xlabel('Distance (m)', fontsize=8, color='#e8e8e8')
        ax.grid(True, alpha=0.2, color='#2a2a2a')
        ax.tick_params(axis='both', colors='#666666', labelsize=7)
        
        plt.tight_layout()
        
        filename = f"{driver}_lap{lap_number}_speed.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=100, facecolor='#0a0a0a', edgecolor='none')
        plt.close()
        
        return filepath
    
    def create_comparison_plot(
        self,
        telemetry_a: pd.DataFrame,
        telemetry_b: pd.DataFrame,
        driver_a: str,
        driver_b: str,
        lap_number: int
    ) -> Path:
        """
        Create a side-by-side comparison plot for two drivers.
        
        Args:
            telemetry_a: Telemetry for driver A
            telemetry_b: Telemetry for driver B
            driver_a: Driver A identifier
            driver_b: Driver B identifier
            lap_number: Lap number
        
        Returns:
            Path to saved image file
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        
        # Driver A
        if 'Distance' in telemetry_a.columns:
            x_a = telemetry_a['Distance']
        else:
            x_a = range(len(telemetry_a))
        
        if 'Speed' in telemetry_a.columns:
            axes[0].plot(x_a, telemetry_a['Speed'], color='#00d2be', linewidth=2, label=driver_a)
            axes[0].fill_between(x_a, 0, telemetry_a['Speed'], color='#00d2be', alpha=0.2)
        
        axes[0].set_title(f'{driver_a} - Lap {lap_number}', fontsize=10, color='white')
        axes[0].set_ylabel('Speed (km/h)', fontsize=8, color='#e8e8e8')
        axes[0].grid(True, alpha=0.2, color='#2a2a2a')
        axes[0].legend(fontsize=8)
        axes[0].tick_params(axis='both', colors='#666666', labelsize=7)
        
        # Driver B
        if 'Distance' in telemetry_b.columns:
            x_b = telemetry_b['Distance']
        else:
            x_b = range(len(telemetry_b))
        
        if 'Speed' in telemetry_b.columns:
            axes[1].plot(x_b, telemetry_b['Speed'], color='#e8002d', linewidth=2, label=driver_b)
            axes[1].fill_between(x_b, 0, telemetry_b['Speed'], color='#e8002d', alpha=0.2)
        
        axes[1].set_title(f'{driver_b} - Lap {lap_number}', fontsize=10, color='white')
        axes[1].set_ylabel('Speed (km/h)', fontsize=8, color='#e8e8e8')
        axes[1].set_xlabel('Distance (m)', fontsize=8, color='#e8e8e8')
        axes[1].grid(True, alpha=0.2, color='#2a2a2a')
        axes[1].legend(fontsize=8)
        axes[1].tick_params(axis='both', colors='#666666', labelsize=7)
        
        plt.tight_layout()
        
        filename = f"{driver_a}_vs_{driver_b}_lap{lap_number}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=100, facecolor='#0a0a0a', edgecolor='none')
        plt.close()
        
        return filepath
    
    def batch_convert_telemetry(
        self,
        telemetry_dict: Dict[str, pd.DataFrame],
        plot_type: str = 'corner'
    ) -> Dict[str, Path]:
        """
        Convert multiple telemetry slices to images.
        
        Args:
            telemetry_dict: Dict mapping lap_id to telemetry DataFrame
            plot_type: Type of plot ('corner', 'speed', or 'comparison')
        
        Returns:
            Dict mapping lap_id to image file path
        """
        image_paths = {}
        
        for lap_id, telemetry in telemetry_dict.items():
            if telemetry is None or len(telemetry) == 0:
                continue
            
            # Parse lap_id
            parts = lap_id.split('_')
            driver = parts[0]
            lap_num = int(parts[1])
            
            try:
                if plot_type == 'corner':
                    path = self.create_corner_plot(telemetry, driver, lap_num)
                elif plot_type == 'speed':
                    path = self.create_speed_trace_plot(telemetry, driver, lap_num)
                else:
                    logger.warning(f"Unknown plot type: {plot_type}")
                    continue
                
                image_paths[lap_id] = path
                logger.info(f"Created {plot_type} plot for {lap_id}")
                
            except Exception as e:
                logger.error(f"Failed to create plot for {lap_id}: {e}")
                continue
        
        logger.info(f"Created {len(image_paths)} telemetry images")
        return image_paths


def main():
    """Test telemetry to image conversion."""
    from data_pipeline import PitGeniusDataPipeline
    
    # Initialize pipeline
    pipeline = PitGeniusDataPipeline()
    
    # Load processed data
    data = pipeline.load_processed_data()
    
    if 'telemetry' in data and len(data['telemetry']) > 0:
        converter = TelemetryToImage()
        
        # Convert first 10 telemetry slices as test
        telemetry_sample = dict(list(data['telemetry'].items())[:10])
        image_paths = converter.batch_convert_telemetry(telemetry_sample, plot_type='corner')
        
        print(f"Created {len(image_paths)} test images")
        for lap_id, path in image_paths.items():
            print(f"  {lap_id}: {path}")


if __name__ == '__main__':
    main()
