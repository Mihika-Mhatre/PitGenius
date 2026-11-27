"""
Generate sample livery/helmet images for Model D training.
Creates placeholder images organized by team for initial model testing.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
IMAGES_DIR = BASE_DIR / 'data' / 'images' / 'livery'

# Team colors for generating sample liveries
TEAM_COLORS = {
    'red_bull': '#3671C6',
    'ferrari': '#E8002D',
    'mercedes': '#27F4D2',
    'mclaren': '#FF8000',
    'aston_martin': '#229971',
    'alpine': '#FF87BC',
    'williams': '#64C4FF',
    'alphatauri': '#5E8FAA',
    'alfa_romeo': '#C92D4B',
    'haas': '#B6BABD',
    'kick_sauber': '#52E252',
    'rb': '#6692FF',
}


def generate_sample_livery(team_name: str, num_samples: int = 20) -> List[Path]:
    """
    Generate sample livery images for a team.
    
    Args:
        team_name: Team identifier (key from TEAM_COLORS)
        num_samples: Number of sample images to generate
    
    Returns:
        List of paths to generated images
    """
    team_dir = IMAGES_DIR / team_name
    team_dir.mkdir(parents=True, exist_ok=True)
    
    color = TEAM_COLORS.get(team_name, '#666666')
    generated_paths = []
    
    for i in range(num_samples):
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        
        # Create a simple livery pattern
        # Background
        ax.set_facecolor('#0a0a0a')
        
        # Main color block (simulating car livery)
        x = np.random.uniform(0.1, 0.3)
        y = np.random.uniform(0.2, 0.8)
        width = np.random.uniform(0.4, 0.6)
        height = np.random.uniform(0.4, 0.6)
        
        rect = plt.Rectangle((x, y), width, height, color=color, alpha=0.8)
        ax.add_patch(rect)
        
        # Add some variation (secondary color accents)
        accent_x = np.random.uniform(0.1, 0.8)
        accent_y = np.random.uniform(0.1, 0.8)
        accent = plt.Circle((accent_x, accent_y), 0.1, color='white', alpha=0.5)
        ax.add_patch(accent)
        
        # Add number (simulating driver number)
        num_x = np.random.uniform(0.4, 0.6)
        num_y = np.random.uniform(0.4, 0.6)
        driver_num = np.random.randint(1, 100)
        ax.text(num_x, num_y, str(driver_num), color='white', 
                fontsize=20, ha='center', va='center', weight='bold')
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        
        # Save image
        filename = f"{team_name}_sample_{i:03d}.png"
        filepath = team_dir / filename
        plt.savefig(filepath, dpi=80, facecolor='#0a0a0a', edgecolor='none')
        plt.close()
        
        generated_paths.append(filepath)
    
    logger.info(f"Generated {len(generated_paths)} sample images for {team_name}")
    return generated_paths


def generate_all_liveries(samples_per_team: int = 20):
    """Generate sample livery images for all teams."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    
    total_generated = 0
    for team_name in TEAM_COLORS.keys():
        paths = generate_sample_livery(team_name, samples_per_team)
        total_generated += len(paths)
    
    logger.info(f"Generated {total_generated} total livery images across {len(TEAM_COLORS)} teams")
    return total_generated


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate sample livery images')
    parser.add_argument('--samples', type=int, default=20, help='Samples per team')
    
    args = parser.parse_args()
    
    generate_all_liveries(args.samples)


if __name__ == '__main__':
    main()
