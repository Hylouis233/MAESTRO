"""
MAESTRO: Multi-modal Adaptive Ensemble for Spectro-Temporal Robust Optimization

A comprehensive training script for the MAESTRO deep learning architecture that combines multiple advanced techniques:
- Transformer attention mechanisms for long-range dependencies
- Mamba state space models for efficient sequence processing
- Frequency domain analysis for periodic pattern recognition
- Multi-scale convolutions for temporal feature extraction
- Uncertainty estimation for prediction reliability

Like a skilled conductor (maestro) orchestrating different instruments to create 
a harmonious symphony, MAESTRO coordinates multiple data sources and techniques 
to produce accurate and robust predictions.

MAESTRO Model Architecture Details:
=====================================

The MAESTRO model is a sophisticated neural architecture that integrates multiple components:

1. Data Embedding Layer:
   - Converts raw input features into high-dimensional embeddings
   - Includes positional encoding for temporal awareness
   - Applies dropout for regularization

2. Series Decomposition (Optional):
   - Decomposes time series into seasonal and trend components
   - Uses moving average decomposition with configurable kernel size
   - Enables specialized processing for different temporal patterns

3. Encoder Architecture:
   - Multi-head self-attention for capturing long-range dependencies
   - Feed-forward networks with configurable dimensions
   - Layer normalization and residual connections
   - Supports separate encoders for seasonal and trend components

4. Enhancement Modules:
   - Mamba Block: State space model for efficient sequence modeling
   - Multi-scale Temporal Convolution: Captures patterns at different time scales
   - Frequency Domain Module: FFT-based analysis for periodic patterns
   - BiLSTM Module: Bidirectional LSTM for sequential dependencies

5. Attention Mechanisms:
   - Cross-channel attention for inter-feature relationships
   - Adaptive weighting for component fusion
   - Temporal projection for sequence-to-sequence mapping

6. Output Processing:
   - Temporal projection to prediction horizon
   - Uncertainty estimation with separate mean and variance outputs
   - Denormalization to original scale

Key Features:
=============
- Modular design with configurable components
- Support for uncertainty quantification
- Robust normalization and denormalization
- Data augmentation during training
- Comprehensive error handling

This script provides:
- Flexible model configuration through command line arguments or config files
- Support for ablation studies and component analysis
- Comprehensive training and evaluation pipeline
- Automatic experiment management and result saving
- Visualization of training progress and predictions
"""

import os
import sys
import argparse
import json
import yaml
import shutil
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import MAESTRO, get_model_config
from src.data_loader import (
    TimeSeriesDataset, load_data_with_original, load_selective_data,
    train_test_split, create_dataloaders
)
from src.utils import (
    setup_training_environment, train_model, test_model,
    plot_training_history, plot_predictions, save_results, save_model
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file, preserving nested structure"""
    with open(config_path, 'r') as f:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            config = yaml.safe_load(f)
        else:
            config = json.load(f)
    flattened = config.copy()
    for key, value in config.items():
        if isinstance(value, dict) and key in ['model', 'data', 'training']:
            for sub_key, sub_value in value.items():
                if sub_key not in flattened:
                    flattened[sub_key] = sub_value
    
    return flattened


def create_experiment_dir(base_dir: str, experiment_name: Optional[str] = None) -> str:
    """Create experiment directory with timestamp"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if experiment_name:
        exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    else:
        exp_dir = os.path.join(base_dir, f"experiment_{timestamp}")
    
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def save_config(config: Dict[str, Any], save_path: str):
    """Save configuration to JSON file"""
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2)


def main():
    args = parse_args()
    config = load_config(args.config)
    device = setup_training_environment(config['seed'])
    save_dir = config['save_dir']
    experiment_name = config.get('experiment_name')
    if 'ablation' in save_dir and experiment_name:
        exp_dir = save_dir
    else:
        exp_dir = create_experiment_dir(save_dir, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    if 'ablation' in save_dir:
        structured_config = {
            'experiment_name': experiment_name,
            'save_dir': save_dir,
            'seed': config['seed'],
            'debug': config['debug'],
            'plot': config['plot'],
            'num_workers': config['num_workers'],
            
            'data': {
                'data_path': config['data']['data_path'],
                'exclude_years': config['data']['exclude_years'],
                'seq_len': config['data']['seq_len'],
                'pred_len': config['data']['pred_len'],
            },
            
            'model': {},
            
            'training': {
                'epochs': config['training']['epochs'],
                'learning_rate': config['training']['learning_rate'],
                'batch_size': config['training']['batch_size'],
                'optimizer': config['training']['optimizer'],
                'loss_function': config['training']['loss_function'],
                'early_stopping_patience': config['training']['early_stopping_patience']
            }
        }
        model_params = ['d_model', 'd_ff', 'dropout', 'use_decomp', 'use_cross_channel_attn', 'use_mamba', 
                       'use_freq', 'use_multiscale', 'use_lstm', 'estimate_uncertainty', 'model_size']
        for param in model_params:
            if param in config['model']:
                structured_config['model'][param] = config['model'][param]
        
        save_config(structured_config, os.path.join(exp_dir, 'config.json'))
    else:
        save_config(config, os.path.join(exp_dir, 'config.json'))
    print("Loading and preparing data...")
    data_sources = config['data'].get('data_sources')
    if data_sources is not None:
        print(f"Using selective data sources: {data_sources}")
        scaled_data, scaler, dates, target_data, original_df = load_selective_data(
            base_dir=config['data']['data_path'],
            data_sources=data_sources,
            exclude_years=config['data']['exclude_years']
        )
    else:
        print("Using all available data sources")
        scaled_data, scaler, dates, target_data, original_df = load_data_with_original(
            data_path=config['data']['data_path'],
            exclude_years=config['data']['exclude_years']
        )
    
    print(f"Data shape: {scaled_data.shape}")
    print(f"Date range: {dates[0]} to {dates[-1]}")
    print(f"Features: {scaled_data.shape[1]}")
    print("Splitting data...")
    (train_data, train_dates), (val_data, val_dates), (test_data, test_dates) = train_test_split(
        scaled_data, dates, 
        train_ratio=config['data']['train_ratio'], 
        val_ratio=config['data']['val_ratio'],
        test_ratio=config['data']['test_ratio']
    )
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print("Creating datasets...")
    train_dataset = TimeSeriesDataset(
        train_data, train_dates, 
        seq_len=config['data']['seq_len'],
        pred_len=config['data']['pred_len'],
        target_idx=0,
        c_out=1
    )
    
    val_dataset = TimeSeriesDataset(
        val_data, val_dates, 
        seq_len=config['data']['seq_len'],
        pred_len=config['data']['pred_len'],
        target_idx=0,
        c_out=1
    )
    
    test_dataset = TimeSeriesDataset(
        test_data, test_dates, 
        seq_len=config['data']['seq_len'],
        pred_len=config['data']['pred_len'],
        target_idx=0,
        c_out=1
    )
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['training']['batch_size'],
        num_workers=config['num_workers']
    )
    
    print(f"Data loaders created - Train: {len(train_loader)}, "
          f"Val: {len(val_loader)}, Test: {len(test_loader)} batches")
    print("Creating model...")
    model_size = config['model']['model_size']
    model_kwargs = {
        'size': model_size,
        'enc_in': scaled_data.shape[1],
        'c_out': 1,
        'seq_len': config['data']['seq_len'],
        'pred_len': config['data']['pred_len'],
        'dropout': config['model']['dropout'],
        'use_decomp': config['model']['use_decomp'],
        'use_cross_channel_attn': config['model']['use_cross_channel_attn'],
        'use_mamba': config['model']['use_mamba'],
        'use_freq': config['model']['use_freq'],
        'use_multiscale': config['model']['use_multiscale'],
        'use_lstm': config['model']['use_lstm'],
        'estimate_uncertainty': config['model']['estimate_uncertainty'],
        'debug': config['debug'],
        'd_model': config['model']['d_model'],
        'd_ff': config['model']['d_ff']
    }
    
    model_config = get_model_config(**model_kwargs)
    
    model = MAESTRO(**model_config)
    model = model.to(device)
    model_info = model.get_model_info()
    print(f"Model: {model_info['model_name']}")
    print(f"Total parameters: {model_info['total_parameters']:,}")
    print(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    with open(os.path.join(exp_dir, 'model_info.json'), 'w') as f:
        json.dump(model_info, f, indent=2)
    
    if 'ablation' in save_dir:
        config_path = os.path.join(exp_dir, 'config.json')
        
        with open(config_path, 'r') as f:
            saved_config = json.load(f)
        
        saved_config['model'].update(model_config)
        
        for key, value in model_config.items():
            saved_config[key] = value
            
        with open(config_path, 'w') as f:
            json.dump(saved_config, f, indent=2)
    train_config = {
        'epochs': config['training']['epochs'],
        'learning_rate': config['training']['learning_rate'],
        'optimizer': config['training']['optimizer'],
        'loss_function': config['training']['loss_function'],
        'early_stopping_patience': config['training']['early_stopping_patience']
    }
    print("Starting training...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
        device=device,
        save_dir=exp_dir
    )
    if config['plot']:
        plot_training_history(history, os.path.join(exp_dir, 'training_history.png'))
    print("Testing model...")
    test_results = test_model(
        model=model,
        dataloader=test_loader,
        criterion=getattr(nn, config['training']['loss_function'])(),
        device=device,
        return_predictions=True
    )
    
    print(f"Test Results:")
    for metric, value in test_results['metrics'].items():
        print(f"  {metric.upper()}: {value:.6f}")
    if (config['plot'] and 
        'predictions' in test_results and 
        test_results['predictions'].size > 0):
        plot_predictions(
            predictions=test_results['predictions'],
            targets=test_results['targets'],
            uncertainties=test_results.get('uncertainties'),
            title="Test Set Predictions",
            save_path=os.path.join(exp_dir, 'test_predictions.png')
        )
    final_results = {
        'config': config,
        'model_info': model_info,
        'data_info': {
            'total_samples': len(scaled_data),
            'train_samples': len(train_data),
            'val_samples': len(val_data),
            'test_samples': len(test_data),
            'n_features': scaled_data.shape[1],
            'date_range': [str(dates[0]), str(dates[-1])]
        },
        'training_history': history,
        'test_metrics': test_results['metrics'],
        'experiment_dir': exp_dir
    }
    save_results(final_results, exp_dir, 'final_results.json')
    best_model_exp_path = os.path.join(exp_dir, 'best_model.pth')
    best_model_root_path = 'best_model.pth'
    
    if os.path.exists(best_model_exp_path):
        shutil.copy2(best_model_exp_path, best_model_root_path)
        print(f"Best model copied to root directory: {best_model_root_path}")
    else:
        checkpoint_files = [f for f in os.listdir(exp_dir) if f.endswith('.pth')]
        if checkpoint_files:
            latest_checkpoint = max(checkpoint_files, key=lambda x: os.path.getmtime(os.path.join(exp_dir, x)))
            latest_checkpoint_path = os.path.join(exp_dir, latest_checkpoint)
            shutil.copy2(latest_checkpoint_path, best_model_root_path)
            print(f"Latest model checkpoint copied to root directory: {best_model_root_path}")
        else:
            print("No model checkpoint found to copy to root directory")
    
    print(f"\nExperiment completed successfully!")
    print(f"Results saved to: {exp_dir}")
    print(f"Best test R²: {test_results['metrics'].get('r2', 0):.4f}")
    print(f"Best test RMSE: {test_results['metrics'].get('rmse', 0):.6f}")


if __name__ == '__main__':
    main()
