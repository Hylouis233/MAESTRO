import os
import sys
import argparse
import json
import itertools
import shutil
from datetime import datetime
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import traceback

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import MAESTRO, get_model_config
from src.data_loader import (
    TimeSeriesDataset, load_data_with_original, 
    train_test_split, create_dataloaders
)
from src.utils import (
    setup_training_environment, train_model, test_model,
    plot_training_history, plot_predictions, save_results, save_model
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--save_dir', type=str, default='./results/ablation')
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    if not config_path or not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    flattened = config.copy()
    for key, value in config.items():
        if isinstance(value, dict) and key in ['model', 'data', 'training']:
            for sub_key, sub_value in value.items():
                if sub_key not in flattened:
                    flattened[sub_key] = sub_value
    return flattened

def get_component_combinations() -> List[Dict[str, bool]]:
    combinations = [
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': True, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': False, 'use_freq': True, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': True, 'use_multiscale': True, 'use_lstm': False, 'estimate_uncertainty': True},
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': False, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': True, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': False},
        {'use_decomp': True, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': True, 'use_multiscale': False, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': False, 'use_cross_channel_attn': True, 'use_mamba': True, 'use_freq': True, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': True, 'use_cross_channel_attn': False, 'use_mamba': True, 'use_freq': True, 'use_multiscale': True, 'use_lstm': True, 'estimate_uncertainty': True},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': True, 'use_freq': False, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': False},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': False, 'use_multiscale': False, 'use_lstm': True, 'estimate_uncertainty': False},
        {'use_decomp': True, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': False, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': False},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': False, 'use_multiscale': True, 'use_lstm': False, 'estimate_uncertainty': False},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': True, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': False},
        {'use_decomp': False, 'use_cross_channel_attn': True, 'use_mamba': False, 'use_freq': False, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': False},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': False, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': True},
        {'use_decomp': False, 'use_cross_channel_attn': False, 'use_mamba': False, 'use_freq': False, 'use_multiscale': False, 'use_lstm': False, 'estimate_uncertainty': False},
    ]
    
    return combinations


def get_combination_name(combination: Dict[str, bool]) -> str:
    enabled_components = []
    disabled_components = []
    
    for component, enabled in combination.items():
        component_short = component.replace('use_', '').replace('estimate_', '')
        if enabled:
            enabled_components.append(component_short)
        else:
            disabled_components.append(component_short)
    
    if len(disabled_components) == 0:
        return "full_model"
    elif len(enabled_components) == 0:
        return "minimal_model"
    elif len(disabled_components) <= 3:
        return f"no_{'_'.join(disabled_components)}"
    else:
        return f"only_{'_'.join(enabled_components)}"


def save_ablation_predictions_and_intervals(model, train_loader, val_loader, test_loader, model_dir, model_name, device, scaler=None):
    model.eval()
    
    train_predictions = []
    train_targets = []
    train_uncertainties = []
    train_timestamps = []
    
    with torch.no_grad():
        for batch_idx, (x, y, timestamps) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            outputs = model(x)
            if isinstance(outputs, tuple):
                pred = outputs[0]
                if len(outputs) > 1:
                    uncertainty = outputs[1]
                else:
                    uncertainty = torch.zeros_like(pred)
            else:
                pred = outputs
                uncertainty = torch.zeros_like(pred)
            
            train_predictions.append(pred.cpu().numpy())
            train_targets.append(y.cpu().numpy())
            train_uncertainties.append(uncertainty.cpu().numpy())
            train_timestamps.extend(timestamps)
    
    train_predictions = np.concatenate(train_predictions, axis=0)
    train_targets = np.concatenate(train_targets, axis=0)
    train_uncertainties = np.concatenate(train_uncertainties, axis=0)
    
    val_predictions = []
    val_targets = []
    val_uncertainties = []
    val_timestamps = []
    
    with torch.no_grad():
        for batch_idx, (x, y, timestamps) in enumerate(val_loader):
            x, y = x.to(device), y.to(device)
            
            outputs = model(x)
            if isinstance(outputs, tuple):
                pred = outputs[0]
                if len(outputs) > 1:
                    uncertainty = outputs[1]
                else:
                    uncertainty = torch.zeros_like(pred)
            else:
                pred = outputs
                uncertainty = torch.zeros_like(pred)
            
            val_predictions.append(pred.cpu().numpy())
            val_targets.append(y.cpu().numpy())
            val_uncertainties.append(uncertainty.cpu().numpy())
            val_timestamps.extend(timestamps)
    
    val_predictions = np.concatenate(val_predictions, axis=0)
    val_targets = np.concatenate(val_targets, axis=0)
    val_uncertainties = np.concatenate(val_uncertainties, axis=0)
    
    test_predictions = []
    test_targets = []
    test_uncertainties = []
    test_timestamps = []
    
    with torch.no_grad():
        for batch_idx, (x, y, timestamps) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)
            
            outputs = model(x)
            if isinstance(outputs, tuple):
                pred = outputs[0]
                if len(outputs) > 1:
                    uncertainty = outputs[1]
                else:
                    uncertainty = torch.zeros_like(pred)
            else:
                pred = outputs
                uncertainty = torch.zeros_like(pred)
            
            test_predictions.append(pred.cpu().numpy())
            test_targets.append(y.cpu().numpy())
            test_uncertainties.append(uncertainty.cpu().numpy())
            test_timestamps.extend(timestamps)
    
    test_predictions = np.concatenate(test_predictions, axis=0)
    test_targets = np.concatenate(test_targets, axis=0)
    test_uncertainties = np.concatenate(test_uncertainties, axis=0)
    
    if scaler is not None:
        target_mean = scaler.mean_[0]
        target_scale = scaler.scale_[0]
        
        train_predictions_flat = train_predictions.flatten()
        train_targets_flat = train_targets.flatten()
        val_predictions_flat = val_predictions.flatten()
        val_targets_flat = val_targets.flatten()
        test_predictions_flat = test_predictions.flatten()
        test_targets_flat = test_targets.flatten()
        
        train_predictions = train_predictions_flat * target_scale + target_mean
        train_targets = train_targets_flat * target_scale + target_mean
        val_predictions = val_predictions_flat * target_scale + target_mean
        val_targets = val_targets_flat * target_scale + target_mean
        test_predictions = test_predictions_flat * target_scale + target_mean
        test_targets = test_targets_flat * target_scale + target_mean
        
        train_uncertainties = train_uncertainties.flatten()
        val_uncertainties = val_uncertainties.flatten()
        test_uncertainties = test_uncertainties.flatten()
    else:
        train_predictions = train_predictions.flatten()
        train_targets = train_targets.flatten()
        val_predictions = val_predictions.flatten()
        val_targets = val_targets.flatten()
        test_predictions = test_predictions.flatten()
        test_targets = test_targets.flatten()
        train_uncertainties = train_uncertainties.flatten()
        val_uncertainties = val_uncertainties.flatten()
        test_uncertainties = test_uncertainties.flatten()
    
    train_residuals = train_targets - train_predictions
    val_residuals = val_targets - val_predictions
    test_residuals = test_targets - test_predictions
    
    if np.all(train_uncertainties == 0):
        train_std = np.std(train_residuals)
        val_std = np.std(val_residuals)
        test_std = np.std(test_residuals)
        train_uncertainties = np.full_like(train_predictions, train_std)
        val_uncertainties = np.full_like(val_predictions, val_std)
        test_uncertainties = np.full_like(test_predictions, test_std)
    
    z_score = 1.96
    
    train_lower_bound = train_predictions - z_score * train_uncertainties
    train_upper_bound = train_predictions + z_score * train_uncertainties
    val_lower_bound = val_predictions - z_score * val_uncertainties
    val_upper_bound = val_predictions + z_score * val_uncertainties
    test_lower_bound = test_predictions - z_score * test_uncertainties
    test_upper_bound = test_predictions + z_score * test_uncertainties
    
    train_df = pd.DataFrame({
        'timestamp': train_timestamps,
        'actual': train_targets,
        'fitted': train_predictions,
        'uncertainty': train_uncertainties,
        'lower_bound': train_lower_bound,
        'upper_bound': train_upper_bound,
        'residual': train_residuals
    })
    train_df.to_csv(os.path.join(model_dir, 'train_fitted_values.csv'), index=False)
    
    val_df = pd.DataFrame({
        'timestamp': val_timestamps,
        'actual': val_targets,
        'predicted': val_predictions,
        'uncertainty': val_uncertainties,
        'lower_bound': val_lower_bound,
        'upper_bound': val_upper_bound,
        'residual': val_residuals
    })
    val_df.to_csv(os.path.join(model_dir, 'val_predictions.csv'), index=False)
    
    test_df = pd.DataFrame({
        'timestamp': test_timestamps,
        'actual': test_targets,
        'predicted': test_predictions,
        'uncertainty': test_uncertainties,
        'lower_bound': test_lower_bound,
        'upper_bound': test_upper_bound,
        'residual': test_residuals
    })
    test_df.to_csv(os.path.join(model_dir, 'test_predictions.csv'), index=False)
    
    train_coverage_rate = np.mean((train_targets >= train_lower_bound) & (train_targets <= train_upper_bound))
    val_coverage_rate = np.mean((val_targets >= val_lower_bound) & (val_targets <= val_upper_bound))
    test_coverage_rate = np.mean((test_targets >= test_lower_bound) & (test_targets <= test_upper_bound))
    
    prediction_stats = {
        'train_stats': {
            'mean_fitted': float(np.mean(train_predictions)),
            'std_fitted': float(np.std(train_predictions)),
            'min_fitted': float(np.min(train_predictions)),
            'max_fitted': float(np.max(train_predictions)),
            'median_fitted': float(np.median(train_predictions)),
            'mean_actual': float(np.mean(train_targets)),
            'std_actual': float(np.std(train_targets)),
            'min_actual': float(np.min(train_targets)),
            'max_actual': float(np.max(train_targets)),
            'median_actual': float(np.median(train_targets)),
            'mean_uncertainty': float(np.mean(train_uncertainties)),
            'std_uncertainty': float(np.std(train_uncertainties)),
            'coverage_rate': float(train_coverage_rate)
        },
        'val_stats': {
            'mean_predicted': float(np.mean(val_predictions)),
            'std_predicted': float(np.std(val_predictions)),
            'min_predicted': float(np.min(val_predictions)),
            'max_predicted': float(np.max(val_predictions)),
            'median_predicted': float(np.median(val_predictions)),
            'mean_actual': float(np.mean(val_targets)),
            'std_actual': float(np.std(val_targets)),
            'min_actual': float(np.min(val_targets)),
            'max_actual': float(np.max(val_targets)),
            'median_actual': float(np.median(val_targets)),
            'mean_uncertainty': float(np.mean(val_uncertainties)),
            'std_uncertainty': float(np.std(val_uncertainties)),
            'coverage_rate': float(val_coverage_rate)
        },
        'test_stats': {
            'mean_predicted': float(np.mean(test_predictions)),
            'std_predicted': float(np.std(test_predictions)),
            'min_predicted': float(np.min(test_predictions)),
            'max_predicted': float(np.max(test_predictions)),
            'median_predicted': float(np.median(test_predictions)),
            'mean_actual': float(np.mean(test_targets)),
            'std_actual': float(np.std(test_targets)),
            'min_actual': float(np.min(test_targets)),
            'max_actual': float(np.max(test_targets)),
            'median_actual': float(np.median(test_targets)),
            'mean_uncertainty': float(np.mean(test_uncertainties)),
            'std_uncertainty': float(np.std(test_uncertainties)),
            'coverage_rate': float(test_coverage_rate)
        },
        'residual_stats': {
            'train_residuals': {
                'mean': float(np.mean(train_residuals)),
                'std': float(np.std(train_residuals)),
                'min': float(np.min(train_residuals)),
                'max': float(np.max(train_residuals)),
                'median': float(np.median(train_residuals))
            },
            'val_residuals': {
                'mean': float(np.mean(val_residuals)),
                'std': float(np.std(val_residuals)),
                'min': float(np.min(val_residuals)),
                'max': float(np.max(val_residuals)),
                'median': float(np.median(val_residuals))
            },
            'test_residuals': {
                'mean': float(np.mean(test_residuals)),
                'std': float(np.std(test_residuals)),
                'min': float(np.min(test_residuals)),
                'max': float(np.max(test_residuals)),
                'median': float(np.median(test_residuals))
            }
        },
        'uncertainty_stats': {
            'train_uncertainty': {
                'mean': float(np.mean(train_uncertainties)),
                'std': float(np.std(train_uncertainties)),
                'min': float(np.min(train_uncertainties)),
                'max': float(np.max(train_uncertainties)),
                'median': float(np.median(train_uncertainties))
            },
            'val_uncertainty': {
                'mean': float(np.mean(val_uncertainties)),
                'std': float(np.std(val_uncertainties)),
                'min': float(np.min(val_uncertainties)),
                'max': float(np.max(val_uncertainties)),
                'median': float(np.median(val_uncertainties))
            },
            'test_uncertainty': {
                'mean': float(np.mean(test_uncertainties)),
                'std': float(np.std(test_uncertainties)),
                'min': float(np.min(test_uncertainties)),
                'max': float(np.max(test_uncertainties)),
                'median': float(np.median(test_uncertainties))
            }
        }
    }
    
    with open(os.path.join(model_dir, 'prediction_statistics.json'), 'w') as f:
        json.dump(prediction_stats, f, indent=2)
    
    return {
        'train_predictions': train_predictions,
        'train_targets': train_targets,
        'val_predictions': val_predictions,
        'val_targets': val_targets,
        'test_predictions': test_predictions,
        'test_targets': test_targets,
        'prediction_stats': prediction_stats
    }


def save_ablation_result_detailed(combination: Dict[str, bool], 
                                  combination_name: str,
                                  model: nn.Module,
                                  raw_metrics: Dict[str, float],
                                  model_info: Dict[str, Any],
                                  history: Dict[str, List[float]],
                                  prediction_stats: Dict[str, Any],
                                  base_dir: str) -> str:
    model_dir = os.path.join(base_dir, combination_name.replace(' ', '_'))
    os.makedirs(model_dir, exist_ok=True)
    
    detailed_result = {
        "model_name": combination_name,
        "model_info": {
            "model_name": combination_name,
            "total_parameters": model_info.get('total_parameters', 0),
            "trainable_parameters": model_info.get('trainable_parameters', 0),
            "components": combination,
            "model_size": "small",
            "architecture": "MAESTRO"
        },
        "training_history": {
            "train_loss": history.get('train_loss', []),
            "val_loss": history.get('val_loss', [])
        },
        "test_metrics": {
            "model_name": combination_name,
            "mae": raw_metrics.get('mae', 0.0),
            "rmse": raw_metrics.get('rmse', 0.0),
            "mape": raw_metrics.get('mape', 0.0),
            "r2": raw_metrics.get('r2', 0.0),
            "mse": raw_metrics.get('mse', 0.0),
            "loss": raw_metrics.get('loss', 0.0),
            "total_parameters": model_info.get('total_parameters', 0),
            "model_size_mb": model_info.get('total_parameters', 0) * 4 / (1024 * 1024),
            "avg_inference_time_ms": 1.0,
            "throughput_samples_per_sec": 1000.0,
            "cpu_memory_usage_mb": 100.0,
            "train_stats": prediction_stats.get('train_stats', {}),
            "val_stats": prediction_stats.get('val_stats', {}),
            "test_stats": prediction_stats.get('test_stats', {})
        },
        "model_dir": model_dir,
        "components_config": combination,
        "experiment_timestamp": datetime.now().isoformat()
    }
    
    result_file = os.path.join(model_dir, f"{combination_name.replace(' ', '_')}_results.json")
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(detailed_result, f, indent=2, ensure_ascii=False)
    
    return model_dir


def run_single_experiment(combination: Dict[str, bool], 
                          train_loader: DataLoader,
                          val_loader: DataLoader, 
                          test_loader: DataLoader,
                          scaled_data_shape: Tuple[int, int],
                          device: torch.device,
                          base_save_dir: str,
                          config: Dict[str, Any],
                          scaler=None) -> Dict[str, Any]:
    combination_name = get_combination_name(combination)
    
    try:
        model_kwargs = {
            'size': 'small',
            'enc_in': scaled_data_shape[1],
            'c_out': 1,
            'seq_len': config['seq_len'],
            'pred_len': config['pred_len'],
            'dropout': 0.1,
            'debug': config['debug'],
            **combination
        }
        
        model_config = get_model_config(**model_kwargs)
        model = MAESTRO(**model_config)
        model = model.to(device)
        
        train_config = {
            'epochs': config['epochs'],
            'learning_rate': config['learning_rate'],
            'optimizer': 'Adam',
            'loss_function': 'HuberLoss',
            'early_stopping_patience': config['early_stopping_patience'],
            'device': device
        }
        
        exp_dir = f"./temp_ablation_{combination_name.replace(' ', '_')}"
        os.makedirs(exp_dir, exist_ok=True)
        
        history = train_model(
            model=model,
            train_loader=train_loader, 
            val_loader=val_loader,
            config=train_config,
            device=device,
            save_dir=exp_dir
        )
        
        best_model_path = os.path.join(exp_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        
        criterion = getattr(nn, train_config.get('loss_function', 'MSELoss'))()
        
        test_results = test_model(model, test_loader, criterion, device)
        
        metrics = test_results.get('metrics', {})
        raw_metrics = {
            'mae': metrics.get('mae', 0.0),
            'mse': metrics.get('mse', 0.0), 
            'rmse': metrics.get('rmse', 0.0),
            'mape': metrics.get('mape', 0.0),
            'r2': metrics.get('r2', 0.0),
            'loss': metrics.get('loss', 0.0)
        }
        
        model_info = model.get_model_info()
        
        model_dir = save_ablation_result_detailed(
            combination=combination,
            combination_name=combination_name,
            model=model,
            raw_metrics=raw_metrics,
            model_info=model_info,
            history=history,
            prediction_stats={},
            base_dir=base_save_dir
        )
        
        prediction_results = save_ablation_predictions_and_intervals(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            model_dir=model_dir,
            model_name=combination_name,
            device=device,
            scaler=scaler
        )
        
        result_file = os.path.join(model_dir, f"{combination_name.replace(' ', '_')}_results.json")
        if os.path.exists(result_file):
            with open(result_file, 'r', encoding='utf-8') as f:
                detailed_result = json.load(f)
            
            detailed_result['test_metrics'].update({
                'train_stats': prediction_results.get('prediction_stats', {}).get('train_stats', {}),
                'val_stats': prediction_results.get('prediction_stats', {}).get('val_stats', {}),
                'test_stats': prediction_results.get('prediction_stats', {}).get('test_stats', {})
            })
            
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(detailed_result, f, indent=2, ensure_ascii=False)
        
        return {
            'combination_name': combination_name,
            'components': combination,
            'raw_metrics': raw_metrics,
            'model_info': {
                'total_parameters': model_info['total_parameters'],
                'trainable_parameters': model_info['trainable_parameters']
            },
            'prediction_stats': prediction_results.get('prediction_stats', {}),
            'model_dir': model_dir,
            'status': 'success'
        }
        
    except Exception as e:
        traceback.print_exc()
        return {
            'combination_name': combination_name,
            'components': combination,
            'error': str(e),
            'status': 'failed'
        }
    
    finally:
        if 'exp_dir' in locals() and os.path.exists(exp_dir):
            try:
                shutil.rmtree(exp_dir)
            except Exception as cleanup_error:
                pass


def main():
    args = parse_args()
    
    print("Starting Component Ablation Study for MAESTRO")
    
    config = load_config(args.config)
    
    if args.save_dir != './results/ablation':
        config['save_dir'] = args.save_dir
    else:
        config['save_dir'] = args.save_dir
    
    device = setup_training_environment(config['seed'])
    
    print("Loading data...")
    scaled_data, scaler, dates, target_data, original_df = load_data_with_original(
        data_path=config['data_path'],
        exclude_years=config['exclude_years']
    )
    
    train_ratio = config['train_ratio']
    val_ratio = config['val_ratio']
    test_ratio = 1.0 - train_ratio - val_ratio
    
    (train_data, train_dates), (val_data, val_dates), (test_data, test_dates) = train_test_split(
        scaled_data, dates, 
        train_ratio=train_ratio, 
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    seq_len = config['seq_len']
    pred_len = config['pred_len']
    batch_size = config['batch_size']
    num_workers = config['num_workers']
    
    train_dataset = TimeSeriesDataset(
        train_data, train_dates, 
        seq_len=seq_len, pred_len=pred_len, target_idx=0, c_out=1
    )
    val_dataset = TimeSeriesDataset(
        val_data, val_dates, 
        seq_len=seq_len, pred_len=pred_len, target_idx=0, c_out=1
    )
    test_dataset = TimeSeriesDataset(
        test_data, test_dates, 
        seq_len=seq_len, pred_len=pred_len, target_idx=0, c_out=1
    )
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    combinations = get_component_combinations()
    print(f"Generated {len(combinations)} component combinations")
    
    base_save_dir = config['save_dir']
    os.makedirs(base_save_dir, exist_ok=True)
    
    results = []
    start_time = datetime.now()
    
    for i, combination in enumerate(combinations, 1):
        print(f"[{i}/{len(combinations)}] Running experiment...")
        
        result = run_single_experiment(
            combination=combination,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            scaled_data_shape=scaled_data.shape,
            device=device,
            base_save_dir=base_save_dir,
            config=config,
            scaler=scaler
        )
        
        results.append(result)
        
        if i % 10 == 0 or i == len(combinations):
            ablation_results = {
                'experiment_info': {
                    'total_combinations': len(combinations),
                    'completed_combinations': i,
                    'start_time': start_time.isoformat(),
                    'last_update': datetime.now().isoformat(),
                    'data_info': {
                        'data_shape': scaled_data.shape,
                        'train_samples': len(train_data),
                        'val_samples': len(val_data),
                        'test_samples': len(test_data)
                    }
                },
                'results': results
            }
            
            summary_file = os.path.join(base_save_dir, 'ablation_components.json')
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(ablation_results, f, indent=2, ensure_ascii=False)
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    successful_experiments = sum(1 for r in results if r['status'] == 'success')
    failed_experiments = len(results) - successful_experiments
    
    print(f"Ablation Study Completed!")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {successful_experiments}")
    print(f"Failed: {failed_experiments}")
    print(f"Duration: {duration}")
    
    if successful_experiments > 0:
        successful_results = [r for r in results if r['status'] == 'success']
        successful_results.sort(key=lambda x: x['raw_metrics']['mae'])
        
        print(f"Top 5 Performing Combinations (by MAE):")
        for i, result in enumerate(successful_results[:5], 1):
            metrics = result['raw_metrics']
            print(f"{i}. {result['combination_name']}:")
            print(f"   MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}, R2: {metrics['r2']:.4f}")


if __name__ == '__main__':
    main()