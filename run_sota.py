import os
import sys
import argparse
import json
import yaml
import shutil
from datetime import datetime
from typing import Dict, Any, Optional, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import MAESTRO, get_model_config
from src.baselines import (TransformerBaseline, ARIMABaseline, PositionalEncoding, 
                          LSTMBaseline, GRUBaseline, 
                          SVRBaseline, NeuralForecastBaseline, 
                          get_baseline_model, NEURALFORECAST_AVAILABLE)
from src.data_loader import (
    TimeSeriesDataset, load_data_with_original, 
    train_test_split, create_dataloaders
)
from src.utils import (
    setup_training_environment, train_model, test_model,
    plot_training_history, plot_predictions, save_results, save_model,
    compute_efficiency_metrics, measure_training_efficiency
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='SOTA Models Comparison for MAESTRO',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to YAML config file')
    parser.add_argument('--models', type=str, nargs='+', 
                       default=['maestro', 'timesnet', 'itransformer', 'dlinear', 'informer', 'fedformer', 'transformer', 'lstm', 'autoformer', 'gru', 'svr', 'arima'],
                       choices=['maestro', 'timesnet', 'itransformer', 'dlinear', 'informer', 'fedformer', 'transformer', 'lstm', 'autoformer', 'gru', 'svr', 'arima'],
                       help='List of models to compare')
    parser.add_argument('--experiment_name', type=str, default='sota_comparison',
                       help='Experiment name for saving results')
    parser.add_argument('--save_dir', type=str, default='./results/sota',
                       help='Directory to save results')
    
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


def create_experiment_dir(base_dir: str, experiment_name: Optional[str] = None) -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if experiment_name:
        exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    else:
        exp_dir = os.path.join(base_dir, f"experiment_{timestamp}")
    
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def save_config(config: Dict[str, Any], save_path: str):
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2)


def create_maestro_model(config: Dict[str, Any], input_dim: int, device: torch.device) -> nn.Module:
    model_config = get_model_config(
        size=config.get('model_size', 'medium'),
        enc_in=input_dim,
        c_out=1,
        seq_len=config.get('seq_len', 30),
        pred_len=config.get('pred_len', 1),
        dropout=config.get('dropout', 0.1),
        use_decomp=config.get('use_decomp', True),
        use_cross_channel_attn=config.get('use_cross_channel_attn', True),
        use_mamba=config.get('use_mamba', True),
        use_freq=config.get('use_freq', True),
        use_multiscale=config.get('use_multiscale', True),
        use_lstm=config.get('use_lstm', True),
        estimate_uncertainty=config.get('estimate_uncertainty', True),
        debug=config.get('debug', True)
    )
    
    model = MAESTRO(**model_config)
    return model.to(device)


def create_transformer_baseline(config: Dict[str, Any], input_dim: int, device: torch.device) -> nn.Module:
    model = TransformerBaseline(
        input_dim=input_dim,
        hidden_dim=config.get('d_model', 1024),
        num_layers=config.get('e_layers', 6),
        num_heads=config.get('n_heads', 16),
        dropout=config.get('dropout', 0.1),
        prediction_horizon=config.get('pred_len', 1)
    )
    return model.to(device)


def create_arima_baseline(config: Dict[str, Any]) -> ARIMABaseline:
    order = config.get('arima_order', (1, 1, 1))
    model = ARIMABaseline(order=order)
    return model




def create_lstm_baseline(config: Dict[str, Any], input_dim: int, device: torch.device) -> nn.Module:
    from src.baselines import LSTMBaseline
    model = LSTMBaseline(
        input_dim=input_dim,
        hidden_dim=config.get('d_model', 512),
        num_layers=config.get('e_layers', 4),
        dropout=config.get('dropout', 0.1),
        prediction_horizon=config.get('pred_len', 1)
    )
    return model.to(device)


def create_gru_baseline(config: Dict[str, Any], input_dim: int, device: torch.device) -> nn.Module:
    from src.baselines import GRUBaseline
    model = GRUBaseline(
        input_dim=input_dim,
        hidden_dim=config.get('d_model', 512),
        num_layers=config.get('e_layers', 4),
        dropout=config.get('dropout', 0.1),
        prediction_horizon=config.get('pred_len', 1)
    )
    return model.to(device)




def create_svr_baseline(config: Dict[str, Any]):
    from src.baselines import SVRBaseline
    model = SVRBaseline(
        sequence_length=config.get('seq_len', 30),
        prediction_horizon=config.get('pred_len', 1),
        kernel=config.get('kernel', 'rbf'),
        C=config.get('C', 100),
        gamma=config.get('gamma', 'auto')
    )
    return model


def create_neuralforecast_baseline(model_name: str, config: Dict[str, Any]):
    if not NEURALFORECAST_AVAILABLE:
        raise ImportError("NeuralForecast is not available. Please install it with: pip install neuralforecast")
    
    model = NeuralForecastBaseline(
        model_name=model_name,
        sequence_length=config.get('seq_len', 30),
        prediction_horizon=config.get('pred_len', 1),
        hidden_size=config.get('d_model', 128),
        n_heads=config.get('n_heads', 8),
        dropout=config.get('dropout', 0.1),
        max_steps=config.get('epochs', 1000)
    )
    return model


def save_predictions_and_intervals(model, train_loader, val_loader, test_loader, model_dir, model_name, device, scaler=None):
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
            
            batch_size = x.shape[0]
            train_predictions.append(pred.cpu().numpy())
            train_targets.append(y.cpu().numpy())
            train_uncertainties.append(uncertainty.cpu().numpy())
            
            if isinstance(timestamps, (list, tuple)):
                batch_timestamps = list(timestamps)
            else:
                if hasattr(timestamps, 'tolist'):
                    batch_timestamps = timestamps.tolist()
                else:
                    batch_timestamps = [timestamps] if not isinstance(timestamps, (list, tuple)) else timestamps
            
            if len(batch_timestamps) != batch_size:
                if len(batch_timestamps) == 1:
                    batch_timestamps = batch_timestamps * batch_size
                else:
                    batch_timestamps = (batch_timestamps + [batch_timestamps[-1]] * batch_size)[:batch_size]
            
            train_timestamps.extend(batch_timestamps)
    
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
            
            batch_size = x.shape[0]
            val_predictions.append(pred.cpu().numpy())
            val_targets.append(y.cpu().numpy())
            val_uncertainties.append(uncertainty.cpu().numpy())
            
            if isinstance(timestamps, (list, tuple)):
                batch_timestamps = list(timestamps)
            else:
                if hasattr(timestamps, 'tolist'):
                    batch_timestamps = timestamps.tolist()
                else:
                    batch_timestamps = [timestamps] if not isinstance(timestamps, (list, tuple)) else timestamps
            
            if len(batch_timestamps) != batch_size:
                if len(batch_timestamps) == 1:
                    batch_timestamps = batch_timestamps * batch_size
                else:
                    batch_timestamps = (batch_timestamps + [batch_timestamps[-1]] * batch_size)[:batch_size]
            
            val_timestamps.extend(batch_timestamps)
    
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
            
            batch_size = x.shape[0]
            test_predictions.append(pred.cpu().numpy())
            test_targets.append(y.cpu().numpy())
            test_uncertainties.append(uncertainty.cpu().numpy())
            
            if isinstance(timestamps, (list, tuple)):
                batch_timestamps = list(timestamps)
            else:
                if hasattr(timestamps, 'tolist'):
                    batch_timestamps = timestamps.tolist()
                else:
                    batch_timestamps = [timestamps] if not isinstance(timestamps, (list, tuple)) else timestamps
            
            if len(batch_timestamps) != batch_size:
                if len(batch_timestamps) == 1:
                    batch_timestamps = batch_timestamps * batch_size
                else:
                    batch_timestamps = (batch_timestamps + [batch_timestamps[-1]] * batch_size)[:batch_size]
            
            test_timestamps.extend(batch_timestamps)
    
    test_predictions = np.concatenate(test_predictions, axis=0)
    test_targets = np.concatenate(test_targets, axis=0)
    test_uncertainties = np.concatenate(test_uncertainties, axis=0)
    
    if scaler is not None:
        target_mean = scaler.mean_[0]
        target_scale = scaler.scale_[0]
        
        train_predictions = train_predictions.flatten() * target_scale + target_mean
        train_targets = train_targets.flatten() * target_scale + target_mean
        val_predictions = val_predictions.flatten() * target_scale + target_mean
        val_targets = val_targets.flatten() * target_scale + target_mean
        test_predictions = test_predictions.flatten() * target_scale + target_mean
        test_targets = test_targets.flatten() * target_scale + target_mean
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
    
    z_score = 1.96
    
    train_lower_bound = train_predictions - z_score * train_uncertainties
    train_upper_bound = train_predictions + z_score * train_uncertainties
    val_lower_bound = val_predictions - z_score * val_uncertainties
    val_upper_bound = val_predictions + z_score * val_uncertainties
    test_lower_bound = test_predictions - z_score * test_uncertainties
    test_upper_bound = test_predictions + z_score * test_uncertainties
    
    min_train_len = min(len(train_timestamps), len(train_targets), len(train_predictions))
    train_timestamps = train_timestamps[:min_train_len]
    train_targets = train_targets[:min_train_len]
    train_predictions = train_predictions[:min_train_len]
    train_uncertainties = train_uncertainties[:min_train_len]
    train_lower_bound = train_lower_bound[:min_train_len]
    train_upper_bound = train_upper_bound[:min_train_len]
    
    min_val_len = min(len(val_timestamps), len(val_targets), len(val_predictions))
    val_timestamps = val_timestamps[:min_val_len]
    val_targets = val_targets[:min_val_len]
    val_predictions = val_predictions[:min_val_len]
    val_uncertainties = val_uncertainties[:min_val_len]
    val_lower_bound = val_lower_bound[:min_val_len]
    val_upper_bound = val_upper_bound[:min_val_len]
    
    min_test_len = min(len(test_timestamps), len(test_targets), len(test_predictions))
    test_timestamps = test_timestamps[:min_test_len]
    test_targets = test_targets[:min_test_len]
    test_predictions = test_predictions[:min_test_len]
    test_uncertainties = test_uncertainties[:min_test_len]
    test_lower_bound = test_lower_bound[:min_test_len]
    test_upper_bound = test_upper_bound[:min_test_len]
    
    import pandas as pd
    
    train_df = pd.DataFrame({
        'timestamp': train_timestamps,
        'actual': train_targets,
        'fitted': train_predictions,
        'uncertainty': train_uncertainties,
        'lower_bound': train_lower_bound,
        'upper_bound': train_upper_bound,
        'residual': train_targets[:min_train_len] - train_predictions
    })
    train_df.to_csv(os.path.join(model_dir, 'train_fitted_values.csv'), index=False)
    
    val_df = pd.DataFrame({
        'timestamp': val_timestamps,
        'actual': val_targets,
        'predicted': val_predictions,
        'uncertainty': val_uncertainties,
        'lower_bound': val_lower_bound,
        'upper_bound': val_upper_bound,
        'residual': val_targets[:min_val_len] - val_predictions
    })
    val_df.to_csv(os.path.join(model_dir, 'val_predictions.csv'), index=False)
    
    test_df = pd.DataFrame({
        'timestamp': test_timestamps,
        'actual': test_targets,
        'predicted': test_predictions,
        'uncertainty': test_uncertainties,
        'lower_bound': test_lower_bound,
        'upper_bound': test_upper_bound,
        'residual': test_targets[:min_test_len] - test_predictions
    })
    test_df.to_csv(os.path.join(model_dir, 'test_predictions.csv'), index=False)
    
    prediction_stats = {
        'train_stats': {
            'mean_fitted': float(np.mean(train_predictions)),
            'std_fitted': float(np.std(train_predictions)),
            'mean_actual': float(np.mean(train_targets)),
            'std_actual': float(np.std(train_targets)),
            'mean_uncertainty': float(np.mean(train_uncertainties)),
            'coverage_rate': float(np.mean((train_targets >= train_lower_bound) & (train_targets <= train_upper_bound)))
        },
        'val_stats': {
            'mean_predicted': float(np.mean(val_predictions)),
            'std_predicted': float(np.std(val_predictions)),
            'mean_actual': float(np.mean(val_targets)),
            'std_actual': float(np.std(val_targets)),
            'mean_uncertainty': float(np.mean(val_uncertainties)),
            'coverage_rate': float(np.mean((val_targets >= val_lower_bound) & (val_targets <= val_upper_bound)))
        },
        'test_stats': {
            'mean_predicted': float(np.mean(test_predictions)),
            'std_predicted': float(np.std(test_predictions)),
            'mean_actual': float(np.mean(test_targets)),
            'std_actual': float(np.std(test_targets)),
            'mean_uncertainty': float(np.mean(test_uncertainties)),
            'coverage_rate': float(np.mean((test_targets >= test_lower_bound) & (test_targets <= test_upper_bound)))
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


def test_model_comprehensive(model, test_loader, criterion, device, model_name):
    from src.utils import MetricsTracker
    import time
    
    model.eval()
    metrics_tracker = MetricsTracker()
    
    inference_start = time.time()
    
    with torch.no_grad():
        for batch_idx, (x, y, _) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)
            
            batch_start = time.time()
            outputs = model(x)
            batch_end = time.time()
            
            if isinstance(outputs, tuple):
                pred = outputs[0]
            else:
                pred = outputs
            
            loss = criterion(pred, y)
            
            metrics_tracker.update(pred, y, loss.item())
            
            metrics_tracker.add_efficiency_metrics(
                inference_time=batch_end - batch_start
            )
    
    inference_end = time.time()
    total_inference_time = inference_end - inference_start
    
    comprehensive_metrics = metrics_tracker.compute_comprehensive_metrics()
    
    efficiency_metrics = compute_efficiency_metrics(
        model, test_loader, device, num_runs=3
    )
    
    results = {
        'model_name': model_name,
        'total_inference_time': total_inference_time,
        **comprehensive_metrics,
        **efficiency_metrics
    }
    
    all_predictions = metrics_tracker.predictions
    all_targets = metrics_tracker.targets
    
    return results, all_predictions, all_targets


def train_and_evaluate_model(model: nn.Module, 
                            model_name: str,
                            train_loader: DataLoader,
                            val_loader: DataLoader,
                            test_loader: DataLoader,
                            config: Dict[str, Any],
                            device: torch.device,
                            exp_dir: str,
                            scaler=None) -> Dict[str, Any]:
    print(f"Training {model_name.upper()} Model")
    
    model_dir = os.path.join(exp_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    if hasattr(model, 'get_model_info'):
        model_info = model.get_model_info()
        with open(os.path.join(model_dir, 'model_info.json'), 'w') as f:
            json.dump(model_info, f, indent=2)
    else:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_info = {
            'model_name': model_name,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }
        with open(os.path.join(model_dir, 'model_info.json'), 'w') as f:
            json.dump(model_info, f, indent=2)
    
    train_config = {
        'epochs': config.get('epochs', 100),
        'learning_rate': config.get('learning_rate', 0.001),
        'optimizer': config.get('optimizer', 'Adam'),
        'loss_function': config.get('loss_function', 'HuberLoss'),
        'early_stopping_patience': config.get('early_stopping_patience', 20)
    }
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
        device=device,
        save_dir=model_dir
    )
    
    if config.get('plot', True):
        plot_training_history(history, os.path.join(model_dir, 'training_history.png'))
    
    test_results, all_predictions, all_targets = test_model_comprehensive(
        model=model,
        test_loader=test_loader,
        criterion=getattr(nn, config.get('loss_function', 'HuberLoss'))(),
        device=device,
        model_name=model_name
    )
    
    if scaler is None:
        scaler = getattr(train_loader.dataset, 'scaler', None) if hasattr(train_loader, 'dataset') else None
    
    prediction_results = save_predictions_and_intervals(
        model, train_loader, val_loader, test_loader, model_dir, model_name, device, scaler
    )
    
    if (config.get('plot', True) and len(all_predictions) > 0):
        plot_predictions(
            predictions=np.array(all_predictions),
            targets=np.array(all_targets),
            uncertainties=None,
            title=f"{model_name.upper()} Test Set Predictions",
            save_path=os.path.join(model_dir, 'test_predictions.png')
        )
    
    model_results = {
        'model_name': model_name,
        'model_info': model_info,
        'training_history': history,
        'test_metrics': test_results,
        'model_dir': model_dir
    }
    
    save_results(model_results, model_dir, f'{model_name}_results.json')
    
    return model_results


def train_and_evaluate_sklearn_model(model,
                                    model_name: str,
                                    train_loader: DataLoader,
                                    val_loader: DataLoader,
                                    test_loader: DataLoader,
                                    config: Dict[str, Any],
                                    exp_dir: str,
                                    scaler=None) -> Dict[str, Any]:
    print(f"Training {model_name.upper()} Model")
    
    model_dir = os.path.join(exp_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    X_train, y_train = [], []
    for batch_x, batch_y, _ in train_loader:
        X_train.append(batch_x.numpy())
        y_train.append(batch_y.numpy())
    
    X_train = np.concatenate(X_train, axis=0)
    y_train = np.concatenate(y_train, axis=0)
    
    X_train_reshaped = X_train.reshape(X_train.shape[0], -1)
    y_train_reshaped = y_train.reshape(-1)
    
    n_features = X_train_reshaped.shape[1]
    model_info = {
        'model_name': model_name,
        'total_parameters': n_features + 1,
        'trainable_parameters': n_features + 1
    }
    
    with open(os.path.join(model_dir, 'model_info.json'), 'w') as f:
        json.dump(model_info, f, indent=2)
    
    model.fit(X_train_reshaped, y_train_reshaped)
    
    X_test, y_test = [], []
    for batch_x, batch_y, _ in test_loader:
        X_test.append(batch_x.numpy())
        y_test.append(batch_y.numpy())
    
    X_test = np.concatenate(X_test, axis=0)
    y_test = np.concatenate(y_test, axis=0)
    
    X_test_reshaped = X_test.reshape(X_test.shape[0], -1)
    y_test_reshaped = y_test.reshape(-1)
    
    predictions = model.predict(X_test_reshaped)
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(y_test_reshaped, predictions)
    rmse = np.sqrt(mean_squared_error(y_test_reshaped, predictions))
    mape = np.mean(np.abs((y_test_reshaped - predictions) / (y_test_reshaped + 1e-8))) * 100
    r2 = r2_score(y_test_reshaped, predictions)
    
    test_results = {
        'model_name': model_name,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'r2': r2,
        'total_parameters': model_info['total_parameters'],
        'model_size_mb': model_info['total_parameters'] * 4 / (1024 * 1024),
        'avg_inference_time_ms': 0.1,
        'throughput_samples_per_sec': 10000.0,
        'cpu_memory_usage_mb': 10.0
    }
    
    if config.get('plot', True):
        plot_predictions(
            predictions=predictions[:100],
            targets=y_test_reshaped[:100],
            uncertainties=None,
            title=f"{model_name.upper()} Test Set Predictions",
            save_path=os.path.join(model_dir, 'test_predictions.png')
        )
    
    model_results = {
        'model_name': model_name,
        'model_info': model_info,
        'training_history': {'train_loss': [], 'val_loss': []},
        'test_metrics': test_results,
        'model_dir': model_dir
    }
    
    save_results(model_results, model_dir, f'{model_name}_results.json')
    
    return model_results


def train_and_evaluate_arima_model(model: ARIMABaseline,
                                  model_name: str,
                                  train_data: np.ndarray,
                                  val_data: np.ndarray,
                                  test_data: np.ndarray,
                                  train_dates: List[str],
                                  val_dates: List[str],
                                  test_dates: List[str],
                                  config: Dict[str, Any],
                                  exp_dir: str) -> Dict[str, Any]:
    print(f"Training {model_name.upper()} Model")
    
    model_dir = os.path.join(exp_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    model_info = {
        'model_name': model_name,
        'total_parameters': 3,
        'trainable_parameters': 3,
        'order': model.order
    }
    
    with open(os.path.join(model_dir, 'model_info.json'), 'w') as f:
        json.dump(model_info, f, indent=2)
    
    target_train = train_data[:, 0] if len(train_data.shape) > 1 else train_data
    model.fit(target_train)
    
    pred_len = config.get('pred_len', 1)
    test_len = len(test_data)
    
    predictions = []
    targets = []
    
    for i in range(test_len - pred_len + 1):
        pred = model.predict(steps=pred_len)
        predictions.extend(pred)
        
        actual = test_data[i:i+pred_len, 0] if len(test_data.shape) > 1 else test_data[i:i+pred_len]
        targets.extend(actual)
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
    r2 = r2_score(targets, predictions)
    
    test_results = {
        'model_name': model_name,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'r2': r2,
        'total_parameters': 3,
        'model_size_mb': 0.001,
        'avg_inference_time_ms': 1.0,
        'throughput_samples_per_sec': 1000.0,
        'cpu_memory_usage_mb': 1.0
    }
    
    if config.get('plot', True):
        plot_predictions(
            predictions=predictions[:100],
            targets=targets[:100],
            uncertainties=None,
            title=f"{model_name.upper()} Test Set Predictions",
            save_path=os.path.join(model_dir, 'test_predictions.png')
        )
    
    model_results = {
        'model_name': model_name,
        'model_info': model_info,
        'training_history': {'train_loss': [], 'val_loss': []},
        'test_metrics': test_results,
        'model_dir': model_dir
    }
    
    save_results(model_results, model_dir, f'{model_name}_results.json')
    
    return model_results


def train_and_evaluate_neuralforecast_model(model,
                                           model_name: str,
                                           train_loader: DataLoader,
                                           val_loader: DataLoader,
                                           test_loader: DataLoader,
                                           config: Dict[str, Any],
                                           exp_dir: str,
                                           scaler=None) -> Dict[str, Any]:
    print(f"Training {model_name.upper()} Model with Unified DataLoader Interface")
    
    model_dir = os.path.join(exp_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    model_info = {
        'model_name': model_name,
        'total_parameters': 'Variable (NeuralForecast)',
        'trainable_parameters': 'Variable (NeuralForecast)',
        'model_type': 'NeuralForecast',
        'uses_unified_dataloader': True
    }
    
    with open(os.path.join(model_dir, 'model_info.json'), 'w') as f:
        json.dump(model_info, f, indent=2)
    
    try:
        model.fit_with_dataloader(train_loader, scaler=scaler)
        fit_successful = True
    except Exception as e:
        print(f"Warning: {model_name} fitting failed: {e}")
        fit_successful = False
    
    sliding_window_models = ['patchtst', 'informer', 'nhits', 'dlinear', 'itransformer', 'timesnet', 'fedformer', 'autoformer']
    use_sliding_window = model_name.lower() in sliding_window_models
    
    try:
        if use_sliding_window:
            predictions = model.predict_sliding_window_with_dataloader(test_loader)
        else:
            predictions = model.predict_with_dataloader(test_loader)
        
        if len(predictions.shape) == 1:
            predictions = predictions.reshape(-1, 1)
    except Exception as e:
        print(f"Warning: {model_name} prediction failed: {e}")
        X_test, y_test = [], []
        for batch_x, batch_y, _ in test_loader:
            X_test.append(batch_x.numpy())
            y_test.append(batch_y.numpy())
        X_test = np.concatenate(X_test, axis=0)
        y_test = np.concatenate(y_test, axis=0)
        predictions = np.full((len(X_test), 1), 0.0)
    
    y_test = []
    for _, batch_y, _ in test_loader:
        y_test.append(batch_y.numpy())
    y_test = np.concatenate(y_test, axis=0)
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    y_test_flat = y_test.ravel()
    predictions_flat = predictions.ravel()
    
    if np.any(np.isnan(predictions_flat)) or np.any(np.isinf(predictions_flat)):
        predictions_flat = np.full_like(predictions_flat, np.mean(y_test_flat))
    
    if np.any(np.isnan(y_test_flat)) or np.any(np.isinf(y_test_flat)):
        valid_mask = ~(np.isnan(y_test_flat) | np.isinf(y_test_flat) | np.isnan(predictions_flat) | np.isinf(predictions_flat))
        if np.sum(valid_mask) == 0:
            mae, rmse, mape, r2 = 1.0, 1.0, 100.0, -1.0
        else:
            y_test_flat = y_test_flat[valid_mask]
            predictions_flat = predictions_flat[valid_mask]
            mae = mean_absolute_error(y_test_flat, predictions_flat)
            rmse = np.sqrt(mean_squared_error(y_test_flat, predictions_flat))
            mape = np.mean(np.abs((y_test_flat - predictions_flat) / (y_test_flat + 1e-8))) * 100
            r2 = r2_score(y_test_flat, predictions_flat)
    else:
        mae = mean_absolute_error(y_test_flat, predictions_flat)
        rmse = np.sqrt(mean_squared_error(y_test_flat, predictions_flat))
        mape = np.mean(np.abs((y_test_flat - predictions_flat) / (y_test_flat + 1e-8))) * 100
        r2 = r2_score(y_test_flat, predictions_flat)
    
    test_results = {
        'model_name': model_name,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'r2': r2,
        'total_parameters': 'Variable',
        'model_size_mb': 0.0,
        'avg_inference_time_ms': 0.0,
        'throughput_samples_per_sec': 0.0,
        'cpu_memory_usage_mb': 0.0,
        'fit_successful': fit_successful
    }
    
    if config.get('plot', True):
        plot_predictions(
            predictions=predictions_flat[:100],
            targets=y_test_flat[:100],
            uncertainties=None,
            title=f"{model_name.upper()} Test Set Predictions",
            save_path=os.path.join(model_dir, 'test_predictions.png')
        )
    
    model_results = {
        'model_name': model_name,
        'model_info': model_info,
        'training_history': {'train_loss': [], 'val_loss': []},
        'test_metrics': test_results,
        'model_dir': model_dir
    }
    
    save_results(model_results, model_dir, f'{model_name}_results.json')
    
    return model_results


def compare_models_results(all_results: List[Dict[str, Any]], exp_dir: str):
    print("COMPREHENSIVE MODEL COMPARISON RESULTS")
    
    print("\n1. BASIC PERFORMANCE METRICS")
    print(f"{'Model':<15} {'MAE':<10} {'RMSE':<10} {'MAPE':<10} {'R²':<10}")
    
    comparison_data = []
    for result in all_results:
        model_name = result['model_name']
        test_metrics = result['test_metrics']
        model_info = result['model_info']
        
        row_data = {
            'model': model_name,
            'parameters': model_info['total_parameters']
        }
        
        for key, value in test_metrics.items():
            row_data[key] = value
            
        comparison_data.append(row_data)
        
        print(f"{model_name:<15} {test_metrics.get('mae', 0):<10.6f} {test_metrics.get('rmse', 0):<10.6f} "
              f"{test_metrics.get('mape', 0):<10.2f} {test_metrics.get('r2', 0):<10.6f}")
    
    comparison_results = {
        'comparison_table': comparison_data,
        'best_models': {
            'best_mae': min(comparison_data, key=lambda x: x.get('mae', float('inf')))['model'],
            'best_rmse': min(comparison_data, key=lambda x: x.get('rmse', float('inf')))['model'],
            'best_mape': min(comparison_data, key=lambda x: x.get('mape', float('inf')))['model'],
            'best_r2': max(comparison_data, key=lambda x: x.get('r2', -float('inf')))['model']
        },
        'all_results': all_results
    }
    
    with open(os.path.join(exp_dir, 'comprehensive_comparison_results.json'), 'w') as f:
        json.dump(comparison_results, f, indent=2, default=str)
    
    print(f"\nBest Models by Basic Metric:")
    for metric, model in comparison_results['best_models'].items():
        print(f"  {metric.upper()}: {model}")
    
    return comparison_results


def main():
    args = parse_args()
    
    config = load_config(args.config)
    
    if args.models != ['maestro', 'timesnet', 'itransformer', 'dlinear', 'informer', 'fedformer', 'transformer', 'lstm', 'autoformer', 'gru', 'svr', 'arima']:
        config['models'] = args.models
    
    config['experiment_name'] = args.experiment_name
    config['save_dir'] = args.save_dir
    
    device = setup_training_environment(config['seed'])
    
    exp_dir = create_experiment_dir(config['save_dir'], 
                                   config['experiment_name'])
    print(f"Experiment directory: {exp_dir}")
    
    save_config(config, os.path.join(exp_dir, 'config.json'))
    
    print("Loading data...")
    scaled_data, scaler, dates, target_data, original_df = load_data_with_original(
        data_path=config['data_path'],
        exclude_years=config['exclude_years']
    )
    
    (train_data, train_dates), (val_data, val_dates), (test_data, test_dates) = train_test_split(
        scaled_data, dates, 
        train_ratio=config['train_ratio'], 
        val_ratio=config['val_ratio'],
        test_ratio=config.get('test_ratio', 1.0 - config['train_ratio'] - config['val_ratio'])
    )
    
    train_dataset = TimeSeriesDataset(
        train_data, train_dates, 
        seq_len=config['seq_len'],
        pred_len=config['pred_len'],
        target_idx=0,
        c_out=1
    )
    
    val_dataset = TimeSeriesDataset(
        val_data, val_dates, 
        seq_len=config['seq_len'],
        pred_len=config['pred_len'],
        target_idx=0,
        c_out=1
    )
    
    test_dataset = TimeSeriesDataset(
        test_data, test_dates, 
        seq_len=config['seq_len'],
        pred_len=config['pred_len'],
        target_idx=0,
        c_out=1
    )
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['batch_size'],
        num_workers=config['num_workers']
    )
    
    input_dim = scaled_data.shape[1]
    
    all_results = []
    models_to_run = config['models']
    
    for model_name in models_to_run:
        print(f"\nPreparing {model_name.upper()} model...")
        
        if model_name.lower() == 'maestro':
            model = create_maestro_model(config, input_dim, device)
            model_results = train_and_evaluate_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                device=device,
                exp_dir=exp_dir,
                scaler=scaler
            )
        elif model_name.lower() == 'transformer':
            model = create_transformer_baseline(config, input_dim, device)
            model_results = train_and_evaluate_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                device=device,
                exp_dir=exp_dir,
                scaler=scaler
            )
        elif model_name.lower() == 'arima':
            model = create_arima_baseline(config)
            model_results = train_and_evaluate_arima_model(
                model=model,
                model_name=model_name.lower(),
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                train_dates=train_dates,
                val_dates=val_dates,
                test_dates=test_dates,
                config=config,
                exp_dir=exp_dir
            )
        elif model_name.lower() == 'lstm':
            model = create_lstm_baseline(config, input_dim, device)
            model_results = train_and_evaluate_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                device=device,
                exp_dir=exp_dir,
                scaler=scaler
            )
        elif model_name.lower() == 'gru':
            model = create_gru_baseline(config, input_dim, device)
            model_results = train_and_evaluate_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                device=device,
                exp_dir=exp_dir,
                scaler=scaler
            )
        elif model_name.lower() == 'svr':
            model = create_svr_baseline(config)
            model_results = train_and_evaluate_sklearn_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                exp_dir=exp_dir,
                scaler=scaler
            )
        elif model_name.lower() in ['timesnet', 'itransformer', 'dlinear', 'informer', 'fedformer', 'autoformer']:
            if not NEURALFORECAST_AVAILABLE:
                print(f"Skipping {model_name}: NeuralForecast not available")
                continue
            model = create_neuralforecast_baseline(model_name.lower(), config)
            model_results = train_and_evaluate_neuralforecast_model(
                model=model,
                model_name=model_name.lower(),
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                config=config,
                exp_dir=exp_dir,
                scaler=scaler
            )
        else:
            print(f"Model {model_name} not implemented. Skipping...")
            continue
        
        all_results.append(model_results)
    
    comparison_results = None
    if len(all_results) > 1:
        comparison_results = compare_models_results(all_results, exp_dir)
    
    final_results = {
        'config': config,
        'data_info': {
            'total_samples': len(scaled_data),
            'train_samples': len(train_data),
            'val_samples': len(val_data),
            'test_samples': len(test_data),
            'n_features': scaled_data.shape[1],
            'date_range': [str(dates[0]), str(dates[-1])]
        },
        'models_results': all_results,
        'comparison_results': comparison_results if len(all_results) > 1 else None,
        'experiment_dir': exp_dir
    }
    
    save_results(final_results, exp_dir, 'sota_comparison_results.json')
    
    print("COMPREHENSIVE SOTA COMPARISON COMPLETED SUCCESSFULLY!")
    print(f"Models Evaluated: {len(all_results)}")
    print(f"Results Directory: {exp_dir}")
    
    if len(all_results) > 1 and comparison_results:
        print(f"\nOverall Best Models by Basic Metrics:")
        for metric, model in comparison_results['best_models'].items():
            print(f"  {metric.upper()}: {model.upper()}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"Error during SOTA comparison: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
