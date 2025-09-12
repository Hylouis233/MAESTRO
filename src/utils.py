import os
import time
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score, max_error, median_absolute_error
)
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
from .data_loader import load_data_with_original
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import psutil
import gc
warnings.filterwarnings('ignore')


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, 
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights and self.best_weights:
                    model.load_state_dict(self.best_weights)
                return True
            return False


class MetricsTracker:
    def __init__(self, pred_len: int = 1):
        self.predictions = []
        self.targets = []
        self.losses = []
        self.pred_len = pred_len
        self.training_times = []
        self.inference_times = []
        self.memory_usage = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, loss: float = None):
        if isinstance(pred, torch.Tensor):
            pred_np = pred.detach().cpu().numpy()
        elif isinstance(pred, np.ndarray):
            pred_np = pred
        else:
            pred_np = np.array(pred)
        
        if isinstance(target, torch.Tensor):
            target_np = target.detach().cpu().numpy()
        elif isinstance(target, np.ndarray):
            target_np = target
        else:
            target_np = np.array(target)
        
        if len(pred_np.shape) > 2:
            pred_np = pred_np.reshape(pred_np.shape[0], -1)
        
        if len(target_np.shape) > 2:
            target_np = target_np.reshape(target_np.shape[0], -1)
        
        if pred_np.shape != target_np.shape:
            min_size = min(pred_np.size, target_np.size)
            pred_np = pred_np.flatten()[:min_size]
            target_np = target_np.flatten()[:min_size]
        
        self.predictions.extend(pred_np.flatten())
        self.targets.extend(target_np.flatten())
        
        if loss is not None:
            self.losses.append(loss)

    def get_avg_loss(self):
        if not self.losses:
            return 0.0
        
        valid_losses = [loss for loss in self.losses if np.isfinite(loss)]
        
        if not valid_losses:
            return 0.0
        
        return sum(valid_losses) / len(valid_losses)
    
    def compute_metrics(self):
        if not self.predictions or not self.targets:
            return {'mae': 0.0, 'rmse': 0.0, 'mse': 0.0, 'mape': 0.0, 'r2': 0.0, 'loss': 0.0}
        
        pred_array = np.array(self.predictions)
        target_array = np.array(self.targets)
        
        if pred_array.shape != target_array.shape:
            min_len = min(len(pred_array), len(target_array))
            pred_array = pred_array[:min_len]
            target_array = target_array[:min_len]
        
        valid_mask = ~(np.isnan(pred_array) | np.isnan(target_array))
        
        if not valid_mask.any():
            return {'mae': float('inf'), 'rmse': float('inf'), 'mse': float('inf'), 'mape': float('inf'), 'r2': -1.0, 'loss': self.get_avg_loss()}
        
        pred_valid = pred_array[valid_mask]
        target_valid = target_array[valid_mask]
        
        mae = np.mean(np.abs(pred_valid - target_valid))
        mse = np.mean((pred_valid - target_valid) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100
        
        ss_res = np.sum((target_valid - pred_valid) ** 2)
        ss_tot = np.sum((target_valid - np.mean(target_valid)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2': float(r2),
            'loss': self.get_avg_loss()
        }
    
    def add_efficiency_metrics(self, training_time: float = None, inference_time: float = None, memory_usage: float = None):
        if training_time is not None:
            self.training_times.append(training_time)
        if inference_time is not None:
            self.inference_times.append(inference_time)
        if memory_usage is not None:
            self.memory_usage.append(memory_usage)
    
    def compute_comprehensive_metrics(self):
        if not self.predictions or not self.targets:
            return self._get_empty_comprehensive_metrics()
        
        pred_array = np.array(self.predictions)
        target_array = np.array(self.targets)
        
        if pred_array.shape != target_array.shape:
            min_len = min(len(pred_array), len(target_array))
            pred_array = pred_array[:min_len]
            target_array = target_array[:min_len]
        
        valid_mask = ~(np.isnan(pred_array) | np.isnan(target_array))
        
        if not valid_mask.any():
            return self._get_empty_comprehensive_metrics()
        
        pred_valid = pred_array[valid_mask]
        target_valid = target_array[valid_mask]
        
        mae = mean_absolute_error(target_valid, pred_valid)
        mse = mean_squared_error(target_valid, pred_valid)
        rmse = np.sqrt(mse)
        r2 = r2_score(target_valid, pred_valid)
        
        mape = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100
        
        explained_var = explained_variance_score(target_valid, pred_valid)
        adjusted_r2 = 1 - (1 - r2) * (len(target_valid) - 1) / (len(target_valid) - 1 - 1)
        
        residuals = target_valid - pred_valid
        max_err = max_error(target_valid, pred_valid)
        median_ae = median_absolute_error(target_valid, pred_valid)
        
        pearson_corr, pearson_p = pearsonr(target_valid, pred_valid)
        spearman_corr, spearman_p = spearmanr(target_valid, pred_valid)
        
        mean_error = np.mean(residuals)
        std_error = np.std(residuals)
        
        relative_rmse = rmse / (np.mean(target_valid) + 1e-8)
        relative_mae = mae / (np.mean(target_valid) + 1e-8)
        
        accuracy_within_5pct = np.mean(np.abs(residuals) <= 0.05 * np.abs(target_valid)) * 100
        accuracy_within_10pct = np.mean(np.abs(residuals) <= 0.10 * np.abs(target_valid)) * 100
        
        if len(target_valid) > 1:
            target_direction = np.diff(target_valid) > 0
            pred_direction = np.diff(pred_valid) > 0
            direction_accuracy = np.mean(target_direction == pred_direction) * 100
        else:
            direction_accuracy = 0.0
        
        prediction_variance = np.var(pred_valid)
        target_variance = np.var(target_valid)
        variance_ratio = prediction_variance / (target_variance + 1e-8)
        
        q25_error = np.percentile(np.abs(residuals), 25)
        q75_error = np.percentile(np.abs(residuals), 75)
        iqr_error = q75_error - q25_error
        
        nrmse_range = rmse / (np.max(target_valid) - np.min(target_valid) + 1e-8)
        nrmse_mean = rmse / (np.mean(target_valid) + 1e-8)
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2': float(r2),
            'explained_variance': float(explained_var),
            'adjusted_r2': float(adjusted_r2),
            'max_error': float(max_err),
            'median_absolute_error': float(median_ae),
            'mean_error': float(mean_error),
            'std_error': float(std_error),
            'pearson_correlation': float(pearson_corr),
            'pearson_p_value': float(pearson_p),
            'spearman_correlation': float(spearman_corr),
            'spearman_p_value': float(spearman_p),
            'relative_rmse': float(relative_rmse),
            'relative_mae': float(relative_mae),
            'nrmse_range': float(nrmse_range),
            'nrmse_mean': float(nrmse_mean),
            'accuracy_within_5pct': float(accuracy_within_5pct),
            'accuracy_within_10pct': float(accuracy_within_10pct),
            'direction_accuracy': float(direction_accuracy),
            'prediction_variance': float(prediction_variance),
            'target_variance': float(target_variance),
            'variance_ratio': float(variance_ratio),
            'q25_error': float(q25_error),
            'q75_error': float(q75_error),
            'iqr_error': float(iqr_error),
            'loss': self.get_avg_loss(),
            'avg_training_time': float(np.mean(self.training_times)) if self.training_times else 0.0,
            'avg_inference_time': float(np.mean(self.inference_times)) if self.inference_times else 0.0,
            'avg_memory_usage': float(np.mean(self.memory_usage)) if self.memory_usage else 0.0,
            'total_training_time': float(np.sum(self.training_times)) if self.training_times else 0.0
        }
    
    def _get_empty_comprehensive_metrics(self):
        return {
            'mae': float('inf'),
            'mse': float('inf'),
            'rmse': float('inf'),
            'mape': float('inf'),
            'r2': -1.0,
            'explained_variance': 0.0,
            'adjusted_r2': -1.0,
            'max_error': float('inf'),
            'median_absolute_error': float('inf'),
            'mean_error': 0.0,
            'std_error': float('inf'),
            'pearson_correlation': 0.0,
            'pearson_p_value': 1.0,
            'spearman_correlation': 0.0,
            'spearman_p_value': 1.0,
            'relative_rmse': float('inf'),
            'relative_mae': float('inf'),
            'nrmse_range': float('inf'),
            'nrmse_mean': float('inf'),
            'accuracy_within_5pct': 0.0,
            'accuracy_within_10pct': 0.0,
            'direction_accuracy': 0.0,
            'prediction_variance': 0.0,
            'target_variance': 0.0,
            'variance_ratio': 0.0,
            'q25_error': float('inf'),
            'q75_error': float('inf'),
            'iqr_error': float('inf'),
            'loss': self.get_avg_loss()
        }


def setup_training_environment(seed: int = 42) -> torch.device:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def train_epoch(model: nn.Module, 
                dataloader: DataLoader, 
                criterion: nn.Module, 
                optimizer: optim.Optimizer, 
                device: torch.device,
                max_grad_norm: float = 1.0) -> Dict[str, float]:
    model.train()
    metrics_tracker = MetricsTracker()
    progress_bar = tqdm(dataloader, desc='Training', leave=False)
    
    for batch_idx, (x, y, _) in enumerate(progress_bar):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        try:
            outputs = model(x)

            pred = None
            uncertainty = None
            if isinstance(outputs, tuple):
                pred, uncertainty = outputs
            else:
                if hasattr(outputs, 'shape') and outputs.shape[-1] == y.shape[-1] * 2:
                    pred = outputs[..., :y.shape[-1]]
                    uncertainty = outputs[..., y.shape[-1]:]
                else:
                    pred = outputs

            loss = criterion(pred, y)
            if uncertainty is not None:
                loss = loss + 0.1 * torch.mean(uncertainty)

            loss.backward()

            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            with torch.no_grad():
                metrics_tracker.update(pred, y, loss.item())

            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    return metrics_tracker.compute_metrics()


def validate_epoch(model: nn.Module, 
                  dataloader: DataLoader, 
                  criterion: nn.Module, 
                  device: torch.device) -> Dict[str, float]:
    model.eval()
    metrics_tracker = MetricsTracker()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch_idx, (x, y, dates) in enumerate(tqdm(dataloader, desc="Validation")):
            try:
                x, y = x.to(device), y.to(device)
                
                pred = model(x)
                
                if isinstance(pred, tuple):
                    pred = pred[0]
                
                if pred.shape != y.shape:
                    if len(pred.shape) == 3 and len(y.shape) == 2:
                        pred = pred.squeeze(-1)
                    elif pred.size(-1) != y.size(-1):
                        pred = pred[..., :y.size(-1)]
                
                loss = criterion(pred, y)
                total_loss += loss.item()
                
                metrics_tracker.update(pred, y, loss.item())
                
            except Exception as e:
                print(f"Error in validation batch {batch_idx}: {str(e)}")
                continue
    
    avg_loss = total_loss / len(dataloader)
    metrics = metrics_tracker.compute_metrics()
    metrics['loss'] = avg_loss
    
    return metrics


def test_model(model: nn.Module, 
               dataloader: DataLoader, 
               criterion: nn.Module, 
               device: torch.device,
               return_predictions: bool = True) -> Dict[str, Any]:
    model.eval()
    metrics_tracker = MetricsTracker()
    
    if len(dataloader) == 0:
        return {
            'metrics': {'mae': 0.0, 'rmse': 0.0, 'mape': 0.0, 'r2': 0.0, 'loss': 0.0},
            'n_samples': 0,
            'predictions': np.array([]),
            'targets': np.array([])
        }
    
    all_predictions = []
    all_targets = []
    all_uncertainties = []
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc='Testing', leave=False)
        
        for batch_idx, (x, y, _) in enumerate(progress_bar):
            x, y = x.to(device), y.to(device)
            try:
                outputs = model(x)
                
                if isinstance(outputs, tuple):
                    pred, uncertainty = outputs
                    loss = criterion(pred, y)
                    all_uncertainties.append(uncertainty.detach().cpu().numpy())
                else:
                    pred = outputs
                    loss = criterion(pred, y)
                
                if return_predictions:
                    pred_np = pred.detach().cpu().numpy()
                    y_np = y.detach().cpu().numpy()
                    all_predictions.append(pred_np)
                    all_targets.append(y_np)
                
                metrics_tracker.update(pred, y, loss.item())
                
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            except Exception as e:
                print(f"Error in test batch {batch_idx}: {e}")
                continue
    
    results = {
        'metrics': metrics_tracker.compute_metrics(),
        'n_samples': len(metrics_tracker.predictions)
    }
    
    if return_predictions:
        results['predictions'] = np.concatenate(all_predictions, axis=0) if all_predictions else np.array([])
        results['targets'] = np.concatenate(all_targets, axis=0) if all_targets else np.array([])
        
        if all_uncertainties:
            results['uncertainties'] = np.concatenate(all_uncertainties, axis=0)
    
    return results


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                config: Dict[str, Any],
                device: torch.device,
                save_dir: str) -> Dict[str, List[float]]:
    criterion = getattr(nn, config.get('loss_function', 'MSELoss'))()
    optimizer_class = getattr(optim, config.get('optimizer', 'Adam'))
    optimizer = optimizer_class(model.parameters(), lr=config.get('learning_rate', 0.001))
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    early_stopping = EarlyStopping(
        patience=config.get('early_stopping_patience', 20),
        min_delta=config.get('early_stopping_min_delta', 1e-6)
    )
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': []
    }
    
    best_val_loss = float('inf')
    epochs = config.get('epochs', 100)
    
    print(f"Training for {epochs} epochs...")
    
    for epoch in range(epochs):
        start_time = time.time()
        
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        val_loss = val_metrics.get('loss', None)
        if val_loss is None:
            val_loss = float('inf')
        scheduler.step(val_loss)
        
        train_loss = train_metrics.get('loss', float('inf'))
        val_loss_record = val_metrics.get('loss', float('inf'))
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss_record)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} ({epoch_time:.2f}s)")
        print(f"  Train - Loss: {train_loss:.6f}, R²: {train_metrics.get('r2', 0):.4f}")
        print(f"  Val   - Loss: {val_loss_record:.6f}, R²: {val_metrics.get('r2', 0):.4f}")
        
        if val_loss_record < best_val_loss:
            best_val_loss = val_loss_record
            save_model(model, os.path.join(save_dir, 'best_model.pth'))
        
        if early_stopping(val_loss_record, model):
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        print()
    
    return history


def compute_efficiency_metrics(model: nn.Module, 
                              dataloader: DataLoader, 
                              device: torch.device,
                              num_runs: int = 10) -> Dict[str, float]:
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    process = psutil.Process()
    memory_before = process.memory_info().rss / 1024 / 1024
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gpu_memory_before = torch.cuda.memory_allocated(device) / 1024 / 1024
    else:
        gpu_memory_before = 0
    
    inference_times = []
    batch_sizes = []
    
    with torch.no_grad():
        for run in range(num_runs):
            for batch_idx, (x, y, _) in enumerate(dataloader):
                if batch_idx >= 5:
                    break
                    
                x = x.to(device)
                batch_sizes.append(x.size(0))
                
                if run == 0 and batch_idx == 0:
                    for _ in range(3):
                        _ = model(x)
                
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                start_time = time.time()
                
                outputs = model(x)
                
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
    
    memory_after = process.memory_info().rss / 1024 / 1024
    
    if torch.cuda.is_available():
        gpu_memory_after = torch.cuda.memory_allocated(device) / 1024 / 1024
        gpu_memory_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
    else:
        gpu_memory_after = 0
        gpu_memory_peak = 0
    
    avg_inference_time = np.mean(inference_times) if inference_times else 0
    std_inference_time = np.std(inference_times) if inference_times else 0
    avg_batch_size = np.mean(batch_sizes) if batch_sizes else 1
    
    throughput = avg_batch_size / avg_inference_time if avg_inference_time > 0 else 0
    
    memory_per_param = (memory_after - memory_before) / total_params if total_params > 0 else 0
    
    model_size_mb = total_params * 4 / 1024 / 1024
    
    return {
        'total_parameters': int(total_params),
        'trainable_parameters': int(trainable_params),
        'model_size_mb': float(model_size_mb),
        'avg_inference_time_ms': float(avg_inference_time * 1000),
        'std_inference_time_ms': float(std_inference_time * 1000),
        'throughput_samples_per_sec': float(throughput),
        'cpu_memory_usage_mb': float(memory_after - memory_before),
        'gpu_memory_usage_mb': float(gpu_memory_after - gpu_memory_before),
        'gpu_memory_peak_mb': float(gpu_memory_peak),
        'memory_per_parameter_bytes': float(memory_per_param * 1024 * 1024),
        'flops_estimate': estimate_model_flops(model, next(iter(dataloader))[0][:1].to(device))
    }


def estimate_model_flops(model: nn.Module, sample_input: torch.Tensor) -> float:
    try:
        total_params = sum(p.numel() for p in model.parameters())
        input_size = sample_input.numel()
        estimated_flops = 2 * total_params * input_size
        return float(estimated_flops)
    except Exception as e:
        print(f"Error estimating FLOPs: {e}")
        return 0.0


def measure_training_efficiency(model: nn.Module,
                              train_loader: DataLoader,
                              criterion: nn.Module,
                              optimizer: torch.optim.Optimizer,
                              device: torch.device,
                              num_epochs: int = 1) -> Dict[str, float]:
    model.train()
    
    process = psutil.Process()
    memory_before = process.memory_info().rss / 1024 / 1024
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gpu_memory_before = torch.cuda.memory_allocated(device) / 1024 / 1024
    
    epoch_times = []
    batch_times = []
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        for batch_idx, (x, y, _) in enumerate(train_loader):
            if batch_idx >= 10:
                break
                
            batch_start = time.time()
            
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)
            
            if isinstance(outputs, tuple):
                pred = outputs[0]
            else:
                pred = outputs
            
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            
            batch_end = time.time()
            batch_times.append(batch_end - batch_start)
        
        epoch_end = time.time()
        epoch_times.append(epoch_end - epoch_start)
    
    memory_after = process.memory_info().rss / 1024 / 1024
    
    if torch.cuda.is_available():
        gpu_memory_after = torch.cuda.memory_allocated(device) / 1024 / 1024
        gpu_memory_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024
    else:
        gpu_memory_after = 0
        gpu_memory_peak = 0
    
    avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
    avg_batch_time = np.mean(batch_times) if batch_times else 0
    
    return {
        'avg_epoch_time_sec': float(avg_epoch_time),
        'avg_batch_time_ms': float(avg_batch_time * 1000),
        'training_memory_usage_mb': float(memory_after - memory_before),
        'training_gpu_memory_mb': float(gpu_memory_after - gpu_memory_before) if torch.cuda.is_available() else 0,
        'training_gpu_peak_mb': float(gpu_memory_peak) if torch.cuda.is_available() else 0,
        'batches_per_second': float(1.0 / avg_batch_time) if avg_batch_time > 0 else 0
    }


def save_model(model: nn.Module, filepath: str, additional_info: Dict = None):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_info': model.get_model_info() if hasattr(model, 'get_model_info') else {},
        'additional_info': additional_info or {}
    }
    
    torch.save(checkpoint, filepath)


def load_model(model: nn.Module, filepath: str) -> Dict:
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return checkpoint.get('additional_info', {})


def plot_training_history(history: Dict[str, List[float]], save_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training History', fontsize=16)
    
    axes[0, 0].plot(history['train_loss'], label='Training Loss', alpha=0.8)
    axes[0, 0].plot(history['val_loss'], label='Validation Loss', alpha=0.8)
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    train_mse = [m.get('mse', 0) for m in history.get('train_metrics', [])]
    val_mse = [m.get('mse', 0) for m in history.get('val_metrics', [])]
    
    if train_mse and val_mse:
        axes[0, 1].plot(train_mse, label='Training MSE', alpha=0.8)
        axes[0, 1].plot(val_mse, label='Validation MSE', alpha=0.8)
        axes[0, 1].set_title('MSE Curves')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MSE')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    train_r2 = [m.get('r2', 0) for m in history.get('train_metrics', [])]
    val_r2 = [m.get('r2', 0) for m in history.get('val_metrics', [])]
    
    if train_r2 and val_r2:
        axes[1, 0].plot(train_r2, label='Training R²', alpha=0.8)
        axes[1, 0].plot(val_r2, label='Validation R²', alpha=0.8)
        axes[1, 0].set_title('R² Score Curves')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    train_mae = [m.get('mae', 0) for m in history.get('train_metrics', [])]
    val_mae = [m.get('mae', 0) for m in history.get('val_metrics', [])]
    
    if train_mae and val_mae:
        axes[1, 1].plot(train_mae, label='Training MAE', alpha=0.8)
        axes[1, 1].plot(val_mae, label='Validation MAE', alpha=0.8)
        axes[1, 1].set_title('MAE Curves')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('MAE')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_predictions(predictions: np.ndarray, 
                    targets: np.ndarray, 
                    dates: Optional[np.ndarray] = None,
                    uncertainties: Optional[np.ndarray] = None,
                    title: str = "Prediction Results",
                    save_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    if dates is not None and len(dates) >= len(pred_flat):
        x_axis = dates[:len(pred_flat)]
        axes[0, 0].plot(x_axis, target_flat, label='True', alpha=0.8, linewidth=1)
        axes[0, 0].plot(x_axis, pred_flat, label='Predicted', alpha=0.8, linewidth=1)
        
        if uncertainties is not None:
            unc_flat = uncertainties.flatten()[:len(pred_flat)]
            axes[0, 0].fill_between(x_axis, 
                                   pred_flat - unc_flat, 
                                   pred_flat + unc_flat, 
                                   alpha=0.3, label='Uncertainty')
        
        axes[0, 0].set_xlabel('Date')
    else:
        x_axis = range(len(pred_flat))
        axes[0, 0].plot(x_axis, target_flat, label='True', alpha=0.8, linewidth=1)
        axes[0, 0].plot(x_axis, pred_flat, label='Predicted', alpha=0.8, linewidth=1)
        axes[0, 0].set_xlabel('Sample')
    
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].set_title('Time Series Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(target_flat, pred_flat, alpha=0.6, s=20)
    
    min_val = min(target_flat.min(), pred_flat.min())
    max_val = max(target_flat.max(), pred_flat.max())
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    axes[0, 1].set_xlabel('True Values')
    axes[0, 1].set_ylabel('Predicted Values')
    axes[0, 1].set_title('Prediction vs Truth')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    try:
        r2 = r2_score(target_flat, pred_flat)
        axes[0, 1].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0, 1].transAxes,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    except:
        pass
    
    residuals = pred_flat - target_flat
    axes[1, 0].scatter(target_flat, residuals, alpha=0.6, s=20)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1, 0].set_xlabel('True Values')
    axes[1, 0].set_ylabel('Residuals')
    axes[1, 0].set_title('Residuals Plot')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Residuals')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def save_results(results: Dict[str, Any], save_dir: str, filename: str = 'results.json'):
    os.makedirs(save_dir, exist_ok=True)
    
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert_numpy(results)
    
    save_path = os.path.join(save_dir, filename)
    with open(save_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)


def load_results(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r') as f:
        return json.load(f)


def plot_multi_model_predictions(models_data: Dict[str, Dict], 
                                target_data: np.ndarray,
                                dates: Optional[np.ndarray] = None,
                                train_size: Optional[int] = None,
                                title: str = "Multi-Model Prediction Comparison",
                                save_path: Optional[str] = None,
                                figsize: tuple = (20, 16)):
    if not models_data:
        return
        
    if len(target_data) == 0:
        return
    
    n_models = len(models_data)
    
    if n_models <= 4:
        nrows, ncols = 2, 2
    elif n_models <= 6:
        nrows, ncols = 2, 3
    elif n_models <= 9:
        nrows, ncols = 3, 3
    elif n_models <= 12:
        nrows, ncols = 3, 4
    else:
        nrows, ncols = 4, 4
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    fig.suptitle(title, fontsize=20, fontweight='bold', y=0.98)
    
    if n_models == 1:
        axes = [axes]
    elif nrows == 1 or ncols == 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    else:
        axes = axes.flatten()
    
    if not isinstance(axes, (list, np.ndarray)):
        axes = [axes]
    
    if dates is not None and len(dates) >= len(target_data):
        x_axis = dates[:len(target_data)]
        xlabel = 'Date'
        date_rotation = 45
    else:
        x_axis = np.arange(len(target_data))
        xlabel = 'Time Step'
        date_rotation = 0
    
    colors = {
        'target': '#2E4057',
        'fitted': '#048A81',
        'predicted': '#FF6B35',
        'split_line': '#FF0000'
    }
    
    model_names = list(models_data.keys())
    
    for idx, model_name in enumerate(model_names):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        model_data = models_data[model_name]
        
        try:
            predictions = model_data.get('predictions', np.array([]))
            fitted = model_data.get('fitted', np.array([]))
            r2_score_val = model_data.get('r2', 0.0)
            
            if not isinstance(predictions, np.ndarray):
                predictions = np.array(predictions) if predictions else np.array([])
            if not isinstance(fitted, np.ndarray):
                fitted = np.array(fitted) if fitted else np.array([])
                
        except Exception as e:
            print(f"Error processing data for model {model_name}: {e}")
            continue
        
        try:
            ax.plot(x_axis, target_data, color=colors['target'], 
                    linewidth=2, label='Original Data', alpha=0.8)
        except Exception as e:
            print(f"Error plotting target data for {model_name}: {e}")
            continue
        
        if len(fitted) > 0 and train_size is not None:
            try:
                fitted_end = min(len(fitted), train_size, len(x_axis))
                fitted_x = x_axis[:fitted_end]
                fitted_y = fitted[:fitted_end]
                
                if len(fitted_x) > 0 and len(fitted_y) > 0:
                    ax.plot(fitted_x, fitted_y, color=colors['fitted'], 
                            linewidth=2, label='Fitted Data', alpha=0.9)
            except Exception as e:
                print(f"Error plotting fitted data for {model_name}: {e}")
        
        if len(predictions) > 0 and train_size is not None:
            try:
                pred_start_idx = min(train_size, len(x_axis))
                pred_end_idx = min(pred_start_idx + len(predictions), len(x_axis))
                
                if pred_start_idx < pred_end_idx:
                    pred_x = x_axis[pred_start_idx:pred_end_idx]
                    pred_y = predictions[:len(pred_x)]
                    
                    if len(pred_x) > 0 and len(pred_y) > 0:
                        ax.plot(pred_x, pred_y, color=colors['predicted'], 
                                linewidth=2, label='Predicted Data', alpha=0.9)
            except Exception as e:
                print(f"Error plotting predictions for {model_name}: {e}")
        
        if train_size is not None and train_size < len(x_axis):
            try:
                split_x = x_axis[train_size]
                ax.axvline(x=split_x, color=colors['split_line'], 
                          linestyle='--', linewidth=2, alpha=0.7)
            except Exception as e:
                print(f"Error adding split line for {model_name}: {e}")
        
        try:
            ax.set_title(f'{model_name}', fontsize=14, fontweight='bold', pad=10)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel('Flu Positive Rate', fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right', fontsize=9)
            
            ax.text(0.02, 0.98, f'R² = {r2_score_val:.4f}', 
                    transform=ax.transAxes, fontsize=12, fontweight='bold',
                    verticalalignment='top', horizontalalignment='left',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                             edgecolor='gray', alpha=0.9))
            
            if dates is not None and date_rotation > 0:
                ax.tick_params(axis='x', rotation=date_rotation)
                ax.locator_params(axis='x', nbins=6)
                
        except Exception as e:
            print(f"Error customizing subplot for {model_name}: {e}")
    
    try:
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)
    except Exception as e:
        print(f"Error hiding empty subplots: {e}")
    
    try:
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    except Exception as e:
        print(f"Error adjusting layout: {e}")
        plt.tight_layout()
    
    if save_path:
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
        except Exception as e:
            print(f"Error saving plot to {save_path}: {e}")
    
    try:
        plt.show()
    except Exception as e:
        print(f"Error showing plot: {e}")


def create_comprehensive_prediction_plots(results_dir: str = "results/reproduction",
                                        data_path: str = "data",
                                        save_dir: str = "results/predictions"):
    os.makedirs(save_dir, exist_ok=True)
    
    data_loader_module = None
    
    import_attempts = [
        lambda: __import__('src.data_loader', fromlist=['load_data_with_original']),
        lambda: __import__('data_loader'),
    ]
    
    for attempt in import_attempts:
        try:
            data_loader_module = attempt()
            load_data_with_original = getattr(data_loader_module, 'load_data_with_original')
            break
        except (ImportError, AttributeError) as e:
            continue
    
    if data_loader_module is None:
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            sys.path.insert(0, current_dir)
            sys.path.insert(0, parent_dir)
            
            import data_loader
            load_data_with_original = data_loader.load_data_with_original
        except Exception as e:
            print(f"Failed to import load_data_with_original: {e}")
            return
    
    try:
        scaled_data, scaler, dates, target_data, original_df = load_data_with_original(
            data_path=data_path,
            exclude_years=[2020, 2021, 2022]
        )
        print(f"Loaded data: {len(target_data)} samples")
    except Exception as e:
        print(f"Error loading original data: {e}")
        return
    
    result_files = []
    if os.path.exists(results_dir):
        for file in os.listdir(results_dir):
            if file.endswith('.json'):
                result_files.append(os.path.join(results_dir, file))
    
    if not result_files:
        print(f"No result files found in {results_dir}")
        return
    
    models_data = {}
    train_size = None
    
    for result_file in result_files:
        try:
            with open(result_file, 'r') as f:
                results = json.load(f)
            
            model_name = os.path.splitext(os.path.basename(result_file))[0]
            
            model_info = {
                'predictions': np.array(results.get('predictions', [])),
                'fitted': np.array(results.get('fitted_values', [])),
                'r2': results.get('test_metrics', {}).get('r2', 0.0)
            }
            
            models_data[model_name] = model_info
            
            if train_size is None and 'train_size' in results:
                train_size = results['train_size']
                
        except Exception as e:
            print(f"Error loading {result_file}: {e}")
            continue
    
    if not models_data:
        print("No valid model results found")
        return
    
    save_path = os.path.join(save_dir, "comprehensive_predictions.png")
    
    plot_multi_model_predictions(
        models_data=models_data,
        target_data=target_data,
        dates=dates,
        train_size=train_size,
        title="MAESTRO: Multi-Model Prediction Comparison",
        save_path=save_path,
        figsize=(20, 16)
    )