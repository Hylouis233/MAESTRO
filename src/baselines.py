import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import traceback
from typing import Optional, Tuple
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import warnings

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import Informer, DLinear, iTransformer, TimesNet, FEDformer, Autoformer
    NEURALFORECAST_AVAILABLE = True
except ImportError:
    NEURALFORECAST_AVAILABLE = False

warnings.filterwarnings('ignore')


class LSTMBaseline(nn.Module):
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 prediction_horizon: int = 1):
        super(LSTMBaseline, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim, prediction_horizon)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        last_hidden = self.dropout(last_hidden)
        output = self.fc(last_hidden)
        output = output.unsqueeze(-1)
        return output


class GRUBaseline(nn.Module):
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 prediction_horizon: int = 1):
        super(GRUBaseline, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim, prediction_horizon)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        gru_out, h_n = self.gru(x)
        last_hidden = h_n[-1]
        last_hidden = self.dropout(last_hidden)
        output = self.fc(last_hidden)
        output = output.unsqueeze(-1)
        return output


class TransformerBaseline(nn.Module):
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 prediction_horizon: int = 1):
        super(TransformerBaseline, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.prediction_horizon = prediction_horizon
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_projection = nn.Linear(hidden_dim, prediction_horizon)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        x = self.input_projection(x)
        x = self.pos_encoding(x)
        transformer_out = self.transformer(x)
        pooled = transformer_out[:, -1]
        pooled = self.dropout(pooled)
        output = self.output_projection(pooled)
        output = output.unsqueeze(-1)
        return output


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        pe = self.pe[:seq_len].transpose(0, 1)
        x = x + pe
        return self.dropout(x)


class ARIMABaseline:
    def __init__(self, order=(1, 1, 1)):
        self.order = order
        self.model = None
        self.scaler = StandardScaler()
        
    def fit(self, data):
        if len(data.shape) > 1:
            data = data.flatten()
        
        data_scaled = self.scaler.fit_transform(data.reshape(-1, 1)).flatten()
        
        try:
            self.model = ARIMA(data_scaled, order=self.order)
            self.model_fit = self.model.fit()
        except Exception as e:
            self.model = ARIMA(data_scaled, order=(1, 0, 0))
            self.model_fit = self.model.fit()
    
    def predict(self, steps=1):
        if self.model_fit is None:
            raise ValueError("Model not fitted yet")
        
        try:
            forecast = self.model_fit.forecast(steps=steps)
            
            if hasattr(forecast, 'values'):
                forecast = forecast.values
            forecast = np.asarray(forecast)
            
            forecast = self.scaler.inverse_transform(forecast.reshape(-1, 1)).flatten()
            return forecast
        except Exception as e:
             return np.full(steps, 0.0)


class SVRBaseline:
    def __init__(self, sequence_length=12, prediction_horizon=1, kernel='rbf', C=1.0, gamma='scale'):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.model = SVR(kernel=kernel, C=C, gamma=gamma)
        self.scaler = StandardScaler()

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X.reshape(X.shape[0], -1))

        if self.prediction_horizon == 1:
            y = y.ravel()
        elif self.prediction_horizon > 1:
            y = y[:, 0]

        self.model.fit(X_scaled, y)

    def predict(self, X):
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        elif len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)
        elif len(X.shape) == 2 and X.shape[0] == 1:
            X = X.reshape(1, -1)

        X_scaled = self.scaler.transform(X.reshape(X.shape[0], -1))
        predictions = self.model.predict(X_scaled)

        if self.prediction_horizon > 1:
            predictions = np.tile(predictions.reshape(-1, 1), (1, self.prediction_horizon))
        elif self.prediction_horizon == 1 and len(predictions.shape) == 1:
            predictions = predictions.reshape(-1, 1)

        return predictions


class NeuralForecastBaseline:
    def __init__(self, model_name: str, sequence_length: int = 12, prediction_horizon: int = 1, **model_kwargs):
        self.model_name = model_name.lower()
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.model_kwargs = model_kwargs
        self.scaler = StandardScaler()
        self.nf = None
        self.is_fitted = False
        
        self.default_params = {
            'informer': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'hidden_size': 128,
                'n_head': 4,
                'encoder_layers': 2,
                'decoder_layers': 1,
                'dropout': 0.1,
                'max_steps': 1000
            },
            'dlinear': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'max_steps': 1000
            },
            'itransformer': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'n_series': 1,
                'hidden_size': 128,
                'n_heads': 4,
                'e_layers': 2,
                'd_layers': 1,
                'dropout': 0.1,
                'max_steps': 1000
            },
            'timesnet': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'hidden_size': 128,
                'top_k': 5,
                'num_kernels': 6,
                'dropout': 0.1,
                'max_steps': 1000
            },
            'fedformer': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'hidden_size': 128,
                'encoder_layers': 2,
                'decoder_layers': 1,
                'dropout': 0.1,
                'max_steps': 1000
            },
            'autoformer': {
                'h': prediction_horizon,
                'input_size': sequence_length,
                'hidden_size': 128,
                'encoder_layers': 2,
                'decoder_layers': 1,
                'dropout': 0.1,
                'max_steps': 1000
            }
        }
        
    def _get_model_class(self):
        model_map = {
            'informer': Informer,
            'dlinear': DLinear,
            'itransformer': iTransformer,
            'timesnet': TimesNet,
            'fedformer': FEDformer,
            'autoformer': Autoformer
        }
        
        if self.model_name not in model_map:
            raise ValueError(f"Unsupported model: {self.model_name}. Available models: {list(model_map.keys())}")
        
        return model_map[self.model_name]
    
    def _prepare_data(self, X, y=None):
        import pandas as pd
        
        if len(X.shape) == 3:
            X = X[:, :, 0]
            if y is not None and len(y.shape) >= 2:
                y = y[..., 0]
                if len(y.shape) == 2:
                    y = y[:, -1]

        if len(X.shape) == 2:
            n_samples, seq_len = X.shape
            data_list = []
            base_date = pd.Timestamp('2020-01-01')
            
            for i in range(n_samples):
                for t in range(seq_len):
                    try:
                        timestamp = base_date + pd.Timedelta(hours=t)
                        data_list.append({
                            'unique_id': f'series_{i}',
                            'ds': timestamp,
                            'y': float(X[i, t])
                        })
                    except (OverflowError, ValueError) as e:
                        data_list.append({
                            'unique_id': f'series_{i}',
                            'ds': pd.Timestamp('2020-01-01') + pd.DateOffset(days=t % 365),
                            'y': float(X[i, t])
                        })
            
            df = pd.DataFrame(data_list)
            
            if y is not None:
                for i in range(n_samples):
                    if len(y.shape) == 1:
                        target_val = float(y[i])
                    else:
                        target_val = float(y[i, 0] if y.shape[1] == 1 else y[i, -1])
                    
                    try:
                        future_timestamp = base_date + pd.Timedelta(hours=seq_len)
                        data_list.append({
                            'unique_id': f'series_{i}',
                            'ds': future_timestamp,
                            'y': target_val
                        })
                    except (OverflowError, ValueError):
                        data_list.append({
                            'unique_id': f'series_{i}',
                            'ds': pd.Timestamp('2020-01-01') + pd.DateOffset(days=(seq_len % 365)),
                            'y': target_val
                        })
                
                df = pd.DataFrame(data_list)
        else:
            X_flat = X.flatten()
            data_list = []
            base_date = pd.Timestamp('2020-01-01')
            
            for t, val in enumerate(X_flat):
                try:
                    timestamp = base_date + pd.Timedelta(hours=t)
                    data_list.append({
                        'unique_id': 'series_0',
                        'ds': timestamp,
                        'y': float(val)
                    })
                except (OverflowError, ValueError):
                    data_list.append({
                        'unique_id': 'series_0',
                        'ds': base_date + pd.DateOffset(days=t % 365),
                        'y': float(val)
                    })
            
            df = pd.DataFrame(data_list)
            
            if y is not None:
                if hasattr(y, 'flatten'):
                    y_flat = y.flatten()
                else:
                    y_flat = [y] if not isinstance(y, (list, tuple)) else y
                
                for i, target_val in enumerate(y_flat):
                    try:
                        future_timestamp = base_date + pd.Timedelta(hours=len(X_flat) + i)
                        data_list.append({
                            'unique_id': 'series_0',
                            'ds': future_timestamp,
                            'y': float(target_val)
                        })
                    except (OverflowError, ValueError):
                        data_list.append({
                            'unique_id': 'series_0',
                            'ds': base_date + pd.DateOffset(days=(len(X_flat) + i) % 365),
                            'y': float(target_val)
                        })
                
                df = pd.DataFrame(data_list)
        
        return df
    
    def fit(self, X, y, val_X=None, val_y=None):
        print(f"Training {self.model_name}...")
        df = self._prepare_data(X, y)
        
        val_df = None
        if val_X is not None and val_y is not None:
            val_df = self._prepare_data(val_X, val_y)
        
        model_params = self.default_params.get(self.model_name, {}).copy()
        model_params.update(self.model_kwargs)
        
        early_stop_patience_steps = model_params.pop('early_stop_patience_steps', None)
        val_check_steps = model_params.pop('val_check_steps', None)
        enable_checkpointing = model_params.pop('enable_checkpointing', None)
        
        model_specific_params = {
            'informer': ['h', 'input_size', 'n_head', 'encoder_layers', 'decoder_layers', 'max_steps'],
            'dlinear': ['h', 'input_size', 'max_steps'],
            'itransformer': ['h', 'input_size', 'hidden_size', 'n_heads', 'e_layers', 'd_layers', 'n_series', 'max_steps'],
            'timesnet': ['h', 'input_size', 'hidden_size', 'n_head', 'max_steps'],
            'fedformer': ['h', 'input_size', 'n_head', 'encoder_layers', 'decoder_layers', 'max_steps'],
            'autoformer': ['h', 'input_size', 'n_head', 'encoder_layers', 'decoder_layers', 'max_steps']
        }
        
        for model_name in model_specific_params:
            if early_stop_patience_steps is not None:
                model_specific_params[model_name].extend(['early_stop_patience_steps', 'val_check_steps', 'enable_checkpointing'])
        
        allowed_params = model_specific_params.get(self.model_name, ['h', 'input_size'])
        clean_model_params = {k: v for k, v in model_params.items() if k in allowed_params}
        
        if early_stop_patience_steps is not None:
            clean_model_params['early_stop_patience_steps'] = early_stop_patience_steps
        if val_check_steps is not None:
            clean_model_params['val_check_steps'] = val_check_steps
        if enable_checkpointing is not None:
            clean_model_params['enable_checkpointing'] = enable_checkpointing
        
        if self.model_name == 'itransformer':
            n_unique_series = df['unique_id'].nunique()
            clean_model_params['n_series'] = n_unique_series
        
        model_class = self._get_model_class()
        
        try:
            trainer_kwargs = {}
            if early_stop_patience_steps is not None and val_df is not None:
                trainer_kwargs['early_stop_patience_steps'] = early_stop_patience_steps
            
            if val_check_steps is not None:
                trainer_kwargs['val_check_interval'] = val_check_steps
            
            if enable_checkpointing is not None:
                trainer_kwargs['enable_checkpointing'] = enable_checkpointing
            
            model_params_with_trainer = clean_model_params.copy()
            if trainer_kwargs:
                for key, value in trainer_kwargs.items():
                    model_params_with_trainer[key] = value
            
            model = model_class(**model_params_with_trainer)
            
            self.nf = NeuralForecast(
                models=[model],
                freq='D'
            )
            
            if val_df is not None:
                n_series = df['unique_id'].nunique()
                steps_per_series = len(df) // max(1, n_series)
                val_size = max(self.prediction_horizon, min(5, steps_per_series // 6))
                
                import pandas as pd
                combined_df = pd.concat([df, val_df], ignore_index=True)
                combined_df = combined_df.sort_values(['unique_id', 'ds']).reset_index(drop=True)
                
                self.nf.fit(combined_df, val_size=val_size)
            else:
                self.nf.fit(df)
            self.is_fitted = True
            
        except Exception as e:
            print(f"Error fitting {self.model_name}: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def predict(self, X):
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.model_name} is not fitted. Call fit() first.")
        
        try:
            df_test = self._prepare_data(X)
            forecasts = self.nf.predict(df_test)
            
            n_samples = X.shape[0]
            predictions = np.zeros((n_samples, self.prediction_horizon))
            
            series_ids = df_test['unique_id'].drop_duplicates().tolist()
            
            for i in range(min(n_samples, len(series_ids))):
                uid = series_ids[i]
                series_forecasts = forecasts[forecasts['unique_id'] == uid]
                if len(series_forecasts) > 0:
                    pred_cols = [col for col in series_forecasts.columns 
                                 if (self.model_name.upper() in col.upper()) and (col not in ['unique_id', 'ds'])]
                    if not pred_cols:
                        pred_cols = [col for col in series_forecasts.columns if col not in ['unique_id', 'ds']]
                    if pred_cols:
                        pred_values = series_forecasts[pred_cols[0]].values
                        predictions[i, :min(len(pred_values), self.prediction_horizon)] = pred_values[:self.prediction_horizon]
            
            return predictions
            
        except Exception as e:
            print(f"Error predicting with {self.model_name}: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def prepare_data_for_training(self, train_loader, val_loader=None):
        train_df = self._prepare_data_from_dataloader(train_loader, include_targets=True)
        
        val_df = None
        if val_loader is not None:
            val_df = self._prepare_data_from_dataloader(val_loader, include_targets=True)
        
        return train_df, val_df
    
    def fit_with_dataloader(self, train_loader, val_loader=None, scaler=None):
        X_train, y_train = [], []
        for batch_data in train_loader:
            if len(batch_data) == 3:
                batch_x, batch_y, _ = batch_data
            elif len(batch_data) == 2:
                batch_x, batch_y = batch_data
            else:
                raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
            X_train.append(batch_x.numpy())
            y_train.append(batch_y.numpy())
        
        X_train = np.concatenate(X_train, axis=0)
        y_train = np.concatenate(y_train, axis=0)
        
        X_val, y_val = None, None
        if val_loader is not None:
            X_val, y_val = [], []
            for batch_data in val_loader:
                if len(batch_data) == 3:
                    batch_x, batch_y, _ = batch_data
                elif len(batch_data) == 2:
                    batch_x, batch_y = batch_data
                else:
                    raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
                X_val.append(batch_x.numpy())
                y_val.append(batch_y.numpy())
            X_val = np.concatenate(X_val, axis=0)
            y_val = np.concatenate(y_val, axis=0)
        
        self.scaler = scaler
        
        return self.fit(X_train, y_train.ravel(), val_X=X_val, val_y=y_val.ravel() if y_val is not None else None)
    
    def predict_with_dataloader(self, test_loader):
        X_test = []
        for batch_data in test_loader:
            if len(batch_data) == 3:
                batch_x, _, _ = batch_data
            elif len(batch_data) == 2:
                batch_x, _ = batch_data
            else:
                raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
            X_test.append(batch_x.numpy())
        
        if len(X_test) == 0:
            return np.array([])
        
        X_test = np.concatenate(X_test, axis=0)
        
        return self.predict(X_test)
    
    def _prepare_data_from_dataloader(self, data_loader, include_targets=False):
        import pandas as pd
        
        data_list = []
        base_date = pd.Timestamp('2020-01-01')
        
        batch_idx = 0
        for batch_data in data_loader:
            if include_targets:
                batch_x, batch_y, _ = batch_data
                batch_x = batch_x.numpy()
                batch_y = batch_y.numpy()
            else:
                batch_x, _, _ = batch_data
                batch_x = batch_x.numpy()
                batch_y = None
            
            for sample_idx in range(batch_x.shape[0]):
                unique_id = f'series_{batch_idx}_{sample_idx}'
                
                for t in range(batch_x.shape[1]):
                    timestamp = base_date + pd.Timedelta(hours=batch_idx * batch_x.shape[1] + t)
                    y_val = float(batch_x[sample_idx, t, 0])
                    
                    data_list.append({
                        'unique_id': unique_id,
                        'ds': timestamp,
                        'y': y_val
                    })
                
                if include_targets and batch_y is not None:
                    future_timestamp = base_date + pd.Timedelta(hours=batch_idx * batch_x.shape[1] + batch_x.shape[1])
                    target_val = float(batch_y[sample_idx, 0] if len(batch_y.shape) > 1 else batch_y[sample_idx])
                    
                    data_list.append({
                        'unique_id': unique_id,
                        'ds': future_timestamp,
                        'y': target_val
                    })
            
            batch_idx += 1
        
        return pd.DataFrame(data_list)
    
    def predict_sliding_window(self, X, window_size=None, step_size=1):
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.model_name} is not fitted. Call fit() first.")
        
        if window_size is None:
            window_size = self.sequence_length
            
        if window_size > X.shape[1]:
            raise ValueError(f"Window size ({window_size}) cannot be larger than sequence length ({X.shape[1]})")
        
        try:
            n_samples, seq_len, n_features = X.shape
            n_windows = (seq_len - window_size) // step_size + 1
            all_predictions = []
            
            for sample_idx in range(n_samples):
                sample_predictions = []
                
                for window_idx in range(n_windows):
                    start_idx = window_idx * step_size
                    end_idx = start_idx + window_size
                    
                    window_data = X[sample_idx:sample_idx+1, start_idx:end_idx, :]
                    window_pred = self.predict(window_data)
                    sample_predictions.append(window_pred[0])
                
                all_predictions.append(np.array(sample_predictions))
            
            predictions = np.array(all_predictions)
            return predictions
            
        except Exception as e:
            print(f"Error in sliding window prediction for {self.model_name}: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def predict_sliding_window_with_dataloader(self, test_loader, window_size=None, step_size=1):
        X_test = []
        for batch_data in test_loader:
            if len(batch_data) == 3:
                batch_x, _, _ = batch_data
            elif len(batch_data) == 2:
                batch_x, _ = batch_data
            else:
                raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
            X_test.append(batch_x.numpy())
        
        if len(X_test) == 0:
            return np.array([])
        
        X_test = np.concatenate(X_test, axis=0)
        
        return self.predict_sliding_window(X_test, window_size=window_size, step_size=step_size)


def get_baseline_model(model_type: str, **kwargs):
    model_type = model_type.lower()
    
    if model_type == 'lstm':
        return LSTMBaseline(**kwargs)
    elif model_type == 'gru':
        return GRUBaseline(**kwargs)
    elif model_type == 'transformer':
        return TransformerBaseline(**kwargs)
    elif model_type == 'arima':
        return ARIMABaseline(**kwargs)
    elif model_type == 'svr':
        return SVRBaseline(**kwargs)
    
    elif model_type in ['informer', 'dlinear', 'itransformer', 
                       'timesnet', 'fedformer', 'autoformer']:
        if not NEURALFORECAST_AVAILABLE:
            print(f"Warning: NeuralForecast not available. {model_type} model will use fallback behavior.")
        return NeuralForecastBaseline(model_name=model_type, **kwargs)
    
    else:
        available_models = ['lstm', 'gru', 'transformer', 'arima', 'svr']
        available_models.extend(['informer', 'dlinear', 'itransformer', 
                                'timesnet', 'fedformer', 'autoformer'])
        raise ValueError(f"Unknown baseline model type: {model_type}. Available models: {available_models}")


class BaselineModelWrapper:
    def __init__(self, model_type: str, **kwargs):
        self.model_type = model_type.lower()
        self.model = get_baseline_model(model_type, **kwargs)
        self.is_pytorch_model = isinstance(self.model, (LSTMBaseline, GRUBaseline, TransformerBaseline))
        self.is_sklearn_model = isinstance(self.model, (SVRBaseline))
        self.is_neuralforecast_model = isinstance(self.model, NeuralForecastBaseline)
        self.is_arima_model = isinstance(self.model, ARIMABaseline)
        
    def fit_with_dataloader(self, train_loader, scaler=None):
        if self.is_neuralforecast_model:
            return self.model.fit_with_dataloader(train_loader, scaler)
        else:
            X_train, y_train = [], []
            for batch_data in train_loader:
                if len(batch_data) == 3:
                    batch_x, batch_y, _ = batch_data
                elif len(batch_data) == 2:
                    batch_x, batch_y = batch_data
                else:
                    raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
                X_train.append(batch_x.numpy())
                y_train.append(batch_y.numpy())
            
            X_train = np.concatenate(X_train, axis=0)
            y_train = np.concatenate(y_train, axis=0)
            
            if self.is_sklearn_model or self.is_arima_model:
                if len(X_train.shape) == 3:
                    X_train = X_train.reshape(X_train.shape[0], -1)
                return self.model.fit(X_train, y_train.ravel())
            else:
                return None
    
    def predict_with_dataloader(self, test_loader):
        if self.is_neuralforecast_model:
            return self.model.predict_with_dataloader(test_loader)
        else:
            X_test = []
            for batch_data in test_loader:
                if len(batch_data) == 3:
                    batch_x, _, _ = batch_data
                elif len(batch_data) == 2:
                    batch_x, _ = batch_data
                else:
                    raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
                X_test.append(batch_x.numpy())
            
            X_test = np.concatenate(X_test, axis=0)
            
            if self.is_sklearn_model or self.is_arima_model:
                if len(X_test.shape) == 3:
                    X_test = X_test.reshape(X_test.shape[0], -1)
                return self.model.predict(X_test)
            else:
                import torch
                with torch.no_grad():
                    predictions = self.model(torch.FloatTensor(X_test))
                    return predictions.numpy()
    
    def get_model(self):
        return self.model
    
    def predict_sliding_window_with_dataloader(self, test_loader, window_size=None, step_size=1):
        if self.is_neuralforecast_model:
            return self.model.predict_sliding_window_with_dataloader(test_loader, window_size, step_size)
        else:
            X_test = []
            for batch_data in test_loader:
                if len(batch_data) == 3:
                    batch_x, _, _ = batch_data
                elif len(batch_data) == 2:
                    batch_x, _ = batch_data
                else:
                    raise ValueError(f"Unexpected batch data length: {len(batch_data)}")
                X_test.append(batch_x.numpy())
            
            if len(X_test) == 0:
                return np.array([])
            
            X_test = np.concatenate(X_test, axis=0)
            
            if window_size is None:
                window_size = X_test.shape[1]
                
            if window_size > X_test.shape[1]:
                raise ValueError(f"Window size ({window_size}) cannot be larger than sequence length ({X_test.shape[1]})")
            
            try:
                n_samples, seq_len, n_features = X_test.shape
                n_windows = (seq_len - window_size) // step_size + 1
                all_predictions = []
                
                for sample_idx in range(n_samples):
                    sample_predictions = []
                    
                    for window_idx in range(n_windows):
                        start_idx = window_idx * step_size
                        end_idx = start_idx + window_size
                        
                        window_data = X_test[sample_idx:sample_idx+1, start_idx:end_idx, :]
                        
                        if self.is_pytorch_model:
                            import torch
                            window_tensor = torch.FloatTensor(window_data)
                            with torch.no_grad():
                                window_pred = self.model(window_tensor).numpy()
                        else:
                            window_2d = window_data.reshape(window_data.shape[0], -1)
                            window_pred = self.model.predict(window_2d)
                            if len(window_pred.shape) == 1:
                                window_pred = window_pred.reshape(-1, 1)
                        
                        sample_predictions.append(window_pred[0])
                    
                    all_predictions.append(np.array(sample_predictions))
                
                predictions = np.array(all_predictions)
                return predictions
                
            except Exception as e:
                print(f"Error in sliding window prediction for {self.model_type}: {e}")
                import traceback
                traceback.print_exc()
                raise e


if __name__ == "__main__":
    print("Testing baseline models...")
    
    np.random.seed(42)
    sample_data = np.random.randn(100, 12)
    sample_targets = np.random.randn(100, 1)
    
    print("Testing PyTorch Models...")
    
    lstm_model = LSTMBaseline(input_dim=12, hidden_dim=64, prediction_horizon=1)
    lstm_output = lstm_model(torch.FloatTensor(sample_data))
    print(f"LSTM output shape: {lstm_output.shape}")
    
    gru_model = GRUBaseline(input_dim=12, hidden_dim=64, prediction_horizon=1)
    gru_output = gru_model(torch.FloatTensor(sample_data))
    print(f"GRU output shape: {gru_output.shape}")
    
    transformer_model = TransformerBaseline(input_dim=12, hidden_dim=64, prediction_horizon=1)
    transformer_output = transformer_model(torch.FloatTensor(sample_data))
    print(f"Transformer output shape: {transformer_output.shape}")
    
    print("Testing Sklearn Models...")
    
    svr_model = SVRBaseline(sequence_length=12, prediction_horizon=1)
    svr_model.fit(sample_data, sample_targets.ravel())
    svr_pred = svr_model.predict(sample_data[:10])
    print(f"SVR prediction shape: {svr_pred.shape}")
    
    if NEURALFORECAST_AVAILABLE:
        print("Testing NeuralForecast Models...")
        
        small_data = sample_data[:20]
        small_targets = sample_targets[:20]
        
        neuralforecast_models = ['informer', 'dlinear', 'itransformer']
        
        for model_name in neuralforecast_models:
            try:
                print(f"Testing {model_name.upper()}...")
                model = NeuralForecastBaseline(
                    model_name=model_name, 
                    sequence_length=12, 
                    prediction_horizon=1,
                    max_steps=10
                )
                model.fit(small_data, small_targets.ravel())
                predictions = model.predict(small_data[:5])
                print(f"{model_name.upper()} prediction shape: {predictions.shape}")
            except Exception as e:
                print(f"Error testing {model_name}: {e}")
    else:
        print("NeuralForecast Models Not Available")