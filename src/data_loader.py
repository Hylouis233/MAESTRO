import os
import sys
import glob
import warnings
from typing import Tuple, Dict, List, Optional, Any, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)


class TimeSeriesDataset(Dataset):
    
    def __init__(self, 
                 data: np.ndarray, 
                 dates: np.ndarray, 
                 seq_len: int, 
                 pred_len: int, 
                 target_idx: Optional[int] = None, 
                 stride: int = 1, 
                 c_out: int = 1):
        
        self.data = data
        self.dates = dates
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target_idx = target_idx
        self.stride = stride
        self.c_out = c_out
        
        self.samples = self._generate_samples()
    
    def _generate_samples(self) -> List[Tuple[int, int, int, int]]:
        samples = []
        
        for i in range(0, len(self.data) - self.seq_len - self.pred_len + 1, self.stride):
            start_idx = i
            end_idx = i + self.seq_len
            pred_start = end_idx
            pred_end = pred_start + self.pred_len
            
            if pred_end <= len(self.data):
                samples.append((start_idx, end_idx, pred_start, pred_end))
        
        if len(samples) > 0:
            last_sample = samples[-1]
            last_pred_end = last_sample[3]
            
            remaining_points = len(self.data) - last_pred_end
            if remaining_points > 0:
                final_start = len(self.data) - self.seq_len - self.pred_len
                if final_start >= 0 and final_start not in [s[0] for s in samples]:
                    final_end = final_start + self.seq_len
                    final_pred_start = final_end
                    final_pred_end = final_pred_start + self.pred_len
                    
                    if final_pred_end <= len(self.data):
                        samples.append((final_start, final_end, final_pred_start, final_pred_end))
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        start_idx, end_idx, pred_start, pred_end = self.samples[idx]
        
        x = self.data[start_idx:end_idx]
        
        if self.target_idx is not None:
            y = self.data[pred_start:pred_end, self.target_idx:self.target_idx+1]
        else:
            y = self.data[pred_start:pred_end, :self.c_out]
        
        pred_timestamp_idx = pred_start
        if pred_timestamp_idx < len(self.dates):
            timestamp = str(self.dates[pred_timestamp_idx])
        else:
            if start_idx < len(self.dates):
                import pandas as pd
                base_date = pd.to_datetime(self.dates[min(start_idx + self.seq_len - 1, len(self.dates) - 1)])
                pred_date = base_date + pd.Timedelta(days=self.pred_len)
                timestamp = str(pred_date.date())
            else:
                timestamp = f"pred_{pred_timestamp_idx}"
        
        return torch.FloatTensor(x), torch.FloatTensor(y), timestamp


def load_flu_hk_weekly_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        
        df['Weekly Date'] = pd.to_datetime(df['Weekly Date'], format='%Y/%m/%d')
        df['Positive Rate'] = df['Positive Rate'].str.rstrip('%').astype('float') / 100.0
        
        daily_data = []
        for idx, row in df.iterrows():
            week_start = row['Weekly Date']
            positive_rate = row['Positive Rate']
            
            for day_offset in range(7):
                current_date = week_start + pd.Timedelta(days=day_offset)
                daily_data.append({
                    'date': current_date,
                    'flu_positive_rate_hk': positive_rate
                })
        
        daily_df = pd.DataFrame(daily_data)
        daily_df = daily_df.set_index('date').sort_index()
        
        print(f"Loading flu data: {len(daily_df)} days")
        return daily_df
        
    except Exception as e:
        print(f"Error loading flu data: {e}")
        return pd.DataFrame()


def load_google_trends_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        
        df['date'] = pd.to_datetime(df['date'], format='%Y/%m/%d')
        df = df.set_index('date').sort_index()
        
        start_date = df.index.min()
        end_date = df.index.max() + pd.offsets.MonthEnd(0)
        
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        df_reindexed = df.reindex(date_range)
        df_interpolated = df_reindexed.interpolate(method='linear')
        
        df_interpolated.columns = [
            'google_flu', 'google_fever', 'google_cold', 
            'google_typeA', 'google_typeB'
        ]
        df_interpolated.index.name = 'date'
        
        print(f"Loading Google trends data: {len(df_interpolated)} days")
        return df_interpolated
        
    except Exception as e:
        print(f"Error loading Google trends data: {e}")
        return pd.DataFrame()


def load_weather_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        
        date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        
        df.columns = [f"weather_{col}" for col in df.columns]
        
        print(f"Loading weather data: {len(df)} days")
        return df
        
    except Exception as e:
        print(f"Error loading weather data: {e}")
        return pd.DataFrame()


def load_integrated_data(base_dir: str = ".") -> Tuple[np.ndarray, StandardScaler, np.ndarray, pd.DataFrame]:
    print("Loading and integrating multi-source data...")
    
    data_files = {
        'flu_hk': os.path.join(base_dir, "flu14-25.csv"),
        'google_trends': os.path.join(base_dir, "googletrend.csv"),
        'weather': os.path.join(base_dir, "hongkong_weather_data_combined.csv")
    }
    
    datasets = []
    
    if os.path.exists(data_files['flu_hk']):
        flu_hk_df = load_flu_hk_weekly_data(data_files['flu_hk'])
        if not flu_hk_df.empty:
            datasets.append(flu_hk_df)
    else:
        print(f"Warning: flu data file not found: {data_files['flu_hk']}")
    
    if os.path.exists(data_files['google_trends']):
        google_df = load_google_trends_data(data_files['google_trends'])
        if not google_df.empty:
            datasets.append(google_df)
    else:
        print(f"Warning: Google trends data file not found: {data_files['google_trends']}")
    
    if os.path.exists(data_files['weather']):
        weather_df = load_weather_data(data_files['weather'])
        if not weather_df.empty:
            datasets.append(weather_df)
    else:
        print(f"Warning: Weather data file not found: {data_files['weather']}")
    
    if not datasets:
        raise ValueError("No valid data files found")
    
    combined_df = datasets[0]
    for df in datasets[1:]:
        combined_df = combined_df.join(df, how='outer')
    
    combined_df = combined_df.sort_index()
    combined_df = combined_df.ffill().bfill()
    combined_df = combined_df.fillna(combined_df.mean())
    
    print(f"Integrated data: {len(combined_df)} days, {len(combined_df.columns)} features")
    
    dates = combined_df.index.values
    data_values = combined_df.values
    
    if np.any(np.isnan(data_values)) or np.any(np.isinf(data_values)):
        print("Warning: NaN or infinite values found in data, cleaning...")
        data_values = np.nan_to_num(data_values, nan=0.0, posinf=1e6, neginf=-1e6)
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_values)
    
    return scaled_data, scaler, dates, combined_df


def train_test_split(data: np.ndarray, 
                    dates: np.ndarray, 
                    train_ratio: float = 0.6, 
                    val_ratio: float = 0.2, 
                    test_ratio: float = 0.2,
                    min_test_size: int = 10,
                    exclude_years: Optional[List[int]] = None) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
    
    if exclude_years is not None:
        print(f"Excluding years from training data: {exclude_years}")
        
        if isinstance(dates[0], str):
            dates_pd = pd.to_datetime(dates)
        else:
            dates_pd = pd.to_datetime(dates)
        
        valid_mask = ~dates_pd.year.isin(exclude_years)
        
        data_to_split = data[valid_mask]
        dates_to_split = dates[valid_mask]
        
        print(f"After excluding {exclude_years}, training data: {len(data_to_split)} "
              f"(original: {len(data)})")
    else:
        data_to_split = data
        dates_to_split = dates
    
    n = len(data_to_split)
    
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio != 1.0:
        train_ratio = train_ratio / total_ratio
        val_ratio = val_ratio / total_ratio
        test_ratio = test_ratio / total_ratio
    
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    test_size = max(n - train_size - val_size, min_test_size)
    
    if test_size > n - train_size - val_size:
        remaining = n - test_size
        train_size = int(remaining * (train_ratio / (train_ratio + val_ratio)))
        val_size = remaining - train_size
    
    train_data = data_to_split[:train_size]
    train_dates = dates_to_split[:train_size]
    
    val_data = data_to_split[train_size:train_size + val_size]
    val_dates = dates_to_split[train_size:train_size + val_size]
    
    test_data = data_to_split[train_size + val_size:]
    test_dates = dates_to_split[train_size + val_size:]
    
    print(f"Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
    
    return (train_data, train_dates), (val_data, val_dates), (test_data, test_dates)


def load_data(data_path: Optional[str] = None) -> Tuple[np.ndarray, StandardScaler, np.ndarray, np.ndarray]:
    if data_path is None:
        data_path = "."
    
    if data_path.endswith('.csv'):
        data_path = os.path.dirname(data_path)
    
    scaled_data, scaler, dates, combined_df = load_integrated_data(data_path)
    
    if 'flu_positive_rate_hk' in combined_df.columns:
        target_data = np.array(combined_df['flu_positive_rate_hk'].values)
    else:
        target_data = np.array(combined_df.iloc[:, 0].values)
        print("Warning: flu_positive_rate_hk not found, using first column as target")
    
    return scaled_data, scaler, dates, target_data


def load_data_with_original(data_path: Optional[str] = None, 
                          exclude_years: Optional[List[int]] = None) -> Tuple[np.ndarray, StandardScaler, np.ndarray, np.ndarray, pd.DataFrame]:
    if data_path is None:
        data_path = "."
    
    if data_path.endswith('.csv'):
        data_path = os.path.dirname(data_path)
    
    full_scaled_data, full_scaler, full_dates, original_df = load_integrated_data(data_path)
    
    if exclude_years is not None:
        print(f"Excluding years from training data: {exclude_years}")
        
        if isinstance(full_dates[0], str):
            dates_pd = pd.to_datetime(full_dates)
        else:
            dates_pd = pd.to_datetime(full_dates)
        
        valid_mask = ~dates_pd.year.isin(exclude_years)
        
        filtered_data = full_scaled_data[valid_mask]
        filtered_dates = full_dates[valid_mask]
        filtered_df = original_df.iloc[valid_mask]
        
        print(f"After excluding {exclude_years}, training data: {len(filtered_data)} "
              f"(original: {len(full_scaled_data)})")
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(filtered_df.values)
        
        if 'flu_positive_rate_hk' in filtered_df.columns:
            target_data = np.array(filtered_df['flu_positive_rate_hk'].values)
        else:
            target_data = np.array(filtered_df.iloc[:, 0].values)
            print("Warning: flu_positive_rate_hk not found, using first column as target")
        
        return scaled_data, scaler, filtered_dates, target_data, original_df
    else:
        if 'flu_positive_rate_hk' in original_df.columns:
            target_data = np.array(original_df['flu_positive_rate_hk'].values)
        else:
            target_data = np.array(original_df.iloc[:, 0].values)
            print("Warning: flu_positive_rate_hk not found, using first column as target")
        
        return full_scaled_data, full_scaler, full_dates, target_data, original_df


def create_dataloaders(train_dataset: TimeSeriesDataset,
                      val_dataset: TimeSeriesDataset,
                      test_dataset: TimeSeriesDataset,
                      batch_size: int = 32,
                      num_workers: int = 0) -> Tuple[torch.utils.data.DataLoader, ...]:
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    return train_loader, val_loader, test_loader


def get_data_info(data: np.ndarray, dates: np.ndarray) -> Dict[str, Any]:
    return {
        'n_samples': len(data),
        'n_features': data.shape[1] if len(data.shape) > 1 else 1,
        'date_range': (str(dates[0]), str(dates[-1])) if len(dates) > 0 else None,
        'data_shape': data.shape,
        'data_stats': {
            'mean': np.mean(data, axis=0).tolist(),
            'std': np.std(data, axis=0).tolist(),
            'min': np.min(data, axis=0).tolist(),
            'max': np.max(data, axis=0).tolist()
        }
    }


def load_selective_data(base_dir: str = ".", 
                       data_sources: List[str] = None,
                       exclude_years: Optional[List[int]] = None) -> Tuple[np.ndarray, StandardScaler, np.ndarray, np.ndarray, pd.DataFrame]:
    if data_sources is None:
        data_sources = ['flu', 'google', 'weather']
    
    print(f"Loading selective data sources: {data_sources}")
    
    data_files = {
        'flu': os.path.join(base_dir, "flu14-25.csv"),
        'google': os.path.join(base_dir, "googletrend.csv"),
        'weather': os.path.join(base_dir, "hongkong_weather_data_combined.csv")
    }
    
    datasets = []
    
    if 'flu' in data_sources:
        if os.path.exists(data_files['flu']):
            flu_hk_df = load_flu_hk_weekly_data(data_files['flu'])
            if not flu_hk_df.empty:
                datasets.append(flu_hk_df)
        else:
            raise FileNotFoundError(f"Flu data file not found: {data_files['flu']}")
    else:
        raise ValueError("Flu data must be included as it contains the target variable")
    
    if 'google' in data_sources:
        if os.path.exists(data_files['google']):
            google_df = load_google_trends_data(data_files['google'])
            if not google_df.empty:
                datasets.append(google_df)
        else:
            print(f"Warning: Google trends data file not found: {data_files['google']}")
    
    if 'weather' in data_sources:
        if os.path.exists(data_files['weather']):
            weather_df = load_weather_data(data_files['weather'])
            if not weather_df.empty:
                datasets.append(weather_df)
        else:
            print(f"Warning: Weather data file not found: {data_files['weather']}")
    
    if not datasets:
        raise ValueError("No valid data files found")
    
    combined_df = datasets[0]
    for df in datasets[1:]:
        combined_df = combined_df.join(df, how='outer')
    
    combined_df = combined_df.sort_index()
    combined_df = combined_df.ffill().bfill()
    combined_df = combined_df.fillna(combined_df.mean())
    
    print(f"Selective integrated data: {len(combined_df)} days, {len(combined_df.columns)} features")
    
    original_df = combined_df.copy()
    
    if exclude_years is not None:
        print(f"Excluding years from training data: {exclude_years}")
        
        dates_pd = combined_df.index
        
        valid_mask = ~dates_pd.year.isin(exclude_years)
        
        filtered_df = combined_df.iloc[valid_mask]
        
        print(f"After excluding {exclude_years}, training data: {len(filtered_df)} "
              f"(original: {len(combined_df)})")
        
        dates = filtered_df.index.values
        data_values = filtered_df.values
        
        if np.any(np.isnan(data_values)) or np.any(np.isinf(data_values)):
            print("Warning: NaN or infinite values found in data, cleaning...")
            data_values = np.nan_to_num(data_values, nan=0.0, posinf=1e6, neginf=-1e6)
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_values)
        
        if 'flu_positive_rate_hk' in filtered_df.columns:
            target_data = np.array(filtered_df['flu_positive_rate_hk'].values)
        else:
            target_data = np.array(filtered_df.iloc[:, 0].values)
            print("Warning: flu_positive_rate_hk not found, using first column as target")
        
        return scaled_data, scaler, dates, target_data, original_df
    else:
        dates = combined_df.index.values
        data_values = combined_df.values
        
        if np.any(np.isnan(data_values)) or np.any(np.isinf(data_values)):
            print("Warning: NaN or infinite values found in data, cleaning...")
            data_values = np.nan_to_num(data_values, nan=0.0, posinf=1e6, neginf=-1e6)
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_values)
        
        if 'flu_positive_rate_hk' in combined_df.columns:
            target_data = np.array(combined_df['flu_positive_rate_hk'].values)
        else:
            target_data = np.array(combined_df.iloc[:, 0].values)
            print("Warning: flu_positive_rate_hk not found, using first column as target")
        
        return scaled_data, scaler, dates, target_data, original_df
