import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def add_covid_background(ax, start_date='2020-01-01', end_date='2022-12-31'):
    covid_start = pd.Timestamp(start_date)
    covid_end = pd.Timestamp(end_date)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='red', 
               label='COVID-19 Period', zorder=0)

def load_original_data(file_path="./data/flu14-25.csv"):
    try:
        data = pd.read_csv(file_path)
        data['Weekly Date'] = pd.to_datetime(data['Weekly Date'], format='%Y/%m/%d')
        data['Positive Rate'] = data['Positive Rate'].str.rstrip('%').astype('float') / 100.0
        data['Positive Rate'] = data['Positive Rate'].clip(lower=0)
        data.set_index('Weekly Date', inplace=True)
        data = data.sort_index()
        return data
    except Exception as e:
        print(f"Error loading original data: {e}")
        return None

def load_model_predictions(train_path, test_path):
    import os
    try:
        train_df = None
        if train_path and os.path.exists(train_path):
            train_df = pd.read_csv(train_path)
            train_df['timestamp'] = pd.to_datetime(train_df['timestamp'])
            train_df.set_index('timestamp', inplace=True)
            for col in ['fitted', 'predicted', 'lower_bound', 'upper_bound', 'actual']:
                if col in train_df.columns:
                    train_df[col] = train_df[col].clip(lower=0)
            train_df = train_df.sort_index()
        
        test_df = None
        if test_path and os.path.exists(test_path):
            test_df = pd.read_csv(test_path)
            test_df['timestamp'] = pd.to_datetime(test_df['timestamp'])
            test_df.set_index('timestamp', inplace=True)
            for col in ['predicted', 'lower_bound', 'upper_bound', 'actual']:
                if col in test_df.columns:
                    test_df[col] = test_df[col].clip(lower=0)
            test_df = test_df.sort_index()
        
        return train_df, test_df
    except Exception as e:
        print(f"Error loading model predictions from {train_path} and {test_path}: {e}")
        return None, None

def load_metrics_data(csv_path="./table/sota_metrics_comparison.csv"):
    try:
        metrics_df = pd.read_csv(csv_path)
        return metrics_df
    except Exception as e:
        print(f"Error loading metrics data: {e}")
        return None

def plot_single_model(ax, model_name, original_data, metrics_row, display_names):
    train_path = f"./table/sota/{model_name}/train_fitted_values.csv"
    test_path = f"./table/sota/{model_name}/test_predictions.csv"
    val_path = f"./table/sota/{model_name}/val_predictions.csv"
    import os
    train_exists = os.path.exists(train_path)
    test_exists = os.path.exists(test_path)
    val_exists = os.path.exists(val_path)
    train_df, test_df = load_model_predictions(train_path if train_exists else None, 
                                               test_path if test_exists else None)
    if test_df is None:
        display_name = display_names.get(model_name, model_name.upper())
        ax.text(0.5, 0.5, f'{display_name}\nNo prediction data available', 
                transform=ax.transAxes, ha='center', va='center', 
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
        ax.set_title(f'{display_name}', fontsize=10, fontweight='bold')
        return
    val_df = None
    if val_exists:
        try:
            val_df = pd.read_csv(val_path)
            val_df['timestamp'] = pd.to_datetime(val_df['timestamp'])
            val_df.set_index('timestamp', inplace=True)
            for col in ['predicted', 'lower_bound', 'upper_bound', 'actual']:
                if col in val_df.columns:
                    val_df[col] = val_df[col].clip(lower=0)
            val_df = val_df.sort_index()
        except:
            val_df = None
    ax.plot(original_data.index, original_data['Positive Rate'], 
            '-', color='black', linewidth=1, alpha=0.6, zorder=10)
    
    add_covid_background(ax)
    if train_df is not None:
        fitted_col = 'fitted' if 'fitted' in train_df.columns else 'predicted'
        if fitted_col in train_df.columns:
            ax.plot(train_df.index, train_df[fitted_col], 
                    '-', color='blue', linewidth=1.5, alpha=0.8, zorder=3)
        
        if 'lower_bound' in train_df.columns and 'upper_bound' in train_df.columns:
            ax.fill_between(train_df.index, 
                            train_df['lower_bound'], 
                            train_df['upper_bound'],
                            color='lightblue', alpha=0.4, zorder=1)
    ax.plot(test_df.index, test_df['predicted'], 
            '-', color='red', linewidth=1.5, alpha=0.8, zorder=4)
    
    if 'lower_bound' in test_df.columns and 'upper_bound' in test_df.columns:
        ax.fill_between(test_df.index, 
                        test_df['lower_bound'], 
                        test_df['upper_bound'],
                        color='lightcoral', alpha=0.4, zorder=2)
    if val_df is not None:
        segment_end = pd.Timestamp('2019-12-31')
        segment_start = pd.Timestamp('2023-01-01')
        
        val_segment1 = val_df[val_df.index <= segment_end]
        val_segment2 = val_df[val_df.index >= segment_start]
        
        if not val_segment1.empty:
            ax.plot(val_segment1.index, val_segment1['predicted'], 
                    '-', color='orange', linewidth=1.5, alpha=0.8, zorder=1)
            if 'lower_bound' in val_segment1.columns and 'upper_bound' in val_segment1.columns:
                ax.fill_between(val_segment1.index, 
                                val_segment1['lower_bound'], 
                                val_segment1['upper_bound'],
                                color='peachpuff', alpha=0.4, zorder=0)
        
        if not val_segment2.empty:
            ax.plot(val_segment2.index, val_segment2['predicted'], 
                    '-', color='orange', linewidth=1.5, alpha=0.8, zorder=1)
            if 'lower_bound' in val_segment2.columns and 'upper_bound' in val_segment2.columns:
                ax.fill_between(val_segment2.index, 
                                val_segment2['lower_bound'], 
                                val_segment2['upper_bound'],
                                color='peachpuff', alpha=0.4, zorder=0)
    display_name = display_names.get(model_name, model_name.upper())
    mae = metrics_row['mae']
    rmse = metrics_row['rmse']
    r2 = metrics_row['r2']
    title = f'{display_name}\nMAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}'
    ax.set_title(title, fontsize=9, fontweight='bold')
    
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.YearLocator())
    
    ax.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2025-03-01'))
    ax.set_ylim(-0.05, 0.5)
    
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    ax.grid(True, alpha=0.3)
    
    if ax.get_subplotspec().colspan.start == 0:
        ax.set_ylabel('Influenza Positive Rate', fontsize=10)

def plot_comprehensive_sota_predictions(save_path="./figures/analysis/comprehensive_sota_predictions.png"):
    print("Loading original data...")
    original_data = load_original_data()
    if original_data is None:
        return
    
    print("Loading metrics data...")
    metrics_df = load_metrics_data()
    if metrics_df is None:
        return
    display_names = {
        'maestro': 'MAESTRO',
        'timesnet': 'TimesNet',
        'itransformer': 'iTransformer',
        'dlinear': 'DLinear',
        'informer': 'Informer',
        'fedformer': 'FEDformer',
        'transformer': 'Transformer',
        'lstm': 'LSTM',
        'autoformer': 'Autoformer',
        'gru': 'GRU',
        'svr': 'SVR',
        'arima': 'ARIMA'
    }
    
    metrics_df_sorted = metrics_df.sort_values('r2', ascending=False)
    model_order = metrics_df_sorted['model_name'].tolist()
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    fig.suptitle('Comprehensive SOTA Models: Predictions Comparison', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    print("Generating plots...")
    for i, model_name in enumerate(model_order):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        model_metrics = metrics_df[metrics_df['model_name'] == model_name]
        if not model_metrics.empty:
            metrics_row = model_metrics.iloc[0]
            plot_single_model(ax, model_name, original_data, metrics_row, display_names)
        else:
            display_name = display_names.get(model_name, model_name.upper())
            ax.text(0.5, 0.5, f'{display_name}\nNo metrics available', 
                    transform=ax.transAxes, ha='center', va='center', 
                    fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
            ax.set_title(f'{display_name}', fontsize=10, fontweight='bold')
    legend_elements = [
        plt.Line2D([0], [0], color='black', linewidth=1.5, label='Original Data'),
        plt.Line2D([0], [0], color='blue', linewidth=1.5, label='Training Fitted'),
        plt.Line2D([0], [0], color='red', linewidth=1.5, label='Test Predictions'),
        plt.Line2D([0], [0], color='orange', linewidth=1.5, label='Validation Predictions'),
        plt.Rectangle((0, 0), 1, 1, facecolor='red', alpha=0.2, label='COVID-19 Period')
    ]
    
    fig.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5), 
               fontsize=12, framealpha=0.9)
    
    plt.tight_layout(rect=[0, 0, 0.98, 0.96])
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    
    plt.show()

def main():
    print("Starting comprehensive SOTA models visualization...")
    
    import os
    os.makedirs("./figures/analysis", exist_ok=True)
    
    plot_comprehensive_sota_predictions()

if __name__ == "__main__":
    main()