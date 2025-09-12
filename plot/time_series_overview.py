import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def load_and_preprocess_flu_data(file_path):
    df = pd.read_csv(file_path)
    df['Weekly Date'] = pd.to_datetime(df['Weekly Date'], format='%Y/%m/%d')
    df['Positive Rate'] = df['Positive Rate'].str.rstrip('%').astype('float')
    df.set_index('Weekly Date', inplace=True)
    return df

def perform_seasonal_decomposition_excluding_covid(ts_data, model='additive', period=52):
    covid_start = pd.Timestamp('2020-01-01')
    covid_end = pd.Timestamp('2022-12-31')
    
    mask = ~((ts_data.index >= covid_start) & (ts_data.index <= covid_end))
    ts_data_filtered = ts_data[mask]
    
    decomposition_filtered = seasonal_decompose(ts_data_filtered, model=model, period=period)
    
    full_index = ts_data.index
    trend_full = pd.Series(index=full_index, dtype=float)
    seasonal_full = pd.Series(index=full_index, dtype=float)
    resid_full = pd.Series(index=full_index, dtype=float)
    
    trend_full[mask] = decomposition_filtered.trend
    seasonal_full[mask] = decomposition_filtered.seasonal
    resid_full[mask] = decomposition_filtered.resid
    
    class CustomDecomposition:
        def __init__(self, observed, trend, seasonal, resid):
            self.observed = observed
            self.trend = trend
            self.seasonal = seasonal
            self.resid = resid
    
    return CustomDecomposition(ts_data, trend_full, seasonal_full, resid_full)

def perform_seasonal_decomposition(ts_data, model='additive', period=52):
    ts_data_filtered = ts_data
    
    decomposition_filtered = seasonal_decompose(ts_data_filtered, model=model, period=period)
    
    full_index = ts_data.index
    trend_full = pd.Series(index=full_index, dtype=float)
    seasonal_full = pd.Series(index=full_index, dtype=float)
    resid_full = pd.Series(index=full_index, dtype=float)
    
    trend_full = decomposition_filtered.trend
    seasonal_full = decomposition_filtered.seasonal
    resid_full = decomposition_filtered.resid
    
    class CustomDecomposition:
        def __init__(self, observed, trend, seasonal, resid):
            self.observed = observed
            self.trend = trend
            self.seasonal = seasonal
            self.resid = resid
    
    return CustomDecomposition(ts_data, trend_full, seasonal_full, resid_full)


def add_covid_background(ax, start_date='2020-01-01', end_date='2022-12-31'):
    covid_start = pd.Timestamp(start_date)
    covid_end = pd.Timestamp(end_date)
    
    ylim = ax.get_ylim()
    
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='red', label='COVID-19 Period', zorder=0)

def format_x_axis(ax, start_date, end_date=None):
    unified_end_date = '2025-01-31'
    
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    ax.set_xlim(pd.Timestamp(start_date), pd.Timestamp(unified_end_date))

def plot_ili_decomposition(df, save_path):
    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    fig.suptitle('ILI Data Time Series Decomposition (Seasonal Component)', 
                 fontsize=16, fontweight='bold')
    
    ili_ts = df['Positive Rate']
    
    decomposition = perform_seasonal_decomposition_excluding_covid(ili_ts)
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    start_date = ili_ts.index.min()
    end_date = ili_ts.index.max()
    
    axes[0].plot(ili_ts.index, ili_ts.values, color=colors[0], linewidth=1.5)
    axes[0].set_title('Original ILI Data', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Positive Rate (%)', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    add_covid_background(axes[0])
    format_x_axis(axes[0], start_date, end_date)
    
    axes[1].plot(decomposition.trend.index, decomposition.trend.values, 
                color=colors[1], linewidth=1.5)
    axes[1].set_title('Trend Component', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Trend', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    add_covid_background(axes[1])
    format_x_axis(axes[1], start_date, end_date)
    
    covid_start = pd.Timestamp('2020-01-01')
    covid_end = pd.Timestamp('2022-12-31')
    
    seasonal_data = decomposition.seasonal.dropna()
    pre_covid = seasonal_data[seasonal_data.index < covid_start]
    post_covid = seasonal_data[seasonal_data.index > covid_end]
    
    if not pre_covid.empty:
        axes[2].plot(pre_covid.index, pre_covid.values, 
                    color=colors[2], linewidth=1.5)
    if not post_covid.empty:
        axes[2].plot(post_covid.index, post_covid.values, 
                    color=colors[2], linewidth=1.5)
    
    axes[2].set_title('Seasonal Component', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Seasonal', fontsize=10)
    axes[2].grid(True, alpha=0.3)
    add_covid_background(axes[2])
    format_x_axis(axes[2], start_date, end_date)
    
    resid_data = decomposition.resid.dropna()
    pre_covid_resid = resid_data[resid_data.index < covid_start]
    post_covid_resid = resid_data[resid_data.index > covid_end]
    
    if not pre_covid_resid.empty:
        axes[3].plot(pre_covid_resid.index, pre_covid_resid.values, 
                    color=colors[3], linewidth=1.5)
    if not post_covid_resid.empty:
        axes[3].plot(post_covid_resid.index, post_covid_resid.values, 
                    color=colors[3], linewidth=1.5)
    
    axes[3].set_title('Residual Component', fontsize=12, fontweight='bold')
    axes[3].set_ylabel('Residual', fontsize=10)
    axes[3].set_xlabel('Date', fontsize=10)
    axes[3].grid(True, alpha=0.3)
    add_covid_background(axes[3])
    format_x_axis(axes[3], start_date, end_date)
    
    ili_legend = Line2D([0], [0], color=colors[0], linewidth=2, label='ILI Positive Rate')
    fig.legend(handles=[ili_legend], 
              bbox_to_anchor=(0.5, 0.00), loc='upper center', ncol=1)
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"ILI time series decomposition saved to: {save_path}")
    
    return decomposition

def plot_combined_ili_google_decomposition(flu_df, save_path):
    print("Loading Google Trends data...")
    google_data = pd.read_csv('./data/googletrend.csv')
    
    google_data['date'] = pd.to_datetime(google_data['日期'], format='%Y/%m/%d')
    google_data.set_index('date', inplace=True)
    
    trend_vars = ['Influenza', 'Fever', 'Cold', 'Type A', 'Type B']
    
    fig, axes = plt.subplots(4, 2, figsize=(20, 16))
    fig.suptitle('ILI and Google Trends Time Series Decomposition', fontsize=18, fontweight='bold')
    
    ili_color = '#2E86AB'
    google_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    covid_start = pd.Timestamp('2020-01-01')
    covid_end = pd.Timestamp('2022-12-31')
    
    print("Performing ILI time series decomposition...")
    
    ili_decomposition = perform_seasonal_decomposition_excluding_covid(
        flu_df['Positive Rate'], model='additive', period=52
    )
    
    axes[0, 0].plot(flu_df.index, flu_df['Positive Rate'], 
                    color=ili_color, linewidth=2, label='ILI Positive Rate')
    axes[0, 0].set_title('ILI Original Data', fontweight='bold', fontsize=14)
    axes[0, 0].set_ylabel('Positive Rate (%)')
    axes[0, 0].grid(True, alpha=0.3)
    
    trend_complete = ili_decomposition.trend.copy()
    covid_mask = (trend_complete.index >= covid_start) & (trend_complete.index <= covid_end)
    trend_complete[covid_mask] = trend_complete[covid_mask].interpolate(method='linear')
    
    axes[1, 0].plot(trend_complete.index, trend_complete.values, 
                    color=ili_color, linewidth=2)
    axes[1, 0].set_title('ILI Trend Component', fontweight='bold', fontsize=14)
    axes[1, 0].set_ylabel('Trend')
    axes[1, 0].grid(True, alpha=0.3)
    
    seasonal_complete = ili_decomposition.seasonal.copy()
    covid_mask = (seasonal_complete.index >= covid_start) & (seasonal_complete.index <= covid_end)
    seasonal_complete[covid_mask] = seasonal_complete[covid_mask].interpolate(method='linear')
    
    axes[2, 0].plot(seasonal_complete.index, seasonal_complete.values, 
                    color=ili_color, linewidth=2)
    axes[2, 0].set_title('ILI Seasonal Component', fontweight='bold', fontsize=14)
    axes[2, 0].set_ylabel('Seasonal')
    axes[2, 0].grid(True, alpha=0.3)
    
    resid_complete = ili_decomposition.resid.copy()
    covid_mask = (resid_complete.index >= covid_start) & (resid_complete.index <= covid_end)
    resid_complete[covid_mask] = resid_complete[covid_mask].interpolate(method='linear')
    
    axes[3, 0].plot(resid_complete.index, resid_complete.values, 
                    color=ili_color, linewidth=2)
    axes[3, 0].set_title('ILI Residual Component', fontweight='bold', fontsize=14)
    axes[3, 0].set_ylabel('Residual')
    axes[3, 0].set_xlabel('Date')
    axes[3, 0].grid(True, alpha=0.3)
    
    print("Performing Google Trends time series decomposition...")
    
    for i, var in enumerate(trend_vars):
        if var in google_data.columns:
            axes[0, 1].plot(google_data.index, google_data[var], 
                           label=var, color=google_colors[i], alpha=0.8, linewidth=1.5)
    
    axes[0, 1].set_title('Google Trends Original Data', fontweight='bold', fontsize=14)
    axes[0, 1].set_ylabel('Search Volume')
    axes[0, 1].grid(True, alpha=0.3)
    
    google_decompositions = {}
    trend_legend_added = False
    
    for i, var in enumerate(trend_vars):
        if var in google_data.columns:
            var_data = google_data[var].dropna()
            
            if len(var_data) > 104:
                try:
                    decomposition = seasonal_decompose(var_data, model='additive', period=12)
                    google_decompositions[var] = decomposition
                    
                    trend_data = decomposition.trend.copy()
                    covid_mask = (trend_data.index >= covid_start) & (trend_data.index <= covid_end)
                    trend_data[covid_mask] = trend_data[covid_mask].interpolate(method='linear')
                    
                    label_trend = var if not trend_legend_added else None
                    axes[1, 1].plot(trend_data.index, trend_data.values, 
                                   label=label_trend, color=google_colors[i], alpha=0.8, linewidth=1.5)
                    
                    seasonal_data = decomposition.seasonal.copy()
                    covid_mask = (seasonal_data.index >= covid_start) & (seasonal_data.index <= covid_end)
                    seasonal_data[covid_mask] = seasonal_data[covid_mask].interpolate(method='linear')
                    
                    axes[2, 1].plot(seasonal_data.index, seasonal_data.values, 
                                   color=google_colors[i], alpha=0.8, linewidth=1.5)
                    
                    resid_data = decomposition.resid.copy()
                    covid_mask = (resid_data.index >= covid_start) & (resid_data.index <= covid_end)
                    resid_data[covid_mask] = resid_data[covid_mask].interpolate(method='linear')
                    
                    axes[3, 1].plot(resid_data.index, resid_data.values, 
                                   color=google_colors[i], alpha=0.8, linewidth=1.5)
                        
                except Exception as e:
                    print(f"Warning: Cannot decompose variable {var}: {str(e)}")
                    continue
    
    axes[1, 1].set_title('Google Trends Trend Components', fontweight='bold', fontsize=14)
    axes[1, 1].set_ylabel('Trend')
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[2, 1].set_title('Google Trends Seasonal Components', fontweight='bold', fontsize=14)
    axes[2, 1].set_ylabel('Seasonal')
    axes[2, 1].grid(True, alpha=0.3)
    
    axes[3, 1].set_title('Google Trends Residual Components', fontweight='bold', fontsize=14)
    axes[3, 1].set_ylabel('Residual')
    axes[3, 1].set_xlabel('Date')
    axes[3, 1].grid(True, alpha=0.3)
    
    for i in range(4):
        for j in range(2):
            axes[i, j].axvspan(covid_start, covid_end, alpha=0.2, color='red')
    
    ili_legend = Line2D([0], [0], color=ili_color, linewidth=2, label='ILI Positive Rate')
    google_legends = [Line2D([0], [0], color=google_colors[i], linewidth=2, label=var) 
                     for i, var in enumerate(trend_vars) if var in google_data.columns]
    all_legends = [ili_legend] + google_legends
    fig.legend(handles=all_legends, 
              bbox_to_anchor=(0.5, 0.00), loc='upper center', ncol=len(all_legends))
    
    for i in range(4):
        for j in range(2):
            axes[i, j].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
            axes[i, j].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.setp(axes[i, j].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"ILI and Google Trends combined time series decomposition saved to: {save_path}")
    return ili_decomposition, google_decompositions

def plot_weather_temp_humidity_wind_decomposition(save_path):
    print("Loading weather data...")
    weather_data = pd.read_csv('./data/hongkong_weather_data_combined.csv')
    
    weather_data['date'] = pd.to_datetime(weather_data['date'])
    weather_data.set_index('date', inplace=True)
    
    weather_vars = [
        'Daily Mean Temperature (°C) at the Hong Kong Observatory',
        'Daily Mean Relative Humidity (%) at the Hong Kong Observatory',
        'Mean Wind Speed (km/h) - Kings Park'
    ]
    
    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    fig.suptitle('Temperature, Humidity & Wind Speed Time Series Decomposition', fontsize=16, fontweight='bold')
    
    weather_colors = ['#e74c3c', '#2ecc71', '#9b59b6']
    
    covid_start = pd.Timestamp('2020-01-01')
    covid_end = pd.Timestamp('2022-12-31')
    
    for i, var in enumerate(weather_vars):
        if var in weather_data.columns:
            axes[0].plot(weather_data.index, weather_data[var], 
                        label=var.split('(')[0].strip(), 
                        color=weather_colors[i], alpha=0.8, linewidth=1.5)
    axes[0].set_title('Original Data', fontweight='bold')
    axes[0].set_ylabel('Values')
    axes[0].grid(True, alpha=0.3)
    
    for i, var in enumerate(weather_vars):
        if var in weather_data.columns:
            var_data = weather_data[var].dropna()
            
            if len(var_data) > 730:
                try:
                    decomposition = seasonal_decompose(var_data, model='additive', period=365)
                    
                    trend_complete = decomposition.trend.copy()
                    covid_mask = (trend_complete.index >= covid_start) & (trend_complete.index <= covid_end)
                    trend_complete[covid_mask] = trend_complete[covid_mask].interpolate(method='linear')
                    
                    axes[1].plot(trend_complete.index, trend_complete.values, 
                               label=var.split('(')[0].strip(), color=weather_colors[i], alpha=0.8, linewidth=1.5)
                    
                    seasonal_complete = decomposition.seasonal.copy()
                    covid_mask = (seasonal_complete.index >= covid_start) & (seasonal_complete.index <= covid_end)
                    seasonal_complete[covid_mask] = seasonal_complete[covid_mask].interpolate(method='linear')
                    
                    axes[2].plot(seasonal_complete.index, seasonal_complete.values, 
                               color=weather_colors[i], alpha=0.8, linewidth=1.5)
                    
                    resid_complete = decomposition.resid.copy()
                    covid_mask = (resid_complete.index >= covid_start) & (resid_complete.index <= covid_end)
                    resid_complete[covid_mask] = resid_complete[covid_mask].interpolate(method='linear')
                    
                    axes[3].plot(resid_complete.index, resid_complete.values, 
                               color=weather_colors[i], alpha=0.8, linewidth=1.5)
                               
                except Exception as e:
                    print(f"Warning: Cannot decompose variable {var}: {str(e)}")
                    continue
    
    axes[1].set_title('Trend Components', fontweight='bold')
    axes[1].set_ylabel('Trend')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_title('Seasonal Components', fontweight='bold')
    axes[2].set_ylabel('Seasonal')
    axes[2].grid(True, alpha=0.3)
    
    axes[3].set_title('Residual Components', fontweight='bold')
    axes[3].set_ylabel('Residual')
    axes[3].set_xlabel('Date')
    axes[3].grid(True, alpha=0.3)
    
    for ax in axes:
        ax.axvspan(covid_start, covid_end, alpha=0.2, color='red')
    
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    weather_legends = [Line2D([0], [0], color=weather_colors[i], linewidth=2, 
                                 label=var.split('(')[0].strip()) 
                      for i, var in enumerate(weather_vars) if var in weather_data.columns]
    fig.legend(handles=weather_legends, 
              bbox_to_anchor=(0.5, 0.00), loc='upper center', ncol=len(weather_legends))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Temperature, humidity, wind speed time series decomposition saved to: {save_path}")

def plot_weather_pressure_rainfall_combined(save_path):
    print("Loading weather data...")
    weather_data = pd.read_csv('./data/hongkong_weather_data_combined.csv')
    
    weather_data['date'] = pd.to_datetime(weather_data['date'])
    weather_data.set_index('date', inplace=True)
    
    pressure_var = 'Daily Mean Pressure (hPa) at the Hong Kong Observatory'
    rainfall_var = 'Daily Total Rainfall (mm) at the Hong Kong Observatory'
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 16))
    fig.suptitle('Pressure and Rainfall Time Series Decomposition (Dual Y-axis)', fontsize=16, fontweight='bold')
    
    pressure_color = '#f39c12'
    rainfall_color = '#3498db'
    
    try:
        pressure_data = None
        rainfall_data = None
        pressure_decomp = None
        rainfall_decomp = None
        
        if pressure_var in weather_data.columns:
            pressure_data = weather_data[pressure_var].dropna()
            pressure_decomp = perform_seasonal_decomposition(
                pressure_data, model='additive', period=365
            )
        
        if rainfall_var in weather_data.columns:
            rainfall_data = weather_data[rainfall_var].dropna()
            rainfall_decomp = perform_seasonal_decomposition(
                rainfall_data, model='additive', period=365
            )
        
        titles = ['Original Data', 'Trend', 'Seasonal', 'Residual']
        
        for i, title in enumerate(titles):
            ax1 = axes[i]
            ax2 = ax1.twinx()
            
            add_covid_background(ax1)
            
            ax1.set_zorder(1)
            ax2.set_zorder(2)
            
            if i == 0:
                if pressure_data is not None:
                    ax1.plot(pressure_data.index, pressure_data.values, 
                             color=pressure_color, alpha=0.8, linewidth=1.5, label='Pressure', zorder=10)
                if rainfall_data is not None:
                    ax2.plot(rainfall_data.index, rainfall_data.values, 
                             color=rainfall_color, alpha=0.8, linewidth=1.5, label='Rainfall', zorder=10)
            elif i == 1:
                if pressure_decomp is not None:
                    ax1.plot(pressure_decomp.trend.index, pressure_decomp.trend.values, 
                             color=pressure_color, alpha=0.8, linewidth=1.5, label='Pressure Trend', zorder=10)
                if rainfall_decomp is not None:
                    ax2.plot(rainfall_decomp.trend.index, rainfall_decomp.trend.values, 
                             color=rainfall_color, alpha=0.8, linewidth=1.5, label='Rainfall Trend', zorder=10)
            elif i == 2:
                if pressure_decomp is not None:
                    ax1.plot(pressure_decomp.seasonal.index, pressure_decomp.seasonal.values, 
                             color=pressure_color, alpha=0.8, linewidth=1.5, label='Pressure Seasonal', zorder=10)
                if rainfall_decomp is not None:
                    ax2.plot(rainfall_decomp.seasonal.index, rainfall_decomp.seasonal.values, 
                             color=rainfall_color, alpha=0.8, linewidth=1.5, label='Rainfall Seasonal', zorder=10)
            elif i == 3:
                if pressure_decomp is not None:
                    ax1.plot(pressure_decomp.resid.index, pressure_decomp.resid.values, 
                             color=pressure_color, alpha=0.8, linewidth=1.5, label='Pressure Residual', zorder=10)
                if rainfall_decomp is not None:
                    ax2.plot(rainfall_decomp.resid.index, rainfall_decomp.resid.values, 
                             color=rainfall_color, alpha=0.8, linewidth=1.5, label='Rainfall Residual', zorder=10)
            
            ax1.set_title(title, fontweight='bold')
            ax1.set_ylabel('Pressure (hPa)', color=pressure_color, fontweight='bold')
            ax2.set_ylabel('Rainfall (mm)', color=rainfall_color, fontweight='bold')
            
            ax1.tick_params(axis='y', labelcolor=pressure_color)
            ax2.tick_params(axis='y', labelcolor=rainfall_color)
            
            ax1.grid(True, alpha=0.3)
            
            if pressure_data is not None:
                format_x_axis(ax1, pressure_data.index.min(), pressure_data.index.max())
            elif rainfall_data is not None:
                format_x_axis(ax1, rainfall_data.index.min(), rainfall_data.index.max())
        
        pressure_legend = Line2D([0], [0], color=pressure_color, linewidth=2, label='Pressure')
        rainfall_legend = Line2D([0], [0], color=rainfall_color, linewidth=2, label='Rainfall')
        fig.legend(handles=[pressure_legend, rainfall_legend], 
                  bbox_to_anchor=(0.5, 0.00), loc='upper center', ncol=2)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, bottom=0.05)
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Pressure and rainfall time series decomposition (dual Y-axis) saved to: {save_path}")
        
    except Exception as e:
        print(f"Error processing pressure and rainfall data: {str(e)}")
        import traceback
        traceback.print_exc()

def plot_comprehensive_time_series_overview(save_path="./figures/analysis/time_series_overview.png"):
    print("Generating comprehensive time series overview...")
    
    fig = plt.figure(figsize=(24, 20))
    fig.suptitle('Time Series Overview', fontsize=20, fontweight='bold')
    
    flu_df = load_and_preprocess_flu_data('./data/flu14-25.csv')
    google_data = pd.read_csv('./data/googletrend.csv')
    google_data['date'] = pd.to_datetime(google_data['日期'])
    google_data = google_data.drop('日期', axis=1)
    google_data.set_index('date', inplace=True)
    google_data.columns = ['influenza', 'fever', 'cold', 'type_a', 'type_b']
    weather_data = pd.read_csv('./data/hongkong_weather_data_combined.csv')
    weather_data['date'] = pd.to_datetime(weather_data['date'])
    weather_data.set_index('date', inplace=True)
    
    ili_color = '#e74c3c'
    google_colors = ['#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#e67e22']
    weather_colors = ['#e74c3c', '#2ecc71', '#9b59b6']
    pressure_color = '#f39c12'
    rainfall_color = '#3498db'
    
    covid_start = pd.Timestamp('2020-01-01')
    covid_end = pd.Timestamp('2022-12-31')
    
    print("Drawing ILI decomposition...")
    gs1 = fig.add_gridspec(4, 1, left=0.05, right=0.48, top=0.95, bottom=0.55, hspace=0.8)
    
    ili_decomposition = perform_seasonal_decomposition_excluding_covid(
        flu_df['Positive Rate'], model='additive', period=52
    )
    
    ax_ili_orig = fig.add_subplot(gs1[0])
    ax_ili_orig.plot(flu_df.index, flu_df['Positive Rate'], 
                     color=ili_color, linewidth=2, label='ILI Positive Rate')
    ax_ili_orig.set_title('ILI Original Data', fontweight='bold', fontsize=12)
    ax_ili_orig.set_ylabel('Positive Rate (%)')
    ax_ili_orig.grid(True, alpha=0.3)
    add_covid_background(ax_ili_orig)
    
    ax_ili_trend = fig.add_subplot(gs1[1])
    trend_complete = ili_decomposition.trend.copy()
    covid_mask = (trend_complete.index >= covid_start) & (trend_complete.index <= covid_end)
    trend_complete[covid_mask] = trend_complete[covid_mask].interpolate(method='linear')
    ax_ili_trend.plot(trend_complete.index, trend_complete.values, color=ili_color, linewidth=2)
    ax_ili_trend.set_title('ILI Trend Component', fontweight='bold', fontsize=12)
    ax_ili_trend.set_ylabel('Trend')
    ax_ili_trend.grid(True, alpha=0.3)
    add_covid_background(ax_ili_trend)
    
    ax_ili_seasonal = fig.add_subplot(gs1[2])
    seasonal_complete = ili_decomposition.seasonal.copy()
    covid_mask = (seasonal_complete.index >= covid_start) & (seasonal_complete.index <= covid_end)
    seasonal_complete[covid_mask] = seasonal_complete[covid_mask].interpolate(method='linear')
    ax_ili_seasonal.plot(seasonal_complete.index, seasonal_complete.values, color=ili_color, linewidth=2)
    ax_ili_seasonal.set_title('ILI Seasonal Component', fontweight='bold', fontsize=12)
    ax_ili_seasonal.set_ylabel('Seasonal')
    ax_ili_seasonal.grid(True, alpha=0.3)
    add_covid_background(ax_ili_seasonal)
    
    ax_ili_resid = fig.add_subplot(gs1[3])
    resid_complete = ili_decomposition.resid.copy()
    covid_mask = (resid_complete.index >= covid_start) & (resid_complete.index <= covid_end)
    resid_complete[covid_mask] = resid_complete[covid_mask].interpolate(method='linear')
    ax_ili_resid.plot(resid_complete.index, resid_complete.values, color=ili_color, linewidth=2)
    ax_ili_resid.set_title('ILI Residual Component', fontweight='bold', fontsize=12)
    ax_ili_resid.set_ylabel('Residual')
    ax_ili_resid.set_xlabel('Date')
    ax_ili_resid.grid(True, alpha=0.3)
    add_covid_background(ax_ili_resid)
    
    print("Drawing Google Trends decomposition...")
    gs2 = fig.add_gridspec(4, 1, left=0.52, right=0.95, top=0.95, bottom=0.55, hspace=0.8)
    
    trend_vars = ['influenza', 'fever', 'cold', 'type_a', 'type_b']
    
    ax_google_orig = fig.add_subplot(gs2[0])
    for i, var in enumerate(trend_vars):
        if var in google_data.columns:
            ax_google_orig.plot(google_data.index, google_data[var], 
                               label=var, color=google_colors[i], alpha=0.8, linewidth=1.5)
    ax_google_orig.set_title('Google Trends Original Data', fontweight='bold', fontsize=12)
    ax_google_orig.set_ylabel('Search Volume')
    ax_google_orig.grid(True, alpha=0.3)
    add_covid_background(ax_google_orig)
    
    ax_google_trend = fig.add_subplot(gs2[1])
    ax_google_seasonal = fig.add_subplot(gs2[2])
    ax_google_resid = fig.add_subplot(gs2[3])
    
    for i, var in enumerate(trend_vars):
        if var in google_data.columns:
            var_data = google_data[var].dropna()
            if len(var_data) > 104:
                try:
                    decomposition = seasonal_decompose(var_data, model='additive', period=12)
                    
                    trend_data = decomposition.trend.copy()
                    covid_mask = (trend_data.index >= covid_start) & (trend_data.index <= covid_end)
                    trend_data[covid_mask] = trend_data[covid_mask].interpolate(method='linear')
                    ax_google_trend.plot(trend_data.index, trend_data.values, 
                                        color=google_colors[i], alpha=0.8, linewidth=1.5)
                    
                    seasonal_data = decomposition.seasonal.copy()
                    covid_mask = (seasonal_data.index >= covid_start) & (seasonal_data.index <= covid_end)
                    seasonal_data[covid_mask] = seasonal_data[covid_mask].interpolate(method='linear')
                    ax_google_seasonal.plot(seasonal_data.index, seasonal_data.values, 
                                           color=google_colors[i], alpha=0.8, linewidth=1.5)
                    
                    resid_data = decomposition.resid.copy()
                    covid_mask = (resid_data.index >= covid_start) & (resid_data.index <= covid_end)
                    resid_data[covid_mask] = resid_data[covid_mask].interpolate(method='linear')
                    ax_google_resid.plot(resid_data.index, resid_data.values, 
                                        color=google_colors[i], alpha=0.8, linewidth=1.5)
                except Exception as e:
                    print(f"Warning: Cannot decompose variable {var}: {str(e)}")
    
    ax_google_trend.set_title('Google Trends Trend Components', fontweight='bold', fontsize=12)
    ax_google_trend.set_ylabel('Trend')
    ax_google_trend.grid(True, alpha=0.3)
    add_covid_background(ax_google_trend)
    
    ax_google_seasonal.set_title('Google Trends Seasonal Components', fontweight='bold', fontsize=12)
    ax_google_seasonal.set_ylabel('Seasonal')
    ax_google_seasonal.grid(True, alpha=0.3)
    add_covid_background(ax_google_seasonal)
    
    ax_google_resid.set_title('Google Trends Residual Components', fontweight='bold', fontsize=12)
    ax_google_resid.set_ylabel('Residual')
    ax_google_resid.set_xlabel('Date')
    ax_google_resid.grid(True, alpha=0.3)
    add_covid_background(ax_google_resid)
    
    print("Drawing weather data decomposition...")
    gs3 = fig.add_gridspec(4, 1, left=0.05, right=0.48, top=0.5, bottom=0.1, hspace=0.8)
    
    weather_vars = [
        'Daily Mean Temperature (°C) at the Hong Kong Observatory',
        'Daily Mean Relative Humidity (%) at the Hong Kong Observatory',
        'Mean Wind Speed (km/h) - Kings Park'
    ]
    
    ax_weather_orig = fig.add_subplot(gs3[0])
    for i, var in enumerate(weather_vars):
        if var in weather_data.columns:
            ax_weather_orig.plot(weather_data.index, weather_data[var], 
                                label=var.split('(')[0].strip(), 
                                color=weather_colors[i], alpha=0.8, linewidth=1.5)
    ax_weather_orig.set_title('Weather Original Data', fontweight='bold', fontsize=12)
    ax_weather_orig.set_ylabel('Values')
    ax_weather_orig.grid(True, alpha=0.3)
    add_covid_background(ax_weather_orig)
    
    ax_weather_trend = fig.add_subplot(gs3[1])
    ax_weather_seasonal = fig.add_subplot(gs3[2])
    ax_weather_resid = fig.add_subplot(gs3[3])
    
    for i, var in enumerate(weather_vars):
        if var in weather_data.columns:
            var_data = weather_data[var].dropna()
            if len(var_data) > 730:
                try:
                    decomposition = seasonal_decompose(var_data, model='additive', period=365)
                    
                    trend_data = decomposition.trend.copy()
                    covid_mask = (trend_data.index >= covid_start) & (trend_data.index <= covid_end)
                    trend_data[covid_mask] = trend_data[covid_mask].interpolate(method='linear')
                    ax_weather_trend.plot(trend_data.index, trend_data.values, 
                                         color=weather_colors[i], alpha=0.8, linewidth=1.5)
                    
                    seasonal_data = decomposition.seasonal.copy()
                    covid_mask = (seasonal_data.index >= covid_start) & (seasonal_data.index <= covid_end)
                    seasonal_data[covid_mask] = seasonal_data[covid_mask].interpolate(method='linear')
                    ax_weather_seasonal.plot(seasonal_data.index, seasonal_data.values, 
                                            color=weather_colors[i], alpha=0.8, linewidth=1.5)
                    
                    resid_data = decomposition.resid.copy()
                    covid_mask = (resid_data.index >= covid_start) & (resid_data.index <= covid_end)
                    resid_data[covid_mask] = resid_data[covid_mask].interpolate(method='linear')
                    ax_weather_resid.plot(resid_data.index, resid_data.values, 
                                         color=weather_colors[i], alpha=0.8, linewidth=1.5)
                except Exception as e:
                    print(f"Warning: Cannot decompose variable {var}: {str(e)}")
    
    ax_weather_trend.set_title('Weather Trend Components', fontweight='bold', fontsize=12)
    ax_weather_trend.set_ylabel('Trend')
    ax_weather_trend.grid(True, alpha=0.3)
    add_covid_background(ax_weather_trend)
    
    ax_weather_seasonal.set_title('Weather Seasonal Components', fontweight='bold', fontsize=12)
    ax_weather_seasonal.set_ylabel('Seasonal')
    ax_weather_seasonal.grid(True, alpha=0.3)
    add_covid_background(ax_weather_seasonal)
    
    ax_weather_resid.set_title('Weather Residual Components', fontweight='bold', fontsize=12)
    ax_weather_resid.set_ylabel('Residual')
    ax_weather_resid.set_xlabel('Date')
    ax_weather_resid.grid(True, alpha=0.3)
    add_covid_background(ax_weather_resid)
    
    print("Drawing pressure and rainfall decomposition...")
    gs4 = fig.add_gridspec(4, 1, left=0.52, right=0.95, top=0.5, bottom=0.1, hspace=0.8)
    
    pressure_var = 'Daily Mean Pressure (hPa) at the Hong Kong Observatory'
    rainfall_var = 'Daily Total Rainfall (mm) at the Hong Kong Observatory'
    
    pressure_data = None
    rainfall_data = None
    pressure_decomp = None
    rainfall_decomp = None
    
    if pressure_var in weather_data.columns:
        pressure_data = weather_data[pressure_var].dropna()
        pressure_decomp = perform_seasonal_decomposition(
            pressure_data, model='additive', period=365
        )
    
    if rainfall_var in weather_data.columns:
        rainfall_data = weather_data[rainfall_var].dropna()
        rainfall_decomp = perform_seasonal_decomposition(
            rainfall_data, model='additive', period=365
        )
    
    titles = ['Original Data', 'Trend', 'Seasonal', 'Residual']
    pressure_rainfall_axes = []
    
    for i, title in enumerate(titles):
        ax1 = fig.add_subplot(gs4[i])
        ax2 = ax1.twinx()
        pressure_rainfall_axes.append(ax1)
        
        add_covid_background(ax1)
        ax1.set_zorder(1)
        ax2.set_zorder(2)
        
        if i == 0:
            if pressure_data is not None:
                ax1.plot(pressure_data.index, pressure_data.values, 
                         color=pressure_color, alpha=0.8, linewidth=1.5, zorder=10)
            if rainfall_data is not None:
                ax2.plot(rainfall_data.index, rainfall_data.values, 
                         color=rainfall_color, alpha=0.8, linewidth=1.5, zorder=10)
        elif i == 1:
            if pressure_decomp is not None:
                ax1.plot(pressure_decomp.trend.index, pressure_decomp.trend.values, 
                         color=pressure_color, alpha=0.8, linewidth=1.5, zorder=10)
            if rainfall_decomp is not None:
                ax2.plot(rainfall_decomp.trend.index, rainfall_decomp.trend.values, 
                         color=rainfall_color, alpha=0.8, linewidth=1.5, zorder=10)
        elif i == 2:
            if pressure_decomp is not None:
                ax1.plot(pressure_decomp.seasonal.index, pressure_decomp.seasonal.values, 
                         color=pressure_color, alpha=0.8, linewidth=1.5, zorder=10)
            if rainfall_decomp is not None:
                ax2.plot(rainfall_decomp.seasonal.index, rainfall_decomp.seasonal.values, 
                         color=rainfall_color, alpha=0.8, linewidth=1.5, zorder=10)
        elif i == 3:
            if pressure_decomp is not None:
                ax1.plot(pressure_decomp.resid.index, pressure_decomp.resid.values, 
                         color=pressure_color, alpha=0.8, linewidth=1.5, zorder=10)
            if rainfall_decomp is not None:
                ax2.plot(rainfall_decomp.resid.index, rainfall_decomp.resid.values, 
                         color=rainfall_color, alpha=0.8, linewidth=1.5, zorder=10)
        
        ax1.set_title(f'Pressure & Rainfall {title}', fontweight='bold', fontsize=12)
        ax1.set_ylabel('Pressure (hPa)', color=pressure_color, fontweight='bold')
        ax2.set_ylabel('Rainfall (mm)', color=rainfall_color, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor=pressure_color)
        ax2.tick_params(axis='y', labelcolor=rainfall_color)
        ax1.grid(True, alpha=0.3)
        
        if i == 3:
            ax1.set_xlabel('Date')
    
    x_start = pd.Timestamp('2014-01-01')
    x_end = pd.Timestamp('2025-01-31')
    
    all_axes = [ax_ili_orig, ax_ili_trend, ax_ili_seasonal, ax_ili_resid,
                ax_google_orig, ax_google_trend, ax_google_seasonal, ax_google_resid,
                ax_weather_orig, ax_weather_trend, ax_weather_seasonal, ax_weather_resid]
    
    all_axes.extend(pressure_rainfall_axes)
    
    for ax in all_axes:
        ax.set_xlim(x_start.value, x_end.value)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    legend_elements = []
    
    from matplotlib.lines import Line2D
    legend_elements.append(Line2D([0], [0], color=ili_color, linewidth=2, label='ILI Positive Rate'))
    
    for i, var in enumerate(trend_vars):
        legend_elements.append(Line2D([0], [0], color=google_colors[i], linewidth=1.5, label=f'Google {var}'))
    
    weather_labels = ['Temperature', 'Humidity', 'Wind Speed']
    for i, label in enumerate(weather_labels):
        legend_elements.append(Line2D([0], [0], color=weather_colors[i], linewidth=1.5, label=label))
    
    legend_elements.append(Line2D([0], [0], color=pressure_color, linewidth=1.5, label='Pressure'))
    legend_elements.append(Line2D([0], [0], color=rainfall_color, linewidth=1.5, label='Rainfall'))
    
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.02), 
               ncol=6, fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Comprehensive time series overview saved to: {save_path}")


def main():
    flu_data_path = "./data/flu14-25.csv"
    combined_output_path = "./figures/analysis/time_series_overview.png"
    
    try:
        plot_comprehensive_time_series_overview('./figures/analysis/time_series_overview.png')
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()