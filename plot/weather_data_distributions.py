import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

def load_and_preprocess_weather_data(file_path="../data/hongkong_weather_data_combined.csv"):
    try:
        df = pd.read_csv(file_path)
        
        print(f"Loading weather data: {len(df)} records")
        
        if df.columns[0] in ['date', 'Date', 'datetime', 'Datetime']:
            df[df.columns[0]] = pd.to_datetime(df[df.columns[0]])
            df.set_index(df.columns[0], inplace=True)
        else:
            try:
                df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
                df.set_index(df.columns[0], inplace=True)
            except:
                print("Warning: Cannot identify date column, continuing with numerical data")
        
        all_cols = df.columns.tolist()
        
        weather_cols = [col for col in all_cols if col not in ['date', 'Date', 'datetime', 'Datetime']]
        
        selected_columns = weather_cols
        
        weather_df = df[selected_columns].dropna()
        
        return weather_df, selected_columns
        
    except Exception as e:
        print(f"Weather data loading failed: {e}")
        return None, None

def plot_weather_distributions(save_path="../figures/analysis/weather_data_distributions.png"):
    weather_df, weather_columns = load_and_preprocess_weather_data()
    if weather_df is None or weather_columns is None:
        return
    
    n_metrics = len(weather_columns)
    if n_metrics <= 2:
        nrows, ncols = 1, n_metrics
    elif n_metrics <= 4:
        nrows, ncols = 2, 2
    elif n_metrics <= 6:
        nrows, ncols = 2, 3
    elif n_metrics <= 9:
        nrows, ncols = 3, 3
    elif n_metrics <= 12:
        nrows, ncols = 3, 4
    else:
        nrows, ncols = 4, 4
        weather_columns = weather_columns[:16]
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*4, nrows*3))
    if n_metrics == 1:
        axes = [axes]
    elif nrows == 1:
        axes = axes if hasattr(axes, '__len__') else [axes]
    else:
        axes = axes.flatten()
    
    weather_colors = ['#d62728', '#ff7f0e', '#ff6b6b', '#ffa500', '#ff4500', '#dc143c', 
                     '#e377c2', '#7f7f7f', '#17becf', '#bcbd22', '#9467bd', '#8c564b',
                     '#f7b6d3', '#c5b0d5', '#c49c94', '#dbdb8d']
    
    for i, metric in enumerate(weather_columns):
        if i >= len(axes):
            break
            
        ax = axes[i]
        data = weather_df[metric].dropna()
        
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        skewness = stats.skew(data)
        
        color = weather_colors[i % len(weather_colors)]
        kde_color = color
        
        n_bins = min(30, int(np.sqrt(len(data))))
        counts, bins, patches = ax.hist(data, bins=n_bins, density=False, alpha=0.7, 
                                  color=color, edgecolor='white', linewidth=0.5)
        
        if len(data) > 1 and data.std() > 0:
            kde_x = np.linspace(data.min(), data.max(), 200)
            kde = stats.gaussian_kde(data)
            kde_y = kde(kde_x)
            bin_width = bins[1] - bins[0]
            total_count = len(data)
            kde_y_scaled = kde_y * total_count * bin_width
            ax.plot(kde_x, kde_y_scaled, color=kde_color, linewidth=2, linestyle='-', 
                   alpha=0.9)
        
        data_max = data.max()
        data_min = data.min()
        data_range = data_max - data_min
        
        if data_range > 100:
            x_max = ((int(data_max) // 100) + 1) * 100
            x_min = (int(data_min) // 100) * 100
        elif data_range > 10:
            x_max = ((int(data_max) // 10) + 1) * 10
            x_min = (int(data_min) // 10) * 10
        else:
            x_max = int(data_max) + 1
            x_min = int(data_min)
        
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
        ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
        
        title_mapping = {
            'Daily Maximum Temperature (°C) at the Hong Kong Observatory': 'Max Temperature (°C)',
            'Daily Minimum Temperature (°C) at the Hong Kong Observatory': 'Min Temperature (°C)',
            'Daily Mean Temperature (°C) at the Hong Kong Observatory': 'Mean Temperature (°C)',
            'Daily Mean Amount of Cloud (%) at the Hong Kong Observatory': 'Cloud Cover (%)',
            'Daily Mean Pressure (hPa) at the Hong Kong Observatory': 'Pressure (hPa)',
            'Daily Total Rainfall (mm) at the Hong Kong Observatory': 'Rainfall (mm)',
            'Daily Mean Relative Humidity (%) at the Hong Kong Observatory': 'Humidity (%)',
            'Daily Mean Wet-Bulb Temperature (°C) at the Hong Kong Observatory': 'Wet-Bulb Temp (°C)',
            'Daily Total Evaporation (mm) at Kings Park': 'Evaporation (mm)',
            'Global Solar Radiation (MJ/m&sup2;) - Kings Park': 'Solar Radiation',
            'Total Bright Sunshine (hours) - Kings Park': 'Sunshine (hours)',
            'Mean Wind Speed (km/h) - Kings Park': 'Wind Speed (km/h)'
        }
        
        if metric in title_mapping:
            metric_name = title_mapping[metric]
        else:
            metric_name = metric.replace('_', ' ').title()
            if len(metric_name) > 20:
                metric_name = metric_name[:17] + '...'
        
        ax.set_title(metric_name, fontsize=10, fontweight='bold', pad=8)
        ax.set_xlabel('Value', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        
        ax.set_xlim(x_min, x_max)
        
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_facecolor('white')
        
        ax.tick_params(axis='both', which='major', labelsize=9)
    
    for i in range(len(weather_columns), len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Hong Kong Weather Data Distributions', fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f"Weather distributions saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save figure: {e}")
        import traceback
        traceback.print_exc()
    
    plt.show()
    
    return fig, axes

def main():
    print("Generating weather data distributions...")
    plot_weather_distributions()
    print("Weather data distributions completed!")

if __name__ == "__main__":
    main()