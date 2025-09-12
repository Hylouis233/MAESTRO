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

def load_and_preprocess_flu_data(file_path="../data/flu14-25.csv"):
    try:
        df = pd.read_csv(file_path)
        
        if 'Weekly Date' in df.columns:
            df['Weekly Date'] = pd.to_datetime(df['Weekly Date'])
            df.set_index('Weekly Date', inplace=True)
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        elif 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        
        ili_columns = [col for col in df.columns if 'ili' in col.lower() or 'ILI' in col]
        if not ili_columns:
            possible_columns = [col for col in df.columns if any(keyword in col.lower() 
                              for keyword in ['case', 'count', 'number', 'total', 'rate', 'positive'])]
            if possible_columns:
                ili_columns = [possible_columns[0]]
        
        if ili_columns:
            ili_column = ili_columns[0]
            if df[ili_column].dtype == 'object' and df[ili_column].str.contains('%').any():
                df['ILI_Cases'] = pd.to_numeric(df[ili_column].str.replace('%', ''), errors='coerce')
            else:
                df['ILI_Cases'] = pd.to_numeric(df[ili_column], errors='coerce')
        else:
            raise ValueError("ILI related data column not found")
        
        df = df.dropna(subset=['ILI_Cases'])
        return df
        
    except Exception as e:
        print(f"Failed to load flu data: {e}")
        return None

def load_and_preprocess_google_trends_data(file_path="../data/googletrend.csv"):
    try:
        df = pd.read_csv(file_path)
        
        if '日期' in df.columns:
            df['日期'] = pd.to_datetime(df['日期'])
            df.set_index('日期', inplace=True)
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        elif 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        
        trend_columns = [col for col in df.columns if col not in ['日期', 'Date', 'date']]
        
        for col in trend_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.dropna()
        return df, trend_columns
        
    except Exception as e:
        print(f"Failed to load Google Trends data: {e}")
        return None, None

def load_and_preprocess_weather_data(file_path="../data/hongkong_weather_data_combined.csv"):
    try:
        df = pd.read_csv(file_path)
        
        if df.columns[0] in ['date', 'Date', 'datetime', 'Datetime']:
            df[df.columns[0]] = pd.to_datetime(df[df.columns[0]])
            df.set_index(df.columns[0], inplace=True)
        else:
            try:
                df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
                df.set_index(df.columns[0], inplace=True)
            except:
                pass
        
        weather_cols = [col for col in df.columns if col not in ['date', 'Date', 'datetime', 'Datetime']]
        weather_df = df[weather_cols].dropna()
        
        return weather_df, weather_cols
        
    except Exception as e:
        print(f"Failed to load weather data: {e}")
        return None, None

def plot_combined_distributions(save_path="../figures/analysis/combined_distributions.png"):
    flu_df = load_and_preprocess_flu_data()
    trends_df, trend_columns = load_and_preprocess_google_trends_data()
    weather_df, weather_columns = load_and_preprocess_weather_data()
    
    if flu_df is None or trends_df is None or weather_df is None:
        print("Data loading failed, cannot generate plots")
        return
    
    fig, axes = plt.subplots(3, 6, figsize=(24, 12))
    axes = axes.flatten()
    
    ili_color = '#1f77b4'
    trend_colors = ['#2ca02c', '#17becf', '#bcbd22', '#8c564b', '#9467bd']
    weather_colors = ['#d62728', '#ff7f0e', '#ff6b6b', '#ffa500', '#ff4500', '#dc143c', 
                     '#e377c2', '#7f7f7f', '#17becf', '#bcbd22', '#9467bd', '#8c564b']
    
    plot_index = 0
    
    ili_cases = flu_df['ILI_Cases'].dropna()
    ax = axes[plot_index]
    
    mean_val = ili_cases.mean()
    median_val = ili_cases.median()
    std_val = ili_cases.std()
    skewness = stats.skew(ili_cases)
    
    n_bins = min(30, int(np.sqrt(len(ili_cases))))
    counts, bins, patches = ax.hist(ili_cases, bins=n_bins, density=False, alpha=0.7, 
                              color=ili_color, edgecolor='white', linewidth=0.5)
    
    if len(ili_cases) > 1 and ili_cases.std() > 0:
        kde_x = np.linspace(ili_cases.min(), ili_cases.max(), 200)
        kde = stats.gaussian_kde(ili_cases)
        kde_y = kde(kde_x)
        bin_width = bins[1] - bins[0]
        total_count = len(ili_cases)
        kde_y_scaled = kde_y * total_count * bin_width
        ax.plot(kde_x, kde_y_scaled, color='#0d5aa7', linewidth=2, linestyle='-', alpha=0.9)
    
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
    
    data_max = ili_cases.max()
    x_max = ((int(data_max) // 10) + 1) * 10
    
    kurtosis_val = stats.kurtosis(ili_cases)
    
    ax.set_title('ILI Cases', fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel('Value', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_xlim(0, x_max)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_facecolor('white')
    ax.tick_params(axis='both', which='major', labelsize=9)
    
    stats_text = f'Mean: {mean_val:.2f}\nMedian: {median_val:.2f}\nStd: {std_val:.2f}\nSkew: {skewness:.2f}\nKurt: {kurtosis_val:.2f}'
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=8, 
            verticalalignment='top', horizontalalignment='right', 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plot_index += 1
    
    if trend_columns is not None:
        for i, keyword in enumerate(trend_columns):
            if plot_index >= len(axes):
                break
                
            ax = axes[plot_index]
            data = trends_df[keyword].dropna()
            
            mean_val = data.mean()
            median_val = data.median()
            std_val = data.std()
            skewness = stats.skew(data)
            
            color = trend_colors[i % len(trend_colors)]
            
            n_bins = min(20, int(np.sqrt(len(data))))
            counts, bins, patches = ax.hist(data, bins=n_bins, density=False, alpha=0.7, 
                                      color=color, edgecolor='white', linewidth=0.5)
            
            if len(data) > 1 and data.std() > 0:
                kde_x = np.linspace(data.min(), data.max(), 200)
                kde = stats.gaussian_kde(data)
                kde_y = kde(kde_x)
                bin_width = bins[1] - bins[0]
                total_count = len(data)
                kde_y_scaled = kde_y * total_count * bin_width
                ax.plot(kde_x, kde_y_scaled, color=color, linewidth=2, linestyle='-', alpha=0.9)
            
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
            ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
            
            data_max = data.max()
            x_max = min(100, ((int(data_max) // 10) + 1) * 10)
            
            kurtosis_val = stats.kurtosis(data)
            
            ax.set_title(f'{keyword}', fontsize=10, fontweight='bold', pad=8)
            ax.set_xlabel('Value', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_xlim(0, x_max)
            ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
            ax.set_facecolor('white')
            ax.tick_params(axis='both', which='major', labelsize=9)
            
            stats_text = f'Mean: {mean_val:.2f}\nMedian: {median_val:.2f}\nStd: {std_val:.2f}\nSkew: {skewness:.2f}\nKurt: {kurtosis_val:.2f}'
            ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=8, 
                    verticalalignment='top', horizontalalignment='right', 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plot_index += 1
    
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
    
    if weather_columns is not None:
        for i, metric in enumerate(weather_columns[:12]):
            if plot_index >= len(axes):
                break
                
            ax = axes[plot_index]
            data = weather_df[metric].dropna()
            
            mean_val = data.mean()
            median_val = data.median()
            std_val = data.std()
            skewness = stats.skew(data)
            
            color = weather_colors[i % len(weather_colors)]
            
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
                ax.plot(kde_x, kde_y_scaled, color=color, linewidth=2, linestyle='-', alpha=0.9)
            
            data_max = data.max()
            data_min = data.min()
            x_max = ((int(data_max) // 10) + 1) * 10
            x_min = (int(data_min) // 10) * 10
            
            kurtosis_val = stats.kurtosis(data)
            
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
            ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
            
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
            
            stats_text = f'Mean: {mean_val:.2f}\nMedian: {median_val:.2f}\nStd: {std_val:.2f}\nSkew: {skewness:.2f}\nKurt: {kurtosis_val:.2f}'
            ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=8, 
                    verticalalignment='top', horizontalalignment='right', 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plot_index += 1
    
    for i in range(plot_index, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle('Distribution of All Variables (ILI, Google Trends, Weather)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f"Combined distribution plot saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save plot: {e}")
    
    plt.show()
    
    return fig, axes

def main():
    print("Generating combined distribution plots...")
    plot_combined_distributions()

if __name__ == "__main__":
    main()