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

def load_and_preprocess_google_trends_data(file_path="../data/googletrend.csv"):
    try:
        df = pd.read_csv(file_path)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        elif 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        
        trend_columns = [col for col in df.columns if col not in ['Date', 'Date', 'date']]
        
        for col in trend_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.dropna()
        
        print(f"Loaded {len(df)} records with trends: {trend_columns}")
        
        return df, trend_columns
        
    except Exception as e:
        print(f"Failed to load data: {e}")
        return None, None

def plot_google_trends_distributions(save_path="../figures/analysis/google_trends_distributions.png"):
    trends_df, trend_columns = load_and_preprocess_google_trends_data()
    if trends_df is None or trend_columns is None:
        return
    
    fig, ax = plt.subplots(figsize=(8, 10))
    
    colors = {
        'Influenza': '#2ca02c',
        'Fever': '#17becf',
        'Cold': '#bcbd22',
        'Type A': '#8c564b',
        'Type B': '#9467bd'
    }
    
    default_colors = ['#2ca02c', '#17becf', '#bcbd22', '#8c564b', '#9467bd']
    
    for i, keyword in enumerate(trend_columns):
        data = trends_df[keyword].dropna()
        
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        skewness = stats.skew(data)
        
        color = colors.get(keyword, default_colors[i % len(default_colors)])
        
        n_bins = min(30, int(np.sqrt(len(data))))
        ax.hist(data, bins=n_bins, alpha=0.6, density=True, 
               color=color, edgecolor='white', linewidth=0.5,
               label=f'{keyword} (μ={mean_val:.1f})')
    
    ax.set_title('Distribution of Google Trends Data', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Google Trends Score', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    
    ax.set_xlim(0, 100)
    
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_facecolor('white')
    
    ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, 
             fontsize=10, ncol=1)
    
    plt.tight_layout()
    
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"Figure saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save figure: {e}")
    
    plt.show()
    
    return fig, ax

def plot_google_trends_distributions_subplots(save_path="../figures/analysis/google_trends_distributions.png"):
    trends_df, trend_columns = load_and_preprocess_google_trends_data()
    if trends_df is None or trend_columns is None:
        return
    
    n_keywords = len(trend_columns)
    n_cols = 2
    n_rows = (n_keywords + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 12))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    colors = ['#2ca02c', '#17becf', '#bcbd22', '#8c564b', '#9467bd']
    
    for i, keyword in enumerate(trend_columns):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col]
        
        data = trends_df[keyword].dropna()
        
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        skewness = stats.skew(data)
        
        color = colors[i % len(colors)]
        
        n_bins = min(20, int(np.sqrt(len(data))))
        counts, bins, patches = ax.hist(data, bins=n_bins, alpha=0.7, density=False, 
               color=color, edgecolor='white', linewidth=0.5)
        
        data_max = data.max()
        x_max = ((int(data_max) // 10) + 1) * 10
        
        ax.axvline(mean_val, color='darkred', linestyle='--', linewidth=1.5, alpha=0.8)
        
        ax.set_title(f'{keyword}\n(μ={mean_val:.1f}, σ={std_val:.1f})', 
                    fontsize=11, fontweight='bold')
        ax.set_xlabel('Google Trends Score', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        
        ax.set_xlim(0, x_max)
        
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_facecolor('white')
        ax.legend(fontsize=8, loc='upper right')
    
    for i in range(n_keywords, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)
    
    fig.suptitle('Distribution of Google Trends Data', fontsize=16, fontweight='bold', y=0.95)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"Figure saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save figure: {e}")
    
    plt.show()
    
    return fig, axes

def main():
    print("Generating Google Trends distribution plots...")
    
    plot_google_trends_distributions_subplots()
    
    print("Google Trends distribution plots completed!")

if __name__ == "__main__":
    main()