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
            raise ValueError("No ILI-related data columns found")
        
        df = df.dropna(subset=['ILI_Cases'])
        
        print(f"Loading data: {len(df)} records")
        
        return df
        
    except Exception as e:
        print(f"Data loading failed: {e}")
        return None

def plot_ili_distribution(save_path="../figures/analysis/ili_distribution.png"):
    flu_df = load_and_preprocess_flu_data()
    if flu_df is None:
        return
    
    ili_cases = flu_df['ILI_Cases'].dropna()
    
    mean_val = ili_cases.mean()
    median_val = ili_cases.median()
    std_val = ili_cases.std()
    skewness = stats.skew(ili_cases)
    kurtosis = stats.kurtosis(ili_cases)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ili_color = '#1f77b4'
    kde_color = '#0d5aa7'
    
    n_bins = min(50, int(np.sqrt(len(ili_cases))))
    counts, bins, patches = ax.hist(ili_cases, bins=n_bins, density=False, alpha=0.7, 
                              color=ili_color, edgecolor='white', linewidth=0.5,
                              label='Histogram')
    
    kde_x = np.linspace(ili_cases.min(), ili_cases.max(), 200)
    kde = stats.gaussian_kde(ili_cases)
    kde_y = kde(kde_x)
    bin_width = bins[1] - bins[0]
    total_count = len(ili_cases)
    kde_y_scaled = kde_y * total_count * bin_width
    ax.plot(kde_x, kde_y_scaled, color=kde_color, linewidth=2.5, linestyle='-', 
            label='KDE Curve', alpha=0.9)
    
    data_max = ili_cases.max()
    x_max = ((int(data_max) // 10) + 1) * 10
    
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, alpha=0.8, label=f'Mean ({mean_val:.1f})')
    ax.axvline(median_val, color='orange', linestyle='--', linewidth=2, alpha=0.8, label=f'Median ({median_val:.1f})')
    
    ax.set_title('Distribution of ILI Cases', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Weekly ILI Cases', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    
    ax.set_xlim(0, x_max)
    
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_facecolor('white')
    
    ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=11)
    
    plt.tight_layout()
    
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f"Figure saved to: {save_path}")
    except Exception as e:
        print(f"Failed to save figure: {e}")
    
    plt.show()
    
    return fig, ax

def main():
    print("Generating ILI distribution plot...")
    plot_ili_distribution()
    print("ILI distribution plot completed!")

if __name__ == "__main__":
    main()