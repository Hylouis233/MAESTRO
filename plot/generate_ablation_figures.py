import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from scipy.spatial import ConvexHull
from sklearn.preprocessing import MinMaxScaler

def compute_pareto_frontier(df, x_col, y_col, maximize_x=False, maximize_y=True):
    points = df[[x_col, y_col]].values
    
    if not maximize_x:
        points[:, 0] = -points[:, 0]
    if not maximize_y:
        points[:, 1] = -points[:, 1]
    
    pareto_points = []
    for i, point in enumerate(points):
        is_pareto = True
        for j, other_point in enumerate(points):
            if i != j:
                if all(other_point >= point) and any(other_point > point):
                    is_pareto = False
                    break
        if is_pareto:
            pareto_points.append(i)
    
    return pareto_points

def plot_ablation_studies_updated(csv_file, data_json_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading component data from: {csv_file}")
    df_components = pd.read_csv(csv_file, encoding='utf-8')
    print(f"Loading data ablation results from: {data_json_file}")
    with open(data_json_file, 'r', encoding='utf-8') as f:
        data_ablation_data = json.load(f)

    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    academic_colors = {
        'primary': '#2E4057',      # Dark blue-gray
        'secondary': '#048A81',    # Teal
        'accent1': '#54C6EB',      # Light blue
        'accent2': '#A8DADC',      # Light gray-blue
        'accent3': '#F1FAEE',      # Off-white
        'warm1': '#E76F51',        # Muted orange
        'warm2': '#F4A261',        # Light orange
        'neutral1': '#6C757D',     # Gray
        'neutral2': '#ADB5BD',     # Light gray
        'success': '#52B788'       # Muted green
    }


    key_components = [
        'full_model', 'no_mamba', 'no_lstm', 'no_freq', 'no_uncertainty', 
        'no_multiscale', 'no_decomp', 'no_cross_attn', 'only_mamba', 
        'only_lstm', 'only_decomp', 'only_multiscale', 'only_freq', 
        'only_cross_attn', 'only_uncertainty', 'minimal_model'
    ]
    
    df_components_main = df_components[df_components['Model Name'].isin(key_components)].copy()
    df_components_main = df_components_main.sort_values('R²', ascending=False)
    display_names = {
        'full_model': 'Full Model',
        'no_mamba': 'w/o Mamba',
        'no_lstm': 'w/o LSTM', 
        'no_freq': 'w/o Frequency',
        'no_uncertainty': 'w/o Uncertainty',
        'no_multiscale': 'w/o Multi-scale',
        'no_decomp': 'w/o Decomposition',
        'no_cross_attn': 'w/o Cross Channel Attention',
        'only_mamba': 'Only Mamba',
        'only_lstm': 'Only LSTM',
        'only_multiscale': 'Only Multi-scale',
        'only_decomp': 'Only Decomposition',
        'only_freq': 'Only Frequency',
        'only_cross_attn': 'Only Cross Channel Attention',
        'only_uncertainty': 'Only Uncertainty',
        'minimal_model': 'Minimal Model'
    }
    
    df_components_main['display_name'] = df_components_main['Model Name'].map(display_names)
    df_data = pd.json_normalize(data_ablation_data['results'])
    
    def format_data_sources(sources):
        source_map = {'flu': 'Flu', 'google': 'Trend', 'weather': 'Weather'}
        return ' + '.join(sorted([source_map.get(s, s) for s in sources]))

    df_data['display_name'] = df_data['data_sources'].apply(format_data_sources)
    df_data = df_data.sort_values('metrics.r2', ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Comprehensive Ablation Study of the MAESTRO Model - Complete Metrics Analysis', 
                 fontsize=18, weight='bold', y=0.98)
    
    plt.subplots_adjust(hspace=0.4, wspace=0.3)

    ax0 = axes[0, 0]
    
    metrics_cols = ['MAE', 'RMSE', 'MAPE', 'R²', 'MSE', 'Total Parameters']
    heatmap_data = df_components_main[['display_name'] + metrics_cols].set_index('display_name')
    heatmap_data_display = heatmap_data.copy()
    heatmap_data_display = heatmap_data_display.rename(columns={'Total Parameters': 'Parameters'})
    for col in heatmap_data_display.columns:
        if col == 'Parameters':
            heatmap_data_display[col] = heatmap_data_display[col].apply(lambda x: f'{x:.2e}')
        else:
            heatmap_data_display[col] = heatmap_data_display[col].apply(lambda x: f'{x:.3g}')
    
    heatmap_normalized = heatmap_data.copy()
    heatmap_normalized = heatmap_normalized.rename(columns={'Total Parameters': 'Parameters'})
    for col in metrics_cols:
        display_col = 'Parameters' if col == 'Total Parameters' else col
        if col == 'R²':
            heatmap_normalized[display_col] = heatmap_data[col]
        elif col == 'Total Parameters':
            min_val, max_val = heatmap_data[col].min(), heatmap_data[col].max()
            heatmap_normalized[display_col] = 1 - (heatmap_data[col] - min_val) / (max_val - min_val)
        else:
            min_val, max_val = heatmap_data[col].min(), heatmap_data[col].max()
            heatmap_normalized[display_col] = 1 - (heatmap_data[col] - min_val) / (max_val - min_val)
    
    sns.heatmap(heatmap_normalized, annot=heatmap_data_display, fmt='', 
                cmap='RdYlBu_r', ax=ax0, 
                cbar_kws={'label': 'Normalized Performance'},
                annot_kws={'fontsize': 8})
    ax0.set_title('A. Complete Performance Metrics Heatmap', 
                  fontsize=14, weight='bold')
    ax0.set_xlabel('Performance Metrics', fontsize=11)
    ax0.set_ylabel('Model Configuration', fontsize=11)
    ax0.tick_params(axis='y', labelsize=9, rotation=0)
    ax0.tick_params(axis='x', labelsize=10, rotation=45)

    ax1 = axes[0, 1]
    data_metrics = ['metrics.mae', 'metrics.mse', 'metrics.rmse', 'metrics.r2', 'metrics.loss']
    data_display_metrics = ['MAE', 'MSE', 'RMSE', 'R²', 'Loss']
    

    x_pos = np.arange(len(df_data))
    width = 0.15
    
    colors = [academic_colors['primary'], academic_colors['secondary'], 
              academic_colors['accent1'], academic_colors['warm1'], 
              academic_colors['neutral1']]
    
    for i, (metric, display_name, color) in enumerate(zip(data_metrics, data_display_metrics, colors)):
        values = df_data[metric].values
        if display_name != 'R²':
            values = (values - values.min()) / (values.max() - values.min())
        bars = ax1.bar(x_pos + i * width, values, width, label=display_name, color=color, alpha=0.8)
        
        for j, (bar, original_value) in enumerate(zip(bars, df_data[metric].values)):
            height = bar.get_height()
            ax1.annotate(f'{original_value:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=7, rotation=0)
    
    ax1.set_title('B. Data Modality Multi-Metric Comparison', fontsize=14, weight='bold')
    ax1.set_ylabel('Normalized Performance Score', fontsize=11)
    ax1.set_xlabel('')
    ax1.set_xticks(x_pos + width * 2)
    ax1.set_xticklabels(df_data['display_name'], rotation=25)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1, 0]
    
    pareto_indices = compute_pareto_frontier(df_components_main, 'Total Parameters', 'R²', maximize_x=False, maximize_y=True)
    pareto_df = df_components_main.iloc[pareto_indices].copy()
    
    scatter = ax2.scatter(df_components_main['Total Parameters']/1e6, df_components_main['R²'], 
                         c=df_components_main['R²'], cmap='Blues', s=120, alpha=0.7, 
                         edgecolors=academic_colors['primary'])
    
    ax2.scatter(pareto_df['Total Parameters']/1e6, pareto_df['R²'], 
                c=academic_colors['warm1'], s=100, marker='^', 
                edgecolors=academic_colors['primary'], linewidth=2, 
                label='Pareto Frontier', zorder=5)
    
    pareto_sorted = pareto_df.sort_values('Total Parameters')
    ax2.plot(pareto_sorted['Total Parameters']/1e6, pareto_sorted['R²'], 
             color=academic_colors['warm1'], linestyle='--', linewidth=2, alpha=0.8, zorder=4)
    
    ax2.set_title('C. Performance vs. Complexity with Pareto Frontier', fontsize=14, weight='bold')
    ax2.set_xlabel('Trainable Parameters (Millions)', fontsize=11)
    ax2.set_ylabel('R² Score', fontsize=11)
    
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('R² Score', fontsize=10)
    
    for idx, (i, row) in enumerate(pareto_df.iterrows()):
        if idx < 3:
            xytext = (-5, 5)
            ha = 'right'
        else:
            xytext = (5, 5)
            ha = 'left'
        
        ax2.annotate(row['display_name'], 
                    (row['Total Parameters']/1e6, row['R²']), 
                    xytext=xytext, textcoords='offset points', 
                    fontsize=8, alpha=0.9, weight='bold', ha=ha)
    ax2.set_ylim(0.85, 1.05)
    
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 1]
    top_models = df_components_main.nlargest(6, 'R²')
    
    radar_models = {}
    for _, row in top_models.iterrows():
        radar_models[row['display_name']] = {
            'mae': row['MAE'],
            'mse': row['MSE'],
            'rmse': row['RMSE'], 
            'mape': row['MAPE'],
            'r2': row['R²']
        }
            
    df_radar = pd.DataFrame(radar_models).T.reset_index().rename(columns={'index': 'model'})
    

    metrics_to_plot = ['mae', 'mse', 'rmse', 'mape', 'r2']
    for metric in metrics_to_plot:
        min_val, max_val = df_radar[metric].min(), df_radar[metric].max()
        if metric == 'r2':
            df_radar[metric + '_norm'] = (df_radar[metric] - min_val) / (max_val - min_val)
        else:
            df_radar[metric + '_norm'] = 1 - (df_radar[metric] - min_val) / (max_val - min_val)
    

    labels = [m.upper() for m in metrics_to_plot]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]


    ax3.remove()
    ax3 = plt.subplot(2, 2, 4, polar=True)
    ax3.set_theta_offset(np.pi / 2)
    ax3.set_theta_direction(-1)


    radar_colors = [academic_colors['primary'], academic_colors['secondary'], 
                   academic_colors['accent1'], academic_colors['warm1'], 
                   academic_colors['warm2'], academic_colors['success']]
    
    for i, (row_idx, row) in enumerate(df_radar.iterrows()):
        values = row[[m + '_norm' for m in metrics_to_plot]].tolist()
        values += values[:1]
        color = radar_colors[i % len(radar_colors)]
        ax3.plot(angles, values, 'o-', linewidth=2, label=row['model'], color=color)
        ax3.fill(angles, values, alpha=0.15, color=color)

    ax3.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax3.tick_params(axis='x', pad=15)
    ax3.set_title('D. Top Models Multi-Metric Radar Chart', fontsize=14, weight='bold', y=1.15)
    ax3.legend(loc='upper right', bbox_to_anchor=(1.6, 1.0), fontsize=9)
    ax3.set_ylim(0, 1)
    
    plt.subplots_adjust(hspace=0.36, wspace=0.3, top=0.94, bottom=0.08, left=0.08, right=0.92)
    output_path_png = os.path.join(output_dir, 'ablation_summary.png')
    output_path_pdf = os.path.join(output_dir, 'ablation_summary.pdf')
    plt.savefig(output_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_path_pdf, bbox_inches='tight')
    
    print(f"Figures saved to: {output_path_png}")
    plt.show()


if __name__ == '__main__':
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_file = os.path.join(project_root, 'table', 'ablation_metrics_comparison.csv')
    data_json_file = os.path.join(project_root, 'results', 'ablation_tables', 'ablation_data.json')
    output_dir = os.path.join(project_root, 'figures', 'ablation')
    
    plot_ablation_studies_updated(csv_file, data_json_file, output_dir)