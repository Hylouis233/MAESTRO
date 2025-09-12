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

def plot_sota_comparison(csv_file, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Loading SOTA comparison data from: {csv_file}")
    df = pd.read_csv(csv_file)
    
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    academic_colors = {
        'primary': '#2E4057',
        'secondary': '#048A81',
        'accent1': '#54C6EB',
        'accent2': '#A8DADC',
        'accent3': '#F1FAEE',
        'warm1': '#E76F51',
        'warm2': '#F4A261',
        'neutral1': '#6C757D',
        'neutral2': '#ADB5BD',
        'success': '#52B788'
    }
    
    df = df.sort_values('r2', ascending=False)
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('SOTA Models Performance Comparison - Comprehensive Analysis', 
                 fontsize=18, weight='bold', y=0.98)
    
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    
    ax0 = axes[0, 0]
    metrics_cols = ['mae', 'rmse', 'mape', 'r2']
    heatmap_data = df[['model_name'] + metrics_cols].set_index('model_name')
    
    heatmap_data_display = heatmap_data.copy()
    for col in heatmap_data_display.columns:
        heatmap_data_display[col] = heatmap_data_display[col].apply(lambda x: f'{x:.3f}')
    
    heatmap_normalized = heatmap_data.copy()
    for col in metrics_cols:
        if col == 'r2':
            heatmap_normalized[col] = heatmap_data[col]
        else:
            min_val, max_val = heatmap_data[col].min(), heatmap_data[col].max()
            heatmap_normalized[col] = 1 - (heatmap_data[col] - min_val) / (max_val - min_val)
    
    sns.heatmap(heatmap_normalized, annot=heatmap_data_display, fmt='', 
                cmap='RdYlBu_r', ax=ax0, 
                cbar_kws={'label': 'Normalized Performance'},
                annot_kws={'fontsize': 9})
    ax0.set_title('A. Performance Metrics Heatmap', fontsize=14, weight='bold')
    ax0.set_xlabel('Performance Metrics', fontsize=11)
    ax0.set_ylabel('Model', fontsize=11)
    ax0.tick_params(axis='y', labelsize=10, rotation=0)
    ax0.tick_params(axis='x', labelsize=11, rotation=0)
    
    ax1 = axes[0, 1]
    
    top_models = df.head(8)
    
    x_pos = np.arange(len(top_models))
    width = 0.2
    
    metrics_to_plot = ['mae', 'rmse', 'mape']
    colors = [academic_colors['primary'], academic_colors['secondary'], academic_colors['accent1']]
    
    for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
        values = top_models[metric]
        min_val, max_val = values.min(), values.max()
        values_norm = (values - min_val) / (max_val - min_val)
        bars = ax1.bar(x_pos + i * width, values_norm, width, 
                      label=metric.upper(), color=color, alpha=0.8)
        
        for j, (bar, original_value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax1.annotate(f'{original_value:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, rotation=0)
    
    ax1.set_title('B. Top Models Multi-Metric Comparison', fontsize=14, weight='bold')
    ax1.set_ylabel('Normalized Performance Score', fontsize=11)
    ax1.set_xlabel('Models', fontsize=11)
    ax1.set_xticks(x_pos + width)
    ax1.set_xticklabels(top_models['model_name'], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1, 0]
    
    colors_list = []
    for model in df['model_name']:
        if model.lower() == 'maestro':
            colors_list.append(academic_colors['warm1'])
        else:
            colors_list.append(academic_colors['primary'])
    
    bars = ax2.barh(range(len(df)), df['r2'], color=colors_list, alpha=0.8)
    
    for i, (bar, value) in enumerate(zip(bars, df['r2'])):
        width = bar.get_width()
        ax2.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', ha='left', va='center', fontsize=9)
    
    ax2.set_title('C. R² Score Ranking', fontsize=14, weight='bold')
    ax2.set_xlabel('R² Score', fontsize=11)
    ax2.set_ylabel('Models', fontsize=11)
    ax2.set_yticks(range(len(df)))
    ax2.set_yticklabels(df['model_name'])
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim(0, max(df['r2']) * 1.15)
    
    ax3 = axes[1, 1]
    
    top_6_models = df.head(6)
    radar_models = {}
    for _, row in top_6_models.iterrows():
        radar_models[row['model_name']] = {
            'mae': row['mae'],
            'rmse': row['rmse'], 
            'mape': row['mape'],
            'r2': row['r2']
        }
    
    df_radar = pd.DataFrame(radar_models).T.reset_index().rename(columns={'index': 'model'})
    metrics_to_plot = ['mae', 'rmse', 'mape', 'r2']
    for metric in metrics_to_plot:
        min_val, max_val = df_radar[metric].min(), df_radar[metric].max()
        if metric == 'r2':
            df_radar[metric + '_norm'] = (df_radar[metric] - min_val) / (max_val - min_val)
        else:
            df_radar[metric + '_norm'] = 1 - (df_radar[metric] - min_val) / (max_val - min_val)
    
    ax3.remove()
    ax3 = plt.subplot(2, 2, 4, polar=True)
    ax3.set_theta_offset(np.pi / 2)
    ax3.set_theta_direction(-1)
    labels = [m.upper() for m in metrics_to_plot]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    radar_colors = [academic_colors['primary'], academic_colors['secondary'], 
                   academic_colors['accent1'], academic_colors['warm1'], 
                   academic_colors['warm2'], academic_colors['success']]
    
    for i, (row_idx, row) in enumerate(df_radar.iterrows()):
        values = row[[m + '_norm' for m in metrics_to_plot]].tolist()
        values += values[:1]
        color = radar_colors[i % len(radar_colors)]
        
        linewidth = 3 if row['model'].lower() == 'maestro' else 2
        alpha_fill = 0.25 if row['model'].lower() == 'maestro' else 0.15
        
        ax3.plot(angles, values, 'o-', linewidth=linewidth, 
                label=row['model'], color=color)
        ax3.fill(angles, values, alpha=alpha_fill, color=color)
    
    ax3.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax3.tick_params(axis='x', pad=15)
    ax3.set_title('D. Top 6 Models Radar Chart', fontsize=14, weight='bold', y=1.15)
    ax3.legend(loc='upper right', bbox_to_anchor=(1.6, 1.0), fontsize=9)
    ax3.set_ylim(0, 1)
    
    plt.subplots_adjust(hspace=0.36, wspace=0.3, top=0.94, bottom=0.08, left=0.08, right=0.92)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    print(f"SOTA comparison figures saved to: {output_path}")
    plt.show()

if __name__ == '__main__':
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_file = os.path.join(project_root, 'table', 'sota_metrics_comparison.csv')
    output_path = os.path.join(project_root, 'figures', 'predictions', 'metrics_comparison.png')
    
    plot_sota_comparison(csv_file, output_path)