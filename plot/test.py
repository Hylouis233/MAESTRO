#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, mannwhitneyu, shapiro, levene, jarque_bera
import warnings
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from itertools import combinations

# Set font and style
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
warnings.filterwarnings('ignore')

class SOTAStatisticalAnalysis:
    
    def __init__(self, sota_dir: str, metrics_file: str, output_dir: str = "../figures/statistical_analysis"):
        self.sota_dir = Path(sota_dir)
        self.metrics_file = Path(metrics_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self.metrics_df = pd.read_csv(self.metrics_file)
        self.predictions_data = {}
        self.load_predictions_data()
        
        # Statistical results storage
        self.statistical_results = {}
        
    def load_predictions_data(self):
        print("Loading model prediction data...")
        
        for model_name in self.metrics_df['model_name']:
            pred_file = self.sota_dir / model_name / "test_predictions.csv"
            if pred_file.exists():
                try:
                    df = pd.read_csv(pred_file)
                    self.predictions_data[model_name] = df
                except Exception as e:
                    print(f"Failed to load {model_name}: {e}")
            else:
                print(f"Prediction file not found for {model_name}")
    
    def calculate_effect_size(self, group1: np.ndarray, group2: np.ndarray, paired: bool = True) -> float:
        if paired:
            differences = group1 - group2
            mean_diff = np.mean(differences)
            std_diff = np.std(differences, ddof=1)
            
            if std_diff == 0 or np.isclose(std_diff, 0, atol=1e-10):
                return 0.0
            
            return mean_diff / std_diff
        else:
            n1, n2 = len(group1), len(group2)
            mean_diff = np.mean(group1) - np.mean(group2)
            
            if np.isclose(mean_diff, 0, atol=1e-10):
                return 0.0
            
            pooled_std = np.sqrt(((n1 - 1) * np.var(group1, ddof=1) + (n2 - 1) * np.var(group2, ddof=1)) / (n1 + n2 - 2))
            
            if pooled_std == 0 or np.isclose(pooled_std, 0, atol=1e-10):
                return 0.0
            
            return mean_diff / pooled_std
    
    def paired_statistical_tests(self, model1: str, model2: str) -> Dict:
        if model1 not in self.predictions_data or model2 not in self.predictions_data:
            return {"error": "Model data does not exist"}
        
        errors1 = np.abs(self.predictions_data[model1]['residual'])
        errors2 = np.abs(self.predictions_data[model2]['residual'])
        
        min_len = min(len(errors1), len(errors2))
        errors1, errors2 = errors1[:min_len], errors2[:min_len]
        
        differences = errors1 - errors2
        
        results = {
            'model1': model1,
            'model2': model2,
            'n_samples': min_len,
            'mean_error1': np.mean(errors1),
            'mean_error2': np.mean(errors2),
            'std_error1': np.std(errors1, ddof=1),
            'std_error2': np.std(errors2, ddof=1),
            'mean_difference': np.mean(differences),
            'std_difference': np.std(differences, ddof=1)
        }
        
        try:
            if len(differences) >= 3:
                shapiro_stat, shapiro_p = shapiro(differences)
                results['normality_test'] = {
                    'shapiro_wilk_statistic': shapiro_stat,
                    'shapiro_wilk_p_value': shapiro_p,
                    'differences_normal': shapiro_p > 0.05
                }
            
            if len(differences) >= 8:
                if np.std(differences, ddof=1) == 0 or np.isclose(np.std(differences, ddof=1), 0, atol=1e-10):
                    results['normality_test']['jarque_bera_statistic'] = 0.0
                    results['normality_test']['jarque_bera_p_value'] = 1.0
                else:
                    jb_stat, jb_p = jarque_bera(differences)
                    results['normality_test']['jarque_bera_statistic'] = jb_stat
                    results['normality_test']['jarque_bera_p_value'] = jb_p
        except Exception as e:
            results['normality_test'] = {'error': str(e)}
        
        try:
            levene_stat, levene_p = levene(errors1, errors2)
            results['variance_equality_test'] = {
                'levene_statistic': levene_stat,
                'levene_p_value': levene_p,
                'equal_variances': levene_p > 0.05
            }
        except Exception as e:
            results['variance_equality_test'] = {'error': str(e)}
        
        try:
            if np.std(differences, ddof=1) == 0 or np.isclose(np.std(differences, ddof=1), 0, atol=1e-10):
                results['paired_ttest'] = {
                    't_statistic': 0.0,
                    'p_value': 1.0,
                    'significant': False,
                    'degrees_of_freedom': min_len - 1,
                    'test_assumption': 'Assumes normality of differences',
                    'note': 'Identical predictions - no statistical difference'
                }
            else:
                t_stat, t_pvalue = ttest_rel(errors1, errors2)
                results['paired_ttest'] = {
                    't_statistic': t_stat,
                    'p_value': t_pvalue,
                    'significant': t_pvalue < 0.05,
                    'degrees_of_freedom': min_len - 1,
                    'test_assumption': 'Assumes normality of differences'
                }
        except Exception as e:
            results['paired_ttest'] = {'error': str(e)}
        
        try:
            if np.all(differences == 0) or np.allclose(differences, 0, atol=1e-10):
                results['wilcoxon_test'] = {
                    'w_statistic': 0.0,
                    'p_value': 1.0,
                    'significant': False,
                    'test_assumption': 'Distribution-free, robust to outliers',
                    'note': 'Identical predictions - no statistical difference'
                }
            else:
                w_stat, w_pvalue = wilcoxon(errors1, errors2, zero_method='wilcox')
                results['wilcoxon_test'] = {
                    'w_statistic': w_stat,
                    'p_value': w_pvalue,
                    'significant': w_pvalue < 0.05,
                    'test_assumption': 'Distribution-free, robust to outliers'
                }
        except Exception as e:
            results['wilcoxon_test'] = {'error': str(e)}
        
        try:
            effect_size = self.calculate_effect_size(errors1, errors2, paired=True)
            results['effect_size'] = {
                'cohens_d': effect_size,
                'interpretation': self.interpret_effect_size(effect_size),
                'calculation_method': 'Paired samples Cohen\'s d'
            }
        except Exception as e:
            results['effect_size'] = {'error': str(e)}
        
        recommendations = []
        if 'normality_test' in results and 'error' not in results['normality_test']:
            if results['normality_test'].get('differences_normal', False):
                recommendations.append("Differences are normally distributed - paired t-test is appropriate")
            else:
                recommendations.append("Differences are not normally distributed - Wilcoxon test is more appropriate")
        
        if 'variance_equality_test' in results and 'error' not in results['variance_equality_test']:
            if not results['variance_equality_test'].get('equal_variances', True):
                recommendations.append("Unequal variances detected - consider robust statistical methods")
        
        results['statistical_recommendations'] = recommendations
        
        return results
    
    def interpret_effect_size(self, d: float) -> str:
        abs_d = abs(d)
        if abs_d < 0.2:
            return "Negligible effect"
        elif abs_d < 0.5:
            return "Small effect"
        elif abs_d < 0.8:
            return "Medium effect"
        else:
            return "Large effect"
    
    def comprehensive_statistical_analysis(self):
        print("Starting comprehensive statistical significance testing...")
        
        models = list(self.predictions_data.keys())
        
        test_selection_summary = {
            'parametric_used': 0, 
            'nonparametric_used': 0, 
            'both_significant': 0, 
            'conflicting_results': 0
        }
        
        comparison_count = 0
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models):
                if i < j:
                    comparison_count += 1
                    result = self.paired_statistical_tests(model1, model2)
                    
                    recommended_test = None
                    if 'normality_test' in result and 'error' not in result['normality_test']:
                        is_normal = result['normality_test'].get('differences_normal', False)
                        if is_normal:
                            recommended_test = 'paired_ttest'
                            test_selection_summary['parametric_used'] += 1
                        else:
                            recommended_test = 'wilcoxon_test'
                            test_selection_summary['nonparametric_used'] += 1
                    
                    result['recommended_test'] = recommended_test
                    
                    t_significant = False
                    w_significant = False
                    
                    if 'paired_ttest' in result and 'error' not in result['paired_ttest']:
                        t_test = result['paired_ttest']
                        t_significant = t_test['significant']
                    
                    if 'wilcoxon_test' in result and 'error' not in result['wilcoxon_test']:
                        w_test = result['wilcoxon_test']
                        w_significant = w_test['significant']
                    
                    if t_significant and w_significant:
                        test_selection_summary['both_significant'] += 1
                    elif t_significant != w_significant:
                        test_selection_summary['conflicting_results'] += 1
                    
                    if recommended_test and recommended_test in result:
                        result['primary_result'] = result[recommended_test]
                    
                    self.statistical_results[f'{model1}_vs_{model2}'] = result
        
        print(f"Completed {comparison_count} pairwise comparisons.")
        
        results_file = self.output_dir / "statistical_test_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.statistical_results, f, indent=2, ensure_ascii=False, default=str)
        
        summary_file = self.output_dir / "test_selection_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(test_selection_summary, f, indent=2, ensure_ascii=False)
    
    

    
    def plot_error_distribution_comparison(self):
        available_models = list(self.predictions_data.keys())
        
        top_4_models = []
        if 'maestro' in available_models:
            top_4_models.append('maestro')
        
        sota_file = Path(self.sota_dir).parent / "table" / "sota_metrics_comparison.csv"
        if sota_file.exists():
            sota_df = pd.read_csv(sota_file, header=None, names=['model_name', 'mae', 'rmse', 'mape', 'r2'])
            sota_df_sorted = sota_df.sort_values('r2', ascending=False)
            sota_model_names = sota_df_sorted['model_name'].tolist()
            
            for model_name in sota_model_names:
                if model_name in available_models and model_name not in top_4_models and len(top_4_models) < 4:
                    top_4_models.append(model_name)
            
            if len(top_4_models) < 4:
                remaining_models = [m for m in available_models if m not in top_4_models]
                top_4_models.extend(remaining_models[:4-len(top_4_models)])
        else:
            model_performance = []
            for model in available_models:
                if model not in top_4_models and model in self.metrics_df['model_name'].values:
                    mae = self.metrics_df[self.metrics_df['model_name'] == model]['mae'].iloc[0]
                    model_performance.append((model, mae))
            model_performance.sort(key=lambda x: x[1])
            remaining_models = [model for model, _ in model_performance[:3]]
            top_4_models.extend(remaining_models)
        
        if len(top_4_models) < 4:
            remaining_models = [m for m in available_models if m not in top_4_models]
            top_4_models.extend(remaining_models[:4-len(top_4_models)])
            
        n_models = len(top_4_models)
        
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
            'arima': 'ARIMA',
            'full_model': 'MAESTRO (Full)',
            'no_cross_attn': 'w/o Cross Channel Attention',
            'no_uncertainty': 'w/o Uncertainty',
            'no_multiscale': 'w/o Multiscale',
            'no_freq': 'w/o Frequency',
            'no_mamba': 'w/o Mamba',
            'no_lstm': 'w/o LSTM',
            'no_decomp': 'w/o Decomposition',
            'only_uncertainty': 'Only Uncertainty',
            'only_multiscale': 'Only Multiscale',
            'only_mamba': 'Only Mamba',
            'only_lstm': 'Only LSTM',
            'only_freq': 'Only Frequency',
            'only_decomp': 'Only Decomposition',
            'only_cross_attn': 'Only Cross Channel Attention',
            'minimal_model': 'Minimal Model'
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Model Prediction Error Distribution Comparison', fontsize=16, fontweight='bold')
        
        colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6', '#1ABC9C', 
                 '#E67E22', '#34495E', '#E91E63', '#FF5722', '#607D8B', '#795548']
        
        while len(colors) < n_models:
            colors.extend(colors)
        
        ax1 = axes[0, 0] if axes.ndim > 1 else axes[0]
        for i, model in enumerate(top_4_models):
            errors = np.abs(self.predictions_data[model]['residual'])
            display_name = display_names.get(model, model.upper())
            ax1.hist(errors, bins=30, alpha=0.6, label=display_name, density=True, color=colors[i])
        ax1.set_xlabel('Absolute Error')
        ax1.set_ylabel('Density')
        ax1.set_title(f'A. Error Distribution Histogram')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[0, 1] if axes.ndim > 1 else axes[1]
        error_data = [np.abs(self.predictions_data[model]['residual']) for model in top_4_models]
        display_labels = [display_names.get(model, model.upper()) for model in top_4_models]
        bp = ax2.boxplot(error_data, labels=display_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors[:n_models]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax2.set_ylabel('Absolute Error')
        ax2.set_title('B. Error Distribution Box Plot')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        
        combined_matrix = np.zeros((n_models, n_models))
        annotations = np.empty((n_models, n_models), dtype=object)
        
        for i, model1 in enumerate(top_4_models):
            for j, model2 in enumerate(top_4_models):
                if i == j:
                    combined_matrix[i, j] = 0
                    annotations[i, j] = ''
                elif i > j:
                    key1 = f'{model1}_vs_{model2}'
                    key2 = f'{model2}_vs_{model1}'
                    
                    result = None
                    if key1 in self.statistical_results:
                        result = self.statistical_results[key1]
                    elif key2 in self.statistical_results:
                        result = self.statistical_results[key2]
                    
                    if result and 'paired_ttest' in result and 'error' not in result['paired_ttest']:
                        p_val = result['paired_ttest']['p_value']
                        combined_matrix[i, j] = p_val
                        if p_val < 0.001:
                            annotations[i, j] = '<0.001***'
                        elif p_val < 0.01:
                            annotations[i, j] = f'{p_val:.3f}**'
                        elif p_val < 0.05:
                            annotations[i, j] = f'{p_val:.3f}*'
                        else:
                            annotations[i, j] = f'{p_val:.3f}'
                    else:
                        combined_matrix[i, j] = 1.0
                        annotations[i, j] = 'N/A'
                else:
                    key1 = f'{model1}_vs_{model2}'
                    key2 = f'{model2}_vs_{model1}'
                    
                    result = None
                    if key1 in self.statistical_results:
                        result = self.statistical_results[key1]
                    elif key2 in self.statistical_results:
                        result = self.statistical_results[key2]
                    
                    if result and 'effect_size' in result and 'error' not in result['effect_size']:
                        effect_size = abs(result['effect_size']['cohens_d'])
                        combined_matrix[i, j] = effect_size
                        annotations[i, j] = f'{effect_size:.3f}'
                    else:
                        combined_matrix[i, j] = 0
                        annotations[i, j] = 'N/A'
        
        lower_mask = np.triu(np.ones_like(combined_matrix, dtype=bool))
        upper_mask = np.tril(np.ones_like(combined_matrix, dtype=bool))
        
        lower_data_normalized = np.ma.masked_where(lower_mask, 1 - combined_matrix)
        upper_data_normalized = np.ma.masked_where(upper_mask, combined_matrix)
        
        im1 = ax3.imshow(lower_data_normalized, cmap='Blues', aspect='auto', vmin=0, vmax=1, alpha=0.8)
        im2 = ax3.imshow(upper_data_normalized, cmap='Blues', aspect='auto', vmin=0, vmax=2.0, alpha=0.8)
        
        for i in range(n_models):
            for j in range(n_models):
                if annotations[i, j]:
                    color = 'white' if (i > j and combined_matrix[i, j] < 0.05) or (i < j and combined_matrix[i, j] > 0.5) else 'black'
                    ax3.text(j, i, annotations[i, j], ha='center', va='center', 
                           fontsize=8, color=color, fontweight='bold')
        
        model_display_names = [display_names.get(model, model.upper()) for model in top_4_models]
        ax3.set_xticks(range(n_models))
        ax3.set_yticks(range(n_models))
        ax3.set_xticklabels(model_display_names, rotation=45, ha='right', fontsize=9)
        ax3.set_yticklabels(model_display_names, fontsize=9)
        
        ax3.set_title('C. Statistical Significance\nLower: p-values | Upper: Effect Size', fontweight='bold', fontsize=10)
        
        for spine in ax3.spines.values():
            spine.set_visible(False)
        
        ax3.grid(False)
        
        ax4 = axes[1, 1] if axes.ndim > 1 else axes[3]
        for i, model in enumerate(top_4_models):
            errors = np.abs(self.predictions_data[model]['residual'])
            display_name = display_names.get(model, model.upper())
            sorted_errors = np.sort(errors)
            y = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
            ax4.plot(sorted_errors, y, label=display_name, color=colors[i], linewidth=2)
        ax4.set_xlabel('Absolute Error')
        ax4.set_ylabel('Cumulative Probability')
        ax4.set_title(f'D. Cumulative Distribution Function')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'error_distribution_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'error_distribution_comparison.pdf', bbox_inches='tight')
        print(f"Error distribution comparison plot saved")
        plt.show()
    
    def generate_statistical_report(self):
        report_file = self.output_dir / "statistical_analysis_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# SOTA Model Statistical Significance Analysis Report\n\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 1. Data Overview\n\n")
            f.write(f"- Number of models analyzed: {len(self.predictions_data)}\n")
            f.write(f"- Number of prediction data points: {len(next(iter(self.predictions_data.values())))}\n")
            f.write(f"- Number of statistical tests: {len(self.statistical_results)}\n\n")
            
            f.write("## 2. Model Performance Ranking\n\n")
            f.write("### Sorted by R² (Descending):\n")
            sorted_by_r2 = self.metrics_df.sort_values('r2', ascending=False)
            for i, (_, row) in enumerate(sorted_by_r2.iterrows(), 1):
                f.write(f"{i}. **{row['model_name'].upper()}**: R²={row['r2']:.4f}, MAE={row['mae']:.4f}\n")
            
            f.write("\n### Sorted by MAE (Ascending):\n")
            sorted_by_mae = self.metrics_df.sort_values('mae', ascending=True)
            for i, (_, row) in enumerate(sorted_by_mae.iterrows(), 1):
                f.write(f"{i}. **{row['model_name'].upper()}**: MAE={row['mae']:.4f}, R²={row['r2']:.4f}\n")
            
            f.write("\n## 3. Statistical Significance Test Results\n\n")
            
            if 'maestro' in self.predictions_data:
                f.write("### MAESTRO vs Other Models:\n\n")
                
                for key, result in self.statistical_results.items():
                    if key.startswith('maestro_vs_'):
                        other_model = key.replace('maestro_vs_', '')
                        f.write(f"#### MAESTRO vs {other_model.upper()}\n\n")
                        
                        if 'paired_ttest' in result and 'error' not in result['paired_ttest']:
                            t_test = result['paired_ttest']
                            significance = "**Significant**" if t_test['significant'] else "Not Significant"
                            f.write(f"- **Paired t-test**: t={t_test['t_statistic']:.4f}, p={t_test['p_value']:.6f} ({significance})\n")
                        
                        if 'wilcoxon_test' in result and 'error' not in result['wilcoxon_test']:
                            w_test = result['wilcoxon_test']
                            significance = "**Significant**" if w_test['significant'] else "Not Significant"
                            f.write(f"- **Wilcoxon signed-rank test**: W={w_test['w_statistic']:.4f}, p={w_test['p_value']:.6f} ({significance})\n")
                        
                        if 'effect_size' in result and 'error' not in result['effect_size']:
                            effect = result['effect_size']
                            f.write(f"- **Effect size**: Cohen's d={effect['cohens_d']:.4f} ({effect['interpretation']})\n")
                        
                        f.write("\n")
    
    def run_complete_analysis(self):
        print("Starting SOTA statistical analysis...")
        
        self.comprehensive_statistical_analysis()
        
        print("Generating visualization charts...")
        self.plot_error_distribution_comparison()
        
        print("Generating analysis report...")
        self.generate_statistical_report()
        
        print("Analysis complete!")


def main():
    current_dir = Path(__file__).parent
    sota_dir = current_dir.parent / "table" / "sota"
    metrics_file = current_dir.parent / "table" / "sota_metrics_comparison.csv"
    output_dir = current_dir.parent / "figures" / "statistical_analysis"
    
    if not sota_dir.exists():
        print(f"Error: SOTA directory does not exist: {sota_dir}")
        return
    
    if not metrics_file.exists():
        print(f"Error: Metrics file does not exist: {metrics_file}")
        return
    
    analyzer = SOTAStatisticalAnalysis(
        sota_dir=str(sota_dir),
        metrics_file=str(metrics_file),
        output_dir=str(output_dir)
    )
    
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()