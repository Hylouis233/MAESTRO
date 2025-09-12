import os
import sys
import argparse
import subprocess
import json
from datetime import datetime
from pathlib import Path

def run_experiment(data_sources, experiment_name, base_config=None):
    print(f"Running experiment: {experiment_name}")
    
    start_time = datetime.now()
    
    cmd = ["python", "train.py"]
    
    if base_config and os.path.exists(base_config):
        cmd.extend(["--config", base_config])
    
    if data_sources:
        cmd.extend(["--data_sources"] + data_sources)
    
    cmd.extend(["--experiment_name", experiment_name])
    
    result = {
        'experiment_name': experiment_name,
        'data_sources': data_sources if data_sources else ['flu', 'google', 'weather'],
        'start_time': start_time.isoformat(),
        'command': ' '.join(cmd),
        'status': 'failed',
        'error_message': None,
        'metrics': None,
        'duration': None
    }
    
    try:
        process_result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        end_time = datetime.now()
        result['end_time'] = end_time.isoformat()
        result['duration'] = str(end_time - start_time)
        result['status'] = 'success'
        
        try:
            experiments_dir = './experiments'
            if os.path.exists(experiments_dir):
                exp_dirs = [d for d in os.listdir(experiments_dir) 
                           if os.path.isdir(os.path.join(experiments_dir, d)) and experiment_name in d]
                
                if exp_dirs:
                    latest_exp_dir = max(exp_dirs, 
                                       key=lambda x: os.path.getmtime(os.path.join(experiments_dir, x)))
                    results_file = os.path.join(experiments_dir, latest_exp_dir, 'final_results.json')
                    
                    if os.path.exists(results_file):
                        with open(results_file, 'r') as f:
                            results_data = json.load(f)
                            if 'test_metrics' in results_data:
                                result['metrics'] = results_data['test_metrics']
        except Exception as e:
            pass
        
        print("Experiment completed successfully!")
        
    except subprocess.CalledProcessError as e:
        end_time = datetime.now()
        result['end_time'] = end_time.isoformat()
        result['duration'] = str(end_time - start_time)
        result['error_message'] = str(e)
        result['stderr'] = e.stderr
        
        print(f"Experiment failed with error: {e}")
    
    return result

def main():
    parser = argparse.ArgumentParser(
        description='Run data ablation experiments for MAESTRO',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to YAML config file')
    parser.add_argument('--experiments', type=str, nargs='+', 
                       choices=['flu_only', 'flu_google', 'flu_weather', 'all_data'],
                       default=['flu_only', 'flu_google', 'flu_weather', 'all_data'])
    
    args = parser.parse_args()
    
    experiments = {
        'flu_only': {
            'data_sources': ['flu'],
            'name': f'flu_only_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        },
        'flu_google': {
            'data_sources': ['flu', 'google'],
            'name': f'flu_google_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        },
        'flu_weather': {
            'data_sources': ['flu', 'weather'],
            'name': f'flu_weather_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        },
        'all_data': {
            'data_sources': None,
            'name': f'all_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        }
    }
    
    start_time = datetime.now()
    results = []
    
    for i, exp_key in enumerate(args.experiments, 1):
        if exp_key in experiments:
            exp_config = experiments[exp_key]
            result = run_experiment(
                data_sources=exp_config['data_sources'],
                experiment_name=exp_config['name'],
                base_config=args.config
            )
            results.append(result)
            
            print(f"Saving intermediate results ({i}/{len(args.experiments)} completed)...")
            
            ablation_results = {
                'experiment_info': {
                    'total_experiments': len(args.experiments),
                    'completed_experiments': i,
                    'start_time': start_time.isoformat(),
                    'last_update': datetime.now().isoformat(),
                    'experiment_type': 'data_ablation',
                    'base_config': args.config
                },
                'results': results
            }
            
            with open('ablation_data.json', 'w') as f:
                json.dump(ablation_results, f, indent=2)
                
        else:
            print(f"Warning: Unknown experiment '{exp_key}' skipped")
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    successful_experiments = sum(1 for r in results if r['status'] == 'success')
    failed_experiments = len(results) - successful_experiments
    
    print(f"Data Ablation Study Completed!")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {successful_experiments}")
    print(f"Failed: {failed_experiments}")
    print(f"Duration: {duration}")
    
    if successful_experiments > 0:
        successful_results = [r for r in results if r['status'] == 'success' and r['metrics']]
        if successful_results:
            try:
                successful_results.sort(key=lambda x: x['metrics'].get('mae', float('inf')))
                
                print(f"Top Performing Data Combinations (by MAE):")
                for i, result in enumerate(successful_results[:3], 1):
                    metrics = result['metrics']
                    data_sources_str = '+'.join(result['data_sources'])
                    print(f"{i}. {data_sources_str}:")
                    if 'mae' in metrics:
                        print(f"   MAE: {metrics['mae']:.4f}")
                    if 'rmse' in metrics:
                        print(f"   RMSE: {metrics['rmse']:.4f}")
                    if 'r2' in metrics:
                        print(f"   R2: {metrics['r2']:.4f}")
            except Exception as e:
                print(f"Could not sort results by metrics: {e}")

if __name__ == '__main__':
    main()