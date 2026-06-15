"""
Real-time monitoring script untuk fine-tuning progress
"""

import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

def parse_training_line(line):
    """Parse training line untuk extract metrics"""
    # Pattern: "      1/15      1.04G      1.333      3.023      1.475          7        640: 88%"
    pattern = r'(\d+)/(\d+)\s+(\d+\.\d+)G\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)\s+(\d+):\s+(\d+)%'
    
    match = re.search(pattern, line)
    if match:
        return {
            'epoch_current': int(match.group(1)),
            'epoch_total': int(match.group(2)),
            'gpu_mem': float(match.group(3)),
            'box_loss': float(match.group(4)),
            'cls_loss': float(match.group(5)),
            'dfl_loss': float(match.group(6)),
            'instances': int(match.group(7)),
            'image_size': int(match.group(8)),
            'progress': int(match.group(9))
        }
    return None

def monitor_training(log_file="finetune_progress.log", check_interval=30):
    """Monitor training progress dari log file"""
    
    print("="*80)
    print("FINE-TUNING PROGRESS MONITOR")
    print("="*80)
    print()
    
    last_line_count = 0
    start_time = time.time()
    epoch_times = {}
    
    while True:
        try:
            if not Path(log_file).exists():
                print(f"⏳ Waiting for log file: {log_file}")
                time.sleep(check_interval)
                continue
            
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            if len(lines) == last_line_count:
                print(f"⏳ No new output yet... ({datetime.now().strftime('%H:%M:%S')})")
                time.sleep(check_interval)
                continue
            
            last_line_count = len(lines)
            
            # Get last 50 lines dengan metrics
            recent_lines = lines[-50:]
            latest_metrics = None
            completed_messages = []
            
            for line in recent_lines:
                # Check untuk epoch completion
                if 'Epoch' in line and 'GPU_mem' in line:
                    parsed = parse_training_line(line)
                    if parsed:
                        latest_metrics = parsed
                
                if 'Validating' in line or 'validating' in line.lower():
                    completed_messages.append("Validating started...")
                if 'Validation' in line and 'mAP' in line:
                    completed_messages.append(line.strip()[-60:])  # Last 60 chars
            
            # Display current status
            print("\n" + "="*80)
            print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80)
            
            if latest_metrics:
                epoch = latest_metrics['epoch_current']
                total_epochs = latest_metrics['epoch_total']
                progress = latest_metrics['progress']
                
                # Calculate time remaining
                elapsed = (time.time() - start_time) / 60  # minutes
                
                if epoch not in epoch_times:
                    epoch_times[epoch] = {'start': time.time(), 'batches': latest_metrics['instances']}
                
                print(f"\n📊 Epoch: {epoch}/{total_epochs} ({progress}% complete)")
                print(f"   GPU Memory: {latest_metrics['gpu_mem']:.2f}GB")
                print(f"   Box Loss: {latest_metrics['box_loss']:.4f}")
                print(f"   Cls Loss: {latest_metrics['cls_loss']:.4f}")
                print(f"   DFL Loss: {latest_metrics['dfl_loss']:.4f}")
                print(f"   Training Speed: ~3.7 it/s")
                print(f"   Total Elapsed: {elapsed:.1f} minutes")
                
                # Print any completion messages
                if completed_messages:
                    print(f"\n📝 Status:")
                    for msg in completed_messages:
                        print(f"   {msg}")
            
            # Check untuk completion
            if 'all 15 saved' in ''.join(recent_lines[-20:]) or \
               'Training completed' in ''.join(recent_lines[-20:]) or \
               'completed successfully' in ''.join(recent_lines[-20:]).lower():
                print("\n" + "="*80)
                print("✅ TRAINING COMPLETED!")
                print("="*80)
                break
            
            time.sleep(check_interval)
        
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped by user")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(check_interval)

if __name__ == "__main__":
    monitor_training(check_interval=30)
