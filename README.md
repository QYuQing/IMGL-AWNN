# IMGL-AWNN

## Quick Start

```bash
pip install -r requirements.txt

# Run 10-fold CV (datasets: F, C, LRSSL)
python main.py --dataset F
python main.py --dataset C
python main.py --dataset LRSSL

# Run 0%-50% missing-rate benchmark
python run_missing_rate_benchmark.py --dataset F
python run_missing_rate_benchmark.py --dataset C
python run_missing_rate_benchmark.py --dataset LRSSL
```
