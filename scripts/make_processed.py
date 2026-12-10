import sys
sys.path.insert(0, 'src')
from pathlib import Path
from gridwise.config import load_config
from gridwise.io import load_table
from gridwise.preprocess import to_hourly_grid

cfg = load_config()
df = load_table(cfg['raw_files'], cfg['columns'])
print('rows read:', len(df), '| buildings:', df['building_id'].nunique())
print('time range:', df['timestamp'].min(), 'to', df['timestamp'].max())
hourly = to_hourly_grid(df, cfg['max_gap_fill'])
print('after full hourly grid:', len(hourly), 'rows')
real = hourly['kwh'].notna() & ~hourly['imputed']
print('real readings:', int(real.sum()))
print('imputed hours:', int(hourly['imputed'].sum()))
print('still missing:', int(hourly['kwh'].isna().sum()))
print('anomaly hours (real readings only):', int(hourly.loc[real, 'label'].sum()))
print('anomaly rate (real readings only):', round(float(hourly.loc[real, 'label'].mean()) * 100, 2), '%')
out = Path(cfg['paths']['processed'])
out.mkdir(parents=True, exist_ok=True)
hourly.to_parquet(out / 'hourly.parquet', index=False)
print('saved', out / 'hourly.parquet')