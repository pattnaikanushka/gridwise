import pandas as pd


def load_table(csv_paths, colmap):
    """Read CSV files and return one tidy table with OUR column names.

    colmap maps our names to their names, for example
    {'building_id': 'building_id', 'timestamp': 'timestamp',
     'kwh': 'meter_reading', 'label': 'anomaly'}
    """
    frames = [pd.read_csv(p) for p in csv_paths]
    df = pd.concat(frames, ignore_index=True)
    rename = {theirs: ours for ours, theirs in colmap.items()}
    df = df.rename(columns=rename)
    keep = [c for c in ['building_id', 'timestamp', 'kwh', 'label'] if c in df.columns]
    df = df[keep].copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['building_id'] = df['building_id'].astype(str)
    df = df.drop_duplicates(['building_id', 'timestamp'])
    df = df.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
    return df