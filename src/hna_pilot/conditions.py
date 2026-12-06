"""Pilot conditions: labels, palette and segment extraction.

Functions moved verbatim from HNA.utils, palette from HNA.viz
(toolbox v0.1.0).
"""
import pandas as pd

CONDITION_COLORS = {
    "RS1":   "#5DA399",   # teal - distinct from VIZ blue
    "RS2":   "#7B5BA6",   # muted purple - distinct from AUD rose
    "VIZ":   "#3B7DD8",   # blue
    "AUD":   "#C9325F",   # rose
    "MULTI": "#E08E1A",   # amber
}

CONDITION_ORDER = ("RS1", "VIZ", "AUD", "MULTI", "RS2")


def get_condition_segments(df, conditions):
    """Return a dict of start/stop indices for each condition"""
    indices = {}
    for cond in conditions:
        # Find all indices labeled as this condition
        cond_idx = df.index[df['condition_names'] == cond].tolist()
        if cond_idx:
            # Assume one continuous segment per condition
            indices[cond] = (cond_idx[0])
        else:
            indices[cond] = None
    return indices


def extract_condition_data(df, condition_name):
    """
    Extract data for a specific condition from the dataframe.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with condition_names column
    condition_name : str
        Condition name (e.g., 'RS1', 'VIZ', 'AUD', 'MULTI', 'RS2')
    
    Returns
    -------
    df_condition : pd.DataFrame
        Dataframe containing only data from start to stop of the condition
    """
    
    start_label = f'{condition_name}_start'
    stop_label = f'{condition_name}_stop'
    
    # Find start and stop indices
    start_idx = df[df['condition_names'] == start_label].index
    stop_idx = df[df['condition_names'] == stop_label].index
    
    if len(start_idx) == 0 or len(stop_idx) == 0:
        print(f"Warning: {condition_name} markers not found in dataframe")
        return None
    
    # Extract data between start and stop (inclusive)
    start = start_idx[0]
    stop = stop_idx[0]
    df_condition = df.iloc[start:stop+1].copy()
    
    duration_sec = len(df_condition) / 256
    print(f"{condition_name}: {len(df_condition)} samples ({duration_sec:.1f} seconds)")
    
    return df_condition
