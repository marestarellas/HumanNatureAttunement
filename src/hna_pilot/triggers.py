"""Trigger alignment and condition annotation for the pilot protocol.

Protocol: AUDIO_SYNC presses, then RS1, three nature conditions in the
order given by config/subjects.json, then RS2 (10 start/stop triggers).
Moved verbatim from HNA.utils (toolbox v0.1.0).
"""
import numpy as np
import pandas as pd

def align_by_first_triggers(physio_df, eeg_df):
    """
    Aligns physio and eeg DataFrames by their respective first trigger event.
    Both DataFrames must have a 'triggers' column.
    Cuts both DataFrames at the later first trigger index so they remain aligned.
    Returns the sliced DataFrames.
    """
    # Find the first nonzero trigger in each DataFrame
    physio_idx = physio_df['physio_triggers'].ne(0).idxmax()
    eeg_idx = eeg_df['eeg_triggers'].ne(0).idxmax()
    print(f"Physio first trigger index: {physio_idx}, EEG first trigger index: {eeg_idx}")
    physio_aligned = physio_df.iloc[physio_idx:].reset_index(drop=True)
    eeg_aligned = eeg_df.iloc[eeg_idx:].reset_index(drop=True)
    return physio_aligned, eeg_aligned


def find_last_high_indices(merged_data, threshold=2000):
    """
    Find the last index in each consecutive run of merged_data['condition_triggers'] > threshold.
    Returns a list of indices.
    """
    high_indices = merged_data.index[merged_data['condition_triggers'] > threshold].tolist()
    high_indices = np.array(high_indices)
    if high_indices.size > 0:
        breaks = np.where(np.diff(high_indices) > 1)[0]
        last_in_run = np.append(breaks, len(high_indices) - 1)
        high_indices = high_indices[last_in_run].tolist()
    return high_indices


def annotate_conditions(merged_data, condition_indices, condition_list, sampling_rate=256):
    """
    Adds a 'condition_names' column to merged_data.
    - Merges triggers less than 1 second apart
    - Each of the first N-10 indices in condition_indices is labeled 'AUDIO_SYNC'.
    - The last 10 are mapped to their event label.
    - All other rows are 0.

    Parameters
    ----------
    merged_data : pd.DataFrame
    condition_indices : list of int
        Event indices (can be more than 10; last 10 are mapped to event labels).
    condition_list : list of str
        Three condition names, e.g. ["MULTI", "AUD", "VIZ"].
    sampling_rate : int
        Sampling rate in Hz (default: 256).

    Returns
    -------
    merged_data : pd.DataFrame
        With new column 'condition_names'.
    """
    assert len(condition_list) == 3, "Expected 3 condition names in condition_list."
    
    # Merge triggers less than 1 second apart
    min_spacing_samples = sampling_rate  # 1 second
    merged_indices = []
    
    for i, idx in enumerate(condition_indices):
        if i == 0:
            merged_indices.append(idx)
        else:
            spacing = idx - merged_indices[-1]
            if spacing >= min_spacing_samples:
                merged_indices.append(idx)
            else:
                print(f"  Merging trigger at index {idx} (spacing: {spacing/sampling_rate:.2f}s from previous)")
    
    condition_indices = merged_indices
    print(f"  After merging: {len(condition_indices)} triggers remain")
    
    assert len(condition_indices) >= 10, f"Need at least 10 indices after merging, but only have {len(condition_indices)}."

    # Labels for last 10
    last_labels = [
        'RS1_start', 'RS1_stop',
        f"{condition_list[0]}_start", f"{condition_list[0]}_stop",
        f"{condition_list[1]}_start", f"{condition_list[1]}_stop",
        f"{condition_list[2]}_start", f"{condition_list[2]}_stop",
        'RS2_start', 'RS2_stop'
    ]

    merged_data = merged_data.copy()
    merged_data['condition_names'] = 0

    # AUDIO_SYNC for all indices before the last 10
    for idx in condition_indices[:-10]:
        if 0 <= idx < len(merged_data):
            merged_data.at[idx, 'condition_names'] = 'AUDIO_SYNC'

    # Event label for the last 10
    for idx, label in zip(condition_indices[-10:], last_labels):
        if 0 <= idx < len(merged_data):
            merged_data.at[idx, 'condition_names'] = label

    return merged_data
