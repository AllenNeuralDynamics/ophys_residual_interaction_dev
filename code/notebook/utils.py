from pathlib import Path
import json
import xarray as xr
import numpy as np
from itertools import product
import matplotlib.pyplot as plt
import pickle

DATA_DIR = Path("/root/capsule/data")

def load_data(session_key, data_type='events', dm_version=None):
    dm_dir = next(DATA_DIR.glob(f"multiplane-ophys_{session_key}_*_ctl-vb-design-matrix_*"))
    if dm_version is not None:
        # check the version and load only when the version matches
        processing_json_fn = dm_dir / "processing.json"
        with open(processing_json_fn, 'r') as f:
            processing_info = json.load(f)
        version = processing_info['processing_pipeline']['data_processes']['parameters']['version']
        if version != dm_version:
            raise ValueError(f"Design matrix version mismatch: expected {dm_version}, found {version}.")

    dm_path = dm_dir / "design_matrix.nc"
    design_matrix = xr.open_dataarray(dm_path)

    data_path = dm_dir / f"{data_type}_activity_trace_matrix.nc"
    activity_trace = xr.open_dataarray(data_path)
    return design_matrix, activity_trace


def get_ophys_frame_rate(session_key, data_type='events'):
    dm_dir = next(DATA_DIR.glob(f"multiplane-ophys_{session_key}_*_ctl-vb-design-matrix_*"))
    activity_info_fn = dm_dir / f"{data_type}_activity_trace_info.npy"
    activity_info = np.load(activity_info_fn, allow_pickle=True).item()
    ophys_frame_rate = activity_info['ophys_frame_rate']
    return ophys_frame_rate


def get_run_params(session_key):
    dm_dir = next(DATA_DIR.glob(f"multiplane-ophys_{session_key}_*_ctl-vb-design-matrix_*"))
    run_params_fn = dm_dir / "run_params.json"
    with open(run_params_fn, 'r') as f:
        run_params = json.load(f)
    return run_params


def get_design_matrix_processing_parameters(session_key):
    dm_dir = next(DATA_DIR.glob(f"multiplane-ophys_{session_key}_*_ctl-vb-design-matrix_*"))
    processing_json_fn = dm_dir / "processing.json"
    with open(processing_json_fn, 'r') as f:
        processing_info = json.load(f)
    processing_parameters = processing_info['processing_pipeline']['data_processes']['parameters']
    return processing_parameters


def get_design_matrix_version(session_key):
    processing_parameters = get_design_matrix_processing_parameters(session_key)
    version = processing_parameters['version']
    return version


def get_eye_tracking_procotol(session_key):
    processing_parameters = get_design_matrix_processing_parameters(session_key)
    eye_tracking_protocol = processing_parameters['eye_tracking_protocol']
    return eye_tracking_protocol


def save_results_pickle(results, filename):
    with open(filename, 'wb') as f:
        pickle.dump(results, f)

def load_results_pickle(filename):
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    return results


def set_contig_bins(num_frames, ophys_frame_rate, contig_length_s=10):    
    contig_length = int(contig_length_s * ophys_frame_rate)
    contig_bins = np.arange(0, num_frames, contig_length)
    if contig_bins[-1] != num_frames:
        if num_frames - contig_bins[-1] < contig_length // 2:
            contig_bins[-1] = num_frames
        else:
            contig_bins = np.append(contig_bins, num_frames)
    return contig_bins


def set_contig_stratification(session_key, design_matrix, contig_bins, num_time_bins=5, kernels=['running', 'licks']):
    # in terms of contig_bins
    stratifications = []
    if num_time_bins is not None:
        bin_edges = np.linspace(0, len(contig_bins), num_time_bins+1, dtype=int)
        time_strat = [np.arange(bin_edges[i], bin_edges[i+1]) for i in range(len(bin_edges)-1)]
        stratifications.append(time_strat)
    if kernels is not None:
        run_params = get_run_params(session_key)
        run_kernels = run_params['kernels']
        dm_weights = design_matrix.weights.values
        for kernel in kernels:
            if kernel not in run_kernels:
                print(f"Kernel {kernel} not found.")
                print(f"Available kernels: {run_kernels}.")
                print("Skipping...")
                continue
            weight = f'{kernel}_0' # only using time-synced regressor
            if weight not in dm_weights:
                print(f"Weight {weight} not found in design matrix weights.")
                print("Skipping...")
                continue
            values = design_matrix.sel(weights=weight)
            if kernel == 'running':
                values = values.clip(min=0) # only consider forward running
            binned_average = [values[contig_bins[i]:contig_bins[i+1]].mean().item() for i in range(len(contig_bins)-1)]
            
            # TODO: for now only stratifying into 2 based on the mean value.
            # Consider implementing different numbers and using different metrics.
            threshold = np.mean(binned_average)
            if threshold > 0:
                strat = [np.where(np.array(binned_average) <= threshold)[0],
                         np.where(np.array(binned_average) > threshold)[0]]
                stratifications.append(strat)
    return stratifications
    

def create_contig_nested_folds(stratifications, n_outer_folds=5, n_inner_folds=5, random_state=42):
    """
    Manually distribute combinations across folds to ensure balance
    """
    np.random.seed(random_state)
    
    # Generate all combinations and their contigs
    num_strata_per_criterion = [len(strat_criterion) for strat_criterion in stratifications]
    strata_combinations = list(product(*[range(n) for n in num_strata_per_criterion]))
    
    # Get contigs for each combination
    combination_contigs = []
    for combo in strata_combinations:
        combo_contigs = None
        for crit_idx, strat_idx in enumerate(combo):
            current_contigs = set(stratifications[crit_idx][strat_idx])
            if combo_contigs is None:
                combo_contigs = current_contigs
            else:
                combo_contigs = combo_contigs.intersection(current_contigs)
        combination_contigs.append(list(combo_contigs))
    
    # Distribute each combination evenly across outer folds
    outer_folds = [[] for _ in range(n_outer_folds)]
    
    for combo_contigs in combination_contigs:
        if not combo_contigs:  # Skip empty combinations
            continue
            
        np.random.shuffle(combo_contigs)
        # Distribute contigs from this combination across all outer folds
        for i, contig in enumerate(combo_contigs):
            fold_idx = i % n_outer_folds
            outer_folds[fold_idx].append(contig)
    
    # Create nested structure
    contig_nested_folds = {}
    for outer_idx in range(n_outer_folds):
        test_contigs = outer_folds[outer_idx]
        train_contigs = []
        for fold_idx in range(n_outer_folds):
            if fold_idx != outer_idx:
                train_contigs.extend(outer_folds[fold_idx])
        
        # Create inner folds by distributing training contigs
        np.random.shuffle(train_contigs)
        inner_fold_size = len(train_contigs) // n_inner_folds
        
        inner_folds = []
        for inner_idx in range(n_inner_folds):
            start_idx = inner_idx * inner_fold_size
            end_idx = start_idx + inner_fold_size if inner_idx < n_inner_folds - 1 else len(train_contigs)
            
            val_contigs = train_contigs[start_idx:end_idx]
            inner_train_contigs = [c for c in train_contigs if c not in val_contigs]
            
            inner_folds.append({
                'train': inner_train_contigs,
                'validation': val_contigs
            })
        
        contig_nested_folds[outer_idx] = {
            'train': train_contigs,
            'test': test_contigs,
            'inner_folds': inner_folds
        }
    
    # QC
    for i in range(n_outer_folds):
        for j in range(n_inner_folds):
            assert len(set(contig_nested_folds[i]['inner_folds'][j]['train']).intersection(set(contig_nested_folds[i]['inner_folds'][j]['validation']))) == 0
            assert len(set(contig_nested_folds[i]['inner_folds'][j]['train'])) + \
                len(set(contig_nested_folds[i]['inner_folds'][j]['validation'])) == len(set(contig_nested_folds[i]['train']))

    
    return contig_nested_folds
                

def convert_contig_to_frame_folds(contig_nested_folds, contig_bins, num_frames):
    frame_nested_folds = {}
    for outer_idx, outer_data in contig_nested_folds.items():
        test_contigs = outer_data['test']
        train_contigs = outer_data['train']
        
        test_frames = []
        for contig in test_contigs:
            test_frames.extend(list(range(contig_bins[contig], contig_bins[contig+1])))
        
        train_frames = []
        for contig in train_contigs:
            train_frames.extend(list(range(contig_bins[contig], contig_bins[contig+1])))
        
        inner_folds = []
        for inner_data in outer_data['inner_folds']:
            val_contigs = inner_data['validation']
            inner_train_contigs = inner_data['train']
            
            val_frames = []
            for contig in val_contigs:
                val_frames.extend(list(range(contig_bins[contig], contig_bins[contig+1])))
            
            inner_train_frames = []
            for contig in inner_train_contigs:
                inner_train_frames.extend(list(range(contig_bins[contig], contig_bins[contig+1])))
            
            inner_folds.append({
                'train': inner_train_frames,
                'validation': val_frames
            })
        
        frame_nested_folds[outer_idx] = {
            'train': train_frames,
            'test': test_frames,
            'inner_folds': inner_folds
        }
    
    # QC
    for i in range(len(frame_nested_folds)):
        for j in range(len(frame_nested_folds[i]['inner_folds'])):
            assert len(set(frame_nested_folds[i]['inner_folds'][j]['train']).intersection(set(frame_nested_folds[i]['inner_folds'][j]['validation']))) == 0
            assert len(set(frame_nested_folds[i]['inner_folds'][j]['train'])) + \
                len(set(frame_nested_folds[i]['inner_folds'][j]['validation'])) == len(set(frame_nested_folds[i]['train']))
        assert len(set(frame_nested_folds[i]['train']).intersection(set(frame_nested_folds[i]['test']))) == 0
        assert len(set(frame_nested_folds[i]['train'] + frame_nested_folds[i]['test'])) == num_frames
    
    return frame_nested_folds


def run_mvarx_workflow(session_key, 
                      contig_length_s=10,
                      n_outer_folds=5,
                      n_inner_folds=5,
                      lag_grid=[1, 2, 3],
                      hyperopt_method='grid',   # 'grid' | 'bayesian_standard' | 'bayesian_optimized' | 'bayesian_quasi_random'
                      alpha_neuronal_grid=np.logspace(1, 6, 7),
                      alpha_exogenous_grid=np.logspace(0, 5, 7),
                      alpha_neuronal_bounds=(1e1, 1e6),
                      alpha_exogenous_bounds=(1e0, 1e5),
                      n_initial_samples=8,
                      n_bo_iterations=15,
                      random_state=None,
                      progress=True):
    """
    Complete MVARX workflow.

    hyperopt_method:
      grid
      bayesian_standard
      bayesian_optimized
      bayesian_quasi_random
    """
    import mvarx
    if random_state is None:
        random_state = np.random.randint(0, 10000)

    design_matrix, activity_traces = load_data(session_key)
    ophys_frame_rate = get_ophys_frame_rate(session_key)
    num_frames = activity_traces.shape[0]

    contig_bins = set_contig_bins(num_frames, ophys_frame_rate, contig_length_s=contig_length_s)
    stratifications = set_contig_stratification(session_key, design_matrix, contig_bins)
    contig_nested_folds = create_contig_nested_folds(stratifications,
                                                     n_outer_folds=n_outer_folds,
                                                     n_inner_folds=n_inner_folds,
                                                     random_state=random_state)
    frame_nested_folds = convert_contig_to_frame_folds(contig_nested_folds, contig_bins, num_frames)

    kwargs = dict(
        activity_traces=activity_traces,
        design_matrix=design_matrix,
        frame_nested_folds=frame_nested_folds,
        lag_grid=lag_grid,
        hyperopt_method=hyperopt_method,
        progress=progress
    )
    if hyperopt_method == 'grid':
        kwargs.update(dict(
            alpha_neuronal_grid=alpha_neuronal_grid,
            alpha_exogenous_grid=alpha_exogenous_grid
        ))
    else:
        kwargs.update(dict(
            alpha_neuronal_bounds=alpha_neuronal_bounds,
            alpha_exogenous_bounds=alpha_exogenous_bounds,
            n_initial_samples=n_initial_samples,
            n_bo_iterations=n_bo_iterations
        ))
    mvarx_results = mvarx.run_mvarx_nested_cv(**kwargs)
    return mvarx_results, design_matrix, activity_traces, frame_nested_folds
