import os
from pathlib import Path
import json

import numpy as np
import xarray as xr
    
from lamf_analysis.code_ocean import capsule_data_utils as cdu

import kernel_tools as ktools
import load_data
import design_matrix_tools as dmtools
from DesignMatrix import DesignMatrix
# import coding_score as cs


###############################################################
# Wrapper for running both generating input matrices and fitting 
# for all the session from a mouse
# for natural images sessions only for now
def process_mouse_glm(mouse_id, version, data_type,
                    glm_path=Path('/root/capsule/scratch/glm/'),
                    natural_images_only=True):
    if isinstance(glm_path, str):
        glm_path = Path(glm_path)
    processed_date_after = None
    processed_date_before = None
    if mouse_id == 747107:
        processed_date_after = '2025-02-01' # inclusive
    elif mouse_id == 755252:
        processed_date_after = '2025-02-07' # inclusive
    elif mouse_id == 736963:
        processed_date_before = '2024-12-31' # inclusive

    success, mouse_session_df = cdu.get_mouse_session_df(mouse_id,
                                                        processed_date_after=processed_date_after,
                                                        processed_date_before=processed_date_before)
    # assert success 
    # can't assert all the sessions attached because there are cortical z-stack sessions
    # they don't have pupil and ophys processing
    # Remove them
    if success == False:
        # either one of two reasons - duplicated raw data and missing pupil data
        # If duplicated raw data, then fail
        # If missing pupil data, then remove them
        if len(np.where(mouse_session_df.num_raw_data_asset_ids.values != 1)[0]) > 0:
            raise ValueError('Multiple raw data asset ids found for a single processed data asset id')
        else:
            missing_pupil_data = np.where(mouse_session_df.pupil_data_asset_id.values == 0)[0]
            if len(missing_pupil_data) > 0:
                print(f'Missing pupil data found for {mouse_session_df.iloc[missing_pupil_data].raw_data_date.values}')
                mouse_session_df = mouse_session_df.drop(missing_pupil_data)
    assert cdu.attach_mouse_data_assets(mouse_session_df)
    session_info_df = cdu.get_session_info(mouse_id)

    if natural_images_only:
        session_info_df = session_info_df[session_info_df.stimulus.str.startswith('images_')]
        # Another temporary filter - remove extinction sessions for now
        # Due to stratification issues (with hits) - need to solve this first
        session_info_df = session_info_df[~session_info_df.session_type.str.contains('OPHYS_6_')]

    for session_key, row in session_info_df.iterrows():
        fit_fn = glm_path / f'{session_key}_glm_v{version:02}' / \
            f'glm_results_v03_{session_key}_{data_type}.npy'
        if os.path.exists(fit_fn):
            print(f'{session_key} already processed')
        else:
            print(f'Processing {session_key}')
            raw_path = row.raw_path
            generate_and_save_matrices(session_key, raw_path, data_type, version, glm_path)
            
            print(f"Done: {session_key} ({row.session_type})")
            print('---------------------------------------\n')


####################################################################################################
# Specific utils for running GLM

def build_input_kernels():
    # Passive change removed for now. (03/07/2025)
    kernels = {
        'intercept':    {'feature':'intercept',   'type':'continuous',    'length':0,     'offset':0,     'num_weights':None, 'dropout':True, 'text': 'constant value'},
        'hits':         {'feature':'hit',         'type':'discrete',      'length':2.25,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'lick to image change'},
        'misses':       {'feature':'miss',        'type':'discrete',      'length':2.25,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'no lick to image change'},
        # 'passive_change':   {'feature':'passive_change','type':'discrete','length':2.25,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'passive session image change'},
        # 'hits':         {'feature':'hit',         'type':'discrete',      'length':1.5,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'lick to image change'},
        # 'misses':       {'feature':'miss',        'type':'discrete',      'length':1.5,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'no lick to image change'},
        # 'passive_change':   {'feature':'passive_change','type':'discrete','length':1.5,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'passive session image change'},
        #'hits':         {'feature':'hit',         'type':'discrete',      'length':.75,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'lick to image change'},
        #'misses':       {'feature':'miss',        'type':'discrete',      'length':.75,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'no lick to image change'},
        #'passive_change':   {'feature':'passive_change','type':'discrete','length':.75,   'offset':0,    'num_weights':None, 'dropout':True, 'text': 'passive session image change'},
        #'post-hits':    {'feature':'hit',         'type':'discrete',      'length':1.5,   'offset':0.75,    'num_weights':None, 'dropout':True, 'text': 'lick to image change'},
        #'post-misses':  {'feature':'miss',        'type':'discrete',      'length':1.5,   'offset':0.75,    'num_weights':None, 'dropout':True, 'text': 'no lick to image change'},
        #'post-passive_change': {'feature':'passive_change','type':'discrete','length':1.5,   'offset':0.75,    'num_weights':None, 'dropout':True, 'text': 'passive session image change'},
        'omissions':        {'feature':'omissions',   'type':'discrete',  'length':3,      'offset':0,     'num_weights':None, 'dropout':True, 'text': 'image was omitted'},
        # 'omissions':        {'feature':'omissions',   'type':'discrete',  'length':1.5,      'offset':0,     'num_weights':None, 'dropout':True, 'text': 'image was omitted'},
        #'omissions':        {'feature':'omissions',   'type':'discrete',  'length':0.75,      'offset':0,     'num_weights':None, 'dropout':True, 'text': 'image was omitted'},
        #'post-omissions':   {'feature':'omissions',   'type':'discrete',  'length':2.25,   'offset':0.75,  'num_weights':None, 'dropout':True, 'text': 'images after omission'},
        'each-image':   {'feature':'each-image',  'type':'discrete',      'length':0.75,  'offset':0,     'num_weights':None, 'dropout':True, 'text': 'image presentation'},
        # 'running':      {'feature':'running',     'type':'continuous',    'length':1,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'normalized running speed'},
        # 'pupil':        {'feature':'pupil',       'type':'continuous',    'length':1,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'Z-scored pupil diameter'},
        # 'licks':        {'feature':'licks',       'type':'discrete',      'length':1,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'mouse lick'},
        'running':      {'feature':'running',     'type':'continuous',    'length':2,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'normalized running speed'},
        'pupil':        {'feature':'pupil',       'type':'continuous',    'length':2,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'Z-scored pupil diameter'},
        'licks':        {'feature':'licks',       'type':'discrete',      'length':2,     'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'mouse lick'},
        #'false_alarms':     {'feature':'false_alarm',   'type':'discrete','length':5.5,   'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'lick on catch trials'},
        #'correct_rejects':  {'feature':'correct_reject','type':'discrete','length':5.5,   'offset':-1,    'num_weights':None, 'dropout':True, 'text': 'no lick on catch trials'},
        #'time':         {'feature':'time',        'type':'continuous',    'length':0,     'offset':0,    'num_weights':None,  'dropout':True, 'text': 'linear ramp from 0 to 1'},
        #'beh_model':    {'feature':'beh_model',   'type':'continuous',    'length':.5,    'offset':-.25, 'num_weights':None,  'dropout':True, 'text': 'behavioral model weights'},
        #'lick_bouts':   {'feature':'lick_bouts',  'type':'discrete',      'length':4,     'offset':-2,   'num_weights':None,  'dropout':True, 'text': 'lick bout'},
        #'lick_model':   {'feature':'lick_model',  'type':'continuous',    'length':2,     'offset':-1,   'num_weights':None,  'dropout':True, 'text': 'lick probability from video'},
        #'groom_model':  {'feature':'groom_model', 'type':'continuous',    'length':2,     'offset':-1,   'num_weights':None,  'dropout':True, 'text': 'groom probability from video'},
    }
    ## add face motion energy PCs
    # for PC in range(5):
    #     kernels['face_motion_PC_{}'.format(PC)] = {'feature':'face_motion_PC_{}'.format(PC), 'type':'continuous', 'length':2, 'offset':-1, 'dropout':True, 'text':'PCA from face motion videos'}
    return kernels

#######################################
# For generating input matrices
def generate_activity_trace_and_design_matrices(bod_list, data_type='events'):
    ###################################################
    # Generate run_params, design matrix, and activity traces
    run_params = {'data_type': data_type}
    input_kernel_dict = build_input_kernels()

    activity_trace_list = []
    run_params_list = []
    for bod in bod_list:
        run_params = ktools.process_kernels(input_kernel_dict, run_params, bod)
        activity_trace, run_params = \
            load_data.extract_and_annotate_ophys_plane(bod, run_params)
        activity_trace_list.append(activity_trace)
        run_params_list.append(run_params)
    
    # assert all run_params are the same
    assert all([run_params == run_params_list[0] for run_params in run_params_list])
    timestamps = [r['timestamps'] for r in activity_trace_list]
    assert all([(ts == timestamps[0]).all() for ts in timestamps])
    timebins = [r['time_bins'] for r in activity_trace_list]
    assert all([(tb == timebins[0]).all() for tb in timebins])
    ophys_frame_rates = [r['ophys_frame_rate'] for r in activity_trace_list]
    assert ~np.diff(ophys_frame_rates).any()
    
    # run params should be the same across planes
    run_params = run_params_list[0]
    run_params['input_kernel_dict'] = input_kernel_dict  # add for future use

    # activity_trace session array from concatenating all planes
    activity_trace_session_arr = xr.concat([r['activity_trace_arr'] for r in activity_trace_list], dim='cell_roi_id')

    # set up a activity_trace dictionary for adding kernels
    activity_trace = {}
    activity_trace['activity_trace_arr'] = activity_trace_session_arr
    activity_trace['timestamps'] = timestamps[0]
    activity_trace['time_bins'] = timebins[0]
    activity_trace['ophys_frame_rate'] = ophys_frame_rates[0]

    # activity_trace archive for saving
    activity_trace_archive = [r['stimulus_interpolation'] for r in activity_trace_list]

    # activity_trace matrix for saving
    activity_trace_matrix = activity_trace['activity_trace_arr']

    # activity_trace info dictionary for saving
    activity_trace_info = {}
    activity_trace_info['timestamps'] = activity_trace['timestamps']
    activity_trace_info['time_bins'] = activity_trace['time_bins']
    activity_trace_info['ophys_frame_rate'] = activity_trace['ophys_frame_rate']
    
    # add kernels to the designMatrix class
    design = DesignMatrix(activity_trace['timestamps'], activity_trace['ophys_frame_rate'])
    dmtools.add_kernels(design, run_params, bod, activity_trace) # need the trace array for kernels like population mean or PC1. 
    
    # assertion
    X = design.get_X()
    assert X.shape[0] == activity_trace['activity_trace_arr'].shape[0]

    return run_params, design, activity_trace_matrix, activity_trace_info, activity_trace_archive


def generate_and_save_matrices(session_key, raw_path, data_type, version, glm_path):
    ''' Generate and save design matrix and activity trace matrix for a session
    
    Parameters
    ----------
    session_key : str
        Key for the session
    raw_path : str
        Path to the raw data folder for the session
    data_type : str
        'events' or 'dff'
    version : int
        Suffix for the design matrix file name
        For now, manually curated.
        v00: for testing (without pupil)
        v01: with pupil (pupil stratified by the mean)
        v02: kernel lenghts updated
        v03: pupil patched, all inputs and results in the same folder
    glm_path : str or Path
        Path to save the files
    
    Returns
    -------
    None
    
    '''
    bod_list = cdu.get_bod_list(raw_path)
    run_params, design, activity_trace_matrix, activity_trace_info, activity_trace_archive = \
        generate_activity_trace_and_design_matrices(bod_list, data_type=data_type)
    
    ###############
    # Save them all
    if isinstance(glm_path, str):
        glm_path = Path(glm_path)
    session_save_path = glm_path / f'{session_key}_glm_v{version:02}'
    session_save_path.mkdir(parents=True, exist_ok=True)

    # serialize sets in run_params
    run_params_keys = list(run_params.keys())
    set_inds = np.where([type(run_params[key])==set for key in run_params_keys])[0]
    for i in set_inds:
        key = run_params_keys[i]
        run_params[key] = list(run_params[key])

    run_params_fn = session_save_path / 'run_params.json'
    with open(run_params_fn, 'w') as f:
        json.dump(run_params, f, indent=4)

    design_matrix_fn = session_save_path / 'design_matrix.nc'
    X = design.get_X()
    X.to_netcdf(design_matrix_fn)

    activity_trace_matrix_fn = session_save_path / f'{data_type}_activity_trace_matrix.nc'
    if not os.path.exists(activity_trace_matrix_fn):
        activity_trace_matrix.to_netcdf(activity_trace_matrix_fn)

    activity_trace_info_fn = session_save_path / f'{data_type}_activity_trace_info.npy'
    if not os.path.exists(activity_trace_info_fn):
        np.save(activity_trace_info_fn, activity_trace_info)
        
    activity_trace_archive_fn = session_save_path / f'{data_type}_activity_trace_archive.npy'
    if not os.path.exists(activity_trace_archive_fn):
        np.save(activity_trace_archive_fn, activity_trace_archive)