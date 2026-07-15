import numpy as np
import os
import os.path

#-- Defining Helper Functions to pull corrections from experimental simulations --#
def get_correction_expt1_2(reach, trial_order):
    '''Collects the target corrections for our data, given a model simulation.

    reach_angles, numpy array, has the reach angles of every trial
    trial_order, numpy array, has the trial condition of every trial
    '''
    
    left_trial = np.where(trial_order == 4)[0] # finding the "4" and "5" clamp trials in the flattened trial array (L vs R clamp)
    right_trial = np.where(trial_order == 5)[0] # index with a [0] b/c returns a 2D tuple??? weird behaviour. 

    # initializing data structures
    all_clamps = np.empty((4,6))
    left_11 = []
    left_10 = []
    right_11 = []
    right_10 = []
    
    reach_diff = np.diff(reach) 
    for i in range(len(left_trial)):
        x = left_trial[i]
        if trial_order[x-1] == 2: # finding the reward "hit" clamps
            left_11.append(reach_diff[x])
        else:
            left_10.append(reach_diff[x])
            
        y = right_trial[i]
        if trial_order[y-1] == 2:
            right_11.append(reach_diff[y])
        else:
            right_10.append(reach_diff[y])

    all_clamps[0, :] = np.array(left_11)
    all_clamps[1, :] = np.array(left_10)
    all_clamps[2, :] = np.array(right_11)
    all_clamps[3, :] = np.array(right_10)
            
    return all_clamps

# Helper function get the error correction size from our model runs
def get_correction_expt3(reach_angles, trial_order):
    '''Collects the target corrections for our data, given a model simulation.

    reach_angles, numpy array, has the reach angles of every trial
    trial_order, numpy array, has the trial condition of every trial
    '''

    # Finding our error clamp (indices) on the right side of the target
    right_clamp_trial_indices = np.where(trial_order == 0)[0] # index with a [0] b/c returns a 2D tuple??? weird behaviour. 

    # Storing our clamp corrections
    all_clamps_corrections = np.empty((4,30))
    large_targ_corrections = []
    large_targ_rf_corrections = []
    small_targ_corrections = []
    small_targ_pun_corrections = []
    
    reach_diff = np.diff(reach_angles) 
    for i in range(len(right_clamp_trial_indices)):

        # Collecting our right clamp trials
        x = right_clamp_trial_indices[i]
        if trial_order[x-1] == 1: # large target clamps
            large_targ_corrections.append(reach_diff[x])
        elif trial_order[x-1] == 2: # large target reinforcement clamps
            large_targ_rf_corrections.append(reach_diff[x])
        elif trial_order[x-1] == 3: # small target clamps
            small_targ_corrections.append(reach_diff[x])
        elif trial_order[x-1] == 4: # small target punishment clamps
            small_targ_pun_corrections.append(reach_diff[x])
        else:
            raise ValueError("The previous trial was not a valid condition. Select a valid condition.")
            
    all_clamps_corrections[0, :] = np.array(large_targ_corrections)
    all_clamps_corrections[1, :] = np.array(large_targ_rf_corrections)
    all_clamps_corrections[2, :] = np.array(small_targ_corrections)
    all_clamps_corrections[3, :] = np.array(small_targ_pun_corrections)
            
    return all_clamps_corrections

def run_experimental_model_expt1_2(model, high_params, low_params):
    #-- Running our model --#
    N = 500 # number of subjects for each run
    high_subs = []
    low_subs = []
    corrections = np.empty((2, N, 4, 6)) #Group, Subject, Clamp, Sub-blocks (pseudorandomized)
    # Data(number of blocks/number of error clamps of each short-history type.)
    

    # Getting our model outcomes for N subjects
    for i in range(N):
        reach_high, history_high, trial_order_high = model(high_params)
        reach_low, history_low, trial_order_low = model(low_params)
        
        # Calculating our error corrections (set array elements with an array)
        # slice out a 2D structure from a 4D structure (specify two 4D indices)
        corrections[0, i] = get_correction_expt1_2(reach_high, trial_order_high) 
        corrections[1, i] = get_correction_expt1_2(reach_low, trial_order_low)
        
    return corrections

def run_experimental_model_expt3(model, params):
    #-- Running our model --#
    N = 500 # number of subjects for each run
    corrections = np.empty((N, 4, 30)) #Subject, Clamp Condition, Data (number of blocks)
    
    # Getting our model outcomes for N subjects
    for i in range(N):
        reach_angles, outcomes, trial_order = model(params) # simulating the model

        # Calculating our error corrections
        corrections[i] = get_correction_expt3(reach_angles, trial_order) # slice out a 2D structure from a 3D structure
        
    return corrections

def calc_expt1_2_model_collapsed(corrections_array):
    '''Takes in the corrections array from experiment 1 or 2 simulations and returns the low and high probability of reward 
    data collapsed across both clamp direction and short term clamp type.
    Inputs:
        corrections_array, numpy array, 2xNx4x6 numpy array
    Outputs:
        group_low_collapsed_hand, list, contains numpy arrays of the average subject error corrections across all
            four clamp types. 
    '''

    if corrections_array.shape != (2, 500, 4, 6):
        raise ValueError("Incorrect shape of corrections array.")

    avg_corrections = np.nanmean(corrections_array, axis = 3) # calculating the average correction across each clamp for each subject

    # Grabbing our average error correction for each short clamp type and direction; 
    group_avg_high_lhit = np.mean(avg_corrections[0, :, 0]) # left clamp collections
    group_avg_high_lmiss = np.mean(avg_corrections[0, :, 1])
    group_avg_high_rhit = -np.mean(avg_corrections[0, :, 2]) # right clamp corrections
    group_avg_high_rmiss = -np.mean(avg_corrections[0, :, 3])
    
    group_avg_low_lhit = np.mean(avg_corrections[1, :, 0])
    group_avg_low_lmiss = np.mean(avg_corrections[1, :, 1])
    group_avg_low_rhit = np.mean(avg_corrections[1, :, 2])
    group_avg_low_rmiss = np.mean(avg_corrections[1, :, 3])

    # Collapsing across both short-term clamp and movement direction; correcting for side!@
    group_low_collapsed_hand = np.array([avg_corrections[1, :, 0], avg_corrections[1, :, 1], 
                                   -avg_corrections[1, :, 2], -avg_corrections[1, :, 3]])
    group_high_collapsed_hand = np.array([avg_corrections[0, :, 0], avg_corrections[0, :, 1], 
                                    -avg_corrections[0, :, 2], -avg_corrections[0, :, 3]])
    

    return group_low_collapsed_hand, group_high_collapsed_hand

def calc_expt3_subject_means(all_corrections):
    '''Takes in a numpy array of the simulated error corrections across experiment 3, and returns the means of each group.  
    '''
    # Calculating our subject means
    large_targ = np.mean(all_corrections[:, 0, :], axis =1) # summing along our rows (along axis 1) to get subject avgs
    large_targ_rf = np.mean(all_corrections[:, 1, :], axis =1)
    small_targ = np.mean(all_corrections[:, 2, :], axis =1)
    small_targ_pun = np.mean(all_corrections[:, 3, :], axis =1)
    
    return {"large_targ": large_targ, "large_targ_rf": large_targ_rf, 
            "small_targ": small_targ, "small_targ_pun": small_targ_pun}

def get_most_recent_file(path, key_string = "", dateformat = "MM_DD_YYYY"):
    """
    key_string can be a single string or a list of strings
    dateformat : {"MM_DD_YYYY", "DD_MM_YYYY"}
    assumes file is a .pkl"""
    if dateformat not in ["MM_DD_YYYY", "DD_MM_YYYY"]:
        raise ValueError("Improper date format. Set dateformat to either \"MM_DD_YYYY\" or \"DD_MM_YYYY\"")
        
    for (dirpath, dirnames, filenames) in os.walk(path):
        most_recent_file = ""
        most_recent_date = {"MM": 0, "YYYY": 0, "DD": 0}
        file_components = {"prefix": "", "date": "", "extension" : ""}
       
        key_string_flag = 0
        date_flag = 0
        file_found_flag = 0
        #for every file
        for i, filename in enumerate(filenames):
            last_date = most_recent_date.copy()
            #check if key_string is in the filename and that the filename ends with the year
            if isinstance(key_string, list):
                for key in key_string:
                    if key not in filename:
                        key_string_flag = 0
                        break
                    key_string_flag = 1
            else:
                if key_string in filename:
                    key_string_flag = 1
                else:
                    key_string_flag = 0
                    
            if key_string_flag:
                prefix, extension = os.path.splitext(filename)
                file_components["prefix"] = prefix[:-10]
                file_components["extension"] = extension
                file_components["date"] = prefix[-10:]

                if file_components["date"][-4:].isnumeric():
                    date_flag = 1
                    file_found_flag = 1
                    #temp dat/time variables
                    year  = file_components["date"][-4:]
                    if dateformat == "MM_DD_YYYY":
                        day     = file_components["date"][3:5]
                        month   = file_components["date"][0:2]
                    else:
                        month = file_components["date"][3:5]
                        day   = file_components["date"][0:2]
                       
                    #Check if this file is more recent than the previous file
                    
                    
                    if int(year) >= int(most_recent_date["YYYY"]):
                        if int(year) > int(most_recent_date["YYYY"]):
                            most_recent_date["MM"] = 0 # resetting our month to 0 if year is greater
                        most_recent_date["YYYY"] = year
                        if int(month) >= int(most_recent_date["MM"]):
                            if int(month) > int(most_recent_date["MM"]):
                                most_recent_date["DD"] = 0 # reset day to 0 if we find more recent month
                            most_recent_date["MM"] = month
                            if int(day) >= int(most_recent_date["DD"]):
                                most_recent_date["DD"] = day
                                
                    if last_date != most_recent_date:
                        most_recent_file = "".join(file_components.values())

                    
        if not key_string_flag and not file_found_flag: raise FileNotFoundError(f"No file with key_string \"{key_string}\" exists.")
        if not date_flag and not file_found_flag: raise FileNotFoundError("No file with properly formatted date found.")
         
        return most_recent_file