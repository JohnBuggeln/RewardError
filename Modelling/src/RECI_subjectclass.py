# Class Dependencies
import numpy as np
import pandas as pd
import numba as nb

import math
from scipy.special import erfinv
from scipy.stats import sem
import scipy.stats as stats
import os, fnmatch, re
import dill

from scipy.stats import spearmanr, linregress

import data_visualization as dv
import analysis_utilities as au

from numba import njit, jit

# For progress bars
from tqdm.notebook import tqdm

class Error_Clamp_Dot_Subject_One_Trial():

    def __init__(self, ID, data_list, target_table, trial_table, **kwargs):
        '''Creates a subject object from the output data of the "SavingZipFiles.m" matlab script created by Jan Calalo. Will load in the trial-by-trial .csv files (that had previously been converted from C3D files), and run relevant analyses as descriped below in their helper functions.

        Args:
            ID, string, subject ID
            data_dict, list, contains dataframes of data from each trial; filtered to only have timepoints with event codes
            target_table, pandas dataframe, contains parameters for experimental targets (converted from "SavingZipFiles.m" output)
            trial_table, pandas dataframe, contains parameters for each trial in the experiment (e.g. trial no., block no.) (converted from "SavingZipFiles.m" output)
        '''

        self.SUBID = ID
        self.bla = "BLA"
        
        # optional keywords
        self.save_path = kwargs.get("save_path", "")
        self.experiment_name = kwargs.get("experiment_name", "")

        # Initializing holders for clamp data
        self.TP2_hand_angle_differences = []
        self.TP3_hand_angle_differences = []
        self.TP4_hand_angle_differences = []
        self.TP5_hand_angle_differences = []
        self.TP10_hand_angle_differences = []
        self.TP11_hand_angle_differences = []
        self.TP12_hand_angle_differences = []
        self.TP13_hand_angle_differences = []
        
        # Getting Trial information and loading in the data
        self.target_table = target_table.dropna() # Keeps track of target objects
        self.trial_table = trial_table # Comes from running through the subject files; keeps track of trial parameters
        self.data_list = data_list
        self.data = self._read_data() # creating one dataframe for all our data

        #### Running subject-level analyses at time of construction ####
        self.hand_endpoints = self._calculate_endpoints()
        self.clamp_updates = self._calculate_clamp_updates()

        # Variability Analyses
        self.std_dict = self._calculate_variability()
        

        print("Finished Analyses.")

    def __repr__(self):
        return self.SUBID
        
    def __eq__(self, x):
        return self.SUBID == x

    def _read_data(self):
        '''Reads data, and stores the trial data at each event code. 
        '''
        print(f'Loading data trials for {self.SUBID}. ')
        sub_id = self.SUBID
        trial_table = self.trial_table
    
        # Extracting our trial numbers, block rows, block steps, and trial protocol rows
        trial_numbers = trial_table['Trial_Num'].to_numpy()
        block_rows = trial_table['Block_Row'].to_numpy()
        block_steps = trial_table['Block_Step'].to_numpy()
        trial_protocol_rows = trial_table['TP_Row'].to_numpy()

        # Read in data:
        subject_data = pd.DataFrame()
        trial_data_list = []
        for trial, trial_data in enumerate(self.data_list):
            block_row = block_rows[trial]
            block_step = block_steps[trial]
            trial_protocol_row = trial_protocol_rows[trial]

            # Grab an individual trial
            # trial_data = pd.read_csv(trial_path, dtype={'Event_Codes': 'string'}, engine="c") # have to set datatype to string so pandas doesn't have a mixed dtype in column
            # add a trial number column to the dataframe for a proper long format dataframe
            trial_data['trial'] = trial

            # add a block number column to identify where we are in the experiment
            trial_data['block'] = block_row

            # Adding TP row (condition) to the dataframe
            trial_data['TP_row'] = trial_protocol_row

            # Drop NaNs in event codes to only get samples with event codes
            trial_data = trial_data.dropna(subset = 'Event_Codes')
            
            # Concatenate each trial dataframe into the overall subject dataframe
            # Notes on concat: default axis = 0, so will join vertically (along the axis) 
            # default join = 'outer'; All potential axis entries are joined (just smush DFs together). If an axis combination DNE,
            # will fill with NaN. 
            subject_data = pd.concat([subject_data, trial_data], join = 'outer' )

        #-- Cleaning up our dataframe a bit --#
        subject_data = subject_data.reset_index(drop = True)

        # shift trial number to the beginning of dataframe
        first_column = subject_data.pop('trial')

        # insert column using insert(position, column_name,
        # first_column) function
        subject_data.insert(0, 'trial', first_column)

        # shift block to the beginning of dataframe
        second_column = subject_data.pop('block')

        # insert column using insert(position,column_name,
        # first_column) function
        subject_data.insert(1, 'block', second_column)

        # shift event codes to the beginning of dataframe
        third_column = subject_data.pop('Event_Codes')

        # insert column using insert(position, column_name, first_column) function
        subject_data.insert(2, 'Event_Codes', third_column)

        # shift event codes to the beginning of dataframe
        fourth_column = subject_data.pop('TP_row')

        # insert column using insert(position, column_name, first_column) function
        subject_data.insert(2, 'TP_row', fourth_column)


        # Note on our analog channels: They display the information of our drawn endpoint (on/off, x, and y (in that order)
        
        return subject_data.reset_index(drop = True)
        
    def _calculate_endpoints(self):
        '''Takes our read in data (self.data, a dataframe), and generates a dataframe, self.hand_endpoints, which
        contains the endpoints and hand angles of all our subject's reaches for each trial.
         
        '''
        
        # Grouping our data by event code:
        event_groups = self.data.groupby("Event_Codes")

        # Extracting all the hand stop trials (TARGET_REACHED/MISSED is when participant intersects axis with the target) :
        hand_endpoints = pd.concat([event_groups.get_group('TARGET_REACHED'), event_groups.get_group('TARGET_MISSED')])
        hand_endpoints = hand_endpoints.sort_values("trial", axis=0)
        
        # Subtracting off the start position for X and Y, to transform us into the start position coordinate system
        handx_column_location = hand_endpoints.columns.get_loc('Right_HandX') + 1
        handy_column_location = hand_endpoints.columns.get_loc('Right_HandY') + 2
        hand_endpoints.insert(handx_column_location, 'Right_HandX_corrected', hand_endpoints['Right_HandX'] - 0.54) # subtract because right robot
        hand_endpoints.insert(handy_column_location, 'Right_HandY_corrected', hand_endpoints['Right_HandY'] - 0.08) # numbers from target table

        # Converting our hand positions into hand angles
        hand_x = hand_endpoints.loc[:, 'Right_HandX_corrected']
        hand_y = hand_endpoints.loc[:, 'Right_HandY_corrected']
        hand_angles = np.rad2deg(np.arctan2(hand_y, hand_x))
        
        # Adding a hand angle column to our dataframe
        event_codes_location = hand_endpoints.columns.get_loc('Event_Codes') + 1
        hand_endpoints.insert(event_codes_location, 'Hand_Angles', hand_angles)

        #-- Adding a raw hand angle metric --#
        hand_angles_side_cor = hand_angles - 90 # centering our angle around 0 (since real angles are around the y-axis) 
        hand_endpoints.insert(event_codes_location+1, 'Hand_angles_centered', hand_angles_side_cor)
        
        # Adding a condition identifier and a subject identifier
        hand_endpoints.insert(0, 'Subject_ID', self.SUBID)
        
        return hand_endpoints.reset_index(drop = True)

    def _calculate_clamp_updates(self):
        '''Uses the hand angles calculated in self._calculate_endpoints() to get the error clamp udates.
        '''

        #-- Parsing out the clamp conditions --#
        # Note that 6,7,8,9 are ommitted because those are the veridical feedback conditions

        
        # 2: Big target, RF, L
        # 3: Big target, RF, R
        # 4: Small target, PF, L
        # 5: Small target, PF, R
        # 10: Big target, L
        # 11: Big target, R
        # 12: Small target, L
        # 13: Small target, R
        
        # Selecting the n+1 trials for each clamp
        TP2_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 2]
        TP2_next_trial_index = TP2_df.index + 1 # original trial index is preserved in new dataframe so we can do this
        
        TP3_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 3]
        TP3_next_trial_index = TP3_df.index + 1
        
        TP4_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 4]
        TP4_next_trial_index = TP4_df.index + 1
        
        TP5_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 5]
        TP5_next_trial_index = TP5_df.index + 1
        
        TP10_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 10]
        TP10_next_trial_index = TP10_df.index + 1
        
        TP11_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 11]
        TP11_next_trial_index = TP11_df.index + 1
        
        TP12_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 12]
        TP12_next_trial_index = TP12_df.index + 1
        
        TP13_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 13]
        TP13_next_trial_index = TP13_df.index + 1

        # Grabbing the nth and n+1 trials (...07/31/2025 realized there was probably a convenience fxn for this)
        TP2_diff_trial_index = TP2_next_trial_index.values.tolist()  # appending the lists
        TP2_clamp_trials = self.hand_endpoints.iloc[TP2_df.index.tolist()]
        TP2_next_trials = self.hand_endpoints.iloc[TP2_diff_trial_index]
        self.TP2_hand_angle_differences = -(TP2_next_trials["Hand_angles_centered"].to_numpy() - TP2_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP3_diff_trial_index = TP3_next_trial_index.values.tolist()  # appending the lists
        TP3_clamp_trials = self.hand_endpoints.iloc[TP3_df.index.tolist()]
        TP3_next_trials = self.hand_endpoints.iloc[TP3_diff_trial_index]
        self.TP3_hand_angle_differences = -(TP3_next_trials["Hand_angles_centered"].to_numpy() - TP3_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP4_diff_trial_index = TP4_next_trial_index.values.tolist()  # appending the lists
        TP4_clamp_trials = self.hand_endpoints.iloc[TP4_df.index.tolist()]
        TP4_next_trials = self.hand_endpoints.iloc[TP4_diff_trial_index]
        self.TP4_hand_angle_differences = -(TP4_next_trials["Hand_angles_centered"].to_numpy() - TP4_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP5_diff_trial_index = TP5_next_trial_index.values.tolist()  # appending the lists
        TP5_clamp_trials = self.hand_endpoints.iloc[TP5_df.index.tolist()]
        TP5_next_trials = self.hand_endpoints.iloc[TP5_diff_trial_index]
        self.TP5_hand_angle_differences = -(TP5_next_trials["Hand_angles_centered"].to_numpy() - TP5_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP10_diff_trial_index = TP10_next_trial_index.values.tolist()  # appending the lists
        TP10_clamp_trials = self.hand_endpoints.iloc[TP10_df.index.tolist()]
        TP10_next_trials = self.hand_endpoints.iloc[TP10_diff_trial_index]
        self.TP10_hand_angle_differences = -(TP10_next_trials["Hand_angles_centered"].to_numpy() - TP10_clamp_trials["Hand_angles_centered"].to_numpy())
        
        TP11_diff_trial_index = TP11_next_trial_index.values.tolist()  # appending the lists
        TP11_clamp_trials = self.hand_endpoints.iloc[TP11_df.index.tolist()]
        TP11_next_trials = self.hand_endpoints.iloc[TP11_diff_trial_index]
        self.TP11_hand_angle_differences = -(TP11_next_trials["Hand_angles_centered"].to_numpy() - TP11_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP12_diff_trial_index = TP12_next_trial_index.values.tolist()  # appending the lists
        TP12_clamp_trials = self.hand_endpoints.iloc[TP12_df.index.tolist()]
        TP12_next_trials = self.hand_endpoints.iloc[TP12_diff_trial_index]
        self.TP12_hand_angle_differences = -(TP12_next_trials["Hand_angles_centered"].to_numpy() - TP12_clamp_trials["Hand_angles_centered"].to_numpy()) 
        
        TP13_diff_trial_index = TP13_next_trial_index.values.tolist()  # appending the lists
        TP13_clamp_trials = self.hand_endpoints.iloc[TP13_df.index.tolist()]
        TP13_next_trials = self.hand_endpoints.iloc[TP13_diff_trial_index]
        self.TP13_hand_angle_differences = -(TP13_next_trials["Hand_angles_centered"].to_numpy() - TP13_clamp_trials["Hand_angles_centered"].to_numpy()) 

        return

    def _calculate_variability(self):
        '''Selects the trials by trial type and calculates the variability (standard deviation) across each condition. Stores the variability as a dataframe
        in the subject-object as an attribute upon construction.
        '''
        
        #-- Calculating the variability for each condition --#

        #-- Non-clamp trials reference --#
        # 1: Baseline
        # 6: Big target, veridical
        # 7: Small target, veridical
        # 8: Big target, R feedback, veridical
        # 9: Small target, P feedback, veridical

        #-- Clamp trials reference --#
        # 2: Big target, RF, L
        # 3: Big target, RF, R
        # 4: Small target, PF, L
        # 5: Small target, PF, R
        # 10: Big target, L
        # 11: Big target, R
        # 12: Small target, L
        # 13: Small target, R
        
        # NON CLAMPS
        # Grab the conditions that have the same kind of feedback (including clamps and baseline)
        TP1_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 1]
        TP6_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 6]
        TP7_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 7]
        TP8_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 8]
        TP9_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 9]
        
        # Calculating our variability per condition
        TP1_std = TP1_df["Hand_angles_centered"][:30].std() # no feedback portion of baseline
        TP6_std = TP6_df["Hand_angles_centered"].std()
        TP7_std = TP7_df["Hand_angles_centered"].std()
        TP8_std = TP8_df["Hand_angles_centered"].std()
        TP9_std = TP9_df["Hand_angles_centered"].std()

        # CLAMPS
        TP2_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 2]
        TP3_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 3]
        TP4_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 4]
        TP5_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 5]
        TP10_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 10]
        TP11_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 11]
        TP12_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 12]
        TP13_df = self.hand_endpoints[self.hand_endpoints['TP_row'] == 13]

        # VAriabilitity (std)
        TP2_std = TP2_df["Hand_angles_centered"].std()
        TP3_std = TP3_df["Hand_angles_centered"].std()
        TP4_std = TP4_df["Hand_angles_centered"].std()
        TP5_std = TP5_df["Hand_angles_centered"].std()
        TP10_std = TP10_df["Hand_angles_centered"].std()
        TP11_std = TP11_df["Hand_angles_centered"].std()
        TP12_std = TP12_df["Hand_angles_centered"].std()
        TP13_std = TP13_df["Hand_angles_centered"].std()
        
        # Creating our dictionary
        var_dict = {"TP1_std": TP1_std, "TP6_std": TP6_std, "TP7_std": TP7_std, "TP8_std": TP8_std, "TP9_std": TP9_std,
                   "TP2_std" : TP2_std, "TP3_std": TP3_std, "TP4_std": TP4_std, "TP5_std": TP5_std, "TP10_std": TP10_std, "TP11_std": TP11_std,
                   "TP12_std":TP11_std, "TP13_std": TP13_std}

        return var_dict

    # def _calc_baseline_stats(self):
    #     pass

    # def _get_xy(self, Condition):
    #     '''Grabs the xy positions from the hand at the moment it reaches the target.
    #     Condition, list, contains dataframes with the data from each trial
    #     '''
        
    #     N = len(Condition)
    #     x_pos, y_pos = np.zeros(N)*np.nan, np.zeros(N)*np.nan
    #     start_x, start_y = self.Target_Table['X'][0]/100, self.Target_Table['Y'][0]/100

    #     event_code = "TARGET_REACHED" # Taking the hand angle from 
    #     for i in range(N):
    #         df = Condition[i]
            
    #         if df[df['Event_Codes'] == event_code]['Right_HandX'].empty: # participant does not reach the target
    #             # masking with *Series* boolean index; this will grab each row that is 'true'
    #             # Like numpy arrays, you can pass a 'Series' of booleans to conditional grab certain items. The default is to select the entire row in which 
    #             # the column condition is true.
    #             x_pos[i] =  float(df[ df['Event_Codes'] == "TARGET_MISSED" ]['Right_HandX'].iloc[0]) - start_x 
    #             y_pos[i] =  float(df[ df['Event_Codes'] == "TARGET_MISSED" ]['Right_HandY'].iloc[0]) - start_y
    #         else:
    #             x_pos[i] =  float(df[ df['Event_Codes'] == event_code ]['Right_HandX'].iloc[0]) - start_x
    #             y_pos[i] =  float(df[ df['Event_Codes'] == event_code ]['Right_HandY'].iloc[0]) - start_y
            
    #     return x_pos, y_pos
        
    # def _get_reach_angle(self, condition):
    #     hyp = (self.x_pos[condition]**2 + self.y_pos[condition]**2) **.5
    #     rad = np.arcsin(self.x_pos[condition]/hyp)
    #     return np.rad2deg(rad)
        

    ### Variability Analyses ###

    ### Calculating clamp updates and statistics ###
        
    #####################################################################################################################

    
    def save_data(self):
        if self.experiment_name != "":
            dill.dump(self, open(os.path.join(self.save_path, f"{self.experiment_name}_{self.ID}.pkl"), "wb"))
        else:
            dill.dump(self, open(os.path.join(self.save_path, f"{self.ID}.pkl"), "wb"))

    # Decorates our function in the class namespace without attaching it to an instance of a class!
    # decorators let you create a new function that has been wrapped in 'more' functionality (https://realpython.com/primer-on-python-decorators/
    @classmethod
    def from_pickle(cls, filePath, subID, exp_name = ""):
        if exp_name != "":
            full_path = os.path.join(filePath, f"{exp_name}_Subject_{subID}.pkl")
        else:
            full_path = os.path.join(filePath, f"Subject_{subID}.pkl")
            
        return dill.load(open(full_path, "rb"))
    
    ######################################################################################################################
    @staticmethod
    @nb.njit
    def _serial_corr(arr, lag=1):
        n = len(arr)
        y1 = arr[lag:]
        y2 = arr[:n-lag]
        corr = np.corrcoef(y1, y2)[0, 1]
        return corr


class Error_Clamp_Dot_Subject():

    def __init__(self, ID, Baseline, Condition_Dict, Target_Table, Trial_Table, **kwargs):
        '''Creates a subject object from the output data of the "SavingZipFiles.m" matlab script created by Jan Calalo. Will load
        in the trial-by-trial .csv files (that had previously been converted from C3D files), and run relevant analyses.

        Args:
            ID, string, subject ID
            Baseline, list, contains dataframes of data from each trial; filtered to only have timepoints with event codes
            Condition_Dict, dictionary, keys are experimental conditions and values are lists that contain trial dataframes
            Target_Table, pandas dataframe, contains parameters for experimental targets
            Trial_Table, pandas dataframe, contains parameters for each trial in the experiment (e.g. trial no., block no.)
            
        '''
        
        self._init_attributes() # runs a function that will initialize all sorts of attributes on the subject class

        self.ID = ID
        self.Condition_Dict = Condition_Dict 
        self.Condition_Dict["Baseline"] = Baseline
        self.condition_list = ["Baseline", *Condition_Dict.keys()] # appends the experimental conditions together into a list

        # Getting Trial information
        self.Target_Table = Target_Table.dropna() # Keeps track of target objects
        self.Trial_Table = Trial_Table # Comes from running through the subject files; keeps track of trial parameters
        self.trial_order = Trial_Table[["Trial_Num", "TP_Row"]].to_numpy() # result is (num, TP row) first is trial number, second is TP Row (for reference)
        
        # Recording reaching target x and y position, correcting for start location
        self.targ_x_pos = Target_Table['X'][1]/100 - Target_Table['X'][0]/100
        self.targ_y_pos = Target_Table['Y'][1]/100 - Target_Table['Y'][0]/100
        
        # optional keywords
        self.save_path = kwargs.get("save_path", "")
        self.experiment_name = kwargs.get("experiment_name", "")

        #### Running subject-level analyses at time of construction ####
        
        #-- Loading in XY, converting XY to reach angles, and storing as an attribute --#
        for key in self.Condition_Dict.keys():
            self.x_pos[key], self.y_pos[key]   = self._get_xy(self.Condition_Dict[key])

            
        for condition in self.condition_list:
            self.reach_angle[condition] = self._get_reach_angle(condition) # storing the reach angles
            
            # Storing our endpoint feedback
            # GRAB THE ENDPOINTS HERE #
            self.endpoint_error_size[condition] = self._calc_error_clamp_magnitude(condition)
            
            self.lag1[condition]= self._calc_acf(1, condition)
            
            self._calc_success_history(condition)

            self.iqr[condition] = self._calc_iqr(condition)
        
            self._calc_variability(condition)  
            self._calc_hit_miss_var(condition)
            
            if condition != "Baseline": 
                self._calc_clamp_trials(condition)
                self._calc_rpe_analysis(condition)
            
                self._calc_slope(condition)
                self._calc_error_clamp_magnitude(condition)
            
        # should always be last
        # reduces file size dramatically (by removing the empty trials?)
        for key in self.Condition_Dict.keys():
            self.Condition_Dict[key] = [x.dropna() for x in self.Condition_Dict[key]]
        
        self.save_data()
        
        ### End __init__

    def _get_xy(self, Condition):
        '''Grabs the xy positions from the hand at the moment it reaches the target.
        Condition, list, contains dataframes with the data from each trial
        '''
        
        N = len(Condition)
        x_pos, y_pos = np.zeros(N)*np.nan, np.zeros(N)*np.nan
        start_x, start_y = self.Target_Table['X'][0]/100, self.Target_Table['Y'][0]/100

        event_code = "TARGET_REACHED" # Taking the hand angle from 
        for i in range(N):
            df = Condition[i]
            
            if df[df['Event_Codes'] == event_code]['Right_HandX'].empty: # participant does not reach the target
                # masking with *Series* boolean index; this will grab each row that is 'true'
                x_pos[i] =  float(df[ df['Event_Codes'] == "TARGET_MISSED" ]['Right_HandX'].iloc[0]) - start_x 
                y_pos[i] =  float(df[ df['Event_Codes'] == "TARGET_MISSED" ]['Right_HandY'].iloc[0]) - start_y
            else:
                x_pos[i] =  float(df[ df['Event_Codes'] == event_code ]['Right_HandX'].iloc[0]) - start_x
                y_pos[i] =  float(df[ df['Event_Codes'] == event_code ]['Right_HandY'].iloc[0]) - start_y
            
        return x_pos, y_pos
        
    def _get_reach_angle(self, condition):
        hyp = (self.x_pos[condition]**2 + self.y_pos[condition]**2) **.5
        rad = np.arcsin(self.x_pos[condition]/hyp)
        return np.rad2deg(rad)
        
    def _calc_success_history(self, condition):
        '''Records the trials that were hits and misses. Also calculates the reward rate. Also calculates the 
        change in reach angle between every subsequent trials. NOTE THIS IS BAD PRACTICE --> One function, one role. 
        '''
        df_list = self.Condition_Dict[condition]
        N = len(df_list)

        # Store reward history in a numpy array. 1 indicates reward.
        reward_history = np.zeros(N)
        reach_delta  = np.zeros(N) * np.nan
        
        reach_angle = self.reach_angle[condition]
        
        for i in range(N):
            df = df_list[i]
            if len(df.index[df['Event_Codes'] == 'SUB_REWARD'].tolist()) != 0 :
                reward_history[i] = 1

            if i+1 < N:
                reach_delta [i] = reach_angle[i+1] - reach_angle[i]
            else:
                reach_delta [i] = np.nan

        self.reward_rate[condition] = np.sum(reward_history)/N*100
        self.reward_history[condition] = reward_history
        self.reward_delta = reach_delta

    ## NO NEED to do at this point. ANOVA did not come out!
    # # 1. Create helper function to pull the actual error clamp position for hit error clamps
    # # Pull the trial order indexes and types (self.trial_order)
    # # Get all center clamp trials
    # # Pull and store clamp endpoint info
    # def _get_endpoint_feedback(self, condition):
    #     '''Grabs the endpoint feedback of each center clamp trial (24 trials for each subject). Return a 2D array with the amount of feedback, and
    #     the trial number.
    #     '''
    #     # Loading our 'condition' trials
    #     df_list = self.Condition_Dict[condition]
    #     N = len(df_list)

    #     # Initializing endpoint trials storage
    #     endpoint_feedback = np.zeros(24)*np.nan

    #     center_clamp_mask = [self.trial_order[:, 1] == 6 or 

    #     for i in range(N):
    #         df = df_list[i]
    #         hit_target = df[df['Event_Codes'] == 'TARGET_REACHED']
    #         if hit_target['Endpoint_On'] == 1:
                
        
    #     pass

    ### Variability Analyses ###
    def _calc_iqr(self, condition):
        q3, q1 = np.percentile(self.reach_angle[condition], [75, 25], axis = 0)
        iqr = q3 - q1
        return iqr    

    def _calc_variability(self, condition):
        if condition == "Baseline" or condition == "Washout":
            # Calculate the variability for the last 10 trials of baseline
            self.total_variability[condition] = np.nanstd(self.reach_angle[condition][40:])  
        else:
            self.total_variability[condition] = np.nanstd(self.reach_angle[condition])

    def _calc_hit_miss_var(self, condition):
        if condition == "Baseline" or condition == "Washout":
            return None
        
        reach_angles = self.reach_angle[condition]
        history = self.reward_history[condition]
        
        hit_deltas = np.empty(len(reach_angles)) * np.nan
        miss_deltas = np.empty(len(reach_angles)) * np.nan
        
        for i in range(len(history) - 1):
            outcome = history[i]
            if outcome == 1:
                hit_deltas[i] = reach_angles[i+1] - reach_angles[i]
            else:
                miss_deltas[i] = reach_angles[i+1] - reach_angles[i]
        
        self.hit_variability[condition] = np.nanstd(hit_deltas)
        self.miss_variability[condition] = np.nanstd(miss_deltas)
    
    def _calc_acf(self, lag, condition):
        return self._serial_corr(self.reach_angle[condition], lag) 

    ### Calculating clamp updates and statistics ###
    def __last_index(self, array, order): # Double underscore means you can't actually touch the function
        # gets last index(s) of trial sequence
        indices = np.zeros_like(array)
        for i in range(len(array)):
            match = 0
            for j in range(len(order)):
                if array[i + j] == order[j]:
                    match += 1
                    continue
                else:
                    break
            if match == len(order):
                indices[i + len(order) - 1] = 1

        return np.where(indices == 1)[0]
        
    def _calc_error_clamp_magnitude(self, condition):
        if condition == "Baseline":
            return

        # Note the trial protocol assignments ( 7(middle), 8(left), 9 (right) are error clamps ): 
        #TP6 is clamp (10)
        #TP5 is clamp (11)

        #-- Hit/Hit Clamps (11) --# 
        center_clamp_trial = self.__last_index(self.trial_order[:, 1], [5, 7]) - len(self.reach_angle["Baseline"]) # center clamp; grabs the last index(s) of trial sequence in trial_order
        left_clamp_trial   = self.__last_index(self.trial_order[:, 1], [5, 8]) - len(self.reach_angle["Baseline"])   # left clamp
        right_clamp_trial  = self.__last_index(self.trial_order[:, 1], [5, 9]) - len(self.reach_angle["Baseline"])  # right clamp

        center_clamp_trial_after = center_clamp_trial + 1
        left_clamp_trial_after   = left_clamp_trial   + 1
        right_clamp_trial_after  = right_clamp_trial  + 1

        self.clamp_correction_magnitude["11"] = dict()
        self.clamp_correction_magnitude["11"]["center"] = self.reach_angle[condition][center_clamp_trial_after] - self.reach_angle[condition][center_clamp_trial]
        self.clamp_correction_magnitude["11"]["left"]   = self.reach_angle[condition][left_clamp_trial_after]   - self.reach_angle[condition][left_clamp_trial]
        self.clamp_correction_magnitude["11"]["right"]  = self.reach_angle[condition][right_clamp_trial_after]  - self.reach_angle[condition][right_clamp_trial]
        
        self.clamp_correction_slope["11"] = dict() 
        self.clamp_correction_slope["11"]["linregress"] = dict()
        self.clamp_correction_slope["11"]["linregress"]["center"] = linregress(self.reach_angle[condition][center_clamp_trial], self.reach_angle[condition][center_clamp_trial_after])
        self.clamp_correction_slope["11"]["linregress"]["left"]   = linregress(self.reach_angle[condition][left_clamp_trial]  , self.reach_angle[condition][left_clamp_trial_after])
        self.clamp_correction_slope["11"]["linregress"]["right"]  = linregress(self.reach_angle[condition][right_clamp_trial] , self.reach_angle[condition][right_clamp_trial_after])
        
        self.clamp_correction_slope["11"]["spearmanr"] = dict()
        self.clamp_correction_slope["11"]["spearmanr"]["center"] = spearmanr(self.reach_angle[condition][center_clamp_trial], self.reach_angle[condition][center_clamp_trial_after])
        self.clamp_correction_slope["11"]["spearmanr"]["left"]   = spearmanr(self.reach_angle[condition][left_clamp_trial]  , self.reach_angle[condition][left_clamp_trial_after])
        self.clamp_correction_slope["11"]["spearmanr"]["right"]  = spearmanr(self.reach_angle[condition][right_clamp_trial] , self.reach_angle[condition][right_clamp_trial_after])
        
        
        #-- Hit/Miss Clamps (10) --#
        center_clamp_trial = self.__last_index(self.trial_order[:, 1], [6, 7]) - len(self.reach_angle["Baseline"]) #center clamp
        left_clamp_trial   = self.__last_index(self.trial_order[:, 1], [6, 8]) - len(self.reach_angle["Baseline"])   #left clamp
        right_clamp_trial  = self.__last_index(self.trial_order[:, 1], [6, 9]) - len(self.reach_angle["Baseline"])  #right clamp

        center_clamp_trial_after = center_clamp_trial + 1
        left_clamp_trial_after   = left_clamp_trial   + 1
        right_clamp_trial_after  = right_clamp_trial  + 1

        self.clamp_correction_magnitude["10"] = dict()
        self.clamp_correction_magnitude["10"]["center"] = self.reach_angle[condition][center_clamp_trial_after] - self.reach_angle[condition][center_clamp_trial]
        self.clamp_correction_magnitude["10"]["left"]   = self.reach_angle[condition][left_clamp_trial_after]   - self.reach_angle[condition][left_clamp_trial]
        self.clamp_correction_magnitude["10"]["right"]  = self.reach_angle[condition][right_clamp_trial_after]  - self.reach_angle[condition][right_clamp_trial]
        
        self.clamp_correction_slope["10"] = dict() 
        self.clamp_correction_slope["10"]["linregress"] = dict()
        self.clamp_correction_slope["10"]["linregress"]["center"] = linregress(self.reach_angle[condition][center_clamp_trial], self.reach_angle[condition][center_clamp_trial_after])
        self.clamp_correction_slope["10"]["linregress"]["left"]   = linregress(self.reach_angle[condition][left_clamp_trial]  , self.reach_angle[condition][left_clamp_trial_after])
        self.clamp_correction_slope["10"]["linregress"]["right"]  = linregress(self.reach_angle[condition][right_clamp_trial] , self.reach_angle[condition][right_clamp_trial_after])
        
        self.clamp_correction_slope["10"]["spearmanr"] = dict()
        self.clamp_correction_slope["10"]["spearmanr"]["center"] = spearmanr(self.reach_angle[condition][center_clamp_trial], self.reach_angle[condition][center_clamp_trial_after])
        self.clamp_correction_slope["10"]["spearmanr"]["left"]   = spearmanr(self.reach_angle[condition][left_clamp_trial]  , self.reach_angle[condition][left_clamp_trial_after])
        self.clamp_correction_slope["10"]["spearmanr"]["right"]  = spearmanr(self.reach_angle[condition][right_clamp_trial] , self.reach_angle[condition][right_clamp_trial_after])
               
    def _calc_clamp_trials(self, condition):
        
        clamp_trial_11C   = self.__last_index(self.trial_order[:, 1], [5, 7]) - len(self.reach_angle["Baseline"]) #center clamp
        clamp_trial_11L   = self.__last_index(self.trial_order[:, 1], [5, 8]) - len(self.reach_angle["Baseline"])   #left clamp
        clamp_trial_11R   = self.__last_index(self.trial_order[:, 1], [5, 9]) - len(self.reach_angle["Baseline"])  #right clamp
        
        trial_set = [*clamp_trial_11C, *clamp_trial_11L, *clamp_trial_11R] # using the unpacking operator to make one list
        clamp_11_temp = []
        
        for trial_num in trial_set:
            three_trial = self.reach_angle[condition][trial_num - 2:trial_num + 1]
            clamp_11_temp.append(three_trial)
            
        self.clamp_11[condition]  = np.array(clamp_11_temp) 
        ##########################
        clamp_trial_10C   = self.__last_index(self.trial_order[:, 1], [6, 7]) - len(self.reach_angle["Baseline"]) #center clamp
        clamp_trial_10L   = self.__last_index(self.trial_order[:, 1], [6, 8]) - len(self.reach_angle["Baseline"])   #left clamp
        clamp_trial_10R   = self.__last_index(self.trial_order[:, 1], [6, 9]) - len(self.reach_angle["Baseline"])  #right clamp

        trial_set = [*clamp_trial_10C, *clamp_trial_10L, *clamp_trial_10R]
        clamp_10_temp = []

        for trial_num in trial_set:
            three_trial = self.reach_angle[condition][trial_num - 2:trial_num + 1] # grabs three reaching trials (clamp and next trial)
            clamp_10_temp.append(three_trial)

        self.clamp_10[condition]  = np.array(clamp_10_temp) # Creates a 2D numpy array

    def _calc_rpe_analysis(self, condition):
        if condition == "Baseline" or condition == "Washout":
            return None

        # Calculating the variability between last reinforcement and the error clamp
        self.clamp_11_variability[condition] = np.nanstd(self.clamp_11[condition][:, 2] - self.clamp_11[condition][:, 1])
        self.clamp_10_variability[condition] = np.nanstd(self.clamp_10[condition][:, 2] - self.clamp_10[condition][:, 1])
        
    
    def _calc_slope(self, condition):
        if condition == "Baseline" or condition == "Washout":
            return None
        
        reach_angles = self.reach_angle[condition]
        history = self.reward_history[condition]
        
        hit, hit_next = np.empty(len(reach_angles)) * np.nan, np.empty(len(reach_angles))*np.nan
        miss, miss_next = np.empty(len(reach_angles)) * np.nan, np.empty(len(reach_angles))*np.nan
        
        for i in range(len(history) -1):
            outcome = history[i]
            if outcome == 1:
                hit[i] = reach_angles[i]
                hit_next[i] = reach_angles[i+1]
            else:
                miss[i] = reach_angles[i]
                miss_next[i] = reach_angles[i+1]

        self.slope_hit[condition]  = au.Linear_Fit(hit,   hit_next)[0] # calculate the slope of hits, and the next point after
        self.slope_miss[condition] = au.Linear_Fit(miss, miss_next)[0]
        
        self.reinforcement_slope_11[condition] = au.Linear_Fit(self.clamp_11[condition][:, 1], self.clamp_11[condition][:, 2])[0]
        self.reinforcement_slope_10[condition] = au.Linear_Fit(self.clamp_10[condition][:, 1], self.clamp_10[condition][:, 2])[0]
        
        self.reinforcement_slope_11_spearman[condition]  = spearmanr(self.clamp_11[condition][:, 1], self.clamp_11[condition][:, 2]) 
        self.reinforcement_slope_10_spearman[condition]  = spearmanr(self.clamp_10[condition][:, 1], self.clamp_10[condition][:, 2]) 
        self.slope_hit_spearman[condition]  = spearmanr(hit,   hit_next) 
        self.slope_miss_spearman[condition] = spearmanr(miss, miss_next)   
        
        self.reinforcement_slope_11_linregress[condition]  = linregress(self.clamp_11[condition][:, 1], self.clamp_11[condition][:, 2]) 
        self.reinforcement_slope_10_linregress[condition]  = linregress(self.clamp_10[condition][:, 1], self.clamp_10[condition][:, 2]) 
        
        self.slope_hit_linregress[condition]  = linregress(hit,   hit_next) 
        self.slope_miss_linregress[condition] = linregress(miss, miss_next)   
        
    #-- Object Methods --#

    # Returns the zscore of each reach
    def zscore(self, reach_angles):
        mean = np.nanmean(self.reach_angle["Baseline"])
        std = np.nanstd(self.reach_angle["Baseline"])
        
        return (reach_angles - mean) / std    
                
    def _init_attributes(self):
        '''
        The keys for each dictionary are each condition in the experiment. Here, we are only really dealing with baseline or 
        '''
        self.x_pos = dict() # recording the x-position for each trial, key is the condition in the experiment
        self.y_pos = dict()
        self.reach_angle = dict()
        
        self.reward_history = dict() # a dictionary with keys being the condition; history is numpy array; 1 denotes success
        self.reward_rate = dict() # actual rate of subject
        self.reward_delta = dict() # records the change in reach angle from the previous trial; note is buried in reward history function

        # Variability attributes
        self.iqr = dict() # iqr for each experimental block
        self.total_variability = dict()
        self.hit_variability = dict()
        self.miss_variability = dict()

        self.lag1 = dict() # lag 1 for each block

        # Clamp analyses
        self.endpoint_error_size = dict() # contains the endpoint error sizes for each experimental condition
        self.clamp_correction_magnitude = dict() # a dictionary of dictionaries( "10", "11" are the hit/miss or hit/hit conditions)
        self.clamp_correction_slope = dict() # same but with linear regressions and spearman r's
        self.clamp_11 = dict() # contains the reach angles of the full clamp's sequence (11 plus error)
        self.clamp_10 = dict() 
        self.clamp_11_variability = dict() # calculates the variability of each clamp sequence using previous attribute (self.clamp_11)
        self.clamp_10_variability = dict()

        # Records the various types of slopes and correlations we may be interested in
        self.reinforcement_slope_11 = dict()
        self.reinforcement_slope_10 = dict()
        self.reinforcement_slope_11_spearman = dict()
        self.reinforcement_slope_10_spearman = dict()
        self.reinforcement_slope_11_linregress = dict()
        self.reinforcement_slope_10_linregress = dict()
        self.slope_hit = dict() # slope of hit and n+1 trial
        self.slope_miss = dict()
        self.slope_hit_spearman = dict()
        self.slope_miss_spearman = dict()
        self.slope_hit_linregress = dict()
        self.slope_miss_linregress = dict()
        
        self.save_path = ""
        
    #####################################################################################################################
    def __eq__(self, x):
        return self.ID == x
    
    def __repr__(self):
        #needs work
        string = f"Subject: {self.ID}\n"
        temp = "Baseline"
        string += f"\tBaseline\n\t\tVariability (St. Dev.): {self.total_variability[temp]:.3f} deg"        
        for key in self.condition_list:
            if key != "Baseline" and key != "Washout":
                string += f"\n\t{key}\n\t\tACF(1): {self.lag1[key]:.3f}"
                string += f"\n\t\t11 Variability: {self.clamp_11_variability[key]:.3f} deg"
                string += f"\n\t\t10 Variability: {self.clamp_10_variability[key]:.3f} deg"
                string += f"\n\t\t11 Slope: {self.reinforcement_slope_11[key]:.3f}"
                string += f"\n\t\t10 Slope: {self.reinforcement_slope_10[key]:.3f}"
        return string
    
    def save_data(self):
        if self.experiment_name != "":
            dill.dump(self, open(os.path.join(self.save_path, f"{self.experiment_name}_{self.ID}.pkl"), "wb"))
        else:
            dill.dump(self, open(os.path.join(self.save_path, f"{self.ID}.pkl"), "wb"))

    # Decorates our function in the class namespace without attaching it to an instance of a class!
    # decorators let you create a new function that has been wrapped in 'more' functionality (https://realpython.com/primer-on-python-decorators/
    @classmethod
    def from_pickle(cls, filePath, subID, exp_name = ""):
        if exp_name != "":
            full_path = os.path.join(filePath, f"{exp_name}_Subject_{subID}.pkl")
        else:
            full_path = os.path.join(filePath, f"Subject_{subID}.pkl")
            
        return dill.load(open(full_path, "rb"))
    
    ######################################################################################################################
    @staticmethod
    @nb.njit
    def _serial_corr(arr, lag=1):
        n = len(arr)
        y1 = arr[lag:]
        y2 = arr[:n-lag]
        corr = np.corrcoef(y1, y2)[0, 1]
        return corr