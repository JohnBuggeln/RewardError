import numpy as np
import numba as nb
import matplotlib.pyplot as plt
from numba import njit
import data_visualization as dv
import math 

wheel = dv.ColorWheel()

from IPython.display import display, HTML
display(HTML("<style>.container { width:100% !important; }</style>"))
# plt.style.use(vp.viper_light)

@njit
def Expected_Value_Model(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We set the seed to aid with model fitting, for consistency.
    '''
    
    # Unpack parameters
    sigma_m = params[0]
    sigma_e = params[1]
    alpha = params[2]
    beta = params[3]
    gamma = params[4]
    POR = params[5]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    
    num_trials = len(trial_order) #624 total trials

    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan
    
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)
    all_exploratory_noise = np.random.normal(0, sigma_e, size = num_trials) # sampling noise up front
    # print(all_motor_noise[:5])

    #Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 4.4
    expected_value = 0
    target_radius = 7.12/2 # in degrees
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        exploratory_noise = (1 - prev_outcome) * all_exploratory_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise + exploratory_noise # simulation of trial execution

        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]:
            # update reach
            X_aim = X_aim + alpha * exploratory_noise 
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value) #update EV via RPE, gamma is the update rate (in
        # Adam's annotated equations you can see it written as 1/tau)
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value)
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value)
            X_aim = X_aim + alpha * exploratory_noise 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value)
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value)
            X_aim = X_aim + (1 - expected_value)*beta * (0 + error_size) # making left-clamp in the correct (minus a negative) direction
            
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value)
            X_aim = X_aim + (1 - expected_value)*beta * (0 - error_size)

        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            X_aim = X_aim + (1 - expected_value)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        

    return reach_angles, outcomes, trial_order

@njit
def Expected_Value_Model_No_eNoise(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We can set the seed to aid with model fitting, for consistency.
    '''
    
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    POR = params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    
    num_trials = len(trial_order) #624 total trials

    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan
    
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 4.4 # in degrees
    expected_value = 0
    target_radius = 7.12/2 # in degrees
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]:
            # update reach (but do nothing, because we have no exploratory noise)
            X_aim = X_aim
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach (but do nothing, because no exploratory noise)
            outcomes[trial_count] = 1
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            X_aim = X_aim
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            X_aim = X_aim + (1 - expected_value)*beta * (0 + error_size) # making the left error correction be in the correct direction
            
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            X_aim = X_aim + (1 - expected_value)*beta * (0 - error_size)

        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            expected_value = expected_value + gamma * (prev_outcome - expected_value) 
            X_aim = X_aim + (1 - expected_value)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order


@njit
def RPE_Model(params, seed = -1):
    '''The reward prediction error model modulates error corrections as a function of the size and direction
    of the reward prediction error. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    sigma_e = params[1]
    alpha = params[2]
    beta = params[3]
    gamma = params[4]
    POR = params[5]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    num_trials = len(trial_order)
    
    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan

    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)
    all_exploratory_noise = np.random.normal(0, sigma_e, size = num_trials)

    #Task; Parameters hard-coded from the experimental design
    prev_outcome = 1
    error_size = 4.4
    expected_value = 0
    target_radius = 7.12/2
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        motor_noise = all_motor_noise[trial_count]
        exploratory_noise = (1 - prev_outcome) * all_exploratory_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise + exploratory_noise

        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]:
            #update reach
            X_aim = X_aim + alpha * exploratory_noise 
            prev_outcome = 1
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim + alpha * exploratory_noise 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            #update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (0 + error_size) # correcting error clamp to be to the left. Positive RPE will decrease correction, and vice versa.
 
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center

                
        expected_value = expected_value + gamma * (prev_outcome - expected_value) #update EV via RPE
        

    return reach_angles, outcomes, trial_order

@njit
def RPE_Model_No_eNoise(params, seed = -1):
    '''The reward prediction error model modulates error corrections as a function of the size and direction
    of the reward prediction error. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    POR = params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    num_trials = len(trial_order)
    
    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan

    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)

    #Task; Parameters hard-coded from the experimental design
    prev_outcome = 1
    error_size = 4.4
    expected_value = 0
    target_radius = 7.12/2
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise

        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]:
            #update reach
            X_aim = X_aim 
            prev_outcome = 1
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            #update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (0 + error_size) # correcting error clamp to be to the left. Positive RPE will decrease correction, and vice versa.
 
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = prev_outcome - expected_value
            X_aim = X_aim + (1-RPE)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center

                
        expected_value = expected_value + gamma * (prev_outcome - expected_value) #update EV via RPE
        

    return reach_angles, outcomes, trial_order

@njit
def NoModulation_Model(params, seed = -1):
    '''The no modulation model. Error corrections are no modulated by reinforcement probability from either the reward prediction error, or the expected value. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    sigma_e = params[1]
    alpha = params[2]
    beta = params[3]
    POR = params[4]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    num_trials = len(trial_order)
    
    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan

    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR # record reward results
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)
    all_exploratory_noise = np.random.normal(0, sigma_e, size = num_trials)

    # Task parameters (in degrees)
    prev_outcome = 1
    error_size = 4.4
    expected_value = 0
    target_radius = 7.12/2
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]

        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        exploratory_noise = (1 - prev_outcome) * all_exploratory_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise + exploratory_noise
        
        
        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]: 
            # update reach
            X_aim = X_aim + alpha * exploratory_noise 
            prev_outcome = 1
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim + alpha * exploratory_noise 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            # minus a negative error, correcting opposite
            X_aim = X_aim + beta * (0 + error_size) 
            
        elif trial_type == 5: #Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            # minus a positive error, correcting opposite
            X_aim = X_aim + beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim + beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order

@njit
def NoModulation_Model_No_eNoise(params, seed = -1):
    '''The no modulation model. Error corrections are no modulated by reinforcement probability from either the reward prediction error, or the expected value. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    POR = params[2]
    
    #-- Set up Trial Schedule --#
    blocks = 6
    total_combos = np.empty((8, 13))
    total_combos[0] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4]) #11L
    total_combos[1] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4]) #10L
    total_combos[2] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 5]) #11R
    total_combos[3] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 5]) #10R
    total_combos[4] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[5] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    total_combos[6] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 6]) #11C
    total_combos[7] = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 6]) #10C
    
    all_trials = np.empty((blocks, 8, 13))
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        all_trials[i] = total_combos[rand_index]
    
    trial_order = np.append(all_trials.flatten(), 1)
    num_trials = len(trial_order)
    
    # Data to Store and Initialize
    X_aim = 0
    reach_angles      = np.ones(num_trials, dtype = np.float64) * np.nan

    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
    outcomes          = np.random.uniform(0, 1, num_trials) < POR # record reward results
    all_motor_noise       = np.random.normal(0, sigma_m, size = num_trials)

    # Task parameters (in degrees)
    prev_outcome = 1
    error_size = 4.4
    expected_value = 0
    target_radius = 7.12/2
    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]

        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise
        
        
        #Probability Trials #################################
        if trial_type == 1 and outcomes[trial_count]: 
            # update reach
            X_aim = X_aim
            prev_outcome = 1
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            # minus a negative error, correcting opposite
            X_aim = X_aim + beta * (0 + error_size) 
            
        elif trial_type == 5: #Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            # minus a positive error, correcting opposite
            X_aim = X_aim + beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            X_aim = X_aim + beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order
        