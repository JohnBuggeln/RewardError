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

#####################################
#---- Experiment 1 and 2 Models ----#
#####################################

@njit
def Expected_Value_Model_eNoise(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We set the seed to aid with model fitting, for consistency.

    Implements our experimental design and schedule as a simulation, applying the mathematical rules of 
    the model to each trial.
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
def Expected_Value_Model(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We can set the seed to aid with model fitting, for consistency.
    '''
    
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha = params[3]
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
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach (but do nothing, because no exploratory noise)
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - expected_value)*beta * (0 + error_size) # making the left error correction be in the correct direction
            
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - expected_value)*beta * (0 - error_size)


        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - expected_value)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order

@njit
def Expected_Value_Model_Floored(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We can set the seed to aid with model fitting, for consistency.
    '''
    
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha = params[3]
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
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach (but do nothing, because no exploratory noise)
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 + error_size) # making the left error correction be in the correct direction
            
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - error_size)


        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order

@njit
def Expected_Value_Model_Floored_Constrained(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We can set the seed to aid with model fitting, for consistency.
    '''
    
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    alpha = params[2]
    POR = params[3]

    # Constraining our expected value to only consider the current trial. 
    gamma = 1.0
    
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
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            # update reach (but do nothing, because no exploratory noise)
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 + error_size) # making the left error correction be in the correct direction
            
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - error_size)


        elif trial_type == 6: #Center Clamp
            # update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center
        
    return reach_angles, outcomes, trial_order


@njit
def RPE_Model_eNoise(params, seed = -1):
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
def RPE_Model(params, seed = -1):
    '''The reward prediction error model modulates error corrections as a function of the size and direction
    of the reward prediction error. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha = params[3]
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
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE)
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE)
            X_aim = X_aim 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE)
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            #update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1-RPE)*beta * (0 + error_size) # correcting error clamp to be to the left. Positive RPE will decrease correction, and vice versa.
 
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1-RPE)*beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp (get reward on the center clamp trials)
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1-RPE)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center

        # expected_value = expected_value + gamma * (prev_outcome - expected_value) #update EV via RPE

        
    return reach_angles, outcomes, trial_order

@njit
def RPE_Model_Floored(params, seed = -1):
    '''The reward prediction error model modulates error corrections as a function of the size and direction
    of the reward prediction error. 
    '''

    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha = params[3]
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
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
        elif trial_type == 1 and not outcomes[trial_count]:
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Reward Clamp Trials ################################
        elif trial_type == 2:
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim 
        elif trial_type == 3:
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            #do nothing

        #Error Clamp Trials #################################
        elif trial_type == 4: #Left Clamp
            #update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 + error_size) # correcting error clamp to be to the left. Positive RPE will decrease correction, and vice versa.
 
        elif trial_type == 5: # Right Clamp
            # update reach
            outcomes[trial_count] = 0
            prev_outcome = 0
            RPE = prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 - error_size) 

        elif trial_type == 6: #Center Clamp
            #update reach
            outcomes[trial_count] = 1
            prev_outcome = 1
            RPE = prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) 
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (-np.random.normal(0, .5*target_radius)) # random noise off the center

                    

    return reach_angles, outcomes, trial_order

@njit
def NoModulation_Model_eNoise(params, seed = -1):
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
def NoModulation_Model(params, seed = -1):
    '''The no modulation model. Error corrections are not modulated by reinforcement probability from either the reward prediction error, or the expected value. 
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


###############################
#---- Experiment 3 Models ----#
###############################
@njit
def NoMod_Expt3(params, seed = -1):
    '''The reward prediction error model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            X_aim = X_aim + beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            X_aim = X_aim + beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            X_aim = X_aim + beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            X_aim = X_aim + beta * (0 - reach_angles[trial_count])


        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
            elif prev_condition == 2:
                prev_outcome = 1
            elif prev_condition == 4:
                prev_outcome = -1

            X_aim = X_aim + beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def EV_Expt3(params, seed = -1):
    '''The EV model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha =  params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - expected_value)*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - expected_value)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - expected_value)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - expected_value)*beta * (0 - reach_angles[trial_count])


        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                RPE = alpha*prev_outcome - expected_value
                # Calculating expected value for our aim update/execute on the nex trial
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 2:
                prev_outcome = 1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 4:
                prev_outcome = -1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate


            X_aim = X_aim + (1 - expected_value)*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def EV_Expt3_Floored(params, seed = -1):
    '''The EV model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha =  params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])


        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                RPE = alpha*prev_outcome - expected_value
                # Calculating expected value for our aim update/execute on the nex trial
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 2:
                prev_outcome = 1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 4:
                prev_outcome = -1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate


            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def EV_Expt3_Floored_Constrained(params, seed = -1):
    '''The EV model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    alpha =  params[2]

    # constrained learning rate on EV to force there to be no influence of history (only consider the last trial)
    gamma = 1.0
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 - reach_angles[trial_count])


        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                RPE = alpha*prev_outcome - expected_value
                # Calculating expected value for our aim update/execute on the nex trial
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 2:
                prev_outcome = 1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            elif prev_condition == 4:
                prev_outcome = -1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate


            X_aim = X_aim + (1 - (np.abs(expected_value)+expected_value)/2)*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def RPE_Expt3(params, seed = -1):
    '''The reward prediction error model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha =  params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - RPE)*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - RPE)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - RPE)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - RPE)*beta * (0 - reach_angles[trial_count])


        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            elif prev_condition == 2:
                prev_outcome = 1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            elif prev_condition == 4:
                prev_outcome = -1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            X_aim = X_aim + (1 - RPE)*beta * (0 + error_size) # left clamp to make corrections more positive
    
  
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def RPE_Expt3_Floored(params, seed = -1):
    '''The expected value model will modulate error corrections by adjusting the size of
    the error correction relative to the expected value. If the current expected value of 
    behaviour is high, updates to aim will be mitigated. If the current value is low,
    error updates will be increased. We can set the seed to aid with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    gamma = params[2]
    alpha = params[3]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            RPE = alpha*prev_outcome - expected_value
            expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 - reach_angles[trial_count])

        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            elif prev_condition == 2:
                prev_outcome = 1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate
            elif prev_condition == 4:
                prev_outcome = -1
                RPE = alpha*prev_outcome - expected_value
                expected_value = expected_value + gamma * (RPE) #update EV via RPE, gamma is the update rate

            X_aim = X_aim + (1 - (np.abs(RPE)+RPE)/2)*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order
    
@njit
def TE_Model_Expt3(params, seed = -1):
    '''The reward prediction error model will modulate error corrections by adjusting the size of
    the error correction relative to the reward prediction error on that trial. We can set the seed to aid 
    with model fitting, for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta_spe = params[1]
    beta_te = params[2]
    
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))

    # We do 15 blocks. Each element of total_combos
    # is a sub-block
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). Later, we find the feedback condition by taking
        # the condition of the last trial in each sub-block
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1) # choose which index to be a clamp.
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_tot = 0
    X_spe = 0
    X_te = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    expected_value = 0
    small_target_radius =  1.43 # in degrees (from 0.5 cm radius)
    larg_target_radius = 3.59 # in degrees (from 1.25 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_tot + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type

            # Checking if within target
            if np.abs(reach_angles[trial_count]) < larg_target_radius:
                task_error = 0
                
            X_spe = X_spe + beta_spe * (0 - reach_angles[trial_count])
            X_te = X_te + beta_te * task_error
            X_tot = X_spe + X_te

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type

            # Checking if within target
            if np.abs(reach_angles[trial_count]) < larg_target_radius:
                task_error = 0
            
            X_spe = X_spe + beta_spe * (0 - reach_angles[trial_count])
            X_te = X_te + beta_te * task_error
            X_tot = X_spe + X_te

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type

            if np.abs(reach_angles[trial_count]) < small_target_radius:
                task_error = 0

            X_spe = X_spe + beta_spe * (0 - reach_angles[trial_count])
            X_te = X_te + beta_te * task_error
            X_tot = X_spe + X_te

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type

            if np.abs(reach_angles[trial_count]) < small_target_radius:
                task_error = 0

            X_spe = X_spe + beta_spe * (0 - reach_angles[trial_count])
            X_te = X_te + beta_te * task_error
            X_tot = X_spe + X_te
            
        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 2:
                task_error = 0
            elif prev_condition == 3 or prev_condition == 4:
                task_error = 1
            else:
                raise ValueError("Please select a valid previous condition")

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
            elif prev_condition == 2:
                prev_outcome = 1
            elif prev_condition == 4:
                prev_outcome = -1
                
            X_te = X_te + beta_te * task_error
            X_spe = X_spe + beta_spe * (0 + error_size)
            X_tot = X_spe + X_te
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order       

@njit
def REW_Expt3(params, seed = -1):
    '''The reward modulation (REW) model will modulate error corrections by adjusting the size of
    the error correction relative to the reward value.We can set the seed to aid with model fitting, 
    for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    alpha = params[2]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (reward))*beta * (0 - reach_angles[trial_count])

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (reward))*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (reward))*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            reward = alpha*prev_outcome
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (reward))*beta * (0 - reach_angles[trial_count])

        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                reward = alpha*prev_outcome
            elif prev_condition == 2:
                prev_outcome = 1
                reward = alpha*prev_outcome
            elif prev_condition == 4:
                prev_outcome = -1
                reward = alpha*prev_outcome

            X_aim = X_aim + (1 - (reward))*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order

@njit
def REW_Expt3_Floored(params, seed = -1):
    '''The reward modulation (REW) model will modulate error corrections by adjusting the size of
    the error correction relative to the reward value. In this version, we floor the reward effect,
    so that punishment don't influence the reinforcement modulation. We can set the seed to aid with model fitting, 
    for consistency.
    '''
    # Setting our seed and calculating noise for the subject
    if seed != -1:
        np.random.seed(seed)
    else:
        pass
        
    # Unpack parameters
    sigma_m = params[0]
    beta = params[1]
    alpha = params[2]
    
    #-- Set up Trial Schedule --#
    blocks = 15
    total_combos = np.empty((8, 5))
    all_trials = np.empty((blocks, 8, 5))
    
    total_combos[0] = np.array([1, 1, 1, 1, 1]) # Large Target
    total_combos[1] = np.array([1, 1, 1, 1, 1]) 
    total_combos[2] = np.array([2, 2, 2, 2, 2]) # Large Target Reinforcement
    total_combos[3] = np.array([2, 2, 2, 2, 2]) 
    total_combos[4] = np.array([3, 3, 3, 3, 3]) # Small Target
    total_combos[5] = np.array([3, 3, 3, 3, 3]) 
    total_combos[6] = np.array([4, 4, 4, 4, 4]) # Small Target Punishment
    total_combos[7] = np.array([4, 4, 4, 4, 4]) 

    # Psuedorandomization of the sub-blocks within a particular block
    indices = np.arange(8)
    for i in range(blocks):
        rand_index = np.random.choice(indices, size = 8, replace = False)
        shuffled_subblocks = total_combos[rand_index] # slicing makes a copy

        # Randomizing our error clamps (denoted with a value of 0). We find the feedback condition by taking
        # the last trial condition
        for j in range(len(shuffled_subblocks)):
            rand_clamp = np.random.choice(np.array([1,2,3]), size = 1)
            shuffled_subblocks[j, rand_clamp] = 0
    
        all_trials[i] = shuffled_subblocks

    # Flattening our trials
    trial_order = all_trials.flatten()
    num_trials = len(trial_order) #600 Total trials

    # Initializing reach angles and noise
    X_aim = 0
    reach_angles = np.ones(num_trials, dtype = np.float64) * np.nan
    all_motor_noise = np.random.normal(0, sigma_m, size = num_trials)
    outcomes = np.ones(num_trials, dtype = np.float64) * np.nan

    # Task and initialization; Parameters hard-coded from the experimental design
    # Parameters are in degrees!
    prev_outcome = 1
    error_size = 2.58 # in degrees (from 0.9 cm clamp)
    target_radius =  1.43 # in degrees (from 0.5 cm radius)

    for trial_count in range(num_trials): 
        trial_type = trial_order[trial_count]
        
        # Execute movement, given previous aim
        motor_noise = all_motor_noise[trial_count]
        reach_angles[trial_count] = X_aim + motor_noise # simulation of trial execution

        #Large Target Trials #################################
        if trial_type == 1:
            prev_outcome = 0 # No reinforcement
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (np.abs(reward)+reward)/2)*beta * (0 - reach_angles[trial_count]) # current execution plus any motor noise we want

        #Large Target Reinforcement Trials #################################
        if trial_type == 2:
            prev_outcome = 1
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (np.abs(reward)+reward)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Trials #################################
        if trial_type == 3:
            prev_outcome = 0
            prev_condition = trial_type
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (np.abs(reward)+reward)/2)*beta * (0 - reach_angles[trial_count])

        #Small Target Punishment Trials #################################
        if trial_type == 4:
            prev_outcome = -1
            prev_condition = trial_type
            reward = alpha*prev_outcome
            reward = alpha*prev_outcome
            X_aim = X_aim + (1 - (np.abs(reward)+reward)/2)*beta * (0 - reach_angles[trial_count])

        #Error Clamp Trials ################################
        if trial_type == 0:

            if prev_condition == 1 or prev_condition == 3:
                prev_outcome = 0
                reward = alpha*prev_outcome
            elif prev_condition == 2:
                prev_outcome = 1
                reward = alpha*prev_outcome
            elif prev_condition == 4:
                prev_outcome = -1
                reward = alpha*prev_outcome

            X_aim = X_aim + (1 - (np.abs(reward)+reward)/2)*beta * (0 + error_size) # left clamp to make corrections more positive
    
        outcomes[trial_count] = prev_outcome
        

    return reach_angles, outcomes, trial_order