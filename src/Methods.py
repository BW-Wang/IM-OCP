import numpy as np 
import scipy.stats as df
from scipy import optimize
from scipy.interpolate import interp1d

def I_ACI(
    scores,
    feedback_index,
    feedback_p,
    confidence,
    lr,
    **kwargs
):
    # Pre-calculate
    T_test = scores.shape[0]
    pre_scores = np.zeros(T_test)
    err = np.zeros(T_test)
    alpha = 1 - confidence

    # Define Step-size
    if isinstance(lr, str):
        lr_fun = lambda t: 1 / np.sqrt(t+1)
    elif isinstance(lr, (int, float)):
        lr_fun = lambda t: lr
    else:
        lr_fun = lambda t: 1 / np.sqrt(T_test)
    
    # Run the main loop
    pre_scores[0] = 1 - alpha
    for t in range(T_test):
        err[t] = int(scores[t] >= pre_scores[t])

        if t < T_test-1:
            if feedback_index[t] == 1:
                grad = (alpha - err[t]) / feedback_p[t]
                pre_scores[t+1] = pre_scores[t]  - lr_fun(t) * grad
            else:
                pre_scores[t+1] = pre_scores[t]

    MisCov = (err - alpha) * feedback_index / feedback_p

    results = {"method": "I-ACI", "predict_scores": pre_scores, "error": err, "Mis": MisCov}

    return results


def IB_ACI(
    scores,
    feedback_index,
    feedback_p,
    confidence,
    **kwargs
):
    # Pre-calculate
    T_test = scores.shape[0]
    pre_scores = np.zeros(T_test)
    err = np.zeros(T_test)
    alpha = 1 - confidence

    obs_score = []
    obs_pt = []

    # Define Step-size
    lr_fun = lambda t: (np.sqrt(t + 2) - 1) / (t+1)
    
    # Different Regularizer
    if "regularizer" in kwargs:
        regularizer = kwargs["regularizer"]
    else:
        regularizer = 'Euclidean'

    regularizer = regularizer
    if regularizer == 'Euclidean':
        link_fun_grad = lambda x: x

    elif regularizer == 'Entropy':
        link_fun_grad = lambda x: (
            np.log( x + 1e-6 ) + 1 if x <= 1e-6
            else np.log( x ) + 1
        )

    elif regularizer == 'Uniform':
        link_fun_grad = lambda x: x - confidence

    elif regularizer == 'Triangular':
        mean = kwargs["mean"]
        dis_Triangular = df.triang(c=mean, loc=0, scale=1)

        link_fun_grad = lambda x: dis_Triangular.cdf(x) - confidence

    elif regularizer == 'Gaussian':
        mean = kwargs["mean"]
        var = kwargs["var"]

        dis_Gaussian = df.truncnorm(a=(0 - mean) / var, b=(1 - mean) / var, loc=mean, scale=var)

        link_fun_grad = lambda x: dis_Gaussian.cdf(x) - confidence
    

    def IB_ACI_objective_func(x, confidence, lr, observations, pt):
        grad_1 = link_fun_grad( x ) / lr

        grad_2 = sum(
            - confidence / pt[i] if observations[i] > x else (1 - confidence) / pt[i]
            for i in range(len(observations))
        )

        return grad_1 + grad_2

    # Run the main loop
    pre_scores[0] = 1 - alpha
    for t in range(T_test):
        err[t] = int(scores[t] >= pre_scores[t])
        if t < T_test - 1:
            if feedback_index[t] == 1:
                obs_score.append(scores[t])
                obs_pt.append(feedback_p[t])

                if IB_ACI_objective_func(0 , confidence, lr_fun(t), obs_score, obs_pt) > 0 and regularizer != 'Entropy':
                    pre_scores[t+1] = 0
                elif IB_ACI_objective_func(1 , confidence, lr_fun(t), obs_score, obs_pt) < 1:
                    pre_scores[t+1] = 1
                else:
                    pre_scores[t+1] = optimize.bisect(IB_ACI_objective_func, 0, 1, args=(confidence, lr_fun(t), obs_score, obs_pt))
            else:
                pre_scores[t+1] = pre_scores[t]

    MisCov = (err - alpha) * feedback_index / feedback_p

    results = {"method": "IB-ACI " + regularizer, "predict_scores": pre_scores, "error": err, "Mis": MisCov}

    return results


def Fast_IB_ACI(
    scores,
    feedback_index,
    feedback_p,
    confidence,
    **kwargs
):
    # Pre-calculate
    T_test = scores.shape[0]
    pre_scores = np.zeros(T_test)
    err = np.zeros(T_test)
    alpha = 1 - confidence

    n_bins = kwargs["bins"]
    observations_1 = np.zeros(n_bins)
    observations_2 = np.zeros(n_bins)
    bins = np.linspace(0, 1, n_bins + 1)
    bins_center = np.zeros(n_bins)
    for n in range(n_bins):
        bins_center[n] = (bins[n] + bins[n+1]) / 2
    bins_center = np.concatenate((np.array([0]),bins_center))
    bins_center = np.concatenate((bins_center, np.array([1])))


    # Define Step-size
    lr_fun = lambda t: (np.sqrt(t + 2) - 1) / (t+1)
    
    # Different Regularizer
    if "regularizer" in kwargs:
        regularizer = kwargs["regularizer"]
    else:
        regularizer = 'Euclidean'

    regularizer = regularizer
    if regularizer == 'Euclidean':
        link_fun_grad = lambda x: x

    elif regularizer == 'Entropy':
        link_fun_grad = lambda x: (
            np.log( x + 1e-6 ) + 1 if x <= 1e-6
            else np.log( x ) + 1
        )

    elif regularizer == 'Uniform':
        link_fun_grad = lambda x: x - confidence

    elif regularizer == 'Triangular':
        mean = kwargs["mean"]
        dis_Triangular = df.triang(c=mean, loc=0, scale=1)
        link_fun_grad = lambda x: dis_Triangular.cdf(x) - confidence

    elif regularizer == 'Gaussian':
        mean = kwargs["mean"]
        var = kwargs["var"]
        dis_Gaussian = df.truncnorm(a=(0 - mean) / var, b=(1 - mean) / var, loc=mean, scale=var)
        link_fun_grad = lambda x: dis_Gaussian.cdf(x) - confidence
    

    def IB_ACI_objective_func(x, lr, bins_center, observations_1, observations_2):
        grad_1 = link_fun_grad( x ) / lr

        if x == 1:
            grad_2 = np.sum(observations_1)
        else:
            ind = np.digitize(x, bins_center) - 1
            grad_2 = np.sum(observations_1[:ind]) + np.sum(observations_2[ind:])

        return grad_1 + grad_2

    # Run the main loop
    pre_scores[0] = 1 - alpha
    for t in range(T_test):
        err[t] = int(scores[t] >= pre_scores[t])
        if t < T_test - 1:
            if feedback_index[t] == 1:
                if scores[t] == 1:
                    observations_1[-1] += (1 - confidence) / feedback_p[t]
                    observations_2[-1] += - confidence / feedback_p[t]
                else:
                    if scores[t] == 1:
                        observations_1[ind] += (1 - confidence) / feedback_p[t]
                        observations_2[ind] += - confidence / feedback_p[t]
                    else:
                        ind = np.digitize(scores[t], bins) - 1
                        if ind >= 50:
                            ind = 49
                        observations_1[ind] += (1 - confidence) / feedback_p[t]
                        observations_2[ind] += - confidence / feedback_p[t]

                if IB_ACI_objective_func(0 , lr_fun(t), bins_center, observations_1, observations_2) > 0 and regularizer != 'Entropy':
                    pre_scores[t+1] = 0
                elif IB_ACI_objective_func(1 , lr_fun(t), bins_center, observations_1, observations_2) < 1:
                    pre_scores[t+1] = 1
                else:
                    pre_scores[t+1] = optimize.bisect(IB_ACI_objective_func, 0, 1, args=(lr_fun(t), bins_center, observations_1, observations_2))
            else:
                pre_scores[t+1] = pre_scores[t]

    MisCov = (err - alpha) * feedback_index / feedback_p

    results = {"method": "Quantilized IB-ACI " + regularizer, "predict_scores": pre_scores, "error": err, "Mis": MisCov}

    return results



def IM_OCP(
    scores,
    feedback_index,
    feedback_p,
    confidence,
    lr,
    **kwargs
):
    # Pre-calculate
    T_test = scores.shape[0]
    pre_scores = np.zeros(T_test)
    err = np.zeros(T_test)
    alpha = 1 - confidence

    # Define Step-size
    if isinstance(lr, str):
        lr_fun = lambda t: 1 / np.sqrt(t+1)
    elif isinstance(lr, (int, float)):
        lr_fun = lambda t: lr
    else:
        lr_fun = lambda t: 0.001
    
    # Different Regularizer
    if "regularizer" in kwargs:
        regularizer = kwargs["regularizer"]
    else:
        regularizer = 'Uniform'

    chi = kwargs["chi"]
    x_grid = np.linspace(0, 1, 10000)

    if regularizer == 'Uniform':
        mixed_cdf_fun = lambda x: x + chi*x - confidence
        icdf_func = lambda y: ( y + confidence ) / ( 1 + chi )

    elif regularizer == 'Triangular':
        mean = kwargs["mean"]
        
        dis_Triangular = df.triang(c=mean, loc=0, scale=1)
        mixed_cdf_fun = lambda x: dis_Triangular.cdf(x) + chi * x - confidence
        cdf_vals = mixed_cdf_fun(x_grid)
        icdf_func = interp1d(cdf_vals, x_grid, kind="linear", bounds_error=False, fill_value=(x_grid[0], x_grid[-1]))

    elif regularizer == 'Gaussian':
        mean = kwargs["mean"]
        var = kwargs["var"]

        dis_Gaussian = df.truncnorm(a=(0 - mean) / var, b=(1 - mean) / var, loc=mean, scale=var)
        mixed_cdf_fun = lambda x: dis_Gaussian.cdf(x) + chi * x - confidence
        cdf_vals = mixed_cdf_fun(x_grid)
        icdf_func = interp1d(cdf_vals, x_grid, kind="linear", bounds_error=False, fill_value=(x_grid[0], x_grid[-1]))

    mirror_map = lambda x: (
            -confidence + chi*x if x <= 0
            else alpha + chi*x if x >= 1
            else mixed_cdf_fun(x)
        )
    
    inverse_mirror_map = lambda y: (
            (y + confidence) / chi if y <= -confidence
            else (y - alpha) / chi if y >= alpha + chi
            else icdf_func(y)
        )

    # Run the main loop
    pre_scores[0] = 1 - alpha
    for t in range(T_test):
        err[t] = int(scores[t] >= pre_scores[t])

        if t < T_test-1:
            if feedback_index[t] == 1:
                grad = (alpha - err[t]) / feedback_p[t]
                pre_scores[t+1] = inverse_mirror_map( mirror_map(pre_scores[t])  - lr_fun(t) * grad )
            else:
                pre_scores[t+1] = pre_scores[t]

    MisCov = (err - alpha) * feedback_index / feedback_p

    results = {"method": "OCP " + regularizer, "predict_scores": pre_scores, "error": err, "Mis": MisCov}

    return results