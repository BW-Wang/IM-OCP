import numpy as np


def quantile_loss(x, reference, quantile):
    if x >= reference:
        return (1 - quantile) * (x - reference)
    else:
        return - quantile * (x - reference)

def calculate_cumulative_loss(score_pre, score_true, pt, confidence):
    score_pre = np.array(score_pre)
    score_true = np.array(score_true)

    T = len(score_pre)

    loss = np.zeros(T)
    for t in range(T):
        loss[t] = quantile_loss(score_pre[t], score_true[t], confidence)

    cumulative_loss = np.cumsum(loss)

    return cumulative_loss

def calculate_regret(score_pre, score_true, score_opt, confidence):
    # Convert inputs to numpy arrays for easier manipulation
    score_pre = np.array(score_pre)
    score_true = np.array(score_true)

    # Ensure input sequences are of the same length
    if len(score_pre) != len(score_true):
        raise ValueError("Input sequences score_pre and score_true must have the same length.")

    # Time series length
    T = len(score_pre)

    # Calculate the first term of the regret
    term_1 = sum(quantile_loss(score_pre[t], score_true[t], confidence) for t in range(T))

    # Calculate the second term of the regret
    term_2 = sum(quantile_loss(score_opt, score_true[t], confidence) for t in range(T))

    # Return the regret
    return term_1 - term_2, term_1



