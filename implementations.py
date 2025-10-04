from helpers.functions import compute_gradient, compute_loss_mse, compute_stoch_gradient

import numpy as np


def mean_squared_error_gd(
        y: np.ndarray, 
        tx: np.ndarray, 
        initial_w: np.ndarray, 
        max_iters: int, 
        gamma: int
    ):

    if y.ndim != 1:
        raise ValueError("y must be a scalar")
    if tx.ndim != 2:
        raise ValueError("tx must be a two‑dimensional matrix")
    if initial_w.ndim != 1:
        raise ValueError("initial_w must be a one-dimentional vector")
    if tx.shape[0] != y.size:
        raise ValueError("Number of rows in tx must match length of y")
    if tx.shape[1] != initial_w.size:
        raise ValueError("Length of initial_w must match number of columns in tx")

    
    w_curr = initial_w
    for _ in range(max_iters):
        grad = compute_gradient(y, tx, w_curr)
        
        w_new = w_curr - gamma * grad

        w_curr = w_new

    return compute_loss_mse(y, tx, w_curr), w_curr


def mean_squared_error_sgd(
        y: np.ndarray, 
        tx: np.ndarray, 
        initial_w: np.ndarray, 
        max_iters: int, 
        gamma: int
    ):
    
    if y.ndim != 1:
        raise ValueError("y must be a one‑dimensional vector")
    if tx.ndim != 2:
        raise ValueError("tx must be a two‑dimensional design matrix")
    if initial_w.ndim != 1:
        raise ValueError("initial_w must be a one‑dimensional weight vector")
    if tx.shape[0] != y.size:
        raise ValueError("Number of rows in tx must match length of y")
    if tx.shape[1] != initial_w.size:
        raise ValueError("Length of initial_w must match number of columns in tx")

    
    w_curr = initial_w
    for _ in range(max_iters):
        grad = compute_stoch_gradient(y, tx, w_curr)
        
        w_new = w_curr - gamma * grad

        w_curr = w_new

    return compute_loss_mse(y, tx, w_curr), w_curr


def least_squares(y, tx):
    pass



def ridge_regression(y, tx, lambda_):
    pass

def logistic_regression(y, tx, initial_w, max_iters, gamma):
    pass

def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    pass


