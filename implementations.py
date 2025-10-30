import numpy as np
import random


def validate_inputs(
    y: np.ndarray,
    tx: np.ndarray,
    w: np.ndarray = None,
    gamma: float = None,
    lambda_: float = None,
):
    """
    Validate common input dimensions for ML functions.

    Args:
        y: numpy array of shape=(N, )
        tx: numpy array of shape=(N, D)
        w: numpy array of shape=(D, ) - optional
        gamma: float value - optional
        lambda_: float value - optional

    Raises:
        ValueError: if dimensions are incompatible
    """

    if y.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got {y.ndim} dimensions")
    if tx.ndim != 2:
        raise ValueError(f"tx must be 2-dimensional, got {tx.ndim} dimensions")

    if y.shape[0] != tx.shape[0]:
        raise ValueError(
            f"y length {y.shape[0]} must be equal to tx rows {tx.shape[0]}"
        )

    if w is not None:
        if not isinstance(w, np.ndarray):
            raise ValueError(f"w must be a numpy array, got {type(w)}")
        if w.ndim != 1:
            raise ValueError(f"w must be 1-dimensional, got {w.ndim} dimensions")
        if w.shape[0] != tx.shape[1]:
            raise ValueError(
                f"w length {w.shape[0]} must be equal to tx columns {tx.shape[1]}"
            )

    if gamma is not None:
        if not isinstance(gamma, (int, float)):
            raise ValueError(f"gamma must be a number, got {type(gamma)}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive")

    if lambda_ is not None:
        if not isinstance(lambda_, (int, float)):
            raise ValueError(f"lambda must be a number, got {type(lambda_)}")
        if lambda_ < 0:
            raise ValueError(f"lambda must be not negative")


def compute_loss_mse(y: np.ndarray, tx: np.ndarray, w: np.ndarray) -> float:
    """
    Calculate the loss using MSE.

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.

    Returns:
        loss: float
            The MSE loss.
    """

    validate_inputs(y, tx, w)

    e = y - tx @ w
    loss = (e.T @ e) / (2 * y.shape[0])
    return loss


def compute_gradient(y: np.ndarray, tx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Computes the gradient at w.

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.

    Returns:
        gradient: numpy array of shape=(D, )
            The gradient of the MSE loss with respect to w weights.
    """

    validate_inputs(y, tx, w)
    e = y - tx.dot(w)
    gradient = -1 / y.shape[0] * tx.T @ e
    return gradient


def compute_stoch_gradient(y: np.ndarray, tx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Compute a stochastic gradient at w from a data sample batch of size B, where B < N, and their corresponding labels.

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.

    Returns:
        gradient: numpy array of shape=(D, )
            The stochastic gradient of the MSE loss with respect to w weights.
    """
    validate_inputs(y, tx, w)
    N = y.shape[0]
    random_n = random.randint(0, N - 1)
    en = y[random_n] - tx[random_n] @ w
    gradient = -tx[random_n] * en
    return gradient


def sigmoid(t: np.ndarray) -> np.ndarray:
    """
    Apply sigmoid function on t.

    Args:
        t: scalar or numpy array
            The input data.

    Returns:
        s: scalar or numpy array
            The output data.
    """

    t = np.clip(t, -500, 500)
    return 1.0 / (1.0 + np.exp(-t))


def compute_loss_logistic(y: np.ndarray, tx: np.ndarray, w: np.ndarray) -> float:
    """
    Compute the cost by negative log likelihood for y in {0, 1}.

    Args:
        y: numpy array of shape=(N, )
            The target binary values in {0, 1}.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.

    Returns:
        loss: float
            The negative log likelihood logistic loss.
    """

    validate_inputs(y, tx, w)

    predictions = sigmoid(tx @ w)

    epsilon = 1e-15
    predictions = np.clip(predictions, epsilon, 1 - epsilon)

    loss = -(1 / y.shape[0]) * (
        y.T @ np.log(predictions) + (1 - y).T @ np.log(1 - predictions)
    )
    return loss


def compute_logistic_gradient(
    y: np.ndarray, tx: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """
    Compute the gradient of loss function for logistic regression.

    Args:
        y: numpy array of shape=(N, )
            The target binary values in {0, 1}.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.

    Returns:
        gradient: numpy array of shape=(D, )
            The gradient of the logistic loss with respect to w weights.
    """

    validate_inputs(y, tx, w)

    p = sigmoid(tx @ w)
    gradient = (tx.T @ (p - y)) / y.shape[0]
    return gradient


def compute_penalized_logistic_gradient(
    y: np.ndarray, tx: np.ndarray, w: np.ndarray, lambda_: float
) -> np.ndarray:
    """
    Compute the gradient of loss function with regularization term.

    Args:
        y: numpy array of shape=(N, )
            The target binary values in {0, 1}.
        tx: numpy array of shape=(N, D)
            The input data.
        w: numpy array of shape=(D, )
            The model weights.
        lambda_: float
            The regularization term.

    Returns:
        gradient: numpy array of shape=(D, )
            The gradient of the logistic loss with respect to w weights with regularization term.
    """

    validate_inputs(y, tx, w, lambda_=lambda_)

    return compute_logistic_gradient(y, tx, w) + 2.0 * lambda_ * w


def mean_squared_error_gd(
    y: np.ndarray, tx: np.ndarray, initial_w: np.ndarray, max_iters: int, gamma: float
) -> tuple[np.ndarray, float]:
    """
    Compute linear regression using gradient descent.

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        initial_w: numpy array of shape=(D, )
            The initial weights.
        max_iters: integer
            The algorithm max iterations.
        gamma: float
            The learning rate.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            MSE loss corresponding to the optimized weights.
    """

    validate_inputs(y, tx, initial_w, gamma)

    w_curr = initial_w
    for _ in range(max_iters):
        gradient = compute_gradient(y, tx, w_curr)
        w_curr -= gamma * gradient

    return w_curr, compute_loss_mse(y, tx, w_curr)


def mean_squared_error_sgd(
    y: np.ndarray, tx: np.ndarray, initial_w: np.ndarray, max_iters: int, gamma: float
) -> tuple[np.ndarray, float]:
    """
    Compute linear regression using stochastic gradient descent

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        initial_w: numpy array of shape=(D, )
            The initial weights.
        max_iters: integer
            The algorithm max iterations
        gamma: float
            The learning rate.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            MSE loss corresponding to the optimized weights.
    """

    validate_inputs(y, tx, initial_w, gamma)

    w_curr = initial_w
    for _ in range(max_iters):
        gradient = compute_stoch_gradient(y, tx, w_curr)
        w_curr -= gamma * gradient

    return w_curr, compute_loss_mse(y, tx, w_curr)


def least_squares(y: np.ndarray, tx: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compute least squares regression using normal equations

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            MSE loss corresponding to the optimized weights.
    """

    w_curr = np.linalg.solve(tx.T @ tx, tx.T @ y)
    return w_curr, compute_loss_mse(y, tx, w_curr)


def ridge_regression(
    y: np.ndarray, tx: np.ndarray, lambda_: float
) -> tuple[np.ndarray, float]:
    """
    Compute ridge regression using normal equations

    Args:
        y: numpy array of shape=(N, )
            The target values.
        tx: numpy array of shape=(N, D)
            The input data.
        lambda_: float
            The regularization term.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            MSE loss corresponding to the optimized weights.
    """

    validate_inputs(y, tx, lambda_=lambda_)

    N, D = tx.shape
    lambda_prime = 2 * N * lambda_

    A = tx.T @ tx + lambda_prime * np.eye(D)
    B = tx.T @ y

    w_curr = np.linalg.solve(A, B)
    return w_curr, compute_loss_mse(y, tx, w_curr)


def logistic_regression(
    y: np.ndarray, tx: np.ndarray, initial_w: np.ndarray, max_iters: int, gamma: float
) -> tuple[np.ndarray, float]:
    """
    Compute logistic regression using gradient descent.

    Args:
        y: numpy array of shape=(N, )
            The target binary values in {0, 1}.
        tx: numpy array of shape=(N, D)
            The input data.
        initial_w: numpy array of shape=(D, )
            The initial weights.
        max_iters: integer
            The algorithm max iterations
        gamma: float
            The learning rate.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            logistic loss corresponding to the optimized weights.
    """
    validate_inputs(y, tx, initial_w, gamma)

    w_curr = initial_w
    for _ in range(max_iters):
        gradient = compute_logistic_gradient(y, tx, w_curr)
        w_curr -= gamma * gradient

    return w_curr, compute_loss_logistic(y, tx, w_curr)


def reg_logistic_regression(
    y: np.ndarray,
    tx: np.ndarray,
    lambda_: float,
    initial_w: np.ndarray,
    max_iters: int,
    gamma: float,
) -> tuple[np.ndarray, float]:
    """
    Compute logistic regression using gradient descent with regularization term

    Args:
        y: numpy array of shape=(N, )
            The target binary values in {0, 1}.
        tx: numpy array of shape=(N, D)
            The input data.
        lambda_: float
            The regularization term.
        initial_w: numpy array of shape=(D, )
            The initial weights.
        max_iters: integer
            The algorithm max iterations
        gamma: float
            The learning rate.

    Returns:
        w_curr: numpy array of shape (D,)
            The optimized weights.
        loss: float
            logistic loss corresponding to the optimized weights.
    """
    validate_inputs(y, tx, initial_w, gamma, lambda_)
    w_curr = initial_w
    for _ in range(max_iters):
        gradient = compute_penalized_logistic_gradient(y, tx, w_curr, lambda_)
        w_curr -= gamma * gradient

    return w_curr, compute_loss_logistic(y, tx, w_curr)
