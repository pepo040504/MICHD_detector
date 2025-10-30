"""Logistic-model wrappers around algorithmic implementations."""

import numpy as np
from numpy.typing import ArrayLike
from mlproject.models.base import Model
from mlproject.utils import validate_inputs


class WeightedRegularizedLogisticRegressionModel(Model):
    """Weighted penalized logistic regression"""

    name = "weight_reg_logistic_regression"

    def fit(self, x_train: ArrayLike, y_train: ArrayLike) -> None:
        """
        Computes the model weights by using the given hyperameters on the train set with the
        adam optimizer.

        Args:
            y_train: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            x_train: numpy array of shape=(N, D)
                The input data.

        """

        # retrieve hyperparameters
        lambda_ = float(self.hyperparams.get("lambda_", 1e-4))
        gamma = float(self.hyperparams.get("gamma", 1e-2))
        max_iters = int(self.hyperparams.get("max_iters", 200))
        exclude_bias = bool(self.hyperparams.get("exclude_bias", True))
        gamma = float(self.hyperparams.get("gamma", 5e-3))
        beta1 = float(self.hyperparams.get("beta1", 0.9))
        beta2 = float(self.hyperparams.get("beta2", 0.999))
        eps = float(self.hyperparams.get("eps", 1e-8))
        clip_norm = self.hyperparams.get("clip_norm", 1.0)
        clip_norm = None if clip_norm in (None, 0, 0.0) else float(clip_norm)
        tol = float(self.hyperparams.get("tol", 1e-6))
        patience = int(self.hyperparams.get("patience", 50))

        initial_w = np.zeros(x_train.shape[1], dtype=np.asarray(x_train).dtype)
        cw0, cw1 = self.compute_class_weights_from_labels(y_train)

        self.w, _ = self.weighted_penalized_logistic_regression_adam(
            y_train,
            x_train,
            initial_w,
            max_iters,
            lambda_,
            gamma,
            cw0,
            cw1,
            beta1,
            beta2,
            eps,
            clip_norm,
            tol,
            patience,
            exclude_bias,
        )

        self.loss = self.compute_logistic_loss(
            y_train,
            x_train,
            self.w,
        )

    def predict_scores(self, tx: ArrayLike) -> ArrayLike:
        """
        Computes the scores of the input values according to the model.

        Args:
            tx: numpy array of shape=(N, D)
                The input data.

        Returns:
            scores: numpy array of shape (N, 1)
                The model scores according to the pretrained weights.
        """

        return self.sigmoid(tx @ self.w)

    def predict(self, tx: ArrayLike) -> ArrayLike:
        """
        Predits the input values according to the model in {-1, 1}

        Args:
            tx: numpy array of shape=(N, D)
                The input data.

        Returns:
            prediction: numpy array of shape (N, 1)
                The model predictions in {-1, 1} according to the pretrained weights.
        """
        scores = self.predict_scores(tx)
        threshold = float(self.hyperparams.get("optimal_threshold", 0.5))
        return np.where(scores >= threshold, 1, -1).astype(int)

    def sigmoid(self, t: np.ndarray) -> np.ndarray:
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

    def compute_class_weights_from_labels(self, y: np.ndarray) -> tuple[float, float]:
        """
            This function gets the weight of each class by checking their occurrences inside of the train set

            Args:
            y: numpy array of shape=(N, )

        Returns:
            weight_negative: float
                weight of class y == -1
            weight_positive: float
                weight of class y == 1
        """

        validate_inputs(y)

        total_count = len(y)

        count_positive = np.sum(y == 1)
        count_negative = total_count - count_positive

        if count_negative == 0 or count_positive == 0:
            return 1.0, 1.0

        weight_positive = total_count / (2 * count_positive)
        weight_negative = total_count / (2 * count_negative)

        return weight_negative, weight_positive

    def compute_logistic_loss(
        self, y: np.ndarray, tx: np.ndarray, w: np.ndarray
    ) -> float:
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

        predictions = self.sigmoid(tx @ w)

        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)

        loss = -(1 / y.shape[0]) * (
            y.T @ np.log(predictions) + (1 - y).T @ np.log(1 - predictions)
        )
        return loss

    def compute_weighted_penalized_logistic_loss(
        self,
        y: np.ndarray,
        tx: np.ndarray,
        w: np.ndarray,
        lambda_: float,
        cw0: float,
        cw1: float,
        exclude_bias: bool = True,
    ) -> float:
        """
        Compute the weighted penalized logistic loss by negative log likelihood for y in {0, 1}.

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            tx: numpy array of shape=(N, D)
                The input data.
            w: numpy array of shape=(D, )
                The model weights.
            lambda_: float
                The regularization term.
            cw0: float
                The negative class weight.
            cw1: float
                The positive class weight.
            exclude_bias: bool
                Exclude bias in regularization.

        Returns:
            loss: float
                The weighted negative log likelihood logistic loss.
        """
        predictions = self.sigmoid(tx @ w)
        eps = 1e-15
        predictions = np.clip(predictions, eps, 1 - eps)

        weights = np.where(y == 1, cw1, cw0)

        weighted_loss = np.mean(
            -weights * (y * np.log(predictions) + (1 - y) * np.log(1 - predictions))
        )

        reg = 0.5 * lambda_ * (np.dot(w[1:], w[1:]) if exclude_bias else np.dot(w, w))

        return float(weighted_loss + reg)

    def compute_weighted_penalized_logistic_gradient(
        self,
        y: np.ndarray,
        tx: np.ndarray,
        w: np.ndarray,
        lambda_: float,
        cw0: float,
        cw1: float,
        exclude_bias: bool = True,
    ) -> np.ndarray:
        """
        Compute the weighted penalized logistic gradient

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            tx: numpy array of shape=(N, D)
                The input data.
            w: numpy array of shape=(D, )
                The model weights.
            lambda_: float
                The regularization term.
            cw0: float
                The negative class weight.
            cw1: float
                The positive class weight.
            exclude_bias: bool
                Exclude bias in regularization.

        Returns:
            gradient: numpy array of shape (D, 1)
                The gradient of the weighted logistic loss with respects to the given weights.
        """

        p = self.sigmoid(tx @ w)
        weights = np.where(y == 1, cw1, cw0)
        gradient = (tx.T @ (weights * (p - y))) / y.shape[0]
        if exclude_bias:
            w_reg = w.copy()
            w_reg[0] = 0.0
        else:
            w_reg = w
        return gradient + lambda_ * w_reg

    def weighted_penalized_logistic_regression_adam(
        self,
        y: np.ndarray,
        tx: np.ndarray,
        initial_w: np.ndarray,
        max_iters: int,
        lambda_: float,
        gamma: float,
        cw0: float,
        cw1: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float | None = None,
        tol: float = 1e-6,
        patience: int = 30,
        exclude_bias: bool = True,
    ) -> tuple[np.ndarray, float]:
        """
        Computes adam gradient descent with class weights and early stopping on weighted penalized loss

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            tx: numpy array of shape=(N, D)
                The input data.
            initial_w: numpy array of shape=(D, )
                The initial weights.
            max_iters: int
                The algorithm max iterations.
            lambda_: float
                The regularization term.
            gamma: float
                The learning rate.
            cw0: float
                The negative class weight.
            cw1: float
                The positive class weight
            beta1: float
                The exponential decay rate for the estimate of the first order momentum of the gradient
            beta2: float
                The exponential decay rate for the estimate of the second order momentum of the gradient
            eps: float
                The small constant for numerical stability.
            clip_norm: float
                The maximum L2-norm allowed for the gradient vector.
            tol: float
                The tolerance level used for early stopping.
            patience: float
                The number of consecutive iterations the loss is allowed to not improve.
            exclude_bias: bool
                Exclude bias in regularization.

        Returns:
            best_w: numpy array of shape (D,)
                The optimized weights.
            best_loss: float
                best weighted logistic loss found.
        """

        w = initial_w.astype(tx.dtype, copy=True)
        first_order_momentum = np.zeros_like(w)
        second_order_momentum = np.zeros_like(w)
        best_loss = np.inf
        best_w = w.copy()
        no_improve = 0

        for iter in range(1, max_iters + 1):
            gradient = self.compute_weighted_penalized_logistic_gradient(
                y, tx, w, lambda_, cw0, cw1, exclude_bias
            )

            if clip_norm and clip_norm > 0:
                gradient_norm = np.linalg.norm(gradient)
                if gradient_norm > clip_norm:
                    gradient *= clip_norm / (gradient_norm + 1e-12)

            first_order_momentum = beta1 * first_order_momentum + (1 - beta1) * gradient
            second_order_momentum = beta2 * second_order_momentum + (1 - beta2) * (
                gradient * gradient
            )

            first_order_momentum_hat = first_order_momentum / (1 - beta1**iter)
            second_order_momentum_hat = second_order_momentum / (1 - beta2**iter)

            w = w - gamma * first_order_momentum_hat / (
                np.sqrt(second_order_momentum_hat) + eps
            )

            loss = self.compute_weighted_penalized_logistic_loss(
                y, tx, w, lambda_, cw0, cw1, exclude_bias
            )

            if loss + tol < best_loss:
                best_loss = loss
                best_w = w.copy()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        return best_w, float(best_loss)
