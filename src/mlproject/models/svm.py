import numpy as np
from mlproject.models.base import Model


class AdamSVMModel(Model):
    """SVM with ADAM optimizer and adaptive threshold tuning."""

    name = "adam_svm"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Computes the model weights by using the given hyperameters on the train set with the
        adam optimizer

        Args:
            y_train: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            x_train: numpy array of shape=(N, D)
                The input data.

        """

        batch_size = int(self.hyperparams.get("batch_size", 256))
        lambda_ = float(self.hyperparams.get("lambda_", 1e-4))
        gamma_0 = float(self.hyperparams.get("gamma_0", 0.015))
        beta1 = float(self.hyperparams.get("beta1", 0.87))
        beta2 = float(self.hyperparams.get("beta2", 0.999))
        max_epochs = int(self.hyperparams.get("max_epochs", 40))
        self.rng = np.random.default_rng(int(self.hyperparams.get("random_seed", 42)))
        self.optimal_threshold = float(self.hyperparams.get("optimal_threshold", 1.07))
        _, n_features = x_train.shape

        self.w = np.zeros(n_features)
        gamma_t = gamma_0
        m = np.zeros_like(self.w)
        v = np.zeros_like(self.w)

        for epoch in range(max_epochs):
            batch_indices = self._sample_balanced_batch(y_train, batch_size)
            grad = self._compute_gradient(
                y_train, x_train, self.w, lambda_, batch_indices
            )
            self.w, m, v, gamma_t = self._update_adam(
                self.w, grad, m, v, gamma_t, epoch + 1, beta1, beta2
            )

        self.loss = self._compute_loss(y_train, x_train, self.w, lambda_)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Predits the input values according to the model in {-1, 1}

        Args:
            tx: numpy array of shape=(N, D)
                The input data.

        Returns:
            prediction: numpy array of shape (N, 1)
                The model predictions in {-1, 1} according to the pretrained weights.
        """
        scores = self.predict_scores(x)
        return np.where(scores >= self.optimal_threshold, 1, -1).astype(int)

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        """
        Computes the scores of the input values according to the model.

        Args:
            tx: numpy array of shape=(N, D)
                The input data.

        Returns:
            scores: numpy array of shape (N, 1)
                The model scores according to the pretrained weights.
        """
        return x @ self.w

    def _sample_balanced_batch(self, y: np.ndarray, batch_size: int):
        """
        Sample a balanced batch of indices.

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            batch_size: int
                The size of the batch to sample.

        Returns:
            batch_indices: numpy array of shape=(batch_size,)
                The indices for the sampled batch.
        """
        unique_classes = np.unique(y)
        class_indices = {cls: np.where(y == cls)[0] for cls in unique_classes}

        class_counts = {cls: len(idx) for cls, idx in class_indices.items()}
        minority_class = min(class_counts, key=class_counts.get)
        majority_class = max(class_counts, key=class_counts.get)

        minority_ratio = self.rng.uniform(0.48, 0.53)
        minority_samples = int(batch_size * minority_ratio)
        majority_samples = batch_size - minority_samples

        minority_idx = self.rng.choice(
            class_indices[minority_class],
            size=minority_samples,
            replace=len(class_indices[minority_class]) < minority_samples,
        )
        majority_idx = self.rng.choice(
            class_indices[majority_class], size=majority_samples, replace=False
        )

        batch_indices = np.concatenate([minority_idx, majority_idx])
        self.rng.shuffle(batch_indices)
        return batch_indices

    def _compute_gradient(
        self,
        y: np.ndarray,
        X: np.ndarray,
        w: np.ndarray,
        lambda_: float,
        batch_indices: np.ndarray,
    ):
        """
        Compute the gradient for SVM with L2 regularization.

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            X: numpy array of shape=(N, D)
                The input data.
            w: numpy array of shape=(D, )
                The current weight vector.
            lambda_: float
                The regularization ter.
            batch_indices: numpy array
                indices for the mini-batch.

        Returns:
            gradient: numpy array of shape (D,)
                The computed gradient.
        """
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        margins = y_batch * (X_batch @ w)
        active_mask = margins < 1

        grad_loss = -np.sum(y_batch[active_mask, None] * X_batch[active_mask], axis=0)
        grad_loss /= len(batch_indices)

        return grad_loss + lambda_ * w

    def _update_adam(
        self,
        w: np.ndarray,
        grad: np.ndarray,
        m: np.ndarray,
        v: np.ndarray,
        gamma_t: float,
        t: int,
        beta1: float,
        beta2: float,
        eps: float = 1e-8,
    ):
        """
        Perform a single update step using the Adam optimizer.

        Args:
            w: numpy array of shape=(D,)
                The current weights.
            grad: numpy array of shape=(D,)
                The gradient of the loss function.
            m: numpy array of shape=(D,),
                The first moment vector (moving average of gradients).
            v: numpy array of shape=(D,)
                The second moment vector (moving average of squared gradients).
            gamma_t: float
                The learning rate at the current time step.
            t: int
                The current time step (iteration number).
            beta1: float
                The exponential decay rate for the first moment estimates.
            beta2: float
                The exponential decay rate for the second moment estimates.
            eps: float
                The small constant for numerical stability.

        Returns:
            w_new: numpy array of
                The updated weights
            m_new: float
                The updated first order moment estimates.
            v_new: float
                The updated second order moment estimates.
            gamma_next: float
                The updated learning rate
        """

        m_new = beta1 * m + (1 - beta1) * grad
        v_new = beta2 * v + (1 - beta2) * (grad**2)

        m_hat = m_new / (1 - beta1**t)
        v_hat = v_new / (1 - beta2**t)

        w_new = w - gamma_t * (m_hat / (np.sqrt(v_hat) + eps))
        gamma_next = gamma_t * 0.999

        return w_new, m_new, v_new, gamma_next

    def _compute_loss(
        self, y: np.ndarray, X: np.ndarray, w: np.ndarray, lambda_: float
    ):
        """
        Compute the SVM loss with L2 regularization.

        Args:
            y: numpy array of shape=(N, )
                The target binary values in {0, 1}.
            X: numpy array of shape=(N, D)
                The input data.
            w: numpy array of shape=(D, )
                The current weight vector.
            lambda_: float
                The regularization parameter

        Returns:
            loss: float
                The computed loss value
        """
        margins = 1 - y * (X @ w)
        hinge_loss = np.mean(np.maximum(0, margins))
        regularizer = (lambda_ / 2) * np.sum(w**2)
        return float(hinge_loss + regularizer)
