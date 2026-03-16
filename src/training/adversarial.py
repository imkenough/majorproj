import tensorflow as tf
import numpy as np
import os
import yaml
from src.data.loader import load_config

class AdversarialAttacker:
    def __init__(self, model, config=None):
        if config is None:
            self.config = load_config()
        else:
            self.config = config
            
        self.model = model
        self.epsilon = self.config['adversarial']['epsilon']
        self.loss_fn = tf.keras.losses.MeanSquaredError()

    def generate_fgsm_samples(self, X):
        """
        Generates adversarial samples using FGSM.
        For AE, we want to MAXIMIZE reconstruction error to 'fool' it.
        """
        X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(X_tf)
            reconstructions = self.model(X_tf, training=False)
            loss = self.loss_fn(X_tf, reconstructions)
            
        # Get gradient of loss w.r.t input
        gradient = tape.gradient(loss, X_tf)
        
        # Get the sign of the gradient
        signed_grad = tf.sign(gradient)
        
        # Perturb input
        X_adv = X_tf + self.epsilon * signed_grad
        
        # Clip back to valid range (assuming 0-1 for MinMaxScaler)
        X_adv = tf.clip_by_value(X_adv, 0.0, 1.0)
        
        return X_adv.numpy()

    def adversarial_training_step(self, X, trainer):
        """
        Performs one step of adversarial training: mix clean + adv samples.
        """
        X_adv = self.generate_fgsm_samples(X)
        
        # Combine (simple 50/50 mix or per config)
        ratio = self.config['adversarial']['adversarial_ratio']
        n_adv = int(len(X) * ratio)
        
        indices = np.random.permutation(len(X))
        adv_indices = indices[:n_adv]
        
        X_mixed = X.copy()
        X_mixed[adv_indices] = X_adv[adv_indices]
        
        return X_mixed
