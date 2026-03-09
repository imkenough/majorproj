import tensorflow as tf
from tensorflow.keras import callbacks
import os
import pandas as pd
import numpy as np
from src.data.loader import load_config

class Trainer:
    def __init__(self, model, config=None):
        if config is None:
            self.config = load_config()
        else:
            self.config = config
            
        self.model = model
        self.epochs = self.config['training']['epochs']
        self.batch_size = self.config['training']['batch_size']
        self.learning_rate = self.config['training']['learning_rate']
        self.early_stopping_patience = self.config['training']['early_stopping_patience']
        self.checkpoint_dir = self.config['training']['checkpoint_dir']
        
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.loss_fn = tf.keras.losses.MeanSquaredError()
        
        self.model.compile(optimizer=self.optimizer, loss=self.loss_fn)

    def train(self, X_train, X_val=None):
        """
        Trains the autoencoder.
        Note: For AE, target is same as input.
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.checkpoint_dir, "transformer_ae_best.weights.h5")
        
        cbs = [
            callbacks.EarlyStopping(patience=self.early_stopping_patience, restore_best_weights=True),
            callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, save_weights_only=True),
            callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
        ]
        
        print(f"Starting training for {self.epochs} epochs...")
        history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val) if X_val is not None else None,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=cbs,
            verbose=1
        )
        
        return history

    def get_reconstruction_error(self, X):
        """
        Calculates MSE for each sample.
        """
        reconstructions = self.model.predict(X, batch_size=self.batch_size)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        return mse
