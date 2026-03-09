import tensorflow as tf
from tensorflow.keras import layers, Model
from .attention import TransformerBlock
from .positional_encoding import PositionalEncoding
import os
import yaml

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class TransformerAE(Model):
    """
    Transformer-based Autoencoder for Tabular Data.
    """
    def __init__(self, config=None, **kwargs):
        super(TransformerAE, self).__init__(**kwargs)
        if config is None:
            config = load_config()
        self.config = config['transformer_ae']
        
        self.input_dim = self.config['input_dim']
        self.embed_dim = self.config['embed_dim']
        self.num_heads = self.config['num_heads']
        self.ff_dim = self.config['ff_dim']
        self.num_blocks = self.config['num_transformer_blocks']
        self.dropout_rate = self.config['dropout_rate']
        self.latent_dim = self.config['latent_dim']
        
        # Encoder
        # Reshape (batch, 78) -> (batch, 78, 1) and project to (batch, 78, embed_dim)
        self.feature_projection = layers.Dense(self.embed_dim)
        self.pos_encoding = PositionalEncoding(self.input_dim, self.embed_dim)
        
        self.enc_blocks = [
            TransformerBlock(self.embed_dim, self.num_heads, self.ff_dim, self.dropout_rate)
            for _ in range(self.num_blocks)
        ]
        
        # Bottleneck
        self.flatten = layers.Flatten()
        self.bottleneck = layers.Dense(self.latent_dim, activation="relu")
        
        # Decoder
        self.latent_to_seq = layers.Dense(self.input_dim * self.embed_dim)
        self.reshape_to_seq = layers.Reshape((self.input_dim, self.embed_dim))
        
        self.dec_blocks = [
            TransformerBlock(self.embed_dim, self.num_heads, self.ff_dim, self.dropout_rate)
            for _ in range(self.num_blocks)
        ]
        
        # Output Reconstruction
        # We want back to (batch, input_dim)
        self.final_projection = layers.Dense(1) # each token becomes 1 value
        self.final_reshape = layers.Reshape((self.input_dim,))

    def call(self, inputs, training=False):
        # inputs shape: (batch, input_dim)
        
        # Encoder
        x = tf.expand_dims(inputs, axis=-1) # (batch, 78, 1)
        x = self.feature_projection(x) # (batch, 78, embed_dim)
        x = self.pos_encoding(x)
        
        for block in self.enc_blocks:
            x = block(x, training=training)
            
        # Bottleneck
        x_flatten = self.flatten(x)
        latent = self.bottleneck(x_flatten)
        
        # Decoder
        x = self.latent_to_seq(latent)
        x = self.reshape_to_seq(x)
        
        for block in self.dec_blocks:
            x = block(x, training=training)
            
        # Output
        x = self.final_projection(x) # (batch, 78, 1)
        reconstruction = self.final_reshape(x) # (batch, 78)
        
        return reconstruction

    def build_model(self):
        """Helper to build and summarize the model."""
        inputs = layers.Input(shape=(self.input_dim,))
        return Model(inputs=inputs, outputs=self.call(inputs))

if __name__ == "__main__":
    # Test model initialization and summary
    model = TransformerAE()
    model_summary = model.build_model()
    model_summary.summary()
