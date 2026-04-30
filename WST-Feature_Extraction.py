import tensorflow as tf
from tensorflow.keras.layers import Input, Flatten, Layer
from tensorflow.keras.models import Model
from kymatio.keras import Scattering1D

J = 2
Q = 1

log_eps = 1e-6

class RemoveZerothOrder(Layer):
    def call(self, inputs):
        return inputs[:, 1:, :]  
        
class LogLayer(Layer):
    def __init__(self, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def call(self, inputs):
        return tf.math.log(tf.abs(inputs) + self.eps)

def build_model():
    inputs = Input(shape=(32,))
    x = Scattering1D(J=J, Q=Q)(inputs)
    # x = RemoveZerothOrder()(x)    
    x = LogLayer(log_eps)(x)   
    x = GlobalAveragePooling1D(data_format='channels_first')(x)
    model = Model(inputs, x)
    model.summary()
    return model

model = build_model()
