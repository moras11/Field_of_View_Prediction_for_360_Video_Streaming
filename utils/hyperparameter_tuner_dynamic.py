from kerastuner.tuners import RandomSearch
from kerastuner import HyperModel
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense

class LSTMHyperModel(HyperModel):
    def __init__(self, history_window, future_window, input_dim):
        self.history_window = history_window
        self.future_window = future_window
        self.input_dim = input_dim

    def build(self, hp):
        # Define model input
        inputs = Input(shape=(self.history_window, self.input_dim))
        # Hyperparameters: number of LSTM layers, units per layer, and loss function
        num_layers = hp.Int('num_layers', min_value=2, max_value=3, step=1)
        units_first = hp.Int('units', min_value=64, max_value=512, step=64)
        
        # Encoder: first LSTM layer (always returns sequence if more layers follow)
        x = LSTM(units_first, return_sequences=(num_layers > 1))(inputs)
        enc_units = [units_first]
        # Additional encoder layers if num_layers > 1
        for i in range(num_layers - 2):
            units_i = hp.Int(f'lstm_units_{i}', min_value=64, max_value=256, step=64)
            enc_units.append(units_i)
            x = LSTM(units_i, return_sequences=True)(x)
        # Final encoder layer (produces the state vectors)
        units_last_enc = hp.Int(f'lstm_units_{num_layers-2}', min_value=64, max_value=256, step=64) if num_layers > 1 else units_first
        enc_units.append(units_last_enc)
        encoder_output, state_h, state_c = LSTM(units_last_enc, return_state=True)(x)
        
        # Decoder: repeat the encoded output for the future window length
        decoder_input = RepeatVector(self.future_window)(encoder_output)
        # First decoder LSTM layer (uses encoder final state as initial state)
        dec = LSTM(enc_units[-1], return_sequences=True)(decoder_input, initial_state=[state_h, state_c])
        # Additional decoder LSTM layers (stacked) if more than one layer in total
        for j in range(1, num_layers):
            # Mirror the encoder layer sizes in reverse order for subsequent decoder layers
            dec_units = enc_units[-1 - j]
            dec = LSTM(dec_units, return_sequences=True)(dec)
        # Output layer: TimeDistributed Dense to produce 3D gaze vector over future_window
        outputs = TimeDistributed(Dense(3))(dec)
        
        model = Model(inputs=inputs, outputs=outputs)
        # Tune the loss function as well (e.g., 'mse' vs 'mae')
        loss_choice = hp.Choice('loss', values=['mse', 'mae'])
        model.compile(optimizer='adam', loss=loss_choice, metrics=['mae'])
        return model

def tune_lstm_model(X_train, Y_train, X_val, Y_val, config):
    # Determine input feature dimension from config or data
    input_dim = config.get("input_dim", X_train.shape[-1])
    hypermodel = LSTMHyperModel(config['history_window'], config['future_window'], input_dim)
    tuner = RandomSearch(
        hypermodel,
        objective='val_loss',
        max_trials=3,
        executions_per_trial=1,
        directory='hyperparam_search',
        project_name='fov_lstm_dynamic_only'
    )
    tuner.search(X_train, Y_train,
                 epochs=config.get("epochs", 10),
                 batch_size=config.get("batch_size", 64),
                 validation_data=(X_val, Y_val),
                 verbose=1)
    best_model = tuner.get_best_models(num_models=1)[0]
    return best_model
