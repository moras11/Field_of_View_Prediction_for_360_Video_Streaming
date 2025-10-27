from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.losses import MeanSquaredError

def build_lstm_model(config):
    """
    Build and compile an encoder-decoder LSTM model for FoV prediction.
    """
    n_units = config['n_units']
    n_layers = config['n_layers']
    history = config['history_window']
    # Determine input feature dimension (Euler angles + gaze [+ head position if used])
    input_dim = 9 if config.get("use_head_pos", False) else 6
    future = config['future_window']

    # Define model architecture
    encoder_inputs = Input(shape=(history, input_dim))
    if n_layers == 1:
        # Single-layer LSTM encoder-decoder
        encoder_output, state_h, state_c = LSTM(n_units, return_state=True)(encoder_inputs)
        encoder_states = [state_h, state_c]
        decoder_inputs = RepeatVector(future)(encoder_output)
        decoder_outputs = LSTM(n_units, return_sequences=True)(decoder_inputs, initial_state=encoder_states)
    else:
        # Multi-layer (stacked) LSTM encoder-decoder
        # Encoder: first LSTM returns sequence, second LSTM returns final state
        encoder_output_seq, state_h, state_c = LSTM(n_units, return_sequences=True, return_state=True)(encoder_inputs)
        if n_layers > 2:
            # Optionally stack additional LSTM layers for deeper encoder
            for _ in range(n_layers - 2):
                encoder_output_seq = LSTM(n_units, return_sequences=True)(encoder_output_seq)
            # Final encoder layer (to get states)
            encoder_output_seq, state_h, state_c = LSTM(n_units, return_state=True)(encoder_output_seq)
        encoder_states = [state_h, state_c]
        # Decoder: repeat last encoder output for each future step and apply LSTM(s)
        decoder_inputs = RepeatVector(future)(state_h)  # use last hidden state as context vector
        decoder_output_seq = LSTM(n_units, return_sequences=True)(decoder_inputs, initial_state=encoder_states)
        if n_layers > 2:
            # Optionally stack additional LSTM layers for deeper decoder
            decoder_output_seq = LSTM(n_units, return_sequences=True)(decoder_output_seq)
        decoder_outputs = decoder_output_seq

    # Output layer: time-distributed Dense to predict 3D gaze vector at each future timestep
    output_sequence = TimeDistributed(Dense(3))(decoder_outputs)

    model = Model(inputs=encoder_inputs, outputs=output_sequence)
    model.compile(optimizer='adam', loss=MeanSquaredError())
    return model
