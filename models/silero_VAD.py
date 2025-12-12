import os
import torch
import logging

from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(message)s", level=logging.INFO
)
class SILERO_VAD:

    def __init__(self):

        device ='cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        logging.info("Running on device: %s", device)

        self.model = load_silero_vad()

        logging.info("Silero VAD model loaded!")
        
    def get_model_name(self):
        return 'silero VAD'
        
    def VAD_to_list(self, audio_filepath):

        logging.info(f"VAD to list started for {audio_filepath.split('/')[-1]}")
        wav = read_audio(audio_filepath)
        speech_timestamps = get_speech_timestamps(
            wav,
            self.model,
            return_seconds=True,  # Return speech timestamps in seconds (default is samples)
        )
        
        return speech_timestamps
    