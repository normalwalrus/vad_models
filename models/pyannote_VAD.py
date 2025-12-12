import os
import torch
import logging

from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection

logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(message)s", level=logging.INFO
)

with open("/run/secrets/hf_token", "r") as f:
    HF_TOKEN = f.read().strip()

class PYANNOTE_VAD:

    def __init__(self):

        device ='cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        logging.info("Running on device: %s", device)

        model = Model.from_pretrained(
                    "pyannote/segmentation-3.0", 
                    token=HF_TOKEN
                    )
        
        self.pipeline = VoiceActivityDetection(segmentation=model)
        HYPER_PARAMETERS = {
            # remove speech regions shorter than that many seconds.
            "min_duration_on": 0.0,
            # fill non-speech regions shorter than that many seconds.
            "min_duration_off": 0.0
        }
        self.pipeline.instantiate(HYPER_PARAMETERS)

        logging.info("Pyannote VAD model loaded!")
        
    def get_model_name(self):
        return 'pyannote VAD'
        
    def VAD_to_string(self, audio_filepath: str)-> str:
        '''
        VAD will produce a string that looks like
        
        "start=0.000s stop=1.000s"
        '''

        logging.info("VAD to string started")
        output = self.pipeline(audio_filepath)
        simple_text = ''

        for speech in output.get_timeline().support():
            simple_text += f"start={speech.start:.3f}s stop={speech.end:.3f}s\n"

        return simple_text
    
    def VAD_to_list(self, audio_filepath:str) -> list:
        
        logging.info(f"VAD to list started for {audio_filepath.split('/')[-1]}")
        output = self.pipeline(audio_filepath)
        simple_list = []

        for speech in output.get_timeline().support():
            simple_list.append(
                {
                    'start': round(speech.start,3),
                    'end': round(speech.end,3)
                }
            )

        return simple_list