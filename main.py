from models.pyannote_VAD import PYANNOTE_VAD
from models.silero_VAD import SILERO_VAD

from utils.file_utils import get_all_files_with_extension, export_rttm_file, write_manifest

import os

###################################################################

PATH_TO_WAV_FOLDERPATH = 'data/NSC_PART3_SPON_DIARISATION/audio'
PATH_TO_OUTPUT_FOLDERPATH = 'outputs'
OUTPUT_FORMAT = 'rttm' # Choose between 'rttm' or 'json'

###################################################################
def VAD_folder(
    input_folderpath:str,
    output_folderpath:str,
    model
):
    filepaths = get_all_files_with_extension(
        input_folderpath,
        extension='.wav'
    )
    
    for filepath in filepaths:
        
        filename = filepath.split('/')[-1].split('.')[0]
        segments = model.VAD_to_list(filepath)
        model_name = model.get_model_name()
        
        output_filename = os.path.join(output_folderpath+f'/{model_name}', filename)
        
        if OUTPUT_FORMAT.lower() == 'rttm':
            output_filename = output_filename+'.rttm'
            export_rttm_file(
                list_rttm_entries=segments,
                file_id='<NA>',
                output_path=output_filename
            )
        else:
            output_filename = output_filename+'.json'
            write_manifest(
                output_filepath=output_filename,
                final_list=segments
            )

def main():
    
    pyannote_vad = PYANNOTE_VAD()
    silero_vad = SILERO_VAD()
    
    list_of_models = [pyannote_vad, silero_vad]
    
    for model in list_of_models:
        
        VAD_folder(
            input_folderpath=PATH_TO_WAV_FOLDERPATH,
            output_folderpath=PATH_TO_OUTPUT_FOLDERPATH,
            model=model
        )
        
if __name__ == '__main__':
    
    main()