from models.pyannote_VAD import PYANNOTE_VAD
from models.silero_VAD import SILERO_VAD

from utils.file_utils import (get_all_files_with_extension, export_rttm_file, 
                              write_manifest, get_folders, ensure_folder_exists_os)

import os
import soundfile as sf
import numpy as np

def load_rttm(path):
    segments = []
    with open(path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                parts = line.split()
                start = float(parts[3])
                dur = float(parts[4])
                end = start + dur
                segments.append((start, end, parts))
    return segments

def intersect_intervals(rttm1, rttm2):
    overlaps = []

    for start1, end1, parts1 in rttm1:
        for start2, end2, parts2 in rttm2:

            overlap_start = max(start1, start2)
            overlap_end = min(end1, end2)

            if overlap_end > overlap_start:
                overlap_dur = overlap_end - overlap_start

                # Create a new RTTM line (you can adapt file/chan/speaker fields)
                new_parts = parts1.copy()
                new_parts[3] = f"{overlap_start:.3f}"
                new_parts[4] = f"{overlap_dur:.3f}"

                overlaps.append(" ".join(new_parts))

    return overlaps

def write_rttm(path, lines):
    ensure_folder_exists_os(os.path.dirname(path))
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")
            
def extract_rttm_audio(
    wav_path,
    rttm_path,
    output_wav,
    concat=True
):
    # Load audio
    audio, sr = sf.read(wav_path)
    if audio.ndim == 1:
        audio = audio[:, None]  # (samples, channels)

    segments = load_rttm(rttm_path)
    if len(segments) <= 0:
        return

    extracted = []

    for start, end, _ in segments:
        s = int(start * sr)
        e = int(end * sr)
        extracted.append(audio[s:e])
    
    extracted = [
        a for a in extracted
        if isinstance(a, np.ndarray) and a.size > 0
    ]
    
    if extracted:
        if concat:
            audio_out = np.concatenate(extracted, axis=0)
        else:
            audio_out = extracted  # list of arrays
        
        ensure_folder_exists_os(os.path.dirname(output_wav))
        sf.write(output_wav, audio_out, sr)
    
    return

###################################################################
OUTPUT_FORMAT = 'rttm' # Choose between 'rttm' or 'json'
###################################################################
def VAD_folder(
    input_folderpath:str,
    output_folderpath:str,
    model,
    num_filepaths:int=-1
):
    filepaths = get_all_files_with_extension(
        input_folderpath,
        extension='.wav'
    )
    
    count = 0
    
    for filepath in filepaths:
        
        filename = filepath.split('/')[-1].split('.')[0]
        segments = model.VAD_to_list(filepath)
        model_name = model.get_model_name()
        
        output_filename = os.path.join(output_folderpath+f'/{model_name}', filename)
        ensure_folder_exists_os(os.path.dirname(output_filename))
        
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
            
        count+=1
        if num_filepaths!=-1 and count>=num_filepaths:
            return

def main():
    
    pyannote_vad = PYANNOTE_VAD()
    silero_vad = SILERO_VAD()
    
    list_of_models = [pyannote_vad, silero_vad]
    
    PATH_TO_SPEAKER_FOLDERPATH = 'data'
    NUM_WAV_TO_GO_THRU = 200
    
    all_speakers_folder = get_folders(PATH_TO_SPEAKER_FOLDERPATH)
    
    for speaker_folder in all_speakers_folder:
        
        path_to_wav_folderpath = os.path.join(speaker_folder, 'WAVE')
        path_to_output_folderpath = os.path.join(speaker_folder, 'VAD_OUTPUT')
        
        # VAD designated folder
    
        for model in list_of_models:
            
            VAD_folder(
                input_folderpath=path_to_wav_folderpath,
                output_folderpath=path_to_output_folderpath,
                model=model,
                num_filepaths=NUM_WAV_TO_GO_THRU
            )

        pyannote_files = get_all_files_with_extension(f'{path_to_output_folderpath}/pyannote VAD', extension='.rttm')
        silero_files = get_all_files_with_extension(f'{path_to_output_folderpath}/silero VAD', extension='.rttm')
        
        num_rttm_files = min(len(pyannote_files), len(silero_files))

        # Combining both into 1
        for x in range(num_rttm_files):
            
            rttm1 = load_rttm(pyannote_files[x])
            rttm2 = load_rttm(silero_files[x])

            overlaps = intersect_intervals(rttm1, rttm2)

            write_rttm(f"{path_to_output_folderpath}/combined/{pyannote_files[x].split('/')[-1]}", overlaps)
            
        # Extracting the audio
        
        path_to_output_audio_folder = f"{speaker_folder}/VAD_wave"
        combined_rttm_files = get_all_files_with_extension(f'{path_to_output_folderpath}/combined', extension='.rttm')
        
        for combined_rttm_file in combined_rttm_files:
            
            wav_filepath = f"{speaker_folder}/WAVE/{os.path.splitext(combined_rttm_file.split('/')[-1])[0]}.wav"
            output_filepath = f"{path_to_output_audio_folder}/{os.path.splitext(combined_rttm_file.split('/')[-1])[0]}.wav"
            
            extract_rttm_audio(
                wav_path=wav_filepath,
                rttm_path=combined_rttm_file,
                output_wav=output_filepath
            )
            
            
        
            
if __name__ == '__main__':
    
    main()