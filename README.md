# VAD_models

This is a repo to provide the tools to do VAD inference on a folder of .wav files. 

List of supported models:

1. Pyannote Segmentation 3.0 VAD
2. Silero

## Setting up

1. Ensure you have a huggingface token and store it into a token_hf.txt file. Refer to token_hf_example.txt on how to store it.

2. Ensure you are volume mounting the correct dataset folder in the docker-compose.yaml, Example:
```yaml
volumes:
    - ./:/opt/app-root
    - /path/to/your/dataset/folder:/opt/app-root/data
```

3. Build the docker image
```bash
docker compose build
```

4. Run the docker image
```bash
docker compose run vad_models
```

## Running the inference

1. In the main.py file, change these variables:

```python

###################################################################

PATH_TO_WAV_FOLDERPATH = 'data/test'
PATH_TO_OUTPUT_FOLDERPATH = 'outputs'
OUTPUT_FORMAT = 'rttm' # Choose between 'rttm' or 'json'

###################################################################

```

2. Within the container, run:

```bash
python3 main.py
```

main.py will look at the folderpath given and the immediate .wav files in that directory to do inference on.

3. The .rttm or .json (your choice) files can be found at where you specified the output folder to be


## Extras

for_NSC.py is a very specific use case that uses VAD models to extract speech from the NSC dataset, combine the VAD to get a strict only speech portions and then concat the speech portions into a new audio clip.

For more information, please contact the owner NormalWalrus (Ian) :)

## Acknowledgements

This repo was created and maintained by the hardworking and death DH employees