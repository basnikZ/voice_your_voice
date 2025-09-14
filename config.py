# config.py
RECORDING_SETTINGS = {
    'sample_rate': 16000,  # Optimalizováno pro speech recognition
    'channels': 1,
    'dtype': 'float32'  # Menší velikost souboru
}

# OpenAI API settings
API_SETTINGS = {
    'model': 'whisper-1',  # Levnější model
    'response_format': 'text',
    'prompt': "The following is a transcript of a person talking, you can remove and duplicated words and any fillers words. If its a longer transcript put new lines (paragraphs for better readability)."
}

# Hotkey settings
HOTKEY = 'ctrl+alt'

# Custom vocabulary for better recognition
CUSTOM_VOCABULARY = {
    # Technical tools and platforms
    'n8n': ['n8n', 'n 8 n', 'n eight n', 'nateon', 'AN10', 'N810', 'N8N', 'A10'],
    'Retell': ['Retell', 'retell', 're-tell', 'retail', 'retale', 're tell'],
}

VOCABULARY_HINT = ', '.join(CUSTOM_VOCABULARY.keys())

# File settings
TEMP_FILE_PREFIX = 'voice_recording_'
RECORDINGS_FILE = 'recordings.json'
TEMP_DIR = 'temp'

# Audio settings
AUDIO_FORMAT = 'wav'
MIN_RECORDING_SECONDS = 1.0  # Minimum recording length to process
