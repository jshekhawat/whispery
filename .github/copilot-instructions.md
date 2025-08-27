# AI Assistant Instructions for Whispery

## Project Overview
Whispery is an experimental implementation of OpenAI's Whisper model for audio transcription, built in Python using PyTorch. The project serves as a learning tool to understand Whisper's architecture through reimplementation.

## Key Components and Architecture

### Audio Processing Pipeline (`audio.py`)
- Audio files are processed through a specific pipeline:
  1. Loading mono WAV files (`load_wav_mono()`) with target sample rate of 16kHz
  2. Converting to mel spectrograms (`log_mel_spectrogram()`) with:
    - FFT size: 400
    - Hop length: 160
    - Window length: 400
    - 80 mel bins
    - Frequency range: 0-8000 Hz

### Positional Encoding (`encoding.py`)
- Implements transformer-style positional encoding using sin/cos functions
- Key function: `get_positional_encoding(max_len, dim)`
- Used to inject sequence order information into the transformer architecture

## Project Conventions

### Constants and Parameters
- Audio processing parameters are defined as module-level constants in `audio.py`
- All numerical operations use `numpy` with `float32` precision

### Data Flow
1. WAV files are read from `outputs/` directory
2. Audio is normalized to float32 in range [-1, 1]
3. Mel spectrograms are generated for transformer input
4. Positional encoding is added to provide sequence information

## Development Workflow

### Running the Code
```python
from audio import load_wav_mono, log_mel_spectrogram
wav = load_wav_mono("./outputs/voice_*.wav")
spectr = log_mel_spectrogram(wav)
```

### Visualization
- The project includes spectrogram visualization using matplotlib
- Example plots can be found in the commented sections of `main.py`

## Integration Points
- Primary input: WAV files in `outputs/` directory
- Output format: Mel spectrograms compatible with transformer architecture
- Core dependencies: NumPy, SciPy, Matplotlib
