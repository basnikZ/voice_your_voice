import os
import json
import time
import threading
import wave
from datetime import datetime
from typing import Optional

import keyboard
import pyaudio
import numpy as np
import pyperclip
import pyautogui
from openai import OpenAI
from dotenv import load_dotenv

import config

# Load environment variables
load_dotenv()

class VoiceDictationTool:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.is_recording = False
        self.recording_data = []
        self.recording_thread = None
        self.max_recording_minutes = int(os.getenv('MAX_RECORDING_MINUTES', 5))
        
        # Ensure temp directory exists
        os.makedirs(config.TEMP_DIR, exist_ok=True)
        
        self._print_welcome_message()

    def _print_welcome_message(self):
        """Print welcome message and instructions."""
        print("🎙️ Voice Dictation Tool Started")
        print(f"📝 Press and hold {config.HOTKEY} to start recording")
        print("🛑 Release keys to stop recording and transcribe")
        print("⏹️ Press Ctrl+C to exit")
        print("-" * 50)

    def _apply_vocabulary_corrections(self, text: str) -> str:
        """Apply custom vocabulary corrections to improve transcription accuracy."""
        corrected_text = text
        
        for correct_word, variations in config.CUSTOM_VOCABULARY.items():
            for variation in variations:
                # Case-insensitive replacement
                corrected_text = corrected_text.replace(variation, correct_word)
                corrected_text = corrected_text.replace(variation.lower(), correct_word)
                corrected_text = corrected_text.replace(variation.upper(), correct_word)
        
        return corrected_text

    def _save_wav_file(self, filename: str, audio_data, sample_rate: int, channels: int):
        """Save audio data to WAV file with automatic compression if needed."""
        try:
            # Convert audio data to int16 for WAV format
            if audio_data.dtype == 'float32':
                audio_int16 = (audio_data * 32767).astype(np.int16)
            else:
                audio_int16 = (audio_data * 32767).astype(np.int16)
            
            # Check if compression is needed
            max_size = 25 * 1024 * 1024  # 25MB limit
            current_size = len(audio_int16) * 2 * channels  # 2 bytes per sample
            
            if current_size > max_size:
                # Calculate compression ratio needed
                compression_ratio = current_size / max_size
                target_sample_rate = int(sample_rate / compression_ratio)
                print(f"🔧 Compressing audio: {sample_rate}Hz → {target_sample_rate}Hz")
                
                # Downsample if needed
                if target_sample_rate < sample_rate:
                    downsample_factor = sample_rate // target_sample_rate
                    audio_int16 = audio_int16[::downsample_factor]
                    sample_rate = target_sample_rate
            
            # Save the file
            with wave.open(filename, 'wb') as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(2)  # 2 bytes for int16
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_int16.tobytes())
            
            final_size = os.path.getsize(filename)
            print(f"✅ Audio saved: {final_size/1024/1024:.1f}MB at {sample_rate}Hz")
                
        except Exception as e:
            print(f"❌ Error saving WAV file: {e}")
            raise

    def _start_recording(self):
        """Start audio recording in a separate thread."""
        try:
            print(f"🔴 Recording started... Speak now!")
            
            # Real-time recording with pyaudio
            self.recording_data = []
            
            # PyAudio settings
            chunk = 1024
            format = pyaudio.paInt16
            channels = config.RECORDING_SETTINGS['channels']
            rate = config.RECORDING_SETTINGS['sample_rate']
            
            # Initialize PyAudio
            p = pyaudio.PyAudio()
            
            # Open stream
            stream = p.open(
                format=format,
                channels=channels,
                rate=rate,
                input=True,
                frames_per_buffer=chunk
            )
            
            # Record while keys are held
            while self.is_recording:
                data = stream.read(chunk)
                self.recording_data.append(data)
            
            # Stop and close stream
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            # Convert to numpy array
            audio_data = b''.join(self.recording_data)
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Convert to float32 for processing
            audio_float = audio_array.astype(np.float32) / 32767.0
            
            # Calculate actual duration
            actual_duration = len(audio_float) / rate
            
            # Check if recording is long enough
            if actual_duration < config.MIN_RECORDING_SECONDS:
                print(f"⚠️ Recording too short ({actual_duration:.1f}s), minimum is {config.MIN_RECORDING_SECONDS}s")
                return
            
            print(f"⏱️ Recorded {actual_duration:.1f}s of audio")
            
            # Save to temporary file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            temp_filename = os.path.join(
                config.TEMP_DIR, 
                f"{config.TEMP_FILE_PREFIX}{timestamp}.{config.AUDIO_FORMAT}"
            )
            
            self._save_wav_file(
                temp_filename,
                audio_float,
                rate,
                channels
            )
            
            print(f"💾 Audio saved: {temp_filename}")
            print("🔄 Transcribing...")
            
            # Transcribe audio
            self._transcribe_and_paste(temp_filename)
            
        except Exception as e:
            print(f"❌ Recording error: {e}")

    def _transcribe_and_paste(self, audio_file_path: str):
        """Transcribe audio file and paste the result."""
        try:
            print(f"🔍 Checking API key...")
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                print("❌ Error: OPENAI_API_KEY not found in environment variables")
                return
            
            print(f"🔑 API key found: {api_key[:10]}...")
            
            with open(audio_file_path, 'rb') as audio_file:
                print(f"📁 Audio file opened: {audio_file_path}")
                # Prepare API request with custom vocabulary hint
                api_prompt = config.API_SETTINGS['prompt']
                if config.VOCABULARY_HINT:
                    api_prompt += f"\n\nNote: The following technical terms may appear: {config.VOCABULARY_HINT}"
                
                print(f"🚀 Sending request to OpenAI API...")
                transcript = self.client.audio.transcriptions.create(
                    model=config.API_SETTINGS['model'],
                    file=audio_file,
                    response_format=config.API_SETTINGS['response_format'],
                    prompt=api_prompt
                )
                print(f"✅ API response received")
            
            # Apply vocabulary corrections
            corrected_text = self._apply_vocabulary_corrections(transcript)
            
            print(f"📝 Transcribed: {corrected_text}")
            
            # Save to clipboard and paste
            pyperclip.copy(corrected_text)
            time.sleep(0.1)  # Small delay to ensure clipboard is ready
            
            # Try to paste using Ctrl+V
            try:
                pyautogui.hotkey('ctrl', 'v')
                print("✅ Text pasted successfully!")
            except Exception as paste_error:
                print(f"⚠️ Could not auto-paste: {paste_error}")
                print("📋 Text copied to clipboard - paste manually with Ctrl+V")
            
            # Save to recordings history
            self._save_recording(corrected_text)
            
            # Clean up temporary file
            try:
                os.remove(audio_file_path)
                print("🗑️ Temporary file cleaned up")
            except Exception as cleanup_error:
                print(f"⚠️ Could not clean up temp file: {cleanup_error}")
                
        except Exception as e:
            print(f"❌ Transcription error: {e}")
            print(f"🔍 Error type: {type(e).__name__}")
            if hasattr(e, 'response'):
                print(f"🔍 API response: {e.response}")
            # Still try to clean up the temp file
            try:
                os.remove(audio_file_path)
                print("🗑️ Temporary file cleaned up after error")
            except:
                pass

    def _save_recording(self, transcription: str):
        """Save transcription to recordings.json file."""
        try:
            recording_entry = {
                'timestamp': datetime.now().isoformat(),
                'transcription': transcription
            }
            
            # Load existing recordings
            if os.path.exists(config.RECORDINGS_FILE):
                with open(config.RECORDINGS_FILE, 'r', encoding='utf-8') as f:
                    recordings = json.load(f)
            else:
                recordings = []
            
            # Add new recording
            recordings.append(recording_entry)
            
            # Save back to file
            with open(config.RECORDINGS_FILE, 'w', encoding='utf-8') as f:
                json.dump(recordings, f, indent=2, ensure_ascii=False)
                
            print(f"💾 Recording saved to {config.RECORDINGS_FILE}")
            
        except Exception as e:
            print(f"⚠️ Could not save recording: {e}")

    def start(self):
        """Start the voice dictation tool."""
        try:
            # Register hotkey events with proper hold-to-record logic
            keyboard.on_press_key('ctrl', self._on_ctrl_press)
            keyboard.on_press_key('alt', self._on_alt_press)
            keyboard.on_release_key('ctrl', self._on_ctrl_release)
            keyboard.on_release_key('alt', self._on_alt_release)
            
            # Keep the program running
            keyboard.wait()
            
        except KeyboardInterrupt:
            print("\n👋 Voice Dictation Tool stopped")
        except Exception as e:
            print(f"❌ Error: {e}")

    def _on_ctrl_press(self, event):
        """Handle Ctrl key press."""
        if keyboard.is_pressed('alt') and not self.is_recording:
            self._start_recording_session()

    def _on_alt_press(self, event):
        """Handle Alt key press."""
        if keyboard.is_pressed('ctrl') and not self.is_recording:
            self._start_recording_session()

    def _on_ctrl_release(self, event):
        """Handle Ctrl key release."""
        if self.is_recording and not keyboard.is_pressed('alt'):
            self._stop_recording_session()

    def _on_alt_release(self, event):
        """Handle Alt key release."""
        if self.is_recording and not keyboard.is_pressed('ctrl'):
            self._stop_recording_session()

    def _start_recording_session(self):
        """Start a new recording session."""
        if not self.is_recording:
            self.is_recording = True
            self.recording_thread = threading.Thread(target=self._start_recording)
            self.recording_thread.daemon = True
            self.recording_thread.start()

    def _stop_recording_session(self):
        """Stop the current recording session."""
        if self.is_recording:
            self.is_recording = False
            print("⏹️ Recording stopped")
            # Wait for recording thread to finish
            if self.recording_thread and self.recording_thread.is_alive():
                self.recording_thread.join()

if __name__ == "__main__":
    # Check if OpenAI API key is available
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ Error: OPENAI_API_KEY not found in environment variables")
        print("Please make sure your .env file contains: OPENAI_API_KEY=your_key_here")
        exit(1)
    
    tool = VoiceDictationTool()
    tool.start()