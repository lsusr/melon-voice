# Melon Voice (`_voice`) — Personalized Android Voice Recognition & Adaptive Phoneme/Language Transcription

Part of **Project Melon** (`_memory_voice`), built via the **Gemini x Claude Duet** (`DUET-06` / `PUSH-08`).

## Key Capabilities ($0/month, 100% On-Device)
1. **Personalized Speaker Verification**: Pure-Kotlin 16 kHz PCM + 39-dim MFCC (+delta/delta2) voice centroid with guarded EMA continual adaptation (`alpha = 0.05` only when similarity >= `0.85`).
2. **Adaptive Phoneme & New-Language Engine**:
   - **7-Axis Articulatory Phoneme Space**: Define brand-new IPA or custom phonemes for unseen dialects, clinical terminology, or new languages.
   - **1-Tap Correction Learning**: Tap any misheard word to run Needleman-Wunsch phoneme alignment and permanently update your personal phoneme confusion matrix.
   - **Few-Shot Acoustic Prototypes (Sakoe-Chiba DTW)**: Record 2–3 spoken samples of completely unseen sounds/words to recognize them offline without cloud retraining.
3. **Zero-IDE APK Build**: Push to GitHub and download the compiled `melon-voice-debug-apk` artifact directly from **GitHub Actions**.

## v1.1: Recording Import, Subtitle Export & Floating Captions
- **Recording Import** (`RecordedAudioTranscriber`): pick any audio or MP4 file and get live, timestamped captions while it plays (Android 13+ on-device recognizer, 2.5 s windows).
- **Subtitle Export** (`SubtitleFormatter`): save captions as synced lyrics (`.lrc`), video subtitles (`.srt`), web captions (`.vtt`) or a plain note (`.md`).
- **Floating Overlay Window** (`FloatingSubtitleService`): a draggable caption bubble that stays on top of other apps.

## v1.2 to v1.4
- **On-device neural model** (`ml/melon_voice_model.py`, `OnnxRecognitionEngine`): `build-model.yml` exports `melon_phoneme_ctc.onnx`; `build-apk.yml` bundles it into `app/src/main/assets/models` (ONNX Runtime Android 1.24.2).
- **6 Guided Practice Packs** (`training_presets.json`, `TrainingPresetProfiles.kt`).
- **Simple 3-tab screen** (Listen, Train, Files & More) with advanced settings tucked away.
- **Multi-speaker captions** (`MultiSpeakerDiarizer`): each caption shows who spoke (You, Voice 1, Voice 2, Other) in its own colour; tap the name to rename or remember that person, and choose whether names appear in exported subtitles.
