package com.melon.voice.asr

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

data class AsrUpdate(
    val partialText: String = "",
    val finalText: String? = null,
    val confidence: Float = 1f,
    val isListening: Boolean = false,
    val errorMessage: String? = null
)

/**
 * Pluggable ASR interface (Rule VC-02):
 * - Phase 1: AndroidNativeAsrAdapter (zero-download offline-preferred)
 * - Phase 2: SherpaOnnxAsrAdapter (offline Whisper / Zipformer / Wav2Vec2-Phoneme)
 */
interface AsrBackend {
    val updates: StateFlow<AsrUpdate>
    fun startListening(bcp47Language: String, preferOffline: Boolean = true)
    fun stopListening()
    fun release()
}

class AndroidNativeAsrAdapter(private val context: Context) : AsrBackend {
    private val _updates = MutableStateFlow(AsrUpdate())
    override val updates: StateFlow<AsrUpdate> = _updates

    private var recognizer: SpeechRecognizer? = null

    override fun startListening(bcp47Language: String, preferOffline: Boolean) {
        if (!SpeechRecognizer.isRecognitionAvailable(context)) {
            _updates.value = AsrUpdate(errorMessage = "Android SpeechRecognizer unavailable; use Phoneme Lab DTW mode or install Phase 2 offline ONNX pack.")
            return
        }
        release()
        val sr = SpeechRecognizer.createSpeechRecognizer(context)
        recognizer = sr
        sr.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                _updates.value = AsrUpdate(isListening = true)
            }
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {
                _updates.value = _updates.value.copy(isListening = false)
            }
            override fun onError(error: Int) {
                val msg = when (error) {
                    SpeechRecognizer.ERROR_AUDIO -> "Audio capture error (retry with backoff)"
                    SpeechRecognizer.ERROR_NO_MATCH -> "No speech match — try Phoneme Lab DTW"
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Recognizer busy — backing off"
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission required"
                    else -> "ASR error code $error"
                }
                _updates.value = AsrUpdate(isListening = false, errorMessage = msg)
            }
            override fun onResults(results: Bundle?) {
                val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                val scores = results?.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)
                val text = matches?.firstOrNull().orEmpty()
                val conf = scores?.firstOrNull() ?: 0.75f
                _updates.value = AsrUpdate(finalText = text, confidence = conf, isListening = false)
            }
            override fun onPartialResults(partialResults: Bundle?) {
                val partial = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    .orEmpty()
                _updates.value = _updates.value.copy(partialText = partial, isListening = true)
            }
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, bcp47Language)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, preferOffline)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
        }
        sr.startListening(intent)
    }

    override fun stopListening() {
        recognizer?.stopListening()
        _updates.value = _updates.value.copy(isListening = false)
    }

    override fun release() {
        runCatching { recognizer?.destroy() }
        recognizer = null
    }
}
