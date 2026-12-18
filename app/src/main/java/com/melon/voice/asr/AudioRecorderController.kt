package com.melon.voice.asr

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.melon.voice.dsp.AudioFeatureExtractor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/**
 * 16 kHz mono 16-bit PCM capture controller with bounded 6-second ring buffer (Rule VC-07).
 * Used for Speaker Enrollment, Speaker Verification, and Few-Shot Phoneme Lab recording.
 */
class AudioRecorderController {
    private val maxSamples = AudioFeatureExtractor.SAMPLE_RATE * 6 // 6 s = 192 KB cap
    private val _rmsLevel = MutableStateFlow(0f)
    val rmsLevel: StateFlow<Float> = _rmsLevel

    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording

    private var captured = ShortArray(0)
    private var capturedCount = 0

    @SuppressLint("MissingPermission")
    suspend fun recordUntilStopped(maxDurationMs: Long = 5500L): ShortArray = withContext(Dispatchers.IO) {
        val minBuf = AudioRecord.getMinBufferSize(
            AudioFeatureExtractor.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(3200)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            AudioFeatureExtractor.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2
        )

        captured = ShortArray(maxSamples)
        capturedCount = 0
        _isRecording.value = true
        val chunk = ShortArray(1600) // 100 ms chunks
        val startMs = System.currentTimeMillis()

        try {
            recorder.startRecording()
            while (isActive && _isRecording.value && (System.currentTimeMillis() - startMs) < maxDurationMs) {
                val read = recorder.read(chunk, 0, chunk.size)
                if (read > 0) {
                    _rmsLevel.value = AudioFeatureExtractor.computeRms(chunk, read)
                    val spaceLeft = maxSamples - capturedCount
                    val toCopy = minOf(read, spaceLeft)
                    if (toCopy > 0) {
                        chunk.copyInto(captured, capturedCount, 0, toCopy)
                        capturedCount += toCopy
                    }
                    if (capturedCount >= maxSamples) break
                }
            }
        } finally {
            _isRecording.value = false
            _rmsLevel.value = 0f
            runCatching { recorder.stop() }
            recorder.release()
        }
        captured.copyOf(capturedCount)
    }

    fun stop() {
        _isRecording.value = false
    }
}
