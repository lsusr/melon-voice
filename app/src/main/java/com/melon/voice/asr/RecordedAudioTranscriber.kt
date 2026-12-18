package com.melon.voice.asr

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import com.melon.voice.dsp.AudioFeatureExtractor
import com.melon.voice.dsp.MultiSpeakerDiarizer
import com.melon.voice.dsp.NamedVoiceProfile
import com.melon.voice.dsp.SpeakerVerifier
import com.melon.voice.phoneme.LanguageProfile
import com.melon.voice.phoneme.PhonemeAdaptationEngine
import com.melon.voice.phoneme.TranscriptEntry
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

class RecordedAudioTranscriber(
    private val context: Context,
    private val speakerVerifier: SpeakerVerifier,
    private val adaptationEngine: PhonemeAdaptationEngine,
    private val diarizer: MultiSpeakerDiarizer
) {
    private val targetRate = AudioFeatureExtractor.SAMPLE_RATE
    // 2.5-second bounded streaming windows for sharper multi-speaker turn detection (Rule VC-09 / VC-14)
    private val segmentWindowSamples = (targetRate * 2.5).toInt()

    suspend fun transcribeFileLive(
        uri: Uri,
        languageProfile: LanguageProfile,
        enrolledProfiles: List<NamedVoiceProfile>,
        playAudioLive: Boolean,
        onProgress: (Float, String) -> Unit,
        onProfileAdapted: (NamedVoiceProfile) -> Unit,
        onSegmentReady: (TranscriptEntry) -> Unit
    ): Int = withContext(Dispatchers.IO) {
        diarizer.resetSession()
        val extractor = MediaExtractor()
        extractor.setDataSource(context, uri, null)

        var trackIndex = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val f = extractor.getTrackFormat(i)
            if (f.getString(MediaFormat.KEY_MIME).orEmpty().startsWith("audio/")) {
                trackIndex = i
                format = f
                break
            }
        }
        if (trackIndex < 0 || format == null) {
            extractor.release()
            error("No audio track found in selected file.")
        }

        extractor.selectTrack(trackIndex)
        val mime = format.getString(MediaFormat.KEY_MIME)!!
        val srcRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        val channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
        val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
            format.getLong(MediaFormat.KEY_DURATION).coerceAtLeast(1L)
        } else 1L

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val audioTrack = if (playAudioLive) createPlaybackTrack() else null
        audioTrack?.play()

        var currentProfiles = enrolledProfiles
        var emittedCount = 0
        val pcmBuffer = ArrayList<Short>(segmentWindowSamples + 4096)
        var segmentStartMs = 0L
        var totalSamplesEmitted = 0L
        var inputDone = false
        var outputDone = false
        val bufferInfo = MediaCodec.BufferInfo()

        suspend fun flushSegment(pcm: ShortArray, startMs: Long, endMs: Long) {
            if (pcm.size < AudioFeatureExtractor.FRAME_SIZE * 2) return
            val hasSpeech = (0 until pcm.size - AudioFeatureExtractor.FRAME_SIZE step AudioFeatureExtractor.HOP_SIZE * 2)
                .any { AudioFeatureExtractor.isSpeechFrame(pcm, it, AudioFeatureExtractor.FRAME_SIZE) }
            if (!hasSpeech) return

            val match = diarizer.identifySpeaker(pcm, currentProfiles)
            match.updatedEnrolledProfile?.let { adapted ->
                currentProfiles = currentProfiles.map { if (it.id == adapted.id) adapted else it }
                withContext(Dispatchers.Main) { onProfileAdapted(adapted) }
            }

            val dtw = adaptationEngine.matchAcousticPrototype(pcm, languageProfile)
            val pipeText = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                recognizePcmSegmentApi33(pcm, languageProfile.bcp47Tag)
            } else null

            val raw = when {
                !pipeText.isNullOrBlank() -> pipeText
                dtw != null -> dtw.prototype.targetText
                else -> "[Speech ${startMs / 1000}s-${endMs / 1000}s · tap to label]"
            }
            val adapted = adaptationEngine.adaptTranscript(raw, languageProfile)
            val entry = TranscriptEntry(
                id = UUID.randomUUID().toString(),
                timestampEpochMs = System.currentTimeMillis(),
                startMs = startMs,
                endMs = endMs.coerceAtLeast(startMs + 500L),
                sourceLabel = "File",
                languageId = languageProfile.id,
                rawText = raw,
                adaptedText = adapted.adaptedText,
                speakerVerified = match.isEnrolled,
                speakerScore = match.score,
                dtwMatchedLabel = dtw?.let { "${it.prototype.targetText} [${it.prototype.ipaSequence}] (d=${"%.2f".format(it.dtwDistance)})" },
                speakerId = match.speakerId,
                speakerLabel = match.speakerLabel,
                speakerColorHex = match.colorHex
            )
            emittedCount++
            withContext(Dispatchers.Main) { onSegmentReady(entry) }
        }

        try {
            while (!outputDone && currentCoroutineContext().isActive) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)!!
                        val read = extractor.readSampleData(inBuf, 0)
                        if (read < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            val pts = extractor.sampleTime
                            codec.queueInputBuffer(inIdx, 0, read, pts, 0)
                            extractor.advance()
                            val pct = (pts.toFloat() / durationUs.toFloat()).coerceIn(0.01f, 0.99f)
                            withContext(Dispatchers.Main) {
                                onProgress(pct, "Live transcribing recording (${(pct * 100).toInt()}%)...")
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                if (outIdx >= 0) {
                    val outBuf = codec.getOutputBuffer(outIdx)
                    if (outBuf != null && bufferInfo.size > 0) {
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        val resampled = decodeTo16kMono(outBuf, channels, srcRate)
                        audioTrack?.write(resampled, 0, resampled.size)
                        for (s in resampled) pcmBuffer.add(s)

                        if (pcmBuffer.size >= segmentWindowSamples) {
                            val seg = ShortArray(pcmBuffer.size) { pcmBuffer[it] }
                            pcmBuffer.clear()
                            val endMs = ((totalSamplesEmitted + seg.size) * 1000L) / targetRate
                            flushSegment(seg, segmentStartMs, endMs)
                            totalSamplesEmitted += seg.size
                            segmentStartMs = endMs
                        }
                    }
                    codec.releaseOutputBuffer(outIdx, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) outputDone = true
                }
            }

            if (pcmBuffer.isNotEmpty() && currentCoroutineContext().isActive) {
                val tail = ShortArray(pcmBuffer.size) { pcmBuffer[it] }
                pcmBuffer.clear()
                val endMs = ((totalSamplesEmitted + tail.size) * 1000L) / targetRate
                flushSegment(tail, segmentStartMs, endMs)
            }
        } finally {
            runCatching { audioTrack?.stop() }
            runCatching { audioTrack?.release() }
            runCatching { codec.stop() }
            runCatching { codec.release() }
            runCatching { extractor.release() }
        }
        emittedCount
    }

    private fun createPlaybackTrack(): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            targetRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(3200)
        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(targetRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(minBuf * 2)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    private fun decodeTo16kMono(buf: ByteBuffer, channels: Int, srcRate: Int): ShortArray {
        val shortBuf = buf.slice().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val frameCount = shortBuf.remaining() / channels
        if (frameCount <= 0) return ShortArray(0)
        val mono = ShortArray(frameCount)
        for (i in 0 until frameCount) {
            var acc = 0
            for (c in 0 until channels) acc += shortBuf.get().toInt()
            mono[i] = (acc / channels).coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        if (srcRate == targetRate) return mono
        val outLen = ((frameCount.toLong() * targetRate) / srcRate).toInt().coerceAtLeast(1)
        val ratio = srcRate.toDouble() / targetRate.toDouble()
        return ShortArray(outLen) { i ->
            val srcPos = i * ratio
            val idx = srcPos.toInt().coerceIn(0, frameCount - 1)
            val nextIdx = (idx + 1).coerceAtMost(frameCount - 1)
            val frac = srcPos - idx
            (mono[idx] * (1.0 - frac) + mono[nextIdx] * frac).toInt().toShort()
        }
    }

    private suspend fun recognizePcmSegmentApi33(pcm: ShortArray, bcp47Language: String): String? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return null
        if (!SpeechRecognizer.isRecognitionAvailable(context)) return null

        val pipe = ParcelFileDescriptor.createPipe()
        val readFd = pipe[0]
        val writeFd = pipe[1]
        val deferred = CompletableDeferred<String?>()

        val sr = withContext(Dispatchers.Main) {
            val recognizer = SpeechRecognizer.createSpeechRecognizer(context)
            recognizer.setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) {}
                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {}
                override fun onError(error: Int) { if (!deferred.isCompleted) deferred.complete(null) }
                override fun onResults(results: Bundle?) {
                    val best = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                    if (!deferred.isCompleted) deferred.complete(best)
                }
                override fun onPartialResults(partialResults: Bundle?) {}
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, bcp47Language)
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, readFd)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, targetRate)
            }
            recognizer.startListening(intent)
            recognizer
        }

        runCatching {
            FileOutputStream(writeFd.fileDescriptor).use { fos ->
                val bytes = ByteArray(pcm.size * 2)
                for (i in pcm.indices) {
                    val v = pcm[i].toInt()
                    bytes[i * 2] = (v and 0xFF).toByte()
                    bytes[i * 2 + 1] = ((v shr 8) and 0xFF).toByte()
                }
                fos.write(bytes)
                fos.flush()
            }
        }
        runCatching { writeFd.close() }

        val text = withTimeoutOrNull(7500L) { deferred.await() }
        withContext(Dispatchers.Main) { runCatching { sr.destroy() } }
        runCatching { readFd.close() }
        return text
    }
}
