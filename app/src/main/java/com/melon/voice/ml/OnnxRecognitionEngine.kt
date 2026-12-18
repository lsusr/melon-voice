package com.melon.voice.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.melon.voice.dsp.AudioFeatureExtractor
import com.melon.voice.dsp.MfccStatsSpeakerEmbedder
import com.melon.voice.dsp.SpeakerEmbedder
import com.melon.voice.phoneme.ArticulatoryFeatures
import com.melon.voice.phoneme.LanguageProfile
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

@Serializable
data class MelonModelManifest(
    val modelName: String = "MelonAcousticNet-v1.2",
    val onnxFile: String = "melon_phoneme_ctc.onnx",
    val sampleRate: Int = 16000,
    val inputDim: Int = 39,
    val speakerEmbeddingDim: Int = 64,
    val vocab: List<String> = emptyList()
)

data class NeuralRecognitionOutput(
    val ctcPhonemes: List<String>,
    val unseenAdaptedPhonemes: List<String>,
    val speakerEmbedding: FloatArray,
    val meanArticulatoryVector: ArticulatoryFeatures
)

/**
 * On-device trainable cosine-prototype linear adapter head (Rule VC-11).
 * Trained directly on Android during Guided Preset Training without needing a PC;
 * exportable as melon_voice_custom_model.json alongside melon_phoneme_ctc.onnx.
 */
@Serializable
data class OnDeviceAdapterEntry(
    val label: String,
    val ipaSequence: String,
    val languageId: String,
    val centroid39: List<Float>,
    val sampleCount: Int = 1
)

@Serializable
data class OnDeviceCustomAdapterModel(
    val modelVersion: String = "1.2",
    val updatedAtEpochMs: Long = 0L,
    val entries: List<OnDeviceAdapterEntry> = emptyList()
)

/**
 * Dual-mode Android Recognition Engine:
 * 1) Runs melon_phoneme_ctc.onnx via Microsoft ONNX Runtime Android (bundled in assets/models/
 *    or hot-swapped from app-private filesDir/models/ after user fine-tuning).
 * 2) Maps continuous 7-axis articulatory outputs onto ANY custom/new-language PhonemeUnit.
 * 3) Implements SpeakerEmbedder so SpeakerVerifier upgrades seamlessly to neural 64-dim embeddings
 *    (with automatic pure-Kotlin MFCC fallback if the .onnx file is absent).
 */
class OnnxRecognitionEngine(private val context: Context) : SpeakerEmbedder {
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true; encodeDefaults = true }
    private val fallbackEmbedder = MfccStatsSpeakerEmbedder()
    private val customModelDir = File(context.filesDir, "models").apply { mkdirs() }
    private val adapterFile = File(customModelDir, "melon_voice_custom_model.json")

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    var manifest: MelonModelManifest = MelonModelManifest()
        private set

    val isOnnxLoaded: Boolean
        get() = session != null

    init {
        loadBestAvailableModel()
    }

    fun loadBestAvailableModel(): Boolean {
        close()
        return runCatching {
            val userOnnx = File(customModelDir, "melon_phoneme_ctc.onnx")
            val userManifest = File(customModelDir, "melon_model_manifest.json")

            val modelBytes = if (userOnnx.exists()) {
                userOnnx.readBytes()
            } else {
                context.assets.open("models/melon_phoneme_ctc.onnx").use { it.readBytes() }
            }

            val manifestText = if (userManifest.exists()) {
                userManifest.readText()
            } else {
                context.assets.open("models/melon_model_manifest.json").bufferedReader().use { it.readText() }
            }
            manifest = json.decodeFromString<MelonModelManifest>(manifestText)

            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
            }
            env = ortEnv
            session = ortEnv.createSession(modelBytes, opts)
            true
        }.getOrDefault(false)
    }

    fun importCustomOnnxBytes(onnxBytes: ByteArray): Boolean {
        File(customModelDir, "melon_phoneme_ctc.onnx").writeBytes(onnxBytes)
        return loadBestAvailableModel()
    }

    override fun computeEmbedding(pcm: ShortArray): FloatArray? {
        val neural = recognize(pcm, null)
        return neural?.speakerEmbedding ?: fallbackEmbedder.computeEmbedding(pcm)
    }

    fun recognize(pcm: ShortArray, activeProfile: LanguageProfile?): NeuralRecognitionOutput? {
        val activeSession = session ?: return null
        val ortEnv = env ?: return null
        val frames = AudioFeatureExtractor.extractMfcc39(pcm, vadFilter = true)
        if (frames.size < 4) return null

        val t = frames.size
        val dim = AudioFeatureExtractor.NUM_MFCC * 3
        val flat = FloatArray(t * dim)
        for (i in 0 until t) {
            frames[i].copyInto(flat, i * dim)
        }

        val tensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(flat), longArrayOf(1L, t.toLong(), dim.toLong()))
        return tensor.use { inputTensor ->
            activeSession.run(mapOf("mfcc" to inputTensor)).use { results ->
                @Suppress("UNCHECKED_CAST")
                val logits = (results[0].value as Array<Array<FloatArray>>)[0] // [T, V]
                @Suppress("UNCHECKED_CAST")
                val art = (results[1].value as Array<Array<FloatArray>>)[0]    // [T, 7]
                @Suppress("UNCHECKED_CAST")
                val spk = (results[2].value as Array<FloatArray>)[0]           // [64]

                val ctc = greedyCtcDecode(logits, manifest.vocab)
                val meanArt = averageArticulatory(art)
                val unseen = if (activeProfile != null && activeProfile.customPhonemes.isNotEmpty()) {
                    decodeCustomArticulatory(art, activeProfile)
                } else {
                    ctc
                }
                NeuralRecognitionOutput(
                    ctcPhonemes = ctc,
                    unseenAdaptedPhonemes = unseen,
                    speakerEmbedding = spk,
                    meanArticulatoryVector = meanArt
                )
            }
        }
    }

    private fun greedyCtcDecode(logits: Array<FloatArray>, vocab: List<String>): List<String> {
        val out = ArrayList<String>()
        var prevIdx = 0
        for (frame in logits) {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (v in frame.indices) {
                if (frame[v] > bestVal) {
                    bestVal = frame[v]
                    bestIdx = v
                }
            }
            if (bestIdx != 0 && bestIdx != prevIdx && bestIdx < vocab.size) {
                out.add(vocab[bestIdx])
            }
            prevIdx = bestIdx
        }
        return out
    }

    private fun averageArticulatory(frames: Array<FloatArray>): ArticulatoryFeatures {
        val acc = FloatArray(7)
        for (f in frames) {
            for (k in 0 until 7) acc[k] += f[k]
        }
        val n = frames.size.coerceAtLeast(1).toFloat()
        return ArticulatoryFeatures(
            isVowel = acc[0] / n, place = acc[1] / n, manner = acc[2] / n,
            voicing = acc[3] / n, height = acc[4] / n, backness = acc[5] / n, roundedness = acc[6] / n
        )
    }

    /**
     * Zero-shot unseen-phoneme decoding: maps each predicted 7-axis articulatory frame
     * to the nearest user-defined PhonemeUnit in the active LanguageProfile.
     */
    private fun decodeCustomArticulatory(frames: Array<FloatArray>, profile: LanguageProfile): List<String> {
        val out = ArrayList<String>()
        var lastSym: String? = null
        for (f in frames) {
            val pred = ArticulatoryFeatures(f[0], f[1], f[2], f[3], f[4], f[5], f[6])
            val nearest = profile.customPhonemes.minByOrNull { it.features.distanceTo(pred) }
            if (nearest != null && nearest.features.distanceTo(pred) <= 0.35f && nearest.ipaSymbol != lastSym) {
                out.add(nearest.ipaSymbol)
                lastSym = nearest.ipaSymbol
            }
        }
        return out
    }

    // --- On-Device Trainable Custom Adapter Model (.json) ---

    fun loadAdapterModel(): OnDeviceCustomAdapterModel {
        if (!adapterFile.exists()) return OnDeviceCustomAdapterModel()
        return runCatching {
            json.decodeFromString<OnDeviceCustomAdapterModel>(adapterFile.readText())
        }.getOrDefault(OnDeviceCustomAdapterModel())
    }

    fun trainAdapterSample(label: String, ipaSequence: String, languageId: String, pcm: ShortArray): OnDeviceCustomAdapterModel? {
        val frames = AudioFeatureExtractor.extractMfcc39(pcm, vadFilter = true)
        if (frames.size < 4) return null
        val dim = frames[0].size
        val mean = FloatArray(dim)
        for (f in frames) for (d in 0 until dim) mean[d] += f[d]
        for (d in 0 until dim) mean[d] /= frames.size
        val norm = MfccStatsSpeakerEmbedder.l2Normalize(mean)

        val current = loadAdapterModel()
        val existing = current.entries.firstOrNull { it.label.equals(label, ignoreCase = true) && it.languageId == languageId }
        val updatedEntry = if (existing == null) {
            OnDeviceAdapterEntry(label, ipaSequence, languageId, norm.toList(), 1)
        } else {
            val n = existing.sampleCount.toFloat()
            val merged = FloatArray(dim) { i -> (existing.centroid39[i] * n + norm[i]) / (n + 1f) }
            existing.copy(
                ipaSequence = ipaSequence.ifBlank { existing.ipaSequence },
                centroid39 = MfccStatsSpeakerEmbedder.l2Normalize(merged).toList(),
                sampleCount = existing.sampleCount + 1
            )
        }
        val nextEntries = current.entries.filterNot { it.label.equals(label, ignoreCase = true) && it.languageId == languageId } + updatedEntry
        val updated = current.copy(updatedAtEpochMs = System.currentTimeMillis(), entries = nextEntries)
        adapterFile.writeText(json.encodeToString(updated))
        return updated
    }

    fun exportAdapterModelJson(): String = json.encodeToString(loadAdapterModel())

    fun close() {
        runCatching { session?.close() }
        session = null
    }
}
