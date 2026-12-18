package com.melon.voice.dsp

import kotlinx.serialization.Serializable
import kotlin.math.sqrt

@Serializable
data class SpeakerProfile(
    val ownerName: String = "Owner",
    val centroid: List<Float> = emptyList(),
    val enrollmentSamples: Int = 0,
    val similarityThreshold: Float = 0.78f,
    val continualEmaEnabled: Boolean = true,
    val updatedAtEpochMs: Long = 0L
)

data class VerificationResult(
    val isOwner: Boolean,
    val score: Float,
    val adaptedCentroid: Boolean
)

/**
 * Pluggable speaker embedding interface (Phase 1: MFCC Mean+Std stats pooling;
 * Phase 2: drop-in ONNX ECAPA-TDNN or 3D-Speaker embedding model).
 */
interface SpeakerEmbedder {
    fun computeEmbedding(pcm: ShortArray): FloatArray?
}

class MfccStatsSpeakerEmbedder : SpeakerEmbedder {
    override fun computeEmbedding(pcm: ShortArray): FloatArray? {
        val frames = AudioFeatureExtractor.extractMfcc39(pcm, vadFilter = true)
        if (frames.size < 15) return null // Require >= 150 ms of active speech
        val dim = frames[0].size
        val mean = FloatArray(dim)
        val std = FloatArray(dim)

        for (f in frames) {
            for (d in 0 until dim) mean[d] += f[d]
        }
        for (d in 0 until dim) mean[d] /= frames.size

        for (f in frames) {
            for (d in 0 until dim) {
                val diff = f[d] - mean[d]
                std[d] += diff * diff
            }
        }
        for (d in 0 until dim) std[d] = sqrt((std[d] / frames.size).toDouble()).toFloat()

        val raw = FloatArray(dim * 2)
        mean.copyInto(raw, 0)
        std.copyInto(raw, dim)
        return l2Normalize(raw)
    }

    companion object {
        fun l2Normalize(v: FloatArray): FloatArray {
            var normSq = 0.0
            for (x in v) normSq += x * x
            val norm = sqrt(normSq).toFloat().coerceAtLeast(1e-8f)
            return FloatArray(v.size) { i -> v[i] / norm }
        }
    }
}

class SpeakerVerifier(
    private val embedder: SpeakerEmbedder = MfccStatsSpeakerEmbedder()
) {
    fun enrollSample(current: SpeakerProfile, pcm: ShortArray): SpeakerProfile? {
        val emb = embedder.computeEmbedding(pcm) ?: return null
        val newCentroid = if (current.centroid.size != emb.size || current.enrollmentSamples == 0) {
            emb.toList()
        } else {
            val n = current.enrollmentSamples.toFloat()
            val merged = FloatArray(emb.size) { i ->
                (current.centroid[i] * n + emb[i]) / (n + 1f)
            }
            MfccStatsSpeakerEmbedder.l2Normalize(merged).toList()
        }
        return current.copy(
            centroid = newCentroid,
            enrollmentSamples = current.enrollmentSamples + 1,
            updatedAtEpochMs = System.currentTimeMillis()
        )
    }

    /**
     * Verifies speaker and optionally performs Rule VC-03 guarded EMA continual adaptation
     * (alpha = 0.05 ONLY when score >= 0.85 so non-owner speech never drifts the centroid).
     */
    fun verifyAndAdapt(profile: SpeakerProfile, pcm: ShortArray): Pair<VerificationResult, SpeakerProfile> {
        if (profile.centroid.isEmpty()) {
            return VerificationResult(isOwner = true, score = 0f, adaptedCentroid = false) to profile
        }
        val emb = embedder.computeEmbedding(pcm)
            ?: return VerificationResult(isOwner = false, score = 0f, adaptedCentroid = false) to profile

        val score = cosineSimilarity(profile.centroid, emb)
        val isOwner = score >= profile.similarityThreshold
        var updatedProfile = profile
        var adapted = false

        if (profile.continualEmaEnabled && score >= 0.85f) {
            val alpha = 0.05f
            val blended = FloatArray(emb.size) { i ->
                (1f - alpha) * profile.centroid[i] + alpha * emb[i]
            }
            updatedProfile = profile.copy(
                centroid = MfccStatsSpeakerEmbedder.l2Normalize(blended).toList(),
                updatedAtEpochMs = System.currentTimeMillis()
            )
            adapted = true
        }
        return VerificationResult(isOwner = isOwner, score = score, adaptedCentroid = adapted) to updatedProfile
    }

    private fun cosineSimilarity(a: List<Float>, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        for (i in b.indices) dot += a[i] * b[i]
        return dot.coerceIn(-1f, 1f)
    }
}
