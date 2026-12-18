package com.melon.voice.dsp

import kotlinx.serialization.Serializable
import java.util.UUID

@Serializable
data class NamedVoiceProfile(
    val id: String = UUID.randomUUID().toString(),
    val displayName: String = "You",
    val centroid: List<Float> = emptyList(),
    val enrollmentSamples: Int = 0,
    val similarityThreshold: Float = 0.76f,
    val continualEmaEnabled: Boolean = true,
    val colorHex: String = "#8FB86C",
    val updatedAtEpochMs: Long = 0L
)

data class SpeakerMatchResult(
    val speakerId: String,
    val speakerLabel: String,
    val score: Float,
    val isEnrolled: Boolean,
    val isOther: Boolean,
    val colorHex: String,
    val updatedEnrolledProfile: NamedVoiceProfile? = null
)

private data class SessionSpeakerCluster(
    val id: String,
    val label: String,
    val colorHex: String,
    var centroid: FloatArray,
    var segmentCount: Int = 1
)

/**
 * On-device multi-speaker recognizer + online diarizer (Rule VC-14):
 * 1) Matches incoming speech against all enrolled NamedVoiceProfiles (You, Voice 2, Dr. Budi, etc.)
 * 2) Auto-clusters unknown speakers within the same recording as "Voice 1", "Voice 2", "Voice 3", ...
 * 3) Labels noisy/unreliable or overflow speakers (> maxAutoVoices) as "Other"
 * 4) Supports 1-tap promotion of any session cluster into a permanent NamedVoiceProfile
 */
class MultiSpeakerDiarizer(
    private val embedder: SpeakerEmbedder = MfccStatsSpeakerEmbedder(),
    private val unknownClusterThreshold: Float = 0.74f,
    private val maxAutoVoices: Int = 5
) {
    private val palette = listOf(
        "#8FB86C", // Sage Green (Voice 1 / You)
        "#4FC3F7", // Sky Blue (Voice 2)
        "#FFB74D", // Warm Amber (Voice 3)
        "#BA68C8", // Soft Violet (Voice 4)
        "#FF8A65", // Coral (Voice 5)
        "#B0BEC5"  // Neutral Grey (Other)
    )

    private val sessionClusters = mutableListOf<SessionSpeakerCluster>()

    fun resetSession() {
        sessionClusters.clear()
    }

    fun enrollProfile(current: NamedVoiceProfile, pcm: ShortArray): NamedVoiceProfile? {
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

    fun identifySpeaker(
        pcm: ShortArray,
        enrolledProfiles: List<NamedVoiceProfile>
    ): SpeakerMatchResult {
        val emb = embedder.computeEmbedding(pcm)
            ?: return SpeakerMatchResult(
                speakerId = "other",
                speakerLabel = "Other",
                score = 0f,
                isEnrolled = false,
                isOther = true,
                colorHex = palette.last()
            )

        // Step 1: Match against enrolled/named profiles (requires matching embedding dimension)
        val eligible = enrolledProfiles.filter { it.centroid.size == emb.size && it.centroid.isNotEmpty() }
        if (eligible.isNotEmpty()) {
            val scored = eligible
                .map { profile -> profile to cosineSimilarity(profile.centroid, emb) }
                .sortedByDescending { it.second }

            val (bestProfile, bestScore) = scored[0]
            val secondScore = scored.getOrNull(1)?.second ?: -1f

            if (bestScore >= bestProfile.similarityThreshold) {
                var adapted: NamedVoiceProfile? = null
                // Margin-guarded EMA (Rule VC-14): prevents cross-speaker voiceprint drift
                if (bestProfile.continualEmaEnabled && bestScore >= 0.86f && (bestScore - secondScore) >= 0.08f) {
                    val alpha = 0.05f
                    val blended = FloatArray(emb.size) { i ->
                        (1f - alpha) * bestProfile.centroid[i] + alpha * emb[i]
                    }
                    adapted = bestProfile.copy(
                        centroid = MfccStatsSpeakerEmbedder.l2Normalize(blended).toList(),
                        updatedAtEpochMs = System.currentTimeMillis()
                    )
                }
                return SpeakerMatchResult(
                    speakerId = bestProfile.id,
                    speakerLabel = bestProfile.displayName,
                    score = bestScore,
                    isEnrolled = true,
                    isOther = false,
                    colorHex = bestProfile.colorHex,
                    updatedEnrolledProfile = adapted
                )
            }
        }

        // Step 2: Match against current recording's auto-discovered clusters (Voice 1, Voice 2, Voice 3...)
        var bestCluster: SessionSpeakerCluster? = null
        var bestClusterScore = -1f
        for (cluster in sessionClusters) {
            if (cluster.centroid.size != emb.size) continue
            val sim = cosineSimilarityArray(cluster.centroid, emb)
            if (sim > bestClusterScore) {
                bestClusterScore = sim
                bestCluster = cluster
            }
        }

        if (bestCluster != null && bestClusterScore >= unknownClusterThreshold) {
            val n = bestCluster.segmentCount.toFloat().coerceAtMost(20f)
            val updated = FloatArray(emb.size) { i ->
                (bestCluster.centroid[i] * n + emb[i]) / (n + 1f)
            }
            bestCluster.centroid = MfccStatsSpeakerEmbedder.l2Normalize(updated)
            bestCluster.segmentCount += 1
            return SpeakerMatchResult(
                speakerId = bestCluster.id,
                speakerLabel = bestCluster.label,
                score = bestClusterScore,
                isEnrolled = false,
                isOther = false,
                colorHex = bestCluster.colorHex
            )
        }

        // Step 3: Spawn next Voice N cluster if under cap, else tag as "Other"
        if (sessionClusters.size < maxAutoVoices) {
            val nextNum = nextAvailableVoiceNumber(enrolledProfiles)
            val color = palette[(nextNum - 1) % (palette.size - 1)]
            val created = SessionSpeakerCluster(
                id = "session-voice-$nextNum",
                label = "Voice $nextNum",
                colorHex = color,
                centroid = emb.copyOf()
            )
            sessionClusters.add(created)
            return SpeakerMatchResult(
                speakerId = created.id,
                speakerLabel = created.label,
                score = 1.0f,
                isEnrolled = false,
                isOther = false,
                colorHex = created.colorHex
            )
        }

        return SpeakerMatchResult(
            speakerId = "other",
            speakerLabel = "Other",
            score = bestClusterScore.coerceAtLeast(0f),
            isEnrolled = false,
            isOther = true,
            colorHex = palette.last()
        )
    }

    /**
     * Promotes a session cluster (e.g., "Voice 2") into a permanent NamedVoiceProfile
     * when the user taps the speaker pill and chooses "Remember this voice".
     */
    fun promoteClusterToProfile(clusterId: String, displayName: String): NamedVoiceProfile? {
        val cluster = sessionClusters.firstOrNull { it.id == clusterId } ?: return null
        return NamedVoiceProfile(
            id = "voice-${UUID.randomUUID().toString().take(8)}",
            displayName = displayName.trim().ifBlank { cluster.label },
            centroid = cluster.centroid.toList(),
            enrollmentSamples = cluster.segmentCount.coerceAtLeast(1),
            colorHex = cluster.colorHex,
            updatedAtEpochMs = System.currentTimeMillis()
        )
    }

    private fun nextAvailableVoiceNumber(enrolled: List<NamedVoiceProfile>): Int {
        val used = buildSet {
            enrolled.forEach { p ->
                Regex("voice\\s+(\\d+)", RegexOption.IGNORE_CASE).find(p.displayName)
                    ?.groupValues?.getOrNull(1)?.toIntOrNull()?.let { add(it) }
            }
            sessionClusters.forEach { c ->
                Regex("voice\\s+(\\d+)", RegexOption.IGNORE_CASE).find(c.label)
                    ?.groupValues?.getOrNull(1)?.toIntOrNull()?.let { add(it) }
            }
        }
        var n = 1
        while (n in used) n++
        return n
    }

    private fun cosineSimilarity(a: List<Float>, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        for (i in b.indices) dot += a[i] * b[i]
        return dot.coerceIn(-1f, 1f)
    }

    private fun cosineSimilarityArray(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        for (i in b.indices) dot += a[i] * b[i]
        return dot.coerceIn(-1f, 1f)
    }
}
