package com.melon.voice.phoneme

import kotlinx.serialization.Serializable

/**
 * 7-axis normalized articulatory vector (0.0..1.0) allowing ANY phoneme—
 * standard IPA, regional dialect sound, or brand-new language/conlang phoneme—
 * to sit in a continuous phonetic similarity space (Rule VC-04).
 */
@Serializable
data class ArticulatoryFeatures(
    val isVowel: Float = 0f,     // 0.0 = consonant, 1.0 = vowel
    val place: Float = 0.5f,     // 0.0 = bilabial/front .. 1.0 = glottal/back
    val manner: Float = 0.5f,    // 0.0 = stop, 0.33 = fricative, 0.66 = nasal/liquid, 1.0 = approximant/click
    val voicing: Float = 0.5f,   // 0.0 = voiceless, 1.0 = voiced
    val height: Float = 0.5f,    // vowels: 0.0 = low/open .. 1.0 = high/close
    val backness: Float = 0.5f,  // vowels: 0.0 = front .. 1.0 = back
    val roundedness: Float = 0f  // 0.0 = unrounded, 1.0 = rounded
) {
    fun distanceTo(other: ArticulatoryFeatures): Float {
        val d0 = (isVowel - other.isVowel) * 2.0f
        val d1 = place - other.place
        val d2 = manner - other.manner
        val d3 = voicing - other.voicing
        val d4 = height - other.height
        val d5 = backness - other.backness
        val d6 = roundedness - other.roundedness
        val sumSq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6
        return kotlin.math.sqrt(sumSq) / 2.65f
    }
}

@Serializable
data class PhonemeUnit(
    val ipaSymbol: String,
    val label: String,
    val graphemes: List<String>,
    val features: ArticulatoryFeatures
)

@Serializable
data class PhonemeConfusionRule(
    val observedIpa: String,
    val intendedIpa: String,
    val count: Int = 1
)

/**
 * Few-shot acoustic template for unseen phonemes, dialects, medical jargon, or new languages.
 * Stores subsampled 13-dim MFCC frames for fast on-device Sakoe-Chiba DTW matching (Rule VC-06).
 */
@Serializable
data class AcousticPrototype(
    val id: String,
    val targetText: String,
    val ipaSequence: String,
    val mfcc13Frames: List<List<Float>>,
    val sampleCount: Int = 1,
    val updatedAtEpochMs: Long = 0L
)

@Serializable
data class LanguageProfile(
    val id: String,
    val displayName: String,
    val bcp47Tag: String,
    val isCustomLanguage: Boolean = false,
    val customPhonemes: List<PhonemeUnit> = emptyList(),
    val g2pOverrides: Map<String, String> = emptyMap(),
    val hotwords: List<String> = emptyList(),
    val confusionRules: List<PhonemeConfusionRule> = emptyList(),
    val acousticPrototypes: List<AcousticPrototype> = emptyList()
)

@Serializable
data class TranscriptEntry(
    val id: String,
    val timestampEpochMs: Long,
    val startMs: Long = 0L,
    val endMs: Long = 2500L,
    val sourceLabel: String = "Mic",
    val languageId: String,
    val rawText: String,
    val adaptedText: String,
    val speakerVerified: Boolean,
    val speakerScore: Float,
    val dtwMatchedLabel: String? = null,
    val speakerId: String = "owner",
    val speakerLabel: String = "You",
    val speakerColorHex: String = "#8FB86C"
)

@Serializable
data class MelonVoiceAdaptationPack(
    val schemaVersion: String = "1.4",
    val exportedAtEpochMs: Long = 0L,
    val speakerProfile: com.melon.voice.dsp.SpeakerProfile,
    val activeLanguageId: String,
    val languages: List<LanguageProfile>,
    val voiceProfiles: List<com.melon.voice.dsp.NamedVoiceProfile> = emptyList()
)
