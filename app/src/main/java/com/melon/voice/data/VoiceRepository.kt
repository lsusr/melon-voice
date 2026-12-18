package com.melon.voice.data

import android.content.Context
import com.melon.voice.dsp.NamedVoiceProfile
import com.melon.voice.dsp.SpeakerProfile
import com.melon.voice.phoneme.ArticulatoryFeatures
import com.melon.voice.phoneme.LanguageProfile
import com.melon.voice.phoneme.MelonVoiceAdaptationPack
import com.melon.voice.phoneme.PhonemeUnit
import com.melon.voice.phoneme.TranscriptEntry
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

/**
 * Local-first JSON repository stored strictly in app-private storage (Rule VC-01).
 * Pre-seeds Indonesian, English, and Javanese profiles.
 */
class VoiceRepository(context: Context) {
    private val json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    private val stateFile = File(context.filesDir, "melon_voice_state.json")
    private val transcriptsFile = File(context.filesDir, "melon_voice_transcripts.json")

    fun loadPack(): MelonVoiceAdaptationPack {
        if (stateFile.exists()) {
            runCatching {
                return migrateVoiceProfiles(json.decodeFromString<MelonVoiceAdaptationPack>(stateFile.readText()))
            }
        }
        return defaultPack().also { savePack(it) }
    }

    /**
     * v1.4 migration (Rule VC-14): legacy v1.0-v1.3 packs only hold a single owner SpeakerProfile.
     * Seed voiceProfiles with "You" (id = owner) so multi-speaker recognition starts from it.
     */
    private fun migrateVoiceProfiles(pack: MelonVoiceAdaptationPack): MelonVoiceAdaptationPack {
        if (pack.voiceProfiles.isNotEmpty()) return pack
        val owner = NamedVoiceProfile(
            id = "owner",
            displayName = "You",
            centroid = pack.speakerProfile.centroid,
            enrollmentSamples = pack.speakerProfile.enrollmentSamples,
            similarityThreshold = pack.speakerProfile.similarityThreshold,
            continualEmaEnabled = pack.speakerProfile.continualEmaEnabled
        )
        return pack.copy(voiceProfiles = listOf(owner))
    }

    fun savePack(pack: MelonVoiceAdaptationPack) {
        val tmp = File(stateFile.parentFile, "melon_voice_state.tmp")
        tmp.writeText(json.encodeToString(pack))
        tmp.renameTo(stateFile)
    }

    fun exportPackJson(pack: MelonVoiceAdaptationPack): String {
        return json.encodeToString(pack.copy(exportedAtEpochMs = System.currentTimeMillis()))
    }

    fun importPackJson(rawJson: String): MelonVoiceAdaptationPack {
        val parsed = migrateVoiceProfiles(json.decodeFromString<MelonVoiceAdaptationPack>(rawJson))
        savePack(parsed)
        return parsed
    }

    fun loadTranscripts(): List<TranscriptEntry> {
        if (!transcriptsFile.exists()) return emptyList()
        return runCatching {
            json.decodeFromString<List<TranscriptEntry>>(transcriptsFile.readText())
        }.getOrDefault(emptyList())
    }

    fun saveTranscripts(items: List<TranscriptEntry>) {
        // Keep active local ledger lean per PR-02 (last 500 entries)
        val trimmed = items.takeLast(500)
        transcriptsFile.writeText(json.encodeToString(trimmed))
    }

    fun exportTranscriptsMarkdown(items: List<TranscriptEntry>): String {
        return SubtitleFormatter.toMarkdown(items)
    }

    private fun defaultPack(): MelonVoiceAdaptationPack {
        val indonesian = LanguageProfile(
            id = "id-ID",
            displayName = "Bahasa Indonesia",
            bcp47Tag = "id-ID",
            customPhonemes = listOf(
                PhonemeUnit("ŋ", "Velar Nasal (ng)", listOf("ng"), ArticulatoryFeatures(0f, 0.8f, 0.66f, 1f)),
                PhonemeUnit("ɲ", "Palatal Nasal (ny)", listOf("ny"), ArticulatoryFeatures(0f, 0.6f, 0.66f, 1f)),
                PhonemeUnit("ʔ", "Glottal Stop", listOf("k'", "'"), ArticulatoryFeatures(0f, 1.0f, 0.0f, 0f))
            ),
            hotwords = listOf("apendisitis", "intususepsi", "kolangitis", "hipokalemia", "pankreatitis")
        )
        val english = LanguageProfile(
            id = "en-US",
            displayName = "English (Adaptive)",
            bcp47Tag = "en-US",
            customPhonemes = listOf(
                PhonemeUnit("θ", "Dental Fricative (th)", listOf("th"), ArticulatoryFeatures(0f, 0.2f, 0.33f, 0f)),
                PhonemeUnit("ð", "Voiced Dental (dh)", listOf("dh"), ArticulatoryFeatures(0f, 0.2f, 0.33f, 1f))
            )
        )
        val javanese = LanguageProfile(
            id = "jv-ID",
            displayName = "Basa Jawa (Retroflex)",
            bcp47Tag = "jv-ID",
            customPhonemes = listOf(
                PhonemeUnit("ʈ", "Retroflex Stop (th)", listOf("th"), ArticulatoryFeatures(0f, 0.45f, 0.0f, 0f)),
                PhonemeUnit("ɖ", "Voiced Retroflex (dh)", listOf("dh"), ArticulatoryFeatures(0f, 0.45f, 0.0f, 1f)),
                PhonemeUnit("ɔ", "Open-Mid Back (o-Jawa)", listOf("a", "o"), ArticulatoryFeatures(1f, 0.85f, 0.5f, 1f, 0.35f, 0.9f, 1f))
            )
        )
        return MelonVoiceAdaptationPack(
            speakerProfile = SpeakerProfile(),
            activeLanguageId = "id-ID",
            languages = listOf(indonesian, english, javanese),
            voiceProfiles = listOf(NamedVoiceProfile(id = "owner", displayName = "You"))
        )
    }
}
