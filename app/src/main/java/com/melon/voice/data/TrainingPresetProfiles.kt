package com.melon.voice.data

import android.content.Context
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

@Serializable
data class TrainingPromptItem(
    val id: String,
    val promptText: String,
    val targetIpa: String,
    val speakingStyle: String = "Normal clear pace",
    val targetTokens: List<String> = emptyList(),
    val isEditableTemplate: Boolean = false
)

@Serializable
data class TrainingPreset(
    val id: String,
    val title: String,
    val languageId: String,
    val bcp47Tag: String,
    val goal: String,
    val updatesSpeakerId: Boolean = true,
    val updatesDtwPrototypes: Boolean = true,
    val updatesAdapterModel: Boolean = true,
    val prompts: List<TrainingPromptItem> = emptyList()
)

@Serializable
data class TrainingPresetCatalog(
    val schemaVersion: String = "1.2",
    val presets: List<TrainingPreset> = emptyList()
)

/**
 * Loads the 6 structured training preset profiles from app/src/main/assets/training_presets.json
 * (falling back to built-in minimal presets if the asset is missing).
 */
class TrainingPresetRepository(private val context: Context) {
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true }

    fun loadPresets(): List<TrainingPreset> {
        return runCatching {
            val raw = context.assets.open("training_presets.json").bufferedReader().use { it.readText() }
            json.decodeFromString<TrainingPresetCatalog>(raw).presets
        }.getOrElse { fallbackPresets() }
    }

    private fun fallbackPresets(): List<TrainingPreset> = listOf(
        TrainingPreset(
            id = "preset-voice-id-core",
            title = "1. Voice ID & Acoustic Robustness",
            languageId = "id-ID",
            bcp47Tag = "id-ID",
            goal = "Calibrate speaker centroid across normal, fast, and quiet speech.",
            prompts = listOf(
                TrainingPromptItem("v1", "Halo, ini suara saya untuk kalibrasi profil pribadi Melon Voice.", "h a l o i n i s u a r a s a j a", "Normal clear pace"),
                TrainingPromptItem("v2", "Satu dua tiga empat lima enam tujuh delapan sembilan sepuluh.", "s a t u d u a t i g a", "Fast natural cadence"),
                TrainingPromptItem("v3", "Testing quiet microphone pickup in a calm room.", "t e s t i ŋ k w a i ə t", "Quiet / low volume")
            )
        )
    )
}
