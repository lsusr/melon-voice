package com.melon.voice.phoneme

import com.melon.voice.dsp.AudioFeatureExtractor
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class AdaptationMatch(
    val adaptedText: String,
    val replacements: List<Pair<String, String>>
)

data class PrototypeMatch(
    val prototype: AcousticPrototype,
    val dtwDistance: Float
)

/**
 * 3-Tier On-Device Adaptive Phoneme & New-Language Engine:
 * 1) Extensible articulatory phoneme inventory + custom G2P rules
 * 2) Online Needleman-Wunsch phoneme alignment & confusion matrix learning from 1-tap corrections
 * 3) Sakoe-Chiba banded DTW few-shot acoustic matching for completely unseen phonemes/languages
 */
class PhonemeAdaptationEngine {

    private val basePhonemes: Map<String, ArticulatoryFeatures> = mapOf(
        "a" to ArticulatoryFeatures(1f, 0.5f, 0.5f, 1f, 0.0f, 0.5f, 0f),
        "e" to ArticulatoryFeatures(1f, 0.2f, 0.5f, 1f, 0.6f, 0.1f, 0f),
        "ə" to ArticulatoryFeatures(1f, 0.5f, 0.5f, 1f, 0.5f, 0.5f, 0f),
        "i" to ArticulatoryFeatures(1f, 0.1f, 0.5f, 1f, 1.0f, 0.0f, 0f),
        "o" to ArticulatoryFeatures(1f, 0.8f, 0.5f, 1f, 0.6f, 0.9f, 1f),
        "u" to ArticulatoryFeatures(1f, 0.9f, 0.5f, 1f, 1.0f, 1.0f, 1f),
        "p" to ArticulatoryFeatures(0f, 0.0f, 0.0f, 0f),
        "b" to ArticulatoryFeatures(0f, 0.0f, 0.0f, 1f),
        "t" to ArticulatoryFeatures(0f, 0.3f, 0.0f, 0f),
        "d" to ArticulatoryFeatures(0f, 0.3f, 0.0f, 1f),
        "ʈ" to ArticulatoryFeatures(0f, 0.45f, 0.0f, 0f), // Javanese/retroflex th
        "ɖ" to ArticulatoryFeatures(0f, 0.45f, 0.0f, 1f), // Javanese/retroflex dh
        "k" to ArticulatoryFeatures(0f, 0.8f, 0.0f, 0f),
        "g" to ArticulatoryFeatures(0f, 0.8f, 0.0f, 1f),
        "ʔ" to ArticulatoryFeatures(0f, 1.0f, 0.0f, 0f), // Glottal stop (Indonesian/regional)
        "f" to ArticulatoryFeatures(0f, 0.1f, 0.33f, 0f),
        "v" to ArticulatoryFeatures(0f, 0.1f, 0.33f, 1f),
        "θ" to ArticulatoryFeatures(0f, 0.2f, 0.33f, 0f),
        "ð" to ArticulatoryFeatures(0f, 0.2f, 0.33f, 1f),
        "s" to ArticulatoryFeatures(0f, 0.3f, 0.33f, 0f),
        "z" to ArticulatoryFeatures(0f, 0.3f, 0.33f, 1f),
        "ʃ" to ArticulatoryFeatures(0f, 0.45f, 0.33f, 0f),
        "x" to ArticulatoryFeatures(0f, 0.8f, 0.33f, 0f),
        "h" to ArticulatoryFeatures(0f, 1.0f, 0.33f, 0f),
        "m" to ArticulatoryFeatures(0f, 0.0f, 0.66f, 1f),
        "n" to ArticulatoryFeatures(0f, 0.3f, 0.66f, 1f),
        "ɲ" to ArticulatoryFeatures(0f, 0.6f, 0.66f, 1f), // Indonesian ny
        "ŋ" to ArticulatoryFeatures(0f, 0.8f, 0.66f, 1f), // Indonesian ng
        "l" to ArticulatoryFeatures(0f, 0.3f, 0.75f, 1f),
        "r" to ArticulatoryFeatures(0f, 0.35f, 0.75f, 1f),
        "tʃ" to ArticulatoryFeatures(0f, 0.45f, 0.2f, 0f),
        "dʒ" to ArticulatoryFeatures(0f, 0.45f, 0.2f, 1f),
        "w" to ArticulatoryFeatures(0f, 0.05f, 0.9f, 1f),
        "j" to ArticulatoryFeatures(0f, 0.6f, 0.9f, 1f)
    )

    private val defaultGraphemeMap: List<Pair<String, String>> = listOf(
        "ng" to "ŋ", "ny" to "ɲ", "sy" to "ʃ", "sh" to "ʃ", "kh" to "x",
        "th" to "θ", "dh" to "ɖ", "ch" to "tʃ", "dj" to "dʒ", "ph" to "f",
        "c" to "tʃ", "j" to "dʒ", "y" to "j", "q" to "k", "'" to "ʔ"
    )

    /**
     * Converts text into a phoneme sequence using the active LanguageProfile's
     * custom phonemes, G2P overrides, and default multilingual digraph rules.
     */
    fun toPhonemes(word: String, profile: LanguageProfile): List<String> {
        val clean = word.lowercase().trim().replace(Regex("[^\\p{L}\\p{M}'-]"), "")
        if (clean.isEmpty()) return emptyList()

        profile.g2pOverrides[clean]?.let { overrideIpa ->
            return overrideIpa.split(" ").filter { it.isNotBlank() }
        }

        val graphemeRules = buildList {
            profile.customPhonemes.forEach { unit ->
                unit.graphemes.forEach { g -> add(g.lowercase() to unit.ipaSymbol) }
            }
            addAll(defaultGraphemeMap)
        }.sortedByDescending { it.first.length }

        val out = ArrayList<String>()
        var i = 0
        while (i < clean.length) {
            var matched = false
            for ((g, ipa) in graphemeRules) {
                if (g.isNotEmpty() && clean.startsWith(g, i)) {
                    out.add(ipa)
                    i += g.length
                    matched = true
                    break
                }
            }
            if (!matched) {
                out.add(clean[i].toString())
                i++
            }
        }
        return out
    }

    private fun featureFor(symbol: String, profile: LanguageProfile): ArticulatoryFeatures {
        profile.customPhonemes.firstOrNull { it.ipaSymbol == symbol }?.let { return it.features }
        return basePhonemes[symbol] ?: ArticulatoryFeatures()
    }

    /**
     * Computes substitution cost combining articulatory feature distance and
     * user-learned phoneme confusion frequency (Rule VC-04 / VC-05).
     */
    fun substitutionCost(observed: String, intended: String, profile: LanguageProfile): Float {
        if (observed == intended) return 0f
        val baseDist = featureFor(observed, profile).distanceTo(featureFor(intended, profile))
        val learnedCount = profile.confusionRules
            .firstOrNull { it.observedIpa == observed && it.intendedIpa == intended }
            ?.count ?: 0
        val discount = 1f / (1f + 0.65f * learnedCount)
        return (baseDist * discount).coerceIn(0.05f, 1.5f)
    }

    /**
     * Weighted phoneme edit distance used to rescore ASR hypotheses against the
     * user's active hotwords, custom language lexicon, and learned phoneme confusions.
     */
    fun phonemeDistance(observedSeq: List<String>, targetSeq: List<String>, profile: LanguageProfile): Float {
        val m = observedSeq.size
        val n = targetSeq.size
        if (m == 0) return n.toFloat()
        if (n == 0) return m.toFloat()

        val dp = Array(m + 1) { FloatArray(n + 1) }
        for (i in 0..m) dp[i][0] = i * 0.75f
        for (j in 0..n) dp[0][j] = j * 0.75f

        for (i in 1..m) {
            for (j in 1..n) {
                val sub = dp[i - 1][j - 1] + substitutionCost(observedSeq[i - 1], targetSeq[j - 1], profile)
                val del = dp[i - 1][j] + 0.75f
                val ins = dp[i][j - 1] + 0.75f
                dp[i][j] = min(sub, min(del, ins))
            }
        }
        return dp[m][n] / max(m, n).toFloat()
    }

    /**
     * Applies learned phoneme confusion rules + hotword rescoring to a raw transcript.
     */
    fun adaptTranscript(rawText: String, profile: LanguageProfile, maxNormalizedDist: Float = 0.34f): AdaptationMatch {
        if (rawText.isBlank() || profile.hotwords.isEmpty()) {
            return AdaptationMatch(rawText, emptyList())
        }
        val tokens = rawText.split(Regex("\\s+"))
        val replacements = mutableListOf<Pair<String, String>>()
        val lexiconPhonemes = profile.hotwords.map { hw -> hw to toPhonemes(hw, profile) }

        val adaptedTokens = tokens.map { token ->
            val obsPh = toPhonemes(token, profile)
            if (obsPh.size < 2) {
                token
            } else {
                var bestWord: String? = null
                var bestDist = Float.MAX_VALUE
                for ((candidate, candPh) in lexiconPhonemes) {
                    if (candPh.isEmpty()) continue
                    val dist = phonemeDistance(obsPh, candPh, profile)
                    if (dist < bestDist) {
                        bestDist = dist
                        bestWord = candidate
                    }
                }
                if (bestWord != null && bestDist <= maxNormalizedDist && !bestWord.equals(token, ignoreCase = true)) {
                    replacements.add(token to bestWord)
                    bestWord
                } else {
                    token
                }
            }
        }
        return AdaptationMatch(adaptedTokens.joinToString(" "), replacements)
    }

    /**
     * Online learning from 1-tap inline user correction (Rule VC-05):
     * Aligns observed ASR phonemes to user-corrected phonemes via Needleman-Wunsch
     * and increments learned substitution weights + promotes corrected word into hotwords.
     */
    fun learnFromCorrection(
        profile: LanguageProfile,
        observedWord: String,
        correctedWord: String
    ): LanguageProfile {
        val obs = toPhonemes(observedWord, profile)
        val cor = toPhonemes(correctedWord, profile)
        if (obs.isEmpty() || cor.isEmpty()) return profile

        val alignedPairs = alignPhonemes(obs, cor, profile)
        val updatedRules = profile.confusionRules.associateBy { it.observedIpa to it.intendedIpa }.toMutableMap()

        for ((o, c) in alignedPairs) {
            if (o != null && c != null && o != c) {
                val key = o to c
                val prev = updatedRules[key]
                updatedRules[key] = PhonemeConfusionRule(o, c, (prev?.count ?: 0) + 1)
            }
        }

        val updatedHotwords = (profile.hotwords + correctedWord.trim())
            .distinctBy { it.lowercase() }
            .takeLast(500)

        return profile.copy(
            hotwords = updatedHotwords,
            confusionRules = updatedRules.values.sortedByDescending { it.count }.take(300)
        )
    }

    private fun alignPhonemes(
        obs: List<String>,
        cor: List<String>,
        profile: LanguageProfile
    ): List<Pair<String?, String?>> {
        val m = obs.size
        val n = cor.size
        val dp = Array(m + 1) { FloatArray(n + 1) }
        for (i in 0..m) dp[i][0] = i * 0.75f
        for (j in 0..n) dp[0][j] = j * 0.75f

        for (i in 1..m) {
            for (j in 1..n) {
                val sub = dp[i - 1][j - 1] + substitutionCost(obs[i - 1], cor[j - 1], profile)
                val del = dp[i - 1][j] + 0.75f
                val ins = dp[i][j - 1] + 0.75f
                dp[i][j] = min(sub, min(del, ins))
            }
        }

        val result = ArrayList<Pair<String?, String?>>()
        var i = m
        var j = n
        while (i > 0 || j > 0) {
            if (i > 0 && j > 0) {
                val sub = dp[i - 1][j - 1] + substitutionCost(obs[i - 1], cor[j - 1], profile)
                if (abs(dp[i][j] - sub) < 1e-4f) {
                    result.add(obs[i - 1] to cor[j - 1])
                    i--; j--
                    continue
                }
            }
            if (i > 0 && abs(dp[i][j] - (dp[i - 1][j] + 0.75f)) < 1e-4f) {
                result.add(obs[i - 1] to null)
                i--
            } else {
                result.add(null to cor[j - 1])
                j--
            }
        }
        return result.reversed()
    }

    /**
     * Builds a compact 13-dim MFCC trajectory (every 2nd frame) for few-shot DTW storage.
     */
    fun extractPrototypeFrames(pcm: ShortArray): List<List<Float>> {
        val frames39 = AudioFeatureExtractor.extractMfcc39(pcm, vadFilter = true)
        if (frames39.isEmpty()) return emptyList()
        return frames39
            .filterIndexed { idx, _ -> idx % 2 == 0 }
            .take(150)
            .map { f -> f.take(AudioFeatureExtractor.NUM_MFCC) }
    }

    /**
     * Matches live audio against user-taught unseen phoneme / new-language acoustic
     * prototypes using Sakoe-Chiba banded DTW (Rule VC-06 & VC-07).
     */
    fun matchAcousticPrototype(
        pcm: ShortArray,
        profile: LanguageProfile,
        maxDtwDistance: Float = 3.2f
    ): PrototypeMatch? {
        if (profile.acousticPrototypes.isEmpty()) return null
        val query = extractPrototypeFrames(pcm)
        if (query.size < 4) return null

        var bestProto: AcousticPrototype? = null
        var bestDist = Float.MAX_VALUE

        for (proto in profile.acousticPrototypes) {
            val ref = proto.mfcc13Frames
            if (ref.size < 4) continue
            val ratio = max(query.size, ref.size).toFloat() / min(query.size, ref.size).toFloat()
            if (ratio > 2.2f) continue // Rule VC-07 duration pruning

            val dist = sakoeChibaDtw(query, ref)
            if (dist < bestDist) {
                bestDist = dist
                bestProto = proto
            }
        }
        return if (bestProto != null && bestDist <= maxDtwDistance) {
            PrototypeMatch(bestProto, bestDist)
        } else {
            null
        }
    }

    private fun sakoeChibaDtw(a: List<List<Float>>, b: List<List<Float>>): Float {
        val n = a.size
        val m = b.size
        val band = max(abs(n - m), (max(n, m) * 0.15f).toInt().coerceAtLeast(3))
        val inf = 1e9f
        val dp = Array(n + 1) { FloatArray(m + 1) { inf } }
        dp[0][0] = 0f

        for (i in 1..n) {
            val jStart = max(1, i - band)
            val jEnd = min(m, i + band)
            for (j in jStart..jEnd) {
                val cost = euclidean13(a[i - 1], b[j - 1])
                dp[i][j] = cost + min(dp[i - 1][j], min(dp[i][j - 1], dp[i - 1][j - 1]))
            }
        }
        return dp[n][m] / (n + m).toFloat()
    }

    private fun euclidean13(x: List<Float>, y: List<Float>): Float {
        var sum = 0f
        val dim = min(x.size, y.size)
        for (k in 0 until dim) {
            val d = x[k] - y[k]
            sum += d * d
        }
        return sqrt(sum)
    }
}
