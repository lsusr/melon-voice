package com.melon.voice.data

import com.melon.voice.phoneme.TranscriptEntry

enum class SubtitleFormat(val extension: String, val mimeType: String) {
    LRC("lrc", "text/plain"),
    SRT("srt", "application/x-subrip"),
    VTT("vtt", "text/vtt"),
    MARKDOWN("md", "text/markdown")
}

/**
 * Multi-speaker subtitle & lyric exporter (Rule VC-10 & VC-14).
 * Formats speaker labels cleanly across .lrc, .srt, .vtt (native <v Name> voice spans), and .md.
 */
object SubtitleFormatter {

    fun format(
        items: List<TranscriptEntry>,
        format: SubtitleFormat,
        title: String = "Melon Voice",
        includeSpeakerTags: Boolean = true
    ): String {
        return when (format) {
            SubtitleFormat.LRC -> toLrc(items, title, includeSpeakerTags)
            SubtitleFormat.SRT -> toSrt(items, includeSpeakerTags)
            SubtitleFormat.VTT -> toVtt(items, includeSpeakerTags)
            SubtitleFormat.MARKDOWN -> toMarkdown(items, includeSpeakerTags)
        }
    }

    fun formatLrcTimestamp(ms: Long): String {
        val safe = ms.coerceAtLeast(0L)
        val minutes = safe / 60_000L
        val seconds = (safe % 60_000L) / 1000L
        val centis = (safe % 1000L) / 10L
        return "[%02d:%02d.%02d]".format(minutes, seconds, centis)
    }

    private fun formatCueTimestamp(ms: Long, decimalSep: Char): String {
        val safe = ms.coerceAtLeast(0L)
        val hours = safe / 3_600_000L
        val minutes = (safe % 3_600_000L) / 60_000L
        val seconds = (safe % 60_000L) / 1000L
        val millis = safe % 1000L
        return "%02d:%02d:%02d%c%03d".format(hours, minutes, seconds, decimalSep, millis)
    }

    private fun ordered(items: List<TranscriptEntry>): List<TranscriptEntry> {
        return items.sortedWith(compareBy<TranscriptEntry> { it.startMs }.thenBy { it.timestampEpochMs })
    }

    private fun resolvedSpeaker(entry: TranscriptEntry): String {
        return entry.speakerLabel.ifBlank { if (entry.speakerVerified) "You" else "Other" }
    }

    fun toLrc(
        items: List<TranscriptEntry>,
        title: String = "Melon Voice",
        includeSpeakerTags: Boolean = true
    ): String {
        val sb = StringBuilder()
        sb.appendLine("[ti:$title]")
        sb.appendLine("[by:Melon Voice (_voice)]")
        sb.appendLine()
        for (entry in ordered(items)) {
            val clean = entry.adaptedText.replace('\n', ' ').trim()
            if (clean.isNotEmpty()) {
                val prefix = if (includeSpeakerTags) "${resolvedSpeaker(entry)}: " else ""
                sb.appendLine("${formatLrcTimestamp(entry.startMs)}$prefix$clean")
            }
        }
        return sb.toString()
    }

    fun toSrt(items: List<TranscriptEntry>, includeSpeakerTags: Boolean = true): String {
        val sb = StringBuilder()
        ordered(items).forEachIndexed { idx, entry ->
            val start = entry.startMs.coerceAtLeast(0L)
            val end = entry.endMs.coerceAtLeast(start + 800L)
            val text = entry.adaptedText.trim()
            val line = if (includeSpeakerTags) "[${resolvedSpeaker(entry)}] $text" else text
            sb.appendLine(idx + 1)
            sb.appendLine("${formatCueTimestamp(start, ',')} --> ${formatCueTimestamp(end, ',')}")
            sb.appendLine(line)
            sb.appendLine()
        }
        return sb.toString()
    }

    fun toVtt(items: List<TranscriptEntry>, includeSpeakerTags: Boolean = true): String {
        val sb = StringBuilder()
        sb.appendLine("WEBVTT")
        sb.appendLine()
        for (entry in ordered(items)) {
            val start = entry.startMs.coerceAtLeast(0L)
            val end = entry.endMs.coerceAtLeast(start + 800L)
            val text = entry.adaptedText.trim()
            val line = if (includeSpeakerTags) "<v ${resolvedSpeaker(entry)}>$text" else text
            sb.appendLine("${formatCueTimestamp(start, '.')} --> ${formatCueTimestamp(end, '.')}")
            sb.appendLine(line)
            sb.appendLine()
        }
        return sb.toString()
    }

    fun toMarkdown(items: List<TranscriptEntry>, includeSpeakerTags: Boolean = true): String {
        val sb = StringBuilder()
        sb.appendLine("# Melon Voice Transcripts")
        sb.appendLine()
        for (t in ordered(items)) {
            val ts = formatLrcTimestamp(t.startMs)
            val spk = if (includeSpeakerTags) "**${resolvedSpeaker(t)}** · " else ""
            sb.appendLine("- $ts $spk[${t.languageId}] ${t.adaptedText}")
            if (t.rawText != t.adaptedText) sb.appendLine("  - Raw ASR: ${t.rawText}")
            t.dtwMatchedLabel?.let { sb.appendLine("  - DTW Match: $it") }
        }
        return sb.toString()
    }
}
