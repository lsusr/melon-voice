package com.melon.voice.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.melon.voice.asr.AndroidNativeAsrAdapter
import com.melon.voice.asr.AudioRecorderController
import com.melon.voice.asr.RecordedAudioTranscriber
import com.melon.voice.data.SubtitleFormatter
import com.melon.voice.data.TrainingPreset
import com.melon.voice.data.TrainingPresetRepository
import com.melon.voice.data.VoiceRepository
import com.melon.voice.dsp.MultiSpeakerDiarizer
import com.melon.voice.dsp.NamedVoiceProfile
import com.melon.voice.dsp.SpeakerVerifier
import com.melon.voice.ml.OnnxRecognitionEngine
import com.melon.voice.phoneme.*
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.util.UUID

class MainActivity : ComponentActivity() {
    private lateinit var repository: VoiceRepository
    private lateinit var asrBackend: AndroidNativeAsrAdapter
    private lateinit var onnxEngine: OnnxRecognitionEngine
    private lateinit var verifier: SpeakerVerifier
    private lateinit var diarizer: MultiSpeakerDiarizer
    private val recorder = AudioRecorderController()
    private val adaptationEngine = PhonemeAdaptationEngine()
    private val hasAudioPermission = mutableStateOf(false)

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasAudioPermission.value = granted }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = VoiceRepository(applicationContext)
        asrBackend = AndroidNativeAsrAdapter(applicationContext)
        onnxEngine = OnnxRecognitionEngine(applicationContext)
        verifier = SpeakerVerifier(onnxEngine)
        diarizer = MultiSpeakerDiarizer(onnxEngine)
        hasAudioPermission.value = ContextCompat.checkSelfPermission(
            this, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED

        setContent {
            MaterialTheme {
                MelonVoiceSimpleApp(
                    hasPermission = hasAudioPermission.value,
                    onRequestPermission = { permissionLauncher.launch(Manifest.permission.RECORD_AUDIO) },
                    repository = repository,
                    asrBackend = asrBackend,
                    onnxEngine = onnxEngine,
                    recorder = recorder,
                    verifier = verifier,
                    diarizer = diarizer,
                    adaptationEngine = adaptationEngine,
                    onCheckOverlayPermission = { Settings.canDrawOverlays(this) },
                    onOpenOverlaySettings = {
                        startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
                    },
                    onSetFloatingOverlay = { enable ->
                        val svc = Intent(this, FloatingSubtitleService::class.java)
                        if (enable) {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(svc) else startService(svc)
                        } else stopService(svc)
                    },
                    onShareText = { title, content ->
                        val share = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_SUBJECT, title)
                            putExtra(Intent.EXTRA_TEXT, content)
                        }
                        startActivity(Intent.createChooser(share, title))
                    }
                )
            }
        }
    }

    override fun onDestroy() {
        asrBackend.release()
        onnxEngine.close()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun MelonVoiceSimpleApp(
    hasPermission: Boolean,
    onRequestPermission: () -> Unit,
    repository: VoiceRepository,
    asrBackend: AndroidNativeAsrAdapter,
    onnxEngine: OnnxRecognitionEngine,
    recorder: AudioRecorderController,
    verifier: SpeakerVerifier,
    diarizer: MultiSpeakerDiarizer,
    adaptationEngine: PhonemeAdaptationEngine,
    onCheckOverlayPermission: () -> Boolean,
    onOpenOverlaySettings: () -> Unit,
    onSetFloatingOverlay: (Boolean) -> Unit,
    onShareText: (String, String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val fileTranscriber = remember { RecordedAudioTranscriber(context, verifier, adaptationEngine, diarizer) }
    val presets = remember { TrainingPresetRepository(context).loadPresets() }

    var tab by remember { mutableIntStateOf(0) }
    var pack by remember { mutableStateOf(repository.loadPack()) }
    var transcripts by remember { mutableStateOf(repository.loadTranscripts()) }
    var feedbackBanner by remember { mutableStateOf("Tap the big button below and start speaking.") }
    var onboardingDismissed by remember {
        mutableStateOf(pack.speakerProfile.enrollmentSamples >= 1 || pack.voiceProfiles.any { it.id == "owner" && it.enrollmentSamples >= 1 })
    }
    var includeSpeakerTags by remember { mutableStateOf(true) }
    var speakerTarget by remember { mutableStateOf<TranscriptEntry?>(null) }
    var sessionStartEpochMs by remember { mutableLongStateOf(System.currentTimeMillis()) }
    var playAudioWhileTranscribing by remember { mutableStateOf(true) }
    var fileJob by remember { mutableStateOf<Job?>(null) }
    var fileProgress by remember { mutableFloatStateOf(0f) }

    var correctionTarget by remember { mutableStateOf<Pair<String, String>?>(null) }
    var correctionInput by remember { mutableStateOf("") }
    var showAddLanguageDialog by remember { mutableStateOf(false) }
    var newLangName by remember { mutableStateOf("") }
    var showSaveSubtitleDialog by remember { mutableStateOf(false) }
    var showClearConfirmDialog by remember { mutableStateOf(false) }
    var showOverlayExplainDialog by remember { mutableStateOf(false) }
    var pendingSaveContent by remember { mutableStateOf<String?>(null) }

    val asrUpdate by asrBackend.updates.collectAsState()
    val rmsLevel by recorder.rmsLevel.collectAsState()
    val isPcmRecording by recorder.isRecording.collectAsState()
    val overlayRunning by LiveCaptionBus.isOverlayRunning.collectAsState()
    val activeLang = pack.languages.firstOrNull { it.id == pack.activeLanguageId } ?: pack.languages.first()

    fun updatePack(newPack: MelonVoiceAdaptationPack) {
        pack = newPack
        repository.savePack(newPack)
    }

    fun updateLangById(langId: String, transform: (LanguageProfile) -> LanguageProfile) {
        val base = if (pack.languages.any { it.id == langId }) pack.languages else pack.languages +
            LanguageProfile(langId, langId.removePrefix("custom-").replace("-", " ").replaceFirstChar { it.uppercase() }, "id-ID", true)
        updatePack(pack.copy(languages = base.map { if (it.id == langId) transform(it) else it }))
    }

    fun ownerProfile(): NamedVoiceProfile =
        pack.voiceProfiles.firstOrNull { it.id == "owner" } ?: NamedVoiceProfile(id = "owner", displayName = "You")

    // v1.4: save any enrolled/adapted voice profile and mirror "owner" back into the legacy speakerProfile.
    fun applyVoiceProfile(updated: NamedVoiceProfile) {
        val profiles = if (pack.voiceProfiles.any { it.id == updated.id }) {
            pack.voiceProfiles.map { if (it.id == updated.id) updated else it }
        } else {
            (pack.voiceProfiles + updated).take(12)
        }
        val legacy = if (updated.id == "owner") {
            pack.speakerProfile.copy(
                centroid = updated.centroid,
                enrollmentSamples = updated.enrollmentSamples,
                similarityThreshold = updated.similarityThreshold,
                continualEmaEnabled = updated.continualEmaEnabled,
                updatedAtEpochMs = updated.updatedAtEpochMs
            )
        } else pack.speakerProfile
        updatePack(pack.copy(voiceProfiles = profiles, speakerProfile = legacy))
    }

    fun appendEntry(entry: TranscriptEntry) {
        val next = (listOf(entry) + transcripts).take(500)
        transcripts = next
        repository.saveTranscripts(next)
        LiveCaptionBus.publish(entry.adaptedText, entry.startMs, entry.speakerLabel, entry.speakerColorHex)
    }

    val audioPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            fileJob?.cancel()
            fileJob = scope.launch {
                fileProgress = 0.02f
                feedbackBanner = "Listening to your recording..."
                runCatching {
                    fileTranscriber.transcribeFileLive(
                        uri = uri, languageProfile = activeLang, enrolledProfiles = pack.voiceProfiles,
                        playAudioLive = playAudioWhileTranscribing,
                        onProgress = { pct, _ -> fileProgress = pct; feedbackBanner = "Transcribing (${(pct * 100).toInt()}%)..." },
                        onProfileAdapted = { updated -> applyVoiceProfile(updated) },
                        onSegmentReady = { entry -> appendEntry(entry) }
                    )
                }.onFailure { feedbackBanner = "Couldn't read audio: ${it.message}" }
                    .onSuccess { count -> feedbackBanner = "Done! Added $count caption(s). Tap Save for .lrc/.srt." }
                fileProgress = 0f; fileJob = null
            }
        }
    }

    val saveDocLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("*/*")) { uri ->
        val payload = pendingSaveContent
        if (uri != null && payload != null) {
            runCatching {
                context.contentResolver.openOutputStream(uri)?.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
                feedbackBanner = "Saved to your phone!"
            }.onFailure { feedbackBanner = "Save failed: ${it.message}" }
        }
        pendingSaveContent = null
    }

    val importModelLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: ByteArray(0)
                val asText = bytes.toString(Charsets.UTF_8).trim()
                when {
                    asText.startsWith("{") -> { pack = repository.importPackJson(asText); feedbackBanner = "Loaded saved voice backup!" }
                    bytes.isNotEmpty() && onnxEngine.importCustomOnnxBytes(bytes) -> feedbackBanner = "Loaded custom voice model!"
                    else -> feedbackBanner = "Unrecognized file. Pick a Melon Voice .json backup or .onnx model."
                }
            }.onFailure { feedbackBanner = "Load failed: ${it.message}" }
        }
    }

    fun saveFile(filename: String, content: String) {
        pendingSaveContent = content
        saveDocLauncher.launch(filename)
    }

    LaunchedEffect(asrUpdate.partialText) {
        if (asrUpdate.partialText.isNotBlank()) {
            LiveCaptionBus.publish(asrUpdate.partialText, (System.currentTimeMillis() - sessionStartEpochMs).coerceAtLeast(0L), "Live")
        }
    }

    LaunchedEffect(asrUpdate.finalText) {
        val raw = asrUpdate.finalText
        if (!raw.isNullOrBlank()) {
            val nowRel = (System.currentTimeMillis() - sessionStartEpochMs).coerceAtLeast(0L)
            val startRel = (nowRel - 2500L).coerceAtLeast(0L)
            val adapted = adaptationEngine.adaptTranscript(raw, activeLang)
            appendEntry(
                TranscriptEntry(
                    id = UUID.randomUUID().toString(), timestampEpochMs = System.currentTimeMillis(),
                    startMs = startRel, endMs = nowRel.coerceAtLeast(startRel + 1000L),
                    sourceLabel = "Mic", languageId = activeLang.id, rawText = raw,
                    adaptedText = adapted.adaptedText, speakerVerified = pack.speakerProfile.centroid.isEmpty(), speakerScore = 0f
                )
            )
            feedbackBanner = if (adapted.replacements.isNotEmpty()) "Auto-fixed ${adapted.replacements.size} word(s) using your habits."
            else "Got it! Tap any wrong word below to fix it."
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Melon Voice", fontWeight = FontWeight.Bold) },
                actions = {
                    if (transcripts.isNotEmpty()) {
                        TextButton(onClick = { showSaveSubtitleDialog = true }) { Text("Save", fontWeight = FontWeight.Bold) }
                    }
                }
            )
        },
        bottomBar = {
            NavigationBar {
                listOf("Listen", "Train", "Files & More").forEachIndexed { idx, label ->
                    NavigationBarItem(
                        selected = tab == idx,
                        onClick = { tab = idx },
                        icon = { Text(listOf("MIC", "LRN", "DOC")[idx], fontSize = 11.sp, fontWeight = FontWeight.Bold) },
                        label = { Text(label) }
                    )
                }
            }
        }
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding).padding(horizontal = 16.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (!hasPermission || !onboardingDismissed) {
                WelcomeSetupCard(
                    hasPermission = hasPermission,
                    enrolledCount = ownerProfile().enrollmentSamples,
                    isRecording = isPcmRecording,
                    onRequestPermission = onRequestPermission,
                    onRecordSample = {
                        if (isPcmRecording) recorder.stop() else scope.launch {
                            feedbackBanner = "Speak normally for 3 seconds..."
                            val pcm = recorder.recordUntilStopped(3500L)
                            val enrolled = diarizer.enrollProfile(ownerProfile(), pcm)
                            if (enrolled != null) {
                                applyVoiceProfile(enrolled)
                                feedbackBanner = "Voice clip #${enrolled.enrollmentSamples} saved!"
                                if (enrolled.enrollmentSamples >= 3) onboardingDismissed = true
                            } else feedbackBanner = "Too quiet — try speaking a bit louder."
                        }
                    },
                    onSkip = { onboardingDismissed = true }
                )
            }

            Text(feedbackBanner, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (isPcmRecording) LinearProgressIndicator(progress = { (rmsLevel * 6f).coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
            else if (fileProgress > 0f) LinearProgressIndicator(progress = { fileProgress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())

            when (tab) {
                0 -> ListenTab(
                    pack = pack, activeLang = activeLang, transcripts = transcripts,
                    hasPermission = hasPermission, isListening = asrUpdate.isListening,
                    partialText = asrUpdate.partialText, isPcmRecording = isPcmRecording,
                    isFileRunning = fileJob != null, overlayRunning = overlayRunning,
                    onSelectLanguage = { updatePack(pack.copy(activeLanguageId = it)); feedbackBanner = "Switched language." },
                    onAddLanguageClick = { showAddLanguageDialog = true },
                    onToggleTalk = {
                        if (asrUpdate.isListening) { asrBackend.stopListening(); feedbackBanner = "Stopped listening." }
                        else {
                            if (transcripts.isEmpty()) sessionStartEpochMs = System.currentTimeMillis()
                            asrBackend.startListening(activeLang.bcp47Tag, preferOffline = true)
                            feedbackBanner = "Listening in ${activeLang.displayName}..."
                        }
                    },
                    onImportAudio = {
                        if (fileJob != null) { fileJob?.cancel(); fileJob = null; fileProgress = 0f; feedbackBanner = "Stopped file." }
                        else audioPicker.launch(arrayOf("audio/*", "video/mp4"))
                    },
                    onToggleFloat = {
                        if (overlayRunning) { onSetFloatingOverlay(false); feedbackBanner = "Floating window turned off." }
                        else if (!onCheckOverlayPermission()) showOverlayExplainDialog = true
                        else { onSetFloatingOverlay(true); feedbackBanner = "Floating captions ON — drag it anywhere!" }
                    },
                    onTapWord = { id, word -> correctionTarget = id to word; correctionInput = word },
                    onTapSpeaker = { entry -> speakerTarget = entry }
                )
                1 -> TrainTab(
                    presets = presets, pack = pack, activeLang = activeLang,
                    hasPermission = hasPermission, isPcmRecording = isPcmRecording,
                    recorder = recorder, verifier = verifier, adaptationEngine = adaptationEngine,
                    onnxEngine = onnxEngine, diarizer = diarizer,
                    onApplyVoiceProfile = ::applyVoiceProfile, onUpdatePack = ::updatePack,
                    onUpdateLang = ::updateLangById, onFeedback = { feedbackBanner = it }
                )
                2 -> FilesAndMoreTab(
                    pack = pack, activeLang = activeLang, transcripts = transcripts,
                    playAudio = playAudioWhileTranscribing, onnxEngine = onnxEngine,
                    onTogglePlayAudio = { playAudioWhileTranscribing = it },
                    includeSpeakerTags = includeSpeakerTags,
                    onToggleSpeakerTags = { includeSpeakerTags = it },
                    onSaveFile = ::saveFile, onShareText = onShareText,
                    onRequestImport = { importModelLauncher.launch(arrayOf("*/*")) },
                    onRequestClear = { showClearConfirmDialog = true },
                    onUpdatePack = ::updatePack, onUpdateLang = ::updateLangById,
                    onFeedback = { feedbackBanner = it }
                )
            }
        }
    }

    // Dialogs rendered in Part B helper
    MelonVoiceDialogs(
        correctionTarget = correctionTarget, correctionInput = correctionInput,
        onCorrectionChange = { correctionInput = it },
        onConfirmCorrection = { entryId, observed ->
            val corrected = correctionInput.trim()
            if (corrected.isNotEmpty()) {
                updateLangById(activeLang.id) { adaptationEngine.learnFromCorrection(it, observed, corrected) }
                val updated = transcripts.map { e -> if (e.id == entryId) e.copy(adaptedText = e.adaptedText.replaceFirst(observed, corrected)) else e }
                transcripts = updated; repository.saveTranscripts(updated)
                feedbackBanner = "Fixed! Next time I'll remember '$corrected'."
            }
            correctionTarget = null
        },
        onDismissCorrection = { correctionTarget = null },
        showAddLang = showAddLanguageDialog, newLangName = newLangName,
        onNewLangChange = { newLangName = it },
        onConfirmAddLang = {
            if (newLangName.isNotBlank()) {
                val id = "custom-${newLangName.lowercase().replace(Regex("[^a-z0-9]+"), "-")}"
                val created = LanguageProfile(id, newLangName.trim(), "id-ID", true)
                updatePack(pack.copy(activeLanguageId = id, languages = pack.languages + created))
                feedbackBanner = "Added '${created.displayName}'! Open Train to teach its words."
                newLangName = ""
            }
            showAddLanguageDialog = false
        },
        onDismissAddLang = { showAddLanguageDialog = false },
        showSaveSheet = showSaveSubtitleDialog, activeLangName = activeLang.displayName,
        transcripts = transcripts, includeSpeakerTags = includeSpeakerTags, onSaveFile = ::saveFile,
        onDismissSaveSheet = { showSaveSubtitleDialog = false },
        showOverlayExplain = showOverlayExplainDialog, onOpenOverlaySettings = onOpenOverlaySettings,
        onDismissOverlayExplain = { showOverlayExplainDialog = false },
        showClearConfirm = showClearConfirmDialog,
        onConfirmClear = {
            transcripts = emptyList(); repository.saveTranscripts(emptyList())
            sessionStartEpochMs = System.currentTimeMillis()
            feedbackBanner = "Cleared! Ready for a fresh recording."
            showClearConfirmDialog = false
        },
        onDismissClear = { showClearConfirmDialog = false }
    )

    // v1.4: "Who is this?" speaker pill rename / remember dialog
    speakerTarget?.let { target ->
        WhoIsThisDialog(
            target = target,
            knownProfiles = pack.voiceProfiles,
            onConfirm = { chosenProfile, typedName, rememberVoice ->
                val oldId = target.speakerId
                var newId = oldId
                var newLabel = target.speakerLabel
                var newColor = target.speakerColorHex
                if (chosenProfile != null) {
                    newId = chosenProfile.id; newLabel = chosenProfile.displayName; newColor = chosenProfile.colorHex
                } else if (typedName.isNotBlank()) {
                    val name = typedName.trim()
                    newLabel = name
                    val existing = pack.voiceProfiles.firstOrNull { it.id == oldId }
                    if (existing != null) {
                        applyVoiceProfile(existing.copy(displayName = name, updatedAtEpochMs = System.currentTimeMillis()))
                    } else if (rememberVoice && pack.voiceProfiles.size < 12) {
                        diarizer.promoteClusterToProfile(oldId, name)?.let { promoted ->
                            applyVoiceProfile(promoted)
                            newId = promoted.id; newColor = promoted.colorHex
                        }
                    }
                }
                val updated = transcripts.map { e ->
                    if (e.speakerId == oldId) e.copy(speakerId = newId, speakerLabel = newLabel, speakerColorHex = newColor) else e
                }
                transcripts = updated; repository.saveTranscripts(updated)
                feedbackBanner = "Saved! Those captions now show '$newLabel'."
                speakerTarget = null
            },
            onDismiss = { speakerTarget = null }
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Part B: helper composables (zero-jargon 3-tab UX, Rule VC-13) + v1.4 multi-speaker additions
// ---------------------------------------------------------------------------------------------

private fun parseHexColor(hex: String, fallback: Color = Color(0xFF8FB86C)): Color =
    runCatching { Color(android.graphics.Color.parseColor(hex)) }.getOrDefault(fallback)

@Composable
private fun WelcomeSetupCard(
    hasPermission: Boolean,
    enrolledCount: Int,
    isRecording: Boolean,
    onRequestPermission: () -> Unit,
    onRecordSample: () -> Unit,
    onSkip: () -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer)
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            if (!hasPermission) {
                Text("Step 1 of 2: Turn on Microphone", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                Text("Everything stays on your phone. Nothing is sent to the internet.", style = MaterialTheme.typography.bodyMedium)
                Button(onClick = onRequestPermission, modifier = Modifier.fillMaxWidth().height(48.dp)) {
                    Text("Allow Microphone")
                }
            } else {
                Text(
                    "Step 2 of 2: Learn Your Voice (${enrolledCount.coerceAtMost(3)} / 3)",
                    style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold
                )
                Text("Say anything natural for 3 seconds so the app learns YOUR voice.", style = MaterialTheme.typography.bodyMedium)
                LinearProgressIndicator(
                    progress = { (enrolledCount / 3f).coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth()
                )
                Button(onClick = onRecordSample, modifier = Modifier.fillMaxWidth().height(48.dp)) {
                    Text(if (isRecording) "Stop" else "Tap & Speak (3s)")
                }
                TextButton(onClick = onSkip, modifier = Modifier.align(Alignment.End)) { Text("Skip") }
            }
        }
    }
}

@Composable
private fun SpeakerBadge(label: String, colorHex: String, onClick: () -> Unit) {
    val color = parseHexColor(colorHex)
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(50))
            .background(color.copy(alpha = 0.22f))
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 3.dp)
    ) {
        Text(label, color = color, fontSize = 12.sp, fontWeight = FontWeight.Bold)
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun ColumnScope.ListenTab(
    pack: MelonVoiceAdaptationPack,
    activeLang: LanguageProfile,
    transcripts: List<TranscriptEntry>,
    hasPermission: Boolean,
    isListening: Boolean,
    partialText: String,
    isPcmRecording: Boolean,
    isFileRunning: Boolean,
    overlayRunning: Boolean,
    onSelectLanguage: (String) -> Unit,
    onAddLanguageClick: () -> Unit,
    onToggleTalk: () -> Unit,
    onImportAudio: () -> Unit,
    onToggleFloat: () -> Unit,
    onTapWord: (String, String) -> Unit,
    onTapSpeaker: (TranscriptEntry) -> Unit
) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        pack.languages.forEach { lang ->
            FilterChip(
                selected = lang.id == activeLang.id,
                onClick = { onSelectLanguage(lang.id) },
                label = { Text(lang.displayName) }
            )
        }
        AssistChip(onClick = onAddLanguageClick, label = { Text("+ New Language") })
    }

    Button(
        onClick = onToggleTalk,
        enabled = hasPermission && !isPcmRecording && !isFileRunning,
        shape = RoundedCornerShape(18.dp),
        colors = if (isListening) ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
        else ButtonDefaults.buttonColors(),
        modifier = Modifier.fillMaxWidth().height(60.dp)
    ) {
        Text(if (isListening) "Stop Listening" else "Tap to Talk", fontSize = 20.sp, fontWeight = FontWeight.Bold)
    }

    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        OutlinedButton(onClick = onImportAudio, modifier = Modifier.weight(1f).height(46.dp)) {
            Text(if (isFileRunning) "Stop Audio" else "Import Audio")
        }
        OutlinedButton(onClick = onToggleFloat, modifier = Modifier.weight(1f).height(46.dp)) {
            Text(if (overlayRunning) "Float: ON" else "Float Window")
        }
    }

    if (partialText.isNotBlank()) {
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer)
        ) {
            Text(partialText, modifier = Modifier.padding(14.dp), fontSize = 18.sp)
        }
    }

    if (transcripts.isEmpty()) {
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Nothing here yet", fontWeight = FontWeight.Bold)
                Text("1. Tap \"Tap to Talk\" and speak normally.")
                Text("2. Or tap \"Import Audio\" to turn a recording into captions.")
                Text("3. Tap any wrong word later to teach the app.")
            }
        }
    } else {
        Text(
            "Tip: Tap any wrong word below to fix it. Tap a name to say who is speaking.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        LazyColumn(
            modifier = Modifier.fillMaxWidth().weight(1f),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            items(transcripts, key = { it.id }) { item ->
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                "${SubtitleFormatter.formatLrcTimestamp(item.startMs)} · ${if (item.sourceLabel == "File") "From Recording" else "Live Mic"}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            SpeakerBadge(item.speakerLabel, item.speakerColorHex) { onTapSpeaker(item) }
                        }
                        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            item.adaptedText.split(Regex("\\s+")).filter { it.isNotBlank() }.forEach { word ->
                                Text(
                                    word,
                                    fontSize = 16.sp,
                                    modifier = Modifier.clickable { onTapWord(item.id, word) }.padding(vertical = 2.dp)
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun ColumnScope.TrainTab(
    presets: List<TrainingPreset>,
    pack: MelonVoiceAdaptationPack,
    activeLang: LanguageProfile,
    hasPermission: Boolean,
    isPcmRecording: Boolean,
    recorder: AudioRecorderController,
    verifier: SpeakerVerifier,
    adaptationEngine: PhonemeAdaptationEngine,
    onnxEngine: OnnxRecognitionEngine,
    diarizer: MultiSpeakerDiarizer,
    onApplyVoiceProfile: (NamedVoiceProfile) -> Unit,
    onUpdatePack: (MelonVoiceAdaptationPack) -> Unit,
    onUpdateLang: (String, (LanguageProfile) -> LanguageProfile) -> Unit,
    onFeedback: (String) -> Unit
) {
    val scope = rememberCoroutineScope()
    val profiles = pack.voiceProfiles.ifEmpty { listOf(NamedVoiceProfile(id = "owner", displayName = "You")) }
    var selectedProfileId by remember { mutableStateOf("owner") }
    val selectedProfile = profiles.firstOrNull { it.id == selectedProfileId } ?: profiles.first()
    var showAddPerson by remember { mutableStateOf(false) }
    var newPersonName by remember { mutableStateOf("") }

    var presetIndex by remember { mutableIntStateOf(0) }
    var promptIndex by remember { mutableIntStateOf(0) }
    var editableText by remember { mutableStateOf("") }
    var newWord by remember { mutableStateOf("") }

    val preset = presets.getOrNull(presetIndex)
    val promptItem = preset?.prompts?.getOrNull(promptIndex)
    LaunchedEffect(presetIndex, promptIndex) { editableText = "" }

    fun saveWordPrototype(langId: String, label: String, ipa: String, tokens: List<String>, pcm: ShortArray): Boolean {
        val frames = adaptationEngine.extractPrototypeFrames(pcm)
        if (frames.isEmpty()) return false
        onUpdateLang(langId) { lang ->
            val proto = AcousticPrototype(
                id = UUID.randomUUID().toString(),
                targetText = label,
                ipaSequence = ipa,
                mfcc13Frames = frames,
                sampleCount = 1,
                updatedAtEpochMs = System.currentTimeMillis()
            )
            lang.copy(
                acousticPrototypes = (lang.acousticPrototypes + proto).takeLast(200),
                hotwords = (lang.hotwords + tokens.filter { it.isNotBlank() }).distinctBy { it.lowercase() }.takeLast(500)
            )
        }
        return true
    }

    LazyColumn(
        modifier = Modifier.fillMaxWidth().weight(1f),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Card 1: Voice Profiles (v1.4 multi-person)
        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Voice Profiles", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        profiles.forEach { p ->
                            FilterChip(
                                selected = p.id == selectedProfile.id,
                                onClick = { selectedProfileId = p.id },
                                label = { Text(p.displayName) }
                            )
                        }
                        AssistChip(onClick = { showAddPerson = true }, label = { Text("+ Add Person") })
                    }
                    val count = selectedProfile.enrollmentSamples
                    Text(
                        if (count >= 3) "${selectedProfile.displayName}: Ready ($count clips)" else "${selectedProfile.displayName}: $count / 3 clips",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Button(
                        enabled = hasPermission,
                        onClick = {
                            if (isPcmRecording) recorder.stop() else scope.launch {
                                onFeedback("Speak normally for 3 seconds...")
                                val pcm = recorder.recordUntilStopped(3500L)
                                val enrolled = diarizer.enrollProfile(selectedProfile, pcm)
                                if (enrolled != null) {
                                    onApplyVoiceProfile(enrolled)
                                    onFeedback("Saved voice clip #${enrolled.enrollmentSamples} for ${enrolled.displayName}!")
                                } else onFeedback("Too quiet. Try speaking a bit louder.")
                            }
                        },
                        modifier = Modifier.fillMaxWidth().height(46.dp)
                    ) { Text(if (isPcmRecording) "Stop" else "Add Voice Clip (3s)") }
                }
            }
        }

        // Card 2: Guided Practice Packs
        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Guided Practice Packs", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        presets.forEachIndexed { idx, p ->
                            FilterChip(
                                selected = idx == presetIndex,
                                onClick = { presetIndex = idx; promptIndex = 0 },
                                label = { Text(p.title.replace(Regex("^\\d+\\.\\s*"), "")) }
                            )
                        }
                    }
                    if (preset == null || promptItem == null) {
                        Text("No practice packs found.")
                    } else {
                        val total = preset.prompts.size
                        LinearProgressIndicator(
                            progress = { ((promptIndex + 1).toFloat() / total.coerceAtLeast(1)).coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth()
                        )
                        Text(
                            "Card ${promptIndex + 1} of $total · ${promptItem.speakingStyle}",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        if (promptItem.isEditableTemplate) {
                            OutlinedTextField(
                                value = editableText,
                                onValueChange = { editableText = it },
                                label = { Text("Type your own word or phrase") },
                                placeholder = { Text(promptItem.promptText) },
                                singleLine = true,
                                modifier = Modifier.fillMaxWidth()
                            )
                        } else {
                            Card(
                                modifier = Modifier.fillMaxWidth(),
                                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer)
                            ) {
                                Text("\"${promptItem.promptText}\"", modifier = Modifier.padding(14.dp), fontSize = 20.sp)
                            }
                        }
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Button(
                                enabled = hasPermission,
                                onClick = {
                                    if (isPcmRecording) recorder.stop() else scope.launch {
                                        val spokenText = if (promptItem.isEditableTemplate) editableText.trim() else promptItem.promptText
                                        if (spokenText.isBlank()) {
                                            onFeedback("Type a word first, then tap Tap & Read.")
                                            return@launch
                                        }
                                        onFeedback("Read it out loud now...")
                                        val pcm = recorder.recordUntilStopped(4500L)
                                        val targetLangId = if (preset.languageId.startsWith("custom")) activeLang.id else preset.languageId
                                        var learned = false
                                        if (preset.updatesSpeakerId) {
                                            val owner = pack.voiceProfiles.firstOrNull { it.id == "owner" }
                                                ?: NamedVoiceProfile(id = "owner", displayName = "You")
                                            diarizer.enrollProfile(owner, pcm)?.let { onApplyVoiceProfile(it); learned = true }
                                        }
                                        if (preset.updatesDtwPrototypes) {
                                            val tokens = if (promptItem.isEditableTemplate) listOf(spokenText) else promptItem.targetTokens
                                            if (saveWordPrototype(targetLangId, spokenText, promptItem.targetIpa, tokens, pcm)) learned = true
                                        }
                                        if (preset.updatesAdapterModel) {
                                            if (onnxEngine.trainAdapterSample(spokenText, promptItem.targetIpa, targetLangId, pcm) != null) learned = true
                                        }
                                        if (learned) {
                                            onFeedback("Nice! Card ${promptIndex + 1} saved.")
                                            if (promptIndex < total - 1) promptIndex += 1
                                            else onFeedback("Pack finished! Great job.")
                                        } else onFeedback("Too quiet. Try reading a bit louder.")
                                    }
                                },
                                modifier = Modifier.weight(2f).height(48.dp)
                            ) { Text(if (isPcmRecording) "Stop" else "Tap & Read") }
                            OutlinedButton(
                                onClick = { promptIndex = if (promptIndex < total - 1) promptIndex + 1 else 0 },
                                modifier = Modifier.weight(1f).height(48.dp)
                            ) { Text("Next") }
                        }
                    }
                }
            }
        }

        // Card 3: Teach a New Word or Sound
        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Teach a New Word or Sound", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    OutlinedTextField(
                        value = newWord,
                        onValueChange = { newWord = it },
                        label = { Text("Word or phrase (e.g., apendisitis, dhahar)") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                    Button(
                        enabled = hasPermission && newWord.isNotBlank(),
                        onClick = {
                            if (isPcmRecording) recorder.stop() else scope.launch {
                                val word = newWord.trim()
                                onFeedback("Say \"$word\" now...")
                                val pcm = recorder.recordUntilStopped(3500L)
                                val ipa = adaptationEngine.toPhonemes(word, activeLang).joinToString(" ")
                                val saved = saveWordPrototype(activeLang.id, word, ipa, listOf(word), pcm)
                                onnxEngine.trainAdapterSample(word, ipa, activeLang.id, pcm)
                                if (saved) {
                                    onFeedback("Learned '$word'!")
                                    newWord = ""
                                } else onFeedback("Too quiet. Try saying it a bit louder.")
                            }
                        },
                        modifier = Modifier.fillMaxWidth().height(46.dp)
                    ) { Text(if (isPcmRecording) "Stop" else "Say It & Save (3s)") }
                }
            }
        }
    }

    if (showAddPerson) {
        AlertDialog(
            onDismissRequest = { showAddPerson = false },
            title = { Text("Add a Person") },
            text = {
                OutlinedTextField(
                    value = newPersonName,
                    onValueChange = { newPersonName = it },
                    label = { Text("Name (e.g., Voice 2, Dr. Budi)") },
                    singleLine = true
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    val name = newPersonName.trim()
                    if (name.isNotEmpty() && pack.voiceProfiles.size < 12) {
                        val palette = listOf("#4FC3F7", "#FFB74D", "#BA68C8", "#FF8A65", "#81C784", "#F06292")
                        val created = NamedVoiceProfile(
                            id = "voice-${UUID.randomUUID().toString().take(8)}",
                            displayName = name,
                            colorHex = palette[pack.voiceProfiles.size % palette.size],
                            updatedAtEpochMs = System.currentTimeMillis()
                        )
                        onApplyVoiceProfile(created)
                        selectedProfileId = created.id
                        onFeedback("Added $name. Tap Add Voice Clip while they speak.")
                    } else if (pack.voiceProfiles.size >= 12) {
                        onFeedback("You can save up to 12 people.")
                    }
                    newPersonName = ""
                    showAddPerson = false
                }) { Text("Add") }
            },
            dismissButton = { TextButton(onClick = { showAddPerson = false }) { Text("Cancel") } }
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ColumnScope.FilesAndMoreTab(
    pack: MelonVoiceAdaptationPack,
    activeLang: LanguageProfile,
    transcripts: List<TranscriptEntry>,
    playAudio: Boolean,
    onnxEngine: OnnxRecognitionEngine,
    onTogglePlayAudio: (Boolean) -> Unit,
    includeSpeakerTags: Boolean,
    onToggleSpeakerTags: (Boolean) -> Unit,
    onSaveFile: (String, String) -> Unit,
    onShareText: (String, String) -> Unit,
    onRequestImport: () -> Unit,
    onRequestClear: () -> Unit,
    onUpdatePack: (MelonVoiceAdaptationPack) -> Unit,
    onUpdateLang: (String, (LanguageProfile) -> LanguageProfile) -> Unit,
    onFeedback: (String) -> Unit
) {
    val context = LocalContext.current
    var showAdvanced by remember { mutableStateOf(false) }
    var phSymbol by remember { mutableStateOf("") }
    var phGraphemes by remember { mutableStateOf("") }
    var phVowel by remember { mutableFloatStateOf(0f) }
    var phBack by remember { mutableFloatStateOf(0.5f) }
    val title = "Melon Voice - ${activeLang.displayName}"
    val hasItems = transcripts.isNotEmpty()

    LazyColumn(
        modifier = Modifier.fillMaxWidth().weight(1f),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Save Subtitles & Notes", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Show speaker names in subtitles (.lrc / .srt)", modifier = Modifier.weight(1f))
                        Switch(checked = includeSpeakerTags, onCheckedChange = onToggleSpeakerTags)
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(enabled = hasItems, modifier = Modifier.weight(1f), onClick = {
                            onSaveFile("melon_voice.lrc", SubtitleFormatter.toLrc(transcripts, title, includeSpeakerTags))
                        }) { Text("Lyrics (.lrc)") }
                        OutlinedButton(enabled = hasItems, modifier = Modifier.weight(1f), onClick = {
                            onSaveFile("melon_voice.srt", SubtitleFormatter.toSrt(transcripts, includeSpeakerTags))
                        }) { Text("Video (.srt)") }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(enabled = hasItems, modifier = Modifier.weight(1f), onClick = {
                            onSaveFile("melon_voice.vtt", SubtitleFormatter.toVtt(transcripts, includeSpeakerTags))
                        }) { Text("Web (.vtt)") }
                        OutlinedButton(enabled = hasItems, modifier = Modifier.weight(1f), onClick = {
                            onSaveFile("melon_voice.md", SubtitleFormatter.toMarkdown(transcripts, includeSpeakerTags))
                        }) { Text("Note (.md)") }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(enabled = hasItems, modifier = Modifier.weight(1f), onClick = {
                            onShareText(title, SubtitleFormatter.toMarkdown(transcripts, includeSpeakerTags))
                        }) { Text("Share Text") }
                        OutlinedButton(enabled = hasItems, modifier = Modifier.weight(1f), onClick = onRequestClear) {
                            Text("Clear Screen")
                        }
                    }
                }
            }
        }

        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("My Personal Voice Model", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(modifier = Modifier.weight(1f), onClick = {
                            val repo = com.melon.voice.data.VoiceRepository(context)
                            onSaveFile("melon_voice_backup.json", repo.exportPackJson(pack))
                        }) { Text("Save Backup") }
                        OutlinedButton(modifier = Modifier.weight(1f), onClick = onRequestImport) { Text("Load Backup") }
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Hear imported audio while transcribing", modifier = Modifier.weight(1f))
                        Switch(checked = playAudio, onCheckedChange = onTogglePlayAudio)
                    }
                }
            }
        }

        item {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Advanced Settings (Phonemes & Model)", modifier = Modifier.weight(1f), fontWeight = FontWeight.Bold)
                Switch(checked = showAdvanced, onCheckedChange = { showAdvanced = it })
            }
        }

        if (showAdvanced) {
            item {
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text(
                            if (onnxEngine.isOnnxLoaded) "Neural model: active (${onnxEngine.manifest.modelName}, ${onnxEngine.manifest.vocab.size} sounds)"
                            else "Neural model: not loaded (using built-in voice features)",
                            style = MaterialTheme.typography.bodyMedium
                        )
                        OutlinedButton(modifier = Modifier.fillMaxWidth(), onClick = {
                            onSaveFile("melon_voice_custom_model.json", onnxEngine.exportAdapterModelJson())
                        }) { Text("Export On-Device Adapter Model (.json)") }

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Auto-adapt voice over time", modifier = Modifier.weight(1f))
                            Switch(
                                checked = pack.speakerProfile.continualEmaEnabled,
                                onCheckedChange = { on ->
                                    onUpdatePack(
                                        pack.copy(
                                            speakerProfile = pack.speakerProfile.copy(continualEmaEnabled = on),
                                            voiceProfiles = pack.voiceProfiles.map { it.copy(continualEmaEnabled = on) }
                                        )
                                    )
                                }
                            )
                        }

                        Text("Voice Match Strictness: ${(pack.speakerProfile.similarityThreshold * 100).toInt()}%")
                        Slider(
                            value = pack.speakerProfile.similarityThreshold.coerceIn(0.55f, 0.95f),
                            onValueChange = { v ->
                                onUpdatePack(
                                    pack.copy(
                                        speakerProfile = pack.speakerProfile.copy(similarityThreshold = v),
                                        voiceProfiles = pack.voiceProfiles.map { it.copy(similarityThreshold = v) }
                                    )
                                )
                            },
                            valueRange = 0.55f..0.95f
                        )

                        HorizontalDivider()
                        Text("Add Custom Phoneme (${activeLang.displayName})", fontWeight = FontWeight.Bold)
                        OutlinedTextField(
                            value = phSymbol, onValueChange = { phSymbol = it },
                            label = { Text("Sound symbol (e.g., ɖ)") }, singleLine = true, modifier = Modifier.fillMaxWidth()
                        )
                        OutlinedTextField(
                            value = phGraphemes, onValueChange = { phGraphemes = it },
                            label = { Text("Spelled as (comma separated, e.g., dh)") }, singleLine = true, modifier = Modifier.fillMaxWidth()
                        )
                        Text("Consonant / Vowel: ${if (phVowel >= 0.5f) "Vowel" else "Consonant"}", style = MaterialTheme.typography.bodySmall)
                        Slider(value = phVowel, onValueChange = { phVowel = it })
                        Text("Front / Back: ${(phBack * 100).toInt()}%", style = MaterialTheme.typography.bodySmall)
                        Slider(value = phBack, onValueChange = { phBack = it })
                        Button(
                            enabled = phSymbol.isNotBlank(),
                            modifier = Modifier.fillMaxWidth(),
                            onClick = {
                                val symbol = phSymbol.trim()
                                val graphemes = phGraphemes.split(",").map { it.trim() }.filter { it.isNotEmpty() }
                                    .ifEmpty { listOf(symbol) }
                                val unit = PhonemeUnit(
                                    ipaSymbol = symbol,
                                    label = "Custom ($symbol)",
                                    graphemes = graphemes,
                                    features = ArticulatoryFeatures(
                                        isVowel = if (phVowel >= 0.5f) 1f else 0f,
                                        place = phBack,
                                        backness = phBack
                                    )
                                )
                                onUpdateLang(activeLang.id) { lang ->
                                    lang.copy(customPhonemes = lang.customPhonemes.filterNot { it.ipaSymbol == symbol } + unit)
                                }
                                onFeedback("Added sound '$symbol' to ${activeLang.displayName}.")
                                phSymbol = ""; phGraphemes = ""
                            }
                        ) { Text("Add Sound") }

                        HorizontalDivider()
                        Text("Auto-learned fixes", fontWeight = FontWeight.Bold)
                        val topRules = activeLang.confusionRules.sortedByDescending { it.count }.take(8)
                        if (topRules.isEmpty()) {
                            Text("None yet. Fix a few words on the Listen tab.", style = MaterialTheme.typography.bodySmall)
                        } else {
                            topRules.forEach { r ->
                                Text("${r.observedIpa} -> ${r.intendedIpa} (${r.count}x)", style = MaterialTheme.typography.bodySmall)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun MelonVoiceDialogs(
    correctionTarget: Pair<String, String>?,
    correctionInput: String,
    onCorrectionChange: (String) -> Unit,
    onConfirmCorrection: (String, String) -> Unit,
    onDismissCorrection: () -> Unit,
    showAddLang: Boolean,
    newLangName: String,
    onNewLangChange: (String) -> Unit,
    onConfirmAddLang: () -> Unit,
    onDismissAddLang: () -> Unit,
    showSaveSheet: Boolean,
    activeLangName: String,
    transcripts: List<TranscriptEntry>,
    includeSpeakerTags: Boolean,
    onSaveFile: (String, String) -> Unit,
    onDismissSaveSheet: () -> Unit,
    showOverlayExplain: Boolean,
    onOpenOverlaySettings: () -> Unit,
    onDismissOverlayExplain: () -> Unit,
    showClearConfirm: Boolean,
    onConfirmClear: () -> Unit,
    onDismissClear: () -> Unit
) {
    correctionTarget?.let { (entryId, observed) ->
        AlertDialog(
            onDismissRequest = onDismissCorrection,
            title = { Text("Fix This Word") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Heard: \"$observed\". Type what you actually meant:")
                    OutlinedTextField(value = correctionInput, onValueChange = onCorrectionChange, singleLine = true)
                }
            },
            confirmButton = { TextButton(onClick = { onConfirmCorrection(entryId, observed) }) { Text("Fix & Remember") } },
            dismissButton = { TextButton(onClick = onDismissCorrection) { Text("Cancel") } }
        )
    }

    if (showAddLang) {
        AlertDialog(
            onDismissRequest = onDismissAddLang,
            title = { Text("Add a New Language") },
            text = {
                OutlinedTextField(
                    value = newLangName, onValueChange = onNewLangChange,
                    label = { Text("Language name (e.g., Madura, Sunda)") }, singleLine = true
                )
            },
            confirmButton = { TextButton(onClick = onConfirmAddLang) { Text("Add") } },
            dismissButton = { TextButton(onClick = onDismissAddLang) { Text("Cancel") } }
        )
    }

    if (showSaveSheet) {
        val title = "Melon Voice - $activeLangName"
        AlertDialog(
            onDismissRequest = onDismissSaveSheet,
            title = { Text("Save Subtitles As...") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(modifier = Modifier.fillMaxWidth(), onClick = {
                        onSaveFile("melon_voice.lrc", SubtitleFormatter.toLrc(transcripts, title, includeSpeakerTags)); onDismissSaveSheet()
                    }) { Text("Synced Lyrics (.lrc)") }
                    Button(modifier = Modifier.fillMaxWidth(), onClick = {
                        onSaveFile("melon_voice.srt", SubtitleFormatter.toSrt(transcripts, includeSpeakerTags)); onDismissSaveSheet()
                    }) { Text("Video Subtitles (.srt)") }
                    Button(modifier = Modifier.fillMaxWidth(), onClick = {
                        onSaveFile("melon_voice.vtt", SubtitleFormatter.toVtt(transcripts, includeSpeakerTags)); onDismissSaveSheet()
                    }) { Text("Web Captions (.vtt)") }
                    Button(modifier = Modifier.fillMaxWidth(), onClick = {
                        onSaveFile("melon_voice.md", SubtitleFormatter.toMarkdown(transcripts, includeSpeakerTags)); onDismissSaveSheet()
                    }) { Text("Plain Text Note (.md)") }
                }
            },
            confirmButton = { TextButton(onClick = onDismissSaveSheet) { Text("Close") } }
        )
    }

    if (showOverlayExplain) {
        AlertDialog(
            onDismissRequest = onDismissOverlayExplain,
            title = { Text("Allow Floating Captions") },
            text = { Text("On the next screen, turn ON 'Display over other apps' for Melon Voice, then press Back and tap 'Float Window' again.") },
            confirmButton = {
                TextButton(onClick = { onOpenOverlaySettings(); onDismissOverlayExplain() }) { Text("Open Settings") }
            },
            dismissButton = { TextButton(onClick = onDismissOverlayExplain) { Text("Cancel") } }
        )
    }

    if (showClearConfirm) {
        AlertDialog(
            onDismissRequest = onDismissClear,
            title = { Text("Clear all captions?") },
            text = { Text("This clears the screen only. Your trained voice and learned words stay safe.") },
            confirmButton = { TextButton(onClick = onConfirmClear) { Text("Clear") } },
            dismissButton = { TextButton(onClick = onDismissClear) { Text("Keep") } }
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun WhoIsThisDialog(
    target: TranscriptEntry,
    knownProfiles: List<NamedVoiceProfile>,
    onConfirm: (NamedVoiceProfile?, String, Boolean) -> Unit,
    onDismiss: () -> Unit
) {
    var chosen by remember(target.id) { mutableStateOf<NamedVoiceProfile?>(null) }
    var typedName by remember(target.id) { mutableStateOf("") }
    var rememberVoice by remember(target.id) { mutableStateOf(target.speakerId.startsWith("session-voice-")) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Who is this?") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Now showing: ${target.speakerLabel}. Pick a person or type a name.")
                if (knownProfiles.isNotEmpty()) {
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        knownProfiles.forEach { p ->
                            FilterChip(
                                selected = chosen?.id == p.id,
                                onClick = { chosen = if (chosen?.id == p.id) null else p; typedName = "" },
                                label = { Text(p.displayName) }
                            )
                        }
                    }
                }
                OutlinedTextField(
                    value = typedName,
                    onValueChange = { typedName = it; if (it.isNotBlank()) chosen = null },
                    label = { Text("New name (e.g., Dr. Budi)") },
                    singleLine = true
                )
                if (chosen == null && knownProfiles.none { it.id == target.speakerId }) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Checkbox(checked = rememberVoice, onCheckedChange = { rememberVoice = it })
                        Text("Remember this person's voice for future recordings", style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        },
        confirmButton = {
            TextButton(
                enabled = chosen != null || typedName.isNotBlank(),
                onClick = { onConfirm(chosen, typedName, rememberVoice) }
            ) { Text("Save") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } }
    )
}
