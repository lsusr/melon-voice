package com.melon.voice.ui

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.IBinder
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import com.melon.voice.data.SubtitleFormatter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

data class LiveCaptionState(
    val text: String = "Melon Voice floating captions active...",
    val timestampMs: Long = 0L,
    val speakerBadge: String = "Ready",
    val accentColorHex: String = "#8FB86C"
)

object LiveCaptionBus {
    private val _caption = MutableStateFlow(LiveCaptionState())
    val caption: StateFlow<LiveCaptionState> = _caption

    private val _isOverlayRunning = MutableStateFlow(false)
    val isOverlayRunning: StateFlow<Boolean> = _isOverlayRunning

    fun publish(text: String, timestampMs: Long, speakerBadge: String, accentColorHex: String = "#8FB86C") {
        _caption.value = LiveCaptionState(text, timestampMs, speakerBadge, accentColorHex)
    }

    internal fun setRunning(running: Boolean) {
        _isOverlayRunning.value = running
    }
}

class FloatingSubtitleService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private lateinit var windowManager: WindowManager
    private var rootView: View? = null
    private var collapsed = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        startOverlayForeground()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        attachFloatingView()
        LiveCaptionBus.setRunning(true)
    }

    private fun startOverlayForeground() {
        val channelId = "melon_voice_overlay"
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(channelId, "Melon Voice Floating Captions", NotificationManager.IMPORTANCE_LOW)
        )
        val notif = Notification.Builder(this, channelId)
            .setContentTitle("Melon Voice Floating Subtitles")
            .setContentText("Live adaptive captions overlay is active.")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(4041, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(4041, notif)
        }
    }

    private fun attachFloatingView() {
        val density = resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()

        val cardBackground = GradientDrawable().apply {
            setColor(Color.argb(220, 22, 27, 34))
            cornerRadius = dp(16).toFloat()
            setStroke(dp(1), Color.argb(120, 143, 184, 108))
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(12))
            background = cardBackground
        }

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val metaText = TextView(this).apply {
            text = "[00:00.00] Melon Voice"
            setTextColor(Color.rgb(212, 227, 147))
            textSize = 11f
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }

        val captionText = TextView(this).apply {
            text = LiveCaptionBus.caption.value.text
            setTextColor(Color.WHITE)
            textSize = 15f
            maxLines = 4
            setPadding(0, dp(6), 0, 0)
        }

        val collapseBtn = TextView(this).apply {
            text = " _ "
            setTextColor(Color.LTGRAY)
            textSize = 13f
            setPadding(dp(8), dp(2), dp(8), dp(2))
            setOnClickListener {
                collapsed = !collapsed
                captionText.visibility = if (collapsed) View.GONE else View.VISIBLE
                text = if (collapsed) " + " else " _ "
            }
        }

        val closeBtn = TextView(this).apply {
            text = " X "
            setTextColor(Color.rgb(255, 138, 128))
            textSize = 13f
            setPadding(dp(8), dp(2), dp(4), dp(2))
            setOnClickListener { stopSelf() }
        }

        headerRow.addView(metaText)
        headerRow.addView(collapseBtn)
        headerRow.addView(closeBtn)
        container.addView(headerRow)
        container.addView(captionText)

        val params = WindowManager.LayoutParams(
            dp(310),
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(20)
            y = dp(120)
        }

        var initialX = 0
        var initialY = 0
        var initialTouchX = 0f
        var initialTouchY = 0f

        container.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x; initialY = params.y
                    initialTouchX = event.rawX; initialTouchY = event.rawY
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    params.x = initialX + (event.rawX - initialTouchX).toInt()
                    params.y = initialY + (event.rawY - initialTouchY).toInt()
                    windowManager.updateViewLayout(container, params)
                    true
                }
                else -> false
            }
        }

        rootView = container
        windowManager.addView(container, params)

        serviceScope.launch {
            LiveCaptionBus.caption.collect { state ->
                val ts = SubtitleFormatter.formatLrcTimestamp(state.timestampMs)
                metaText.text = "$ts · ${state.speakerBadge}"
                captionText.text = state.text
                // Speaker-tinted header + border so Voice 1 / Voice 2 / Other are distinct at a glance (Rule VC-14)
                val accent = runCatching { Color.parseColor(state.accentColorHex) }
                    .getOrDefault(Color.rgb(143, 184, 108))
                metaText.setTextColor(accent)
                cardBackground.setStroke(dp(2), accent)
            }
        }
    }

    override fun onDestroy() {
        LiveCaptionBus.setRunning(false)
        serviceScope.cancel()
        rootView?.let { runCatching { windowManager.removeView(it) } }
        rootView = null
        super.onDestroy()
    }
}
