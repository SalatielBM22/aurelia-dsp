// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Lightweight diagnostic UI for AureliaDSP Phase 5:
 * - Start/Stop AudioPlaybackCapture (MediaProjection) + 1-tap 440 Hz test tone
 * - Dynamic 9-stage strip built from `AureliaNative.describeStages()` (toggle + reorder)
 * - Dynamic parameter sliders for the selected stage + Compressor transform/granularity selectors + Post Gain
 * - WAV IR loader (`OpenDocument`) and `ChainState` preset export/import
 * - ~20 Hz `StateFlow` telemetry panel
 */
class MainActivity : AppCompatActivity() {

    private var service: AureliaForegroundService? = null
    private var serviceCollectJob: Job? = null
    private var bound = false

    private var stages: List<StageDescriptor> = emptyList()
    private var selectedStageIndex: Int = 0
    private var latestState: ServiceUiState = ServiceUiState()
    private var renderedOrder: List<Int> = emptyList()
    private var renderedEnabled: List<Boolean> = emptyList()
    private var renderedRunning: Boolean = false
    private var renderedSelectedStage: Int = -1
    private var renderedStageValues: List<Float> = emptyList()
    private val activeParamSeekBars = mutableListOf<SeekBar>()
    private var suppressToneToggle = false
    private var suppressPostGainSeek = false

    private lateinit var statusView: TextView
    private lateinit var telemetryView: TextView
    private lateinit var captureBtn: Button
    private lateinit var toneSwitch: Switch
    private lateinit var postGainLabel: TextView
    private lateinit var postGainSeek: SeekBar
    private lateinit var stageListContainer: LinearLayout
    private lateinit var selectedStageTitle: TextView
    private lateinit var paramContainer: LinearLayout
    private lateinit var irLabel: TextView

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { granted ->
            if (granted[Manifest.permission.RECORD_AUDIO] == true || hasRecordAudioPermission()) {
                launchMediaProjectionPrompt()
            } else {
                toast("RECORD_AUDIO permission is required for AudioPlaybackCapture")
            }
        }

    private val projectionLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == Activity.RESULT_OK && result.data != null) {
                val intent = Intent(this, AureliaForegroundService::class.java).apply {
                    action = AureliaForegroundService.ACTION_START_CAPTURE
                    putExtra(AureliaForegroundService.EXTRA_RESULT_CODE, result.resultCode)
                    putExtra(AureliaForegroundService.EXTRA_RESULT_DATA, result.data)
                }
                ContextCompat.startForegroundService(this, intent)
                bindToService()
            } else {
                toast("MediaProjection consent denied")
            }
        }

    private val irDocumentLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) loadIrFromUri(uri)
        }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val svc = (binder as? AureliaForegroundService.LocalBinder)?.service() ?: return
            service = svc
            bound = true
            observeService(svc)
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            serviceCollectJob?.cancel()
            service = null
            bound = false
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        stages = AureliaNative.describeStages()
        setContentView(buildUi())
        bindToService()
    }

    override fun onDestroy() {
        serviceCollectJob?.cancel()
        if (bound) {
            runCatching { unbindService(connection) }
            bound = false
        }
        super.onDestroy()
    }

    private fun bindToService() {
        val intent = Intent(this, AureliaForegroundService::class.java)
        bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    private fun observeService(svc: AureliaForegroundService) {
        serviceCollectJob?.cancel()
        serviceCollectJob = lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                svc.uiState.collect { state -> renderState(state) }
            }
        }
    }

    private fun buildUi(): ScrollView {
        val pad = dp(12)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, dp(24), pad, dp(32))
            setBackgroundColor(Color.parseColor("#111318"))
        }

        root.addView(
            TextView(this).apply {
                text = "AureliaDSP — Phase 5 Diagnostic"
                textSize = 20f
                setTypeface(Typeface.DEFAULT_BOLD)
                setTextColor(Color.parseColor("#E6EAF2"))
            },
        )

        statusView = TextView(this).apply {
            text = "Stopped"
            textSize = 13f
            setTextColor(Color.parseColor("#8AB4F8"))
            setPadding(0, dp(4), 0, dp(10))
        }
        root.addView(statusView)

        // Primary transport controls
        val transportRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        captureBtn = Button(this).apply {
            text = "Start Capture"
            setOnClickListener {
                if (latestState.running) {
                    service?.stopEngine()
                } else {
                    requestCapturePermissionsAndStart()
                }
            }
        }
        transportRow.addView(captureBtn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

        toneSwitch = Switch(this).apply {
            text = "440 Hz Tone "
            setTextColor(Color.parseColor("#E6EAF2"))
            setPadding(dp(12), 0, 0, 0)
            setOnCheckedChangeListener { _, isChecked ->
                if (suppressToneToggle) return@setOnCheckedChangeListener
                if (isChecked && !latestState.running) {
                    val intent = Intent(this@MainActivity, AureliaForegroundService::class.java).apply {
                        action = AureliaForegroundService.ACTION_START_TEST_TONE
                    }
                    ContextCompat.startForegroundService(this@MainActivity, intent)
                    bindToService()
                } else {
                    service?.setTestTone(isChecked)
                }
            }
        }
        transportRow.addView(toneSwitch)
        root.addView(transportRow)

        // Telemetry card (~20 Hz)
        telemetryView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11.5f
            setTextColor(Color.parseColor("#B8F2C6"))
            setBackgroundColor(Color.parseColor("#1A1F29"))
            setPadding(dp(10), dp(8), dp(10), dp(8))
            text = "Telemetry idle"
        }
        root.addView(
            telemetryView,
            LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(10) },
        )

        // Post Gain slider
        postGainLabel = sectionLabel("Post Gain: 0.0 dB")
        root.addView(postGainLabel)
        postGainSeek = SeekBar(this).apply {
            max = 360 // -24.0 .. +12.0 dB in 0.1 dB steps
            progress = 240
            setOnSeekBarChangeListener(
                simpleSeekListener { p ->
                    val db = (p - 240) / 10f
                    postGainLabel.text = String.format(Locale.US, "Post Gain: %+.1f dB", db)
                    if (!suppressPostGainSeek) {
                        service?.setPostGainDb(db)
                    }
                },
            )
        }
        root.addView(postGainSeek)

        // Convolver IR + Preset row
        irLabel = sectionLabel("Convolver IR: None")
        root.addView(irLabel)
        val ioRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        ioRow.addView(
            Button(this).apply {
                text = "Load WAV IR"
                setOnClickListener { irDocumentLauncher.launch(arrayOf("audio/wav", "audio/x-wav", "audio/*", "*/*")) }
            },
            LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f),
        )
        ioRow.addView(
            Button(this).apply {
                text = "Clear IR"
                setOnClickListener { service?.clearIr() }
            },
            LinearLayout.LayoutParams(0, WRAP_CONTENT, 0.8f),
        )
        ioRow.addView(
            Button(this).apply {
                text = "Presets"
                setOnClickListener { showPresetDialog() }
            },
            LinearLayout.LayoutParams(0, WRAP_CONTENT, 0.9f),
        )
        root.addView(ioRow)

        // Dynamic 9-stage strip
        root.addView(sectionLabel("Signal Chain (tap stage to edit controls; ↑/↓ to reorder)"))
        stageListContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(stageListContainer)

        // Selected stage controls
        selectedStageTitle = sectionLabel("Stage Controls")
        root.addView(selectedStageTitle)
        paramContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#1A1F29"))
            setPadding(dp(10), dp(8), dp(10), dp(8))
        }
        root.addView(paramContainer)

        return ScrollView(this).apply { addView(root) }
    }

    private fun renderState(state: ServiceUiState) {
        latestState = state
        if (state.stages.isNotEmpty()) {
            stages = state.stages
        }
        statusView.text = state.statusText
        captureBtn.text = if (state.running) "Stop Engine" else "Start Capture"
        irLabel.text = "Convolver IR: ${state.irName}"

        suppressToneToggle = true
        if (toneSwitch.isChecked != state.testToneEnabled) {
            toneSwitch.isChecked = state.testToneEnabled
        }
        suppressToneToggle = false

        val t = state.telemetry
        telemetryView.text = String.format(
            Locale.US,
            "Peak L/R: %s / %s dBFS | LimGR: %5.2f dB\n" +
                "LUFS M/S/I: %s / %s / %s\n" +
                "Rate: %d Hz | Latency: %d smp (%.2f ms)\n" +
                "Oboe burst/buf/XRuns: %d / %d / %d\n" +
                "Ring fill: %d | U/O/D: %d / %d / %d",
            fmtDb(t.peakLeftDb),
            fmtDb(t.peakRightDb),
            t.limiterGrDb,
            fmtDb(t.momentaryLufs),
            fmtDb(t.shortTermLufs),
            fmtDb(t.integratedLufs),
            t.sampleRateHz,
            t.latencySamples,
            t.latencyMs,
            t.oboeBurstFrames,
            t.oboeBufferFrames,
            t.oboeXRuns,
            t.ringFillFrames,
            t.underruns,
            t.overruns,
            t.driftDrops,
        )

        val chain = state.chain
        val order = chain?.order ?: stages.map { it.index }
        val enabled = chain?.enabled ?: List(stages.size) { false }
        if (chain != null) {
            val targetProgress = ((chain.postGainDb.coerceIn(-24f, 12f) + 24f) * 10f).roundToInt()
            if (!postGainSeek.isPressed && postGainSeek.progress != targetProgress) {
                suppressPostGainSeek = true
                postGainSeek.progress = targetProgress
                postGainLabel.text = String.format(Locale.US, "Post Gain: %+.1f dB", chain.postGainDb)
                suppressPostGainSeek = false
            }
        }

        if (order != renderedOrder ||
            enabled != renderedEnabled ||
            selectedStageIndex != renderedSelectedStage ||
            state.running != renderedRunning
        ) {
            renderedOrder = order
            renderedEnabled = enabled
            renderedRunning = state.running
            rebuildStageStrip(order, enabled)
        }

        val stageValues = chain?.values?.getOrNull(selectedStageIndex) ?: emptyList()
        val stageChanged = selectedStageIndex != renderedSelectedStage
        val valuesChanged = stageValues != renderedStageValues
        val anySeekPressed = activeParamSeekBars.any { it.isPressed }
        if (stageChanged || (valuesChanged && !anySeekPressed)) {
            renderedSelectedStage = selectedStageIndex
            renderedStageValues = stageValues
            rebuildParamPanel(chain)
        }
    }

    private fun rebuildStageStrip(order: List<Int>, enabled: List<Boolean>) {
        stageListContainer.removeAllViews()
        val byIndex = stages.associateBy { it.index }
        order.forEachIndexed { position, stageIdx ->
            val desc = byIndex[stageIdx] ?: return@forEachIndexed
            val isSelected = stageIdx == selectedStageIndex
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(8), dp(4), dp(8), dp(4))
                setBackgroundColor(
                    Color.parseColor(if (isSelected) "#26334A" else "#171B24"),
                )
            }

            val nameTv = TextView(this).apply {
                text = "${position + 1}. ${desc.name}"
                textSize = 14f
                setTextColor(Color.parseColor(if (isSelected) "#8AB4F8" else "#E6EAF2"))
                setOnClickListener {
                    selectedStageIndex = stageIdx
                    renderedSelectedStage = -1
                    renderState(latestState)
                }
            }
            row.addView(nameTv, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

            val upBtn = Button(this).apply {
                text = "↑"
                isEnabled = position > 0 && latestState.running
                setOnClickListener { service?.moveStage(position, position - 1) }
            }
            val downBtn = Button(this).apply {
                text = "↓"
                isEnabled = position < order.lastIndex && latestState.running
                setOnClickListener { service?.moveStage(position, position + 1) }
            }
            val toggle = Switch(this).apply {
                isChecked = enabled.getOrElse(stageIdx) { false }
                isEnabled = latestState.running
                setOnCheckedChangeListener { _, on ->
                    service?.setStageEnabled(stageIdx, on)
                }
            }

            row.addView(upBtn, LinearLayout.LayoutParams(dp(44), dp(36)))
            row.addView(downBtn, LinearLayout.LayoutParams(dp(44), dp(36)))
            row.addView(toggle)
            stageListContainer.addView(
                row,
                LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(4) },
            )
        }
    }

    private fun rebuildParamPanel(chain: ChainSnapshot?) {
        paramContainer.removeAllViews()
        activeParamSeekBars.clear()
        val stage = stages.firstOrNull { it.index == selectedStageIndex } ?: return
        selectedStageTitle.text = "${stage.name} Controls"
        if (stage.params.isEmpty()) {
            paramContainer.addView(
                TextView(this).apply {
                    text = if (stage.name == "Convolver") {
                        "Use Load WAV IR / Clear IR above."
                    } else {
                        "No scalar parameters for ${stage.name}."
                    }
                    setTextColor(Color.parseColor("#9AA4B2"))
                },
            )
            return
        }

        val currentValues = chain?.values?.getOrNull(stage.index)
        for (p in stage.params) {
            val current = currentValues?.getOrNull(p.index) ?: p.defaultValue
            if (stage.name == "Compressor" && p.name == "transform") {
                addDiscreteSelector(
                    title = "Compressor transform",
                    labels = listOf("Time LR4", "Tight WOLA", "Pseudo-MR", "Dual-Res"),
                    selectedIndex = current.roundToInt().coerceIn(0, 3),
                ) { chosen ->
                    service?.setParam(stage.index, p.index, chosen.toFloat())
                }
                continue
            }
            if (stage.name == "Compressor" && p.name == "granularity") {
                addDiscreteSelector(
                    title = "Spectral granularity (base @ 48 kHz)",
                    labels = listOf("512", "1024", "2048", "4096"),
                    selectedIndex = current.roundToInt().coerceIn(0, 3),
                ) { chosen ->
                    service?.setParam(stage.index, p.index, chosen.toFloat())
                }
                continue
            }

            val label = TextView(this).apply {
                text = formatParam(p, current)
                textSize = 12.5f
                setTextColor(Color.parseColor("#D5DCE8"))
            }
            val steps = 1000
            val span = (p.max - p.min).takeIf { it > 0f } ?: 1f
            val seek = SeekBar(this).apply {
                max = steps
                progress = (((current - p.min) / span).coerceIn(0f, 1f) * steps).roundToInt()
                setOnSeekBarChangeListener(
                    simpleSeekListener { prog ->
                        val v = p.min + (prog.toFloat() / steps) * span
                        label.text = formatParam(p, v)
                        service?.setParam(stage.index, p.index, v)
                    },
                )
            }
            paramContainer.addView(label)
            paramContainer.addView(seek)
            activeParamSeekBars.add(seek)
        }
    }

    private fun requestCapturePermissionsAndStart() {
        val needed = mutableListOf<String>()
        if (!hasRecordAudioPermission()) {
            needed += Manifest.permission.RECORD_AUDIO
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            needed += Manifest.permission.POST_NOTIFICATIONS
        }
        if (needed.isNotEmpty()) {
            permissionLauncher.launch(needed.toTypedArray())
        } else {
            launchMediaProjectionPrompt()
        }
    }

    private fun hasRecordAudioPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun launchMediaProjectionPrompt() {
        val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projectionLauncher.launch(mgr.createScreenCaptureIntent())
    }

    private fun loadIrFromUri(uri: Uri) {
        val name = queryDisplayName(uri) ?: "impulse.wav"
        val bytes = try {
            contentResolver.openInputStream(uri)?.use { it.readBytes() }
        } catch (e: Exception) {
            toast("Failed to read WAV: ${e.message}")
            return
        }
        if (bytes == null || bytes.isEmpty()) {
            toast("Selected file is empty")
            return
        }
        service?.loadIrWav(name, bytes)
    }

    private fun queryDisplayName(uri: Uri): String? =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    private fun showPresetDialog() {
        val svc = service
        if (svc == null) {
            toast("Service not connected yet")
            return
        }
        svc.exportPreset { exported ->
            runOnUiThread {
                val input = EditText(this).apply {
                    setText(exported.orEmpty())
                    typeface = Typeface.MONOSPACE
                    textSize = 11f
                    minLines = 10
                    maxLines = 18
                }
                AlertDialog.Builder(this)
                    .setTitle("ChainState Preset")
                    .setView(input)
                    .setPositiveButton("Import") { _, _ ->
                        svc.importPreset(input.text.toString())
                    }
                    .setNeutralButton("Copy") { _, _ ->
                        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        cm.setPrimaryClip(ClipData.newPlainText("AureliaDSP Preset", input.text.toString()))
                        toast("Preset copied to clipboard")
                    }
                    .setNegativeButton("Close", null)
                    .show()
            }
        }
    }

    private fun fmtDb(value: Float): String =
        if (value.isFinite()) String.format(Locale.US, "%6.1f", value) else "  -inf"

    private fun addDiscreteSelector(
        title: String,
        labels: List<String>,
        selectedIndex: Int,
        onSelected: (Int) -> Unit,
    ) {
        paramContainer.addView(
            TextView(this).apply {
                text = title
                textSize = 12.5f
                setTextColor(Color.parseColor("#D5DCE8"))
                setPadding(0, dp(6), 0, dp(4))
            },
        )
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val buttons = mutableListOf<Button>()
        fun styleButtons(active: Int) {
            buttons.forEachIndexed { idx, btn ->
                btn.setBackgroundColor(
                    Color.parseColor(if (idx == active) "#2E7CF6" else "#222938"),
                )
                btn.setTextColor(Color.parseColor(if (idx == active) "#FFFFFF" else "#B8C2D4"))
            }
        }
        labels.forEachIndexed { idx, label ->
            val btn = Button(this).apply {
                text = label
                textSize = 11f
                isAllCaps = false
                setPadding(dp(4), dp(4), dp(4), dp(4))
                setOnClickListener {
                    styleButtons(idx)
                    onSelected(idx)
                }
            }
            buttons += btn
            row.addView(
                btn,
                LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply {
                    if (idx > 0) marginStart = dp(4)
                },
            )
        }
        styleButtons(selectedIndex)
        paramContainer.addView(
            row,
            LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(6) },
        )
    }

    private fun formatParam(p: ParamDescriptor, value: Float): String {
        if (p.name == "time constant" && value <= 0.05f) {
            return String.format(Locale.US, "%s: %.2f ms (Instant Peak)", p.name, value)
        }
        val unitSuffix = if (p.unit.isEmpty()) "" else " ${p.unit}"
        return String.format(Locale.US, "%s: %.2f%s", p.name, value, unitSuffix)
    }

    private fun sectionLabel(title: String): TextView = TextView(this).apply {
        text = title
        textSize = 13.5f
        setTypeface(Typeface.DEFAULT_BOLD)
        setTextColor(Color.parseColor("#9AA4B2"))
        setPadding(0, dp(12), 0, dp(4))
    }

    private fun simpleSeekListener(onChanged: (Int) -> Unit): SeekBar.OnSeekBarChangeListener =
        object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) onChanged(progress)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
        }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}
