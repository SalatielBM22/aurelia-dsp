// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Binder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.util.concurrent.Executors

data class ServiceUiState(
    val running: Boolean = false,
    val capturing: Boolean = false,
    val testToneEnabled: Boolean = false,
    val statusText: String = "Stopped",
    val irName: String = "None",
    val stages: List<StageDescriptor> = emptyList(),
    val chain: ChainSnapshot? = null,
    val telemetry: TelemetrySnapshot = TelemetrySnapshot(),
)

/**
 * Foreground audio DSP service owning the Oboe output stream, optional `MediaProjection`
 * playback capture thread, and the single-control-thread Rust `AureliaSession`.
 *
 * Teardown strictly obeys `docs/FFI_CONTRACT.md` §3:
 * 1. Stop `AudioCaptureThread` + `join()`, then `nativeReturnCapture`.
 * 2. Close Oboe stream (`nativeStopAndDestroy`), then `nativeReturnAudio`.
 * 3. `nativeTryDestroy` verifying status `0` (never ignoring `-104`).
 * 4. Stop `MediaProjection`.
 */
class AureliaForegroundService : Service() {

    inner class LocalBinder : Binder() {
        fun service(): AureliaForegroundService = this@AureliaForegroundService
    }

    private val binder = LocalBinder()
    private val controlExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "aurelia-control").apply { isDaemon = true }
    }
    private val controlDispatcher = controlExecutor.asCoroutineDispatcher()
    private val serviceScope = CoroutineScope(SupervisorJob() + controlDispatcher)

    private val _uiState = MutableStateFlow(ServiceUiState(stages = AureliaNative.describeStages()))
    val uiState: StateFlow<ServiceUiState> = _uiState.asStateFlow()

    private lateinit var coordinator: ControlCoordinator

    // Owned exclusively by controlDispatcher:
    private var sessionHandle: Long = 0L
    private var audioHandle: Long = 0L
    private var captureHandle: Long = 0L
    private var oboeHandle: Long = 0L
    private var captureThread: AudioCaptureThread? = null
    private var mediaProjection: MediaProjection? = null
    private var projectionCallback: MediaProjection.Callback? = null
    private var telemetryJob: Job? = null
    private var lastIrWavName: String = "None"
    private var lastIrWavBytes: ByteArray? = null
    private var cachedPreset: String? = null
    private var testToneDesired: Boolean = false

    private val metersBuf = FloatArray(AureliaNative.METERS_LEN)
    private val statsBuf = IntArray(AureliaNative.CAPTURE_STATS_LEN)

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        coordinator = ControlCoordinator(
            scope = serviceScope,
            controlDispatcher = controlDispatcher,
            handleProvider = { sessionHandle },
            onStatus = { label, status ->
                val msg = if (status.isOk) "$label applied" else "$label failed: ${status.summary()}"
                _uiState.update { it.copy(statusText = msg) }
            },
            onStateMutated = { publishChainSnapshot() },
        )
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START_CAPTURE -> {
                val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0)
                val data = getParcelableIntent(intent, EXTRA_RESULT_DATA)
                // Android 14+ requires startForeground(MEDIA_PROJECTION) BEFORE getMediaProjection().
                enterForeground(withMediaProjection = true)
                serviceScope.launch { startCaptureSession(resultCode, data) }
            }
            ACTION_START_TEST_TONE -> {
                enterForeground(withMediaProjection = false)
                serviceScope.launch { startTestToneOnlySession() }
            }
            ACTION_STOP -> {
                serviceScope.launch {
                    teardownAll(stopProjection = true)
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        runBlocking(controlDispatcher) {
            teardownAll(stopProjection = true)
        }
        serviceScope.cancel()
        controlDispatcher.close()
        controlExecutor.shutdownNow()
        super.onDestroy()
    }

    fun setTestTone(enabled: Boolean) {
        serviceScope.launch {
            testToneDesired = enabled
            if (sessionHandle == 0L && enabled) {
                enterForeground(withMediaProjection = false)
                startTestToneOnlySession()
                return@launch
            }
            if (sessionHandle != 0L) {
                val code = AureliaNative.nativeSetTestTone(sessionHandle, enabled)
                val status = AureliaNative.status(sessionHandle, code)
                _uiState.update {
                    it.copy(
                        testToneEnabled = enabled && status.isOk,
                        statusText = if (status.isOk) {
                            if (enabled) "440 Hz test tone active (-18 dBFS)" else "Test tone off"
                        } else {
                            "Test tone error: ${status.summary()}"
                        },
                    )
                }
            }
        }
    }

    fun setStageEnabled(stageIndex: Int, enabled: Boolean) {
        serviceScope.launch {
            val h = sessionHandle
            if (h == 0L) return@launch
            val status = AureliaNative.status(h, AureliaNative.nativeSetStageEnabled(h, stageIndex, enabled))
            if (!status.isOk) {
                _uiState.update { it.copy(statusText = "Stage toggle failed: ${status.summary()}") }
            }
            publishChainSnapshot()
        }
    }

    fun moveStage(fromIndex: Int, toIndex: Int) {
        serviceScope.launch {
            val h = sessionHandle
            if (h == 0L) return@launch
            val status = AureliaNative.status(h, AureliaNative.nativeMoveStage(h, fromIndex, toIndex))
            if (!status.isOk) {
                _uiState.update { it.copy(statusText = "Move failed: ${status.summary()}") }
            }
            publishChainSnapshot()
        }
    }

    fun setParam(stageIndex: Int, paramIndex: Int, value: Float) {
        coordinator.submitParam(stageIndex, paramIndex, value)
    }

    fun setPostGainDb(gainDb: Float) {
        coordinator.submitPostGainDb(gainDb)
    }

    fun loadIrWav(displayName: String, wavBytes: ByteArray) {
        serviceScope.launch {
            lastIrWavName = displayName
            lastIrWavBytes = wavBytes
            _uiState.update { it.copy(irName = displayName, statusText = "Loading IR (debounced 100 ms)...") }
            coordinator.submitHeavy(ControlCoordinator.HeavyOp.LoadIrWav(displayName, wavBytes))
        }
    }

    fun clearIr() {
        serviceScope.launch {
            lastIrWavName = "None"
            lastIrWavBytes = null
            val h = sessionHandle
            if (h != 0L) {
                val status = AureliaNative.status(h, AureliaNative.nativeClearIr(h))
                _uiState.update {
                    it.copy(
                        irName = "None",
                        statusText = if (status.isOk) "IR cleared" else "Clear IR failed: ${status.summary()}",
                    )
                }
            }
        }
    }

    fun exportPreset(onResult: (String?) -> Unit) {
        serviceScope.launch {
            val h = sessionHandle
            val text = if (h != 0L) AureliaNative.nativeExportPreset(h) else cachedPreset
            onResult(text)
        }
    }

    fun importPreset(presetText: String) {
        serviceScope.launch {
            cachedPreset = presetText
            val h = sessionHandle
            if (h == 0L) {
                _uiState.update { it.copy(statusText = "Preset queued for next start") }
                return@launch
            }
            val status = AureliaNative.status(h, AureliaNative.nativeImportPreset(h, presetText))
            _uiState.update {
                it.copy(
                    statusText = if (status.isOk) "Preset imported" else "Import failed: ${status.summary()}",
                )
            }
            publishChainSnapshot()
        }
    }

    fun stopEngine() {
        serviceScope.launch {
            teardownAll(stopProjection = true)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private suspend fun startTestToneOnlySession() {
        testToneDesired = true
        if (sessionHandle != 0L) {
            AureliaNative.nativeSetTestTone(sessionHandle, true)
            _uiState.update { it.copy(testToneEnabled = true, statusText = "440 Hz test tone active (-18 dBFS)") }
            return
        }
        teardownAll(stopProjection = false)
        if (openAndStartPipeline(withCapture = false)) {
            AureliaNative.nativeSetTestTone(sessionHandle, true)
            _uiState.update { it.copy(testToneEnabled = true, statusText = "440 Hz test tone active (-18 dBFS)") }
        }
    }

    private suspend fun startCaptureSession(resultCode: Int, data: Intent?) {
        teardownAll(stopProjection = true)
        if (data == null) {
            _uiState.update { it.copy(statusText = "MediaProjection consent missing") }
            return
        }
        val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = try {
            mgr.getMediaProjection(resultCode, data)
        } catch (e: Exception) {
            Log.e(TAG, "getMediaProjection failed", e)
            _uiState.update { it.copy(statusText = "MediaProjection error: ${e.message}") }
            return
        }
        if (projection == null) {
            _uiState.update { it.copy(statusText = "MediaProjection returned null") }
            return
        }
        val callback = object : MediaProjection.Callback() {
            override fun onStop() {
                Log.i(TAG, "MediaProjection stopped by system or user; tearing down engine")
                stopEngine()
            }
        }
        projection.registerCallback(callback, Handler(Looper.getMainLooper()))
        projectionCallback = callback
        mediaProjection = projection
        openAndStartPipeline(withCapture = true)
    }

    private fun openAndStartPipeline(withCapture: Boolean): Boolean {
        val oboe = OboeNative.nativeOpen()
        if (oboe == 0L) {
            _uiState.update { it.copy(statusText = "Failed to open Oboe output stream") }
            return false
        }
        oboeHandle = oboe
        val sampleRate = OboeNative.nativeGetSampleRate(oboe).coerceAtLeast(8_000)
        val burstFrames = OboeNative.nativeGetFramesPerBurst(oboe).coerceAtLeast(64)

        val outHandle = LongArray(1)
        val createCode = AureliaNative.nativeCreate(sampleRate.toDouble(), burstFrames, outHandle)
        if (createCode != 0 || outHandle[0] == 0L) {
            val st = AureliaStatus.fromCode(createCode)
            OboeNative.nativeStopAndDestroy(oboe)
            oboeHandle = 0L
            _uiState.update { it.copy(statusText = "Session create failed: ${st.summary()}") }
            return false
        }
        sessionHandle = outHandle[0]

        cachedPreset?.let { preset ->
            val imp = AureliaNative.nativeImportPreset(sessionHandle, preset)
            if (imp != 0) Log.w(TAG, "Preset restore returned $imp")
        }
        lastIrWavBytes?.let { wav ->
            val irCode = AureliaNative.nativeLoadIrWavBytes(sessionHandle, wav)
            if (irCode != 0) Log.w(TAG, "IR reload at $sampleRate Hz returned $irCode")
        }
        if (testToneDesired) {
            AureliaNative.nativeSetTestTone(sessionHandle, true)
        }

        val outAudio = LongArray(1)
        val takeAudioCode = AureliaNative.nativeTakeAudio(sessionHandle, outAudio)
        if (takeAudioCode != 0 || outAudio[0] == 0L) {
            teardownAll(stopProjection = false)
            _uiState.update { it.copy(statusText = "takeAudio failed: ${AureliaStatus.fromCode(takeAudioCode).summary()}") }
            return false
        }
        audioHandle = outAudio[0]

        val startCode = OboeNative.nativeStart(oboeHandle, audioHandle)
        if (startCode != 0) {
            teardownAll(stopProjection = false)
            _uiState.update { it.copy(statusText = "Oboe start failed: $startCode") }
            return false
        }

        var capturing = false
        val projection = mediaProjection
        if (withCapture && projection != null) {
            val outCap = LongArray(1)
            val takeCapCode = AureliaNative.nativeTakeCapture(sessionHandle, outCap)
            if (takeCapCode == 0 && outCap[0] != 0L) {
                captureHandle = outCap[0]
                val thread = AudioCaptureThread(projection, sampleRate, burstFrames, captureHandle)
                if (thread.startCapture()) {
                    captureThread = thread
                    capturing = true
                } else {
                    val ret = AureliaNative.nativeReturnCapture(sessionHandle, captureHandle)
                    if (ret != 0) Log.e(TAG, "returnCapture after failed start returned $ret")
                    captureHandle = 0L
                }
            }
        }

        coordinator.start()
        startTelemetryLoop()
        publishChainSnapshot()
        _uiState.update {
            it.copy(
                running = true,
                capturing = capturing,
                testToneEnabled = testToneDesired,
                irName = lastIrWavName,
                statusText = if (capturing) {
                    "Capturing @ $sampleRate Hz (burst $burstFrames)"
                } else {
                    "Playback @ $sampleRate Hz (burst $burstFrames)"
                },
            )
        }
        return true
    }

    private fun startTelemetryLoop() {
        telemetryJob?.cancel()
        telemetryJob = serviceScope.launch {
            while (isActive) {
                val h = sessionHandle
                val oboe = oboeHandle
                if (h != 0L && oboe != 0L) {
                    if (OboeNative.nativeConsumeRouteReset(oboe)) {
                        rebuildForRouteChange()
                    } else {
                        val bufSize = OboeNative.nativeTuneBufferForXRuns(oboe)
                        val xruns = OboeNative.nativeGetXRunCount(oboe)
                        val burst = OboeNative.nativeGetFramesPerBurst(oboe)
                        if (AureliaNative.nativeReadMeters(h, metersBuf) == 0 &&
                            AureliaNative.nativeReadCaptureStats(h, statsBuf) == 0
                        ) {
                            _uiState.update { state ->
                                state.copy(
                                    telemetry = TelemetrySnapshot(
                                        limiterGrDb = metersBuf[0],
                                        compressorGainDb = listOf(metersBuf[1], metersBuf[2], metersBuf[3]),
                                        levelerGainDb = metersBuf[4],
                                        momentaryLufs = metersBuf[5],
                                        shortTermLufs = metersBuf[6],
                                        integratedLufs = metersBuf[7],
                                        peakLeftDb = metersBuf[8],
                                        peakRightDb = metersBuf[9],
                                        latencySamples = metersBuf[10].toInt(),
                                        sampleRateHz = metersBuf[11].toInt(),
                                        oboeBurstFrames = burst,
                                        oboeBufferFrames = bufSize,
                                        oboeXRuns = xruns,
                                        underruns = statsBuf[0].toUInt().toLong(),
                                        overruns = statsBuf[1].toUInt().toLong(),
                                        driftDrops = statsBuf[2].toUInt().toLong(),
                                        ringFillFrames = statsBuf[3].toUInt().toLong(),
                                    ),
                                )
                            }
                        }
                    }
                }
                delay(TELEMETRY_PERIOD_MS)
            }
        }
    }

    private fun rebuildForRouteChange() {
        Log.i(TAG, "Rebuilding session after Oboe audio route/rate change")
        val hadCapture = mediaProjection != null && captureThread != null
        if (sessionHandle != 0L) {
            cachedPreset = AureliaNative.nativeExportPreset(sessionHandle)
        }
        teardownAll(stopProjection = false)
        openAndStartPipeline(withCapture = hadCapture)
    }

    private fun teardownAll(stopProjection: Boolean) {
        telemetryJob?.cancel()
        telemetryJob = null
        if (::coordinator.isInitialized) {
            coordinator.stop()
        }

        // 1. Stop capture thread and join BEFORE returning capture half.
        val captureStopped = captureThread?.stopAndJoin() ?: true
        if (captureStopped) {
            captureThread = null
            if (sessionHandle != 0L && captureHandle != 0L) {
                val retCap = AureliaNative.nativeReturnCapture(sessionHandle, captureHandle)
                if (retCap != 0) {
                    Log.e(TAG, "nativeReturnCapture returned $retCap")
                }
                captureHandle = 0L
            }
        } else {
            Log.e(
                TAG,
                "AudioCaptureThread still alive after join timeout; keeping captureHandle lent so tryDestroy refuses (-104)",
            )
        }

        // 2. Stop & close Oboe BEFORE returning audio half.
        if (oboeHandle != 0L) {
            OboeNative.nativeStopAndDestroy(oboeHandle)
            oboeHandle = 0L
        }
        if (sessionHandle != 0L && audioHandle != 0L) {
            val retAudio = AureliaNative.nativeReturnAudio(sessionHandle, audioHandle)
            if (retAudio != 0) {
                Log.e(TAG, "nativeReturnAudio returned $retAudio")
            }
            audioHandle = 0L
        }

        // 3. Destroy session verifying status 0 (never ignore -104).
        if (sessionHandle != 0L) {
            cachedPreset = AureliaNative.nativeExportPreset(sessionHandle) ?: cachedPreset
            val destroyCode = AureliaNative.nativeTryDestroy(sessionHandle)
            if (destroyCode != 0) {
                Log.e(TAG, "nativeTryDestroy refused teardown with code $destroyCode (handle kept alive)")
            } else {
                sessionHandle = 0L
            }
        }

        // 4. Unregister callback and stop MediaProjection when fully stopping.
        if (stopProjection) {
            val projection = mediaProjection
            val callback = projectionCallback
            projectionCallback = null
            mediaProjection = null
            if (projection != null && callback != null) {
                runCatching { projection.unregisterCallback(callback) }
            }
            runCatching { projection?.stop() }
            testToneDesired = false
        }

        _uiState.update {
            it.copy(
                running = false,
                capturing = false,
                testToneEnabled = if (stopProjection) false else it.testToneEnabled,
                statusText = "Stopped",
                telemetry = TelemetrySnapshot(),
            )
        }
    }

    private fun publishChainSnapshot() {
        val h = sessionHandle
        if (h == 0L) return
        val snap = AureliaNative.describeState(h) ?: return
        _uiState.update { it.copy(chain = snap) }
    }

    private fun createNotificationChannel() {
        val mgr = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "AureliaDSP Engine",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Active low-latency AureliaDSP audio processing"
        }
        mgr.createNotificationChannel(channel)
    }

    private fun enterForeground(withMediaProjection: Boolean) {
        val openApp = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val notification: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_silent_mode_off)
            .setContentTitle("AureliaDSP")
            .setContentText(
                if (withMediaProjection) "AudioPlaybackCapture + Oboe active" else "440 Hz diagnostic engine active",
            )
            .setOngoing(true)
            .setContentIntent(openApp)
            .build()

        val fgsType = if (withMediaProjection) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION or
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
        } else {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
        }
        startForeground(NOTIFICATION_ID, notification, fgsType)
    }

    @Suppress("DEPRECATION")
    private fun getParcelableIntent(intent: Intent, key: String): Intent? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(key, Intent::class.java)
        } else {
            intent.getParcelableExtra(key)
        }

    companion object {
        private const val TAG = "AureliaService"
        private const val CHANNEL_ID = "aurelia_dsp_engine"
        private const val NOTIFICATION_ID = 1001
        private const val TELEMETRY_PERIOD_MS = 50L // ~20 Hz

        const val ACTION_START_CAPTURE = "com.smacoustics.aurelia.ACTION_START_CAPTURE"
        const val ACTION_START_TEST_TONE = "com.smacoustics.aurelia.ACTION_START_TEST_TONE"
        const val ACTION_STOP = "com.smacoustics.aurelia.ACTION_STOP"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
    }
}
