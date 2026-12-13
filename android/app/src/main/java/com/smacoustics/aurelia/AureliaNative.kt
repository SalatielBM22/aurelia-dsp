// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer

data class ParamDescriptor(
    val index: Int,
    val name: String,
    val unit: String,
    val min: Float,
    val max: Float,
    val defaultValue: Float,
    val smooth: Boolean,
)

data class StageDescriptor(
    val index: Int,
    val name: String,
    val params: List<ParamDescriptor>,
)

data class ChainSnapshot(
    val order: List<Int>,
    val enabled: List<Boolean>,
    val postGainDb: Float,
    val levelerEnabled: Boolean,
    val limiterEnabled: Boolean,
    val ditherEnabled: Boolean,
    val values: List<List<Float>>,
)

data class TelemetrySnapshot(
    val limiterGrDb: Float = 0f,
    val compressorGainDb: List<Float> = listOf(0f, 0f, 0f),
    val levelerGainDb: Float = 0f,
    val momentaryLufs: Float = Float.NEGATIVE_INFINITY,
    val shortTermLufs: Float = Float.NEGATIVE_INFINITY,
    val integratedLufs: Float = Float.NEGATIVE_INFINITY,
    val peakLeftDb: Float = Float.NEGATIVE_INFINITY,
    val peakRightDb: Float = Float.NEGATIVE_INFINITY,
    val latencySamples: Int = 0,
    val sampleRateHz: Int = 0,
    val oboeBurstFrames: Int = 0,
    val oboeBufferFrames: Int = 0,
    val oboeXRuns: Int = 0,
    val underruns: Long = 0,
    val overruns: Long = 0,
    val driftDrops: Long = 0,
    val ringFillFrames: Long = 0,
) {
    val latencyMs: Float
        get() = if (sampleRateHz > 0) latencySamples * 1000f / sampleRateHz else 0f
}

/**
 * JNI bridge for `crates/aurelia-jni` (`libaurelia_jni.so`).
 * All session methods must be called from the single control thread, except [nativePushCapture]
 * which runs wait-free on [AudioCaptureThread] against an exclusively owned `captureHandle`.
 */
object AureliaNative {
    const val METERS_LEN = 14
    const val CAPTURE_STATS_LEN = 4

    init {
        System.loadLibrary("aurelia_jni")
    }

    @JvmStatic external fun nativeCreate(sampleRate: Double, burstFrames: Int, outHandle: LongArray): Int
    @JvmStatic external fun nativeTakeAudio(handle: Long, outAudio: LongArray): Int
    @JvmStatic external fun nativeReturnAudio(handle: Long, audioHandle: Long): Int
    @JvmStatic external fun nativeTakeCapture(handle: Long, outCapture: LongArray): Int
    @JvmStatic external fun nativePushCapture(captureHandle: Long, buffer: ByteBuffer, frames: Int): Int
    @JvmStatic external fun nativeReturnCapture(handle: Long, captureHandle: Long): Int
    @JvmStatic external fun nativeTryDestroy(handle: Long): Int
    @JvmStatic external fun nativeSetTestTone(handle: Long, enabled: Boolean): Int

    @JvmStatic external fun nativeSetStageEnabled(handle: Long, stageIndex: Int, enabled: Boolean): Int
    @JvmStatic external fun nativeMoveStage(handle: Long, fromIndex: Int, toIndex: Int): Int
    @JvmStatic external fun nativeSetParam(handle: Long, stageIndex: Int, paramIndex: Int, value: Float): Int
    @JvmStatic external fun nativeSetPostGainDb(handle: Long, gainDb: Float): Int
    @JvmStatic external fun nativeSetEqBands(
        handle: Long,
        enabled: IntArray,
        modes: IntArray,
        families: IntArray,
        orders: IntArray,
        freqsHz: DoubleArray,
        qs: DoubleArray,
        gainsDb: DoubleArray,
    ): Int
    @JvmStatic external fun nativeEvalEqMagnitude(handle: Long, freqsHz: FloatArray, outMag: FloatArray): Int
    @JvmStatic external fun nativeSetLeveler(
        handle: Long,
        enabled: Boolean,
        targetLufs: Float,
        maxBoostDb: Float,
    ): Int
    @JvmStatic external fun nativeResetLoudness(handle: Long): Int
    @JvmStatic external fun nativeSetLimiter(
        handle: Long,
        enabled: Boolean,
        ceilingDb: Float,
        releaseMs: Float,
        lookaheadMs: Float,
    ): Int
    @JvmStatic external fun nativeSetDither(handle: Long, enabled: Boolean, bits: Int, profileCode: Int): Int
    @JvmStatic external fun nativeLoadIrWavBytes(handle: Long, wavBytes: ByteArray): Int
    @JvmStatic external fun nativeLoadGraphicEq(handle: Long, text: String, irLen: Int): Int
    @JvmStatic external fun nativeClearIr(handle: Long): Int
    @JvmStatic external fun nativeLoadFaust(handle: Long, name: String, source: String): Int
    @JvmStatic external fun nativeClearFaust(handle: Long): Int
    @JvmStatic external fun nativeSetLiveParamByIndex(handle: Long, index: Int, value: Double): Int

    @JvmStatic external fun nativeExportPreset(handle: Long): String?
    @JvmStatic external fun nativeImportPreset(handle: Long, presetText: String): Int
    @JvmStatic external fun nativeReadMeters(handle: Long, outMeters: FloatArray): Int
    @JvmStatic external fun nativeReadCaptureStats(handle: Long, outStats: IntArray): Int
    @JvmStatic external fun nativeDescribeStages(): String
    @JvmStatic external fun nativeDescribeState(handle: Long): String?
    @JvmStatic external fun nativeDescribeFaustControls(handle: Long): String?
    @JvmStatic external fun nativeLastError(handle: Long): String?

    fun status(handle: Long, code: Int): AureliaStatus {
        if (code == 0) return AureliaStatus.Ok
        val detail = if (handle != 0L) nativeLastError(handle).orEmpty() else ""
        return AureliaStatus.fromCode(code, detail)
    }

    fun describeStages(): List<StageDescriptor> {
        val raw = nativeDescribeStages()
        val arr = JSONArray(raw)
        return List(arr.length()) { i ->
            val obj = arr.getJSONObject(i)
            val paramsArr = obj.getJSONArray("params")
            val params = List(paramsArr.length()) { j ->
                val p = paramsArr.getJSONObject(j)
                ParamDescriptor(
                    index = p.getInt("index"),
                    name = p.getString("name"),
                    unit = p.getString("unit"),
                    min = p.getDouble("min").toFloat(),
                    max = p.getDouble("max").toFloat(),
                    defaultValue = p.getDouble("default").toFloat(),
                    smooth = p.getBoolean("smooth"),
                )
            }
            StageDescriptor(
                index = obj.getInt("index"),
                name = obj.getString("name"),
                params = params,
            )
        }
    }

    fun describeState(handle: Long): ChainSnapshot? {
        val raw = nativeDescribeState(handle) ?: return null
        val obj = JSONObject(raw)
        val orderArr = obj.getJSONArray("order")
        val enabledArr = obj.getJSONArray("enabled")
        val valuesArr = obj.getJSONArray("values")
        return ChainSnapshot(
            order = List(orderArr.length()) { orderArr.getInt(it) },
            enabled = List(enabledArr.length()) { enabledArr.getBoolean(it) },
            postGainDb = obj.getDouble("postGainDb").toFloat(),
            levelerEnabled = obj.getBoolean("levelerEnabled"),
            limiterEnabled = obj.getBoolean("limiterEnabled"),
            ditherEnabled = obj.getBoolean("ditherEnabled"),
            values = List(valuesArr.length()) { i ->
                val inner = valuesArr.getJSONArray(i)
                List(inner.length()) { j -> inner.getDouble(j).toFloat() }
            },
        )
    }
}

/**
 * Native C++ Oboe audio stream wrapper (`libaurelia_oboe.so`).
 */
object OboeNative {
    init {
        System.loadLibrary("aurelia_jni")
        System.loadLibrary("aurelia_oboe")
    }

    @JvmStatic external fun nativeOpen(): Long
    @JvmStatic external fun nativeStart(oboeHandle: Long, audioHalfHandle: Long): Int
    @JvmStatic external fun nativeStopAndDestroy(oboeHandle: Long)
    @JvmStatic external fun nativeGetSampleRate(oboeHandle: Long): Int
    @JvmStatic external fun nativeGetFramesPerBurst(oboeHandle: Long): Int
    @JvmStatic external fun nativeGetBufferSizeInFrames(oboeHandle: Long): Int
    @JvmStatic external fun nativeSetBufferSizeInFrames(oboeHandle: Long, frames: Int): Int
    @JvmStatic external fun nativeGetXRunCount(oboeHandle: Long): Int
    @JvmStatic external fun nativeTuneBufferForXRuns(oboeHandle: Long): Int
    @JvmStatic external fun nativeConsumeRouteReset(oboeHandle: Long): Boolean
}
