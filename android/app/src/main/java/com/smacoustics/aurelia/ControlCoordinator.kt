// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.ConcurrentHashMap

/**
 * Coordinates control-plane traffic onto the single control thread while protecting the engine
 * from redundant bursts:
 *
 * - **Fast scalar controls** (`Param`, `PostGain`, `LiveParamByIndex`): latest-wins coalescing
 *   via a conflated wake signal so rapid slider drags never overflow the 256-entry command ring.
 * - **Heavy IR / FIR / Faust operations** (`LoadIrWavBytes`, `LoadGraphicEq`, `LoadFaust`):
 *   debounced by ~100 ms ([HEAVY_DEBOUNCE_MS]) with `collectLatest` on [Dispatchers.Default]
 *   before applying on the control thread, matching the kernel crossfade window (~50 ms + IR delay).
 */
@OptIn(FlowPreview::class)
class ControlCoordinator(
    private val scope: CoroutineScope,
    private val controlDispatcher: CoroutineDispatcher,
    private val handleProvider: () -> Long,
    private val onStatus: (String, AureliaStatus) -> Unit,
    private val onStateMutated: () -> Unit,
) {
    private sealed interface ScalarKey {
        data class StageParam(val stageIndex: Int, val paramIndex: Int) : ScalarKey
        data object PostGainDb : ScalarKey
        data class LiveParam(val index: Int) : ScalarKey
    }

    sealed interface HeavyOp {
        class LoadIrWav(val displayName: String, val bytes: ByteArray) : HeavyOp
        data class LoadGraphicEq(val text: String, val irLen: Int = 4096) : HeavyOp
        data class LoadFaust(val name: String, val source: String) : HeavyOp
    }

    private val pendingScalars = ConcurrentHashMap<ScalarKey, Double>()
    private val scalarSignal = Channel<Unit>(Channel.CONFLATED)
    private val heavyOps = MutableSharedFlow<HeavyOp>(
        replay = 0,
        extraBufferCapacity = 1,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )

    private var scalarJob: Job? = null
    private var heavyJob: Job? = null

    fun start() {
        stop()
        scalarJob = scope.launch(controlDispatcher) {
            for (unused in scalarSignal) {
                drainPendingScalars()
            }
        }
        heavyJob = scope.launch {
            heavyOps
                .debounce(HEAVY_DEBOUNCE_MS)
                .flowOn(Dispatchers.Default)
                .collectLatest { op ->
                    withContext(controlDispatcher) {
                        executeHeavyOp(op)
                    }
                }
        }
    }

    fun stop() {
        scalarJob?.cancel()
        scalarJob = null
        heavyJob?.cancel()
        heavyJob = null
        pendingScalars.clear()
    }

    fun submitParam(stageIndex: Int, paramIndex: Int, value: Float) {
        pendingScalars[ScalarKey.StageParam(stageIndex, paramIndex)] = value.toDouble()
        scalarSignal.trySend(Unit)
    }

    fun submitPostGainDb(gainDb: Float) {
        pendingScalars[ScalarKey.PostGainDb] = gainDb.toDouble()
        scalarSignal.trySend(Unit)
    }

    fun submitLiveParam(index: Int, value: Double) {
        pendingScalars[ScalarKey.LiveParam(index)] = value
        scalarSignal.trySend(Unit)
    }

    fun submitHeavy(op: HeavyOp) {
        heavyOps.tryEmit(op)
    }

    private fun drainPendingScalars() {
        val handle = handleProvider()
        if (handle == 0L) {
            pendingScalars.clear()
            return
        }
        val keys = pendingScalars.keys.toList()
        var mutated = false
        for (key in keys) {
            val value = pendingScalars.remove(key) ?: continue
            val code = when (key) {
                is ScalarKey.StageParam ->
                    AureliaNative.nativeSetParam(handle, key.stageIndex, key.paramIndex, value.toFloat())
                ScalarKey.PostGainDb ->
                    AureliaNative.nativeSetPostGainDb(handle, value.toFloat())
                is ScalarKey.LiveParam ->
                    AureliaNative.nativeSetLiveParamByIndex(handle, key.index, value)
            }
            val status = AureliaNative.status(handle, code)
            if (!status.isOk) {
                onStatus("scalar", status)
            } else {
                mutated = true
            }
        }
        if (mutated) {
            onStateMutated()
        }
    }

    private fun executeHeavyOp(op: HeavyOp) {
        val handle = handleProvider()
        if (handle == 0L) return
        val (label, code) = when (op) {
            is HeavyOp.LoadIrWav ->
                "IR ${op.displayName}" to AureliaNative.nativeLoadIrWavBytes(handle, op.bytes)
            is HeavyOp.LoadGraphicEq ->
                "GraphicEQ" to AureliaNative.nativeLoadGraphicEq(handle, op.text, op.irLen)
            is HeavyOp.LoadFaust ->
                "Faust ${op.name}" to AureliaNative.nativeLoadFaust(handle, op.name, op.source)
        }
        val status = AureliaNative.status(handle, code)
        onStatus(label, status)
        if (status.isOk) {
            onStateMutated()
        }
    }

    companion object {
        const val HEAVY_DEBOUNCE_MS = 100L
    }
}
