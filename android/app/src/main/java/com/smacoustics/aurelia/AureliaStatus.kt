// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

/**
 * Contract status codes mirroring `docs/FFI_CONTRACT.md` §1 verbatim.
 */
sealed class AureliaStatus(val code: Int, val label: String) {
    val isOk: Boolean get() = this is Ok

    data object Ok : AureliaStatus(0, "OK")
    data class InvalidSampleRate(val detail: String = "") : AureliaStatus(-1, "InvalidSampleRate")
    data class WorkspaceTooSmall(val detail: String = "") : AureliaStatus(-2, "WorkspaceTooSmall")
    data class UnknownStageParam(val detail: String = "") : AureliaStatus(-3, "UnknownStageParam")
    data class NonFiniteParam(val detail: String = "") : AureliaStatus(-4, "NonFiniteParam")
    data class QueueFull(val detail: String = "") : AureliaStatus(-5, "QueueFull")
    data class EngineDisconnected(val detail: String = "") : AureliaStatus(-6, "EngineDisconnected")
    data class InvalidChainOrder(val detail: String = "") : AureliaStatus(-7, "InvalidChainOrder")
    data class InvalidIr(val detail: String = "") : AureliaStatus(-8, "InvalidIr")
    data class InvalidWav(val detail: String = "") : AureliaStatus(-9, "InvalidWav")
    data class UnknownCoreError(val detail: String = "") : AureliaStatus(-100, "UnknownCoreError")
    data class InvalidHandle(val detail: String = "") : AureliaStatus(-101, "InvalidHandle")
    data class Panic(val detail: String = "") : AureliaStatus(-102, "RustPanic")
    data class InvalidArgument(val detail: String = "") : AureliaStatus(-103, "InvalidArgument")
    data class AudioTaken(val detail: String = "") : AureliaStatus(-104, "AudioTaken")
    data class FaustError(val detail: String = "") : AureliaStatus(-105, "FaustError")
    data class Unmapped(val rawCode: Int, val detail: String = "") : AureliaStatus(rawCode, "Error($rawCode)")

    fun summary(): String = when (this) {
        Ok -> "OK"
        is InvalidSampleRate -> format(detail)
        is WorkspaceTooSmall -> format(detail)
        is UnknownStageParam -> format(detail)
        is NonFiniteParam -> format(detail)
        is QueueFull -> format(detail)
        is EngineDisconnected -> format(detail)
        is InvalidChainOrder -> format(detail)
        is InvalidIr -> format(detail)
        is InvalidWav -> format(detail)
        is UnknownCoreError -> format(detail)
        is InvalidHandle -> format(detail)
        is Panic -> format(detail)
        is InvalidArgument -> format(detail)
        is AudioTaken -> format(detail)
        is FaustError -> format(detail)
        is Unmapped -> format(detail)
    }

    private fun format(detail: String): String =
        if (detail.isBlank()) "$label ($code)" else "$label ($code): $detail"

    companion object {
        fun fromCode(code: Int, detail: String = ""): AureliaStatus = when (code) {
            0 -> Ok
            -1 -> InvalidSampleRate(detail)
            -2 -> WorkspaceTooSmall(detail)
            -3 -> UnknownStageParam(detail)
            -4 -> NonFiniteParam(detail)
            -5 -> QueueFull(detail)
            -6 -> EngineDisconnected(detail)
            -7 -> InvalidChainOrder(detail)
            -8 -> InvalidIr(detail)
            -9 -> InvalidWav(detail)
            -100 -> UnknownCoreError(detail)
            -101 -> InvalidHandle(detail)
            -102 -> Panic(detail)
            -103 -> InvalidArgument(detail)
            -104 -> AudioTaken(detail)
            -105 -> FaustError(detail)
            else -> Unmapped(code, detail)
        }
    }
}
