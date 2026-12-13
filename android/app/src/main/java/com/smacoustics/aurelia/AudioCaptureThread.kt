// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: AGPL-3.0-or-later

package com.smacoustics.aurelia

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.projection.MediaProjection
import android.os.Process
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Clean-room capture thread using official Android `AudioPlaybackCaptureConfiguration` +
 * `AudioRecord` (`ENCODING_PCM_FLOAT`, stereo) at the exact Oboe native sample rate.
 *
 * Reuses one `DirectByteBuffer` across reads so the loop performs zero GC allocations and
 * pushes directly into the Rust SPSC jitter ring via [AureliaNative.nativePushCapture].
 */
class AudioCaptureThread(
    private val mediaProjection: MediaProjection,
    private val sampleRateHz: Int,
    private val burstFrames: Int,
    private val captureHandle: Long,
) : Thread("aurelia-capture") {

    private val running = AtomicBoolean(false)
    @Volatile
    private var audioRecord: AudioRecord? = null

    @SuppressLint("MissingPermission")
    fun startCapture(): Boolean {
        if (captureHandle == 0L || sampleRateHz <= 0) return false
        val captureConfig = AudioPlaybackCaptureConfiguration.Builder(mediaProjection)
            .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
            .addMatchingUsage(AudioAttributes.USAGE_GAME)
            .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
            .build()

        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
            .setSampleRate(sampleRateHz)
            .setChannelMask(AudioFormat.CHANNEL_IN_STEREO)
            .build()

        val minBytes = AudioRecord.getMinBufferSize(
            sampleRateHz,
            AudioFormat.CHANNEL_IN_STEREO,
            AudioFormat.ENCODING_PCM_FLOAT,
        )
        if (minBytes <= 0) {
            Log.e(TAG, "AudioRecord.getMinBufferSize failed ($minBytes) at $sampleRateHz Hz")
            return false
        }

        val chunkFrames = burstFrames.coerceIn(128, 1024)
        val recordBytes = maxOf(minBytes * 2, chunkFrames * BYTES_PER_STEREO_FRAME * 4)

        val record = try {
            AudioRecord.Builder()
                .setAudioFormat(format)
                .setBufferSizeInBytes(recordBytes)
                .setAudioPlaybackCaptureConfig(captureConfig)
                .build()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to build AudioRecord for playback capture", e)
            return false
        }

        if (record.state != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord did not initialize (state=${record.state})")
            record.release()
            return false
        }

        audioRecord = record
        running.set(true)
        start()
        return true
    }

    override fun run() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val record = audioRecord ?: return
        val chunkFrames = burstFrames.coerceIn(128, 1024)
        val chunkBytes = chunkFrames * BYTES_PER_STEREO_FRAME
        val directBuffer = ByteBuffer.allocateDirect(chunkBytes).order(ByteOrder.nativeOrder())

        try {
            record.startRecording()
            while (running.get()) {
                directBuffer.clear()
                val bytesRead = record.read(directBuffer, chunkBytes, AudioRecord.READ_BLOCKING)
                if (bytesRead > 0) {
                    val framesRead = bytesRead / BYTES_PER_STEREO_FRAME
                    if (framesRead > 0) {
                        AureliaNative.nativePushCapture(captureHandle, directBuffer, framesRead)
                    }
                } else if (bytesRead < 0) {
                    Log.w(TAG, "AudioRecord.read returned $bytesRead")
                    if (!running.get() ||
                        bytesRead == AudioRecord.ERROR_DEAD_OBJECT ||
                        bytesRead == AudioRecord.ERROR_INVALID_OPERATION
                    ) {
                        break
                    }
                    try {
                        Thread.sleep(10L)
                    } catch (_: InterruptedException) {
                        currentThread().interrupt()
                        break
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Capture loop error", e)
        } finally {
            runCatching { record.stop() }
            runCatching { record.release() }
            audioRecord = null
        }
    }

    /**
     * Stops recording and blocks until the capture thread exits.
     *
     * @return `true` when the thread has terminated and `captureHandle` is safe to return;
     * `false` if the thread is still alive after the timeout.
     */
    fun stopAndJoin(): Boolean {
        running.set(false)
        runCatching { audioRecord?.stop() }
        if (isAlive) {
            try {
                join(2_000L)
            } catch (_: InterruptedException) {
                currentThread().interrupt()
            }
        }
        return !isAlive
    }

    companion object {
        private const val TAG = "AureliaCapture"
        private const val BYTES_PER_STEREO_FRAME = 2 * 4 // 2 channels * sizeof(float)
    }
}
