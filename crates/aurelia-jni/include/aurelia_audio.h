/*
 * SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */

#ifndef AURELIA_AUDIO_H
#define AURELIA_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles owned by Rust (`crates/aurelia-jni`). */
typedef struct AureliaSession AureliaSession;
typedef struct AudioHalf AudioHalf;
typedef struct CaptureHalf CaptureHalf;

/* Contract status codes (`docs/FFI_CONTRACT.md` §1). */
#define AURELIA_OK 0
#define AURELIA_ERR_INVALID_SAMPLE_RATE (-1)
#define AURELIA_ERR_WORKSPACE_TOO_SMALL (-2)
#define AURELIA_ERR_UNKNOWN_STAGE_PARAM (-3)
#define AURELIA_ERR_NON_FINITE_PARAM (-4)
#define AURELIA_ERR_QUEUE_FULL (-5)
#define AURELIA_ERR_ENGINE_DISCONNECTED (-6)
#define AURELIA_ERR_INVALID_CHAIN_ORDER (-7)
#define AURELIA_ERR_INVALID_IR (-8)
#define AURELIA_ERR_INVALID_WAV (-9)
#define AURELIA_ERR_UNKNOWN (-100)
#define AURELIA_ERR_INVALID_HANDLE (-101)
#define AURELIA_ERR_PANIC (-102)
#define AURELIA_ERR_INVALID_ARGUMENT (-103)
#define AURELIA_ERR_AUDIO_TAKEN (-104)
#define AURELIA_ERR_FAUST (-105)

#define AURELIA_METERS_LEN 14
#define AURELIA_CAPTURE_STATS_LEN 4

/* Lifecycle (control thread). */
int32_t aurelia_create(double sample_rate, AureliaSession **out_handle);
int32_t aurelia_create_with_burst(double sample_rate, uint32_t burst_frames, AureliaSession **out_handle);
int32_t aurelia_take_audio(AureliaSession *handle, AudioHalf **out_audio);
int32_t aurelia_return_audio(AureliaSession *handle, AudioHalf *audio);
int32_t aurelia_take_capture(AureliaSession *handle, CaptureHalf **out_capture);
int32_t aurelia_return_capture(AureliaSession *handle, CaptureHalf *capture);
int32_t aurelia_try_destroy(AureliaSession *handle);

/* Real-time audio callback (audio thread: no locks, no heap, no JNI). */
int32_t aurelia_process(AudioHalf *audio, float *left, float *right, size_t frames);
int32_t aurelia_process_interleaved_from_ring(AudioHalf *audio, float *interleaved, size_t frames);

/* Capture thread producer (capture thread: wait-free, no locks, no heap). */
int32_t aurelia_push_capture_interleaved(
    CaptureHalf *capture,
    const float *interleaved,
    size_t frames,
    size_t *out_written
);

/* Control-thread telemetry and diagnostic tone toggle. */
int32_t aurelia_meters(const AureliaSession *handle, float out_meters[AURELIA_METERS_LEN]);
int32_t aurelia_capture_stats(const AureliaSession *handle, uint32_t out_stats[AURELIA_CAPTURE_STATS_LEN]);
int32_t aurelia_set_test_tone(const AureliaSession *handle, int32_t enabled);

#ifdef __cplusplus
}
#endif

#endif /* AURELIA_AUDIO_H */
