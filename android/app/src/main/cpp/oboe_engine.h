/*
 * SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */

#ifndef AURELIA_OBOE_ENGINE_H
#define AURELIA_OBOE_ENGINE_H

#include <atomic>
#include <cstdint>
#include <memory>

#include <oboe/Oboe.h>

#include "aurelia_audio.h"

namespace aurelia {

/**
 * Low-latency Oboe output engine driving a Rust AudioHalf exclusively inside onAudioReady().
 *
 * Contract:
 *  - open() opens the shared low-latency float stereo stream so Kotlin can query the true
 *    hardware sample rate and framesPerBurst before creating the Rust AureliaSession.
 *  - start(AudioHalf*) attaches the lent audio pointer and starts playback.
 *  - onAudioReady() calls only aurelia_process_interleaved_from_ring() — zero JNI, zero lock,
 *    zero heap allocation.
 *  - stopAndClose() synchronously closes the Oboe stream before Kotlin returns AudioHalf.
 */
class OboeAudioEngine final : public oboe::AudioStreamDataCallback,
                              public oboe::AudioStreamErrorCallback {
public:
    OboeAudioEngine() = default;
    ~OboeAudioEngine() override;

    OboeAudioEngine(const OboeAudioEngine &) = delete;
    OboeAudioEngine &operator=(const OboeAudioEngine &) = delete;

    oboe::Result open();
    oboe::Result start(AudioHalf *audioHalf);
    void stopAndClose();

    int32_t getSampleRate() const;
    int32_t getFramesPerBurst() const;
    int32_t getBufferSizeInFrames() const;
    int32_t getBufferCapacityInFrames() const;
    int32_t setBufferSizeInFrames(int32_t frames);
    int32_t getXRunCount() const;

    /**
     * Conservatively raises bufferSizeInFrames by 1 burst (up to min(capacity, 8 * burst))
     * whenever Oboe reports new XRuns. Called from the control telemetry loop, never onAudioReady.
     */
    int32_t tuneBufferForXRuns();

    /** Returns true once after onErrorAfterClose fires (e.g. route/device disconnect). */
    bool consumeRouteResetNeeded();

    oboe::DataCallbackResult onAudioReady(
        oboe::AudioStream *oboeStream,
        void *audioData,
        int32_t numFrames
    ) override;

    void onErrorAfterClose(oboe::AudioStream *oboeStream, oboe::Result error) override;

private:
    std::shared_ptr<oboe::AudioStream> stream_;
    std::atomic<AudioHalf *> audioHalf_{nullptr};
    std::atomic<bool> routeResetNeeded_{false};
    int32_t lastObservedXRuns_{0};
};

} // namespace aurelia

#endif // AURELIA_OBOE_ENGINE_H
