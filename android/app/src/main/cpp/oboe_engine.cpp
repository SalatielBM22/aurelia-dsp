/*
 * SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */

#include "oboe_engine.h"

#include <algorithm>
#include <cstring>
#include <new>

#include <android/log.h>
#include <jni.h>

namespace {
constexpr const char *kTag = "AureliaOboe";
} // namespace

namespace aurelia {

OboeAudioEngine::~OboeAudioEngine() {
    stopAndClose();
}

oboe::Result OboeAudioEngine::open() {
    stopAndClose();
    routeResetNeeded_.store(false, std::memory_order_release);
    lastObservedXRuns_ = 0;

    oboe::AudioStreamBuilder builder;
    builder.setDirection(oboe::Direction::Output)
        ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
        ->setSharingMode(oboe::SharingMode::Shared)
        ->setFormat(oboe::AudioFormat::Float)
        ->setChannelCount(oboe::ChannelCount::Stereo)
        ->setUsage(oboe::Usage::Media)
        ->setContentType(oboe::ContentType::Music)
        ->setDataCallback(this)
        ->setErrorCallback(this);

    oboe::Result result = builder.openStream(stream_);
    if (result != oboe::Result::OK || !stream_) {
        __android_log_print(
            ANDROID_LOG_ERROR,
            kTag,
            "Failed to open Oboe stream: %s",
            oboe::convertToText(result)
        );
        stream_.reset();
        return result;
    }

    const int32_t burst = std::max<int32_t>(stream_->getFramesPerBurst(), 64);
    const int32_t targetBuffer = std::min<int32_t>(burst * 2, stream_->getBufferCapacityInFrames());
    if (targetBuffer > 0) {
        (void)stream_->setBufferSizeInFrames(targetBuffer);
    }

    __android_log_print(
        ANDROID_LOG_INFO,
        kTag,
        "Opened Oboe stream: fs=%d Hz, burst=%d, buf=%d/%d, api=%s",
        stream_->getSampleRate(),
        stream_->getFramesPerBurst(),
        stream_->getBufferSizeInFrames(),
        stream_->getBufferCapacityInFrames(),
        oboe::convertToText(stream_->getAudioApi())
    );
    return oboe::Result::OK;
}

oboe::Result OboeAudioEngine::start(AudioHalf *audioHalf) {
    if (!stream_ || !audioHalf) {
        return oboe::Result::ErrorInvalidState;
    }
    audioHalf_.store(audioHalf, std::memory_order_release);
    oboe::Result result = stream_->requestStart();
    if (result != oboe::Result::OK) {
        audioHalf_.store(nullptr, std::memory_order_release);
        __android_log_print(
            ANDROID_LOG_ERROR,
            kTag,
            "Failed to start Oboe stream: %s",
            oboe::convertToText(result)
        );
    }
    return result;
}

void OboeAudioEngine::stopAndClose() {
    if (stream_) {
        (void)stream_->requestStop();
        (void)stream_->close();
        stream_.reset();
    }
    audioHalf_.store(nullptr, std::memory_order_release);
}

int32_t OboeAudioEngine::getSampleRate() const {
    return stream_ ? stream_->getSampleRate() : 0;
}

int32_t OboeAudioEngine::getFramesPerBurst() const {
    return stream_ ? stream_->getFramesPerBurst() : 0;
}

int32_t OboeAudioEngine::getBufferSizeInFrames() const {
    return stream_ ? stream_->getBufferSizeInFrames() : 0;
}

int32_t OboeAudioEngine::getBufferCapacityInFrames() const {
    return stream_ ? stream_->getBufferCapacityInFrames() : 0;
}

int32_t OboeAudioEngine::setBufferSizeInFrames(int32_t frames) {
    if (!stream_ || frames <= 0) {
        return -1;
    }
    auto res = stream_->setBufferSizeInFrames(frames);
    return res ? res.value() : -1;
}

int32_t OboeAudioEngine::getXRunCount() const {
    if (!stream_) {
        return 0;
    }
    auto res = stream_->getXRunCount();
    return res ? res.value() : 0;
}

int32_t OboeAudioEngine::tuneBufferForXRuns() {
    if (!stream_) {
        return 0;
    }
    const int32_t xruns = getXRunCount();
    const int32_t current = stream_->getBufferSizeInFrames();
    if (xruns > lastObservedXRuns_) {
        lastObservedXRuns_ = xruns;
        const int32_t burst = std::max<int32_t>(stream_->getFramesPerBurst(), 64);
        const int32_t maxTarget = std::min<int32_t>(stream_->getBufferCapacityInFrames(), burst * 8);
        const int32_t next = std::min<int32_t>(current + burst, maxTarget);
        if (next > current) {
            auto res = stream_->setBufferSizeInFrames(next);
            if (res) {
                return res.value();
            }
        }
    }
    return current;
}

bool OboeAudioEngine::consumeRouteResetNeeded() {
    return routeResetNeeded_.exchange(false, std::memory_order_acq_rel);
}

oboe::DataCallbackResult OboeAudioEngine::onAudioReady(
    oboe::AudioStream * /*oboeStream*/,
    void *audioData,
    int32_t numFrames
) {
    if (numFrames <= 0 || !audioData) {
        return oboe::DataCallbackResult::Continue;
    }
    auto *out = static_cast<float *>(audioData);
    AudioHalf *audio = audioHalf_.load(std::memory_order_acquire);
    if (audio != nullptr) {
        (void)aurelia_process_interleaved_from_ring(audio, out, static_cast<size_t>(numFrames));
    } else {
        std::memset(out, 0, static_cast<size_t>(numFrames) * 2U * sizeof(float));
    }
    return oboe::DataCallbackResult::Continue;
}

void OboeAudioEngine::onErrorAfterClose(oboe::AudioStream * /*oboeStream*/, oboe::Result error) {
    __android_log_print(
        ANDROID_LOG_WARN,
        kTag,
        "Oboe stream closed with error (%s); flagging route/session rebuild",
        oboe::convertToText(error)
    );
    audioHalf_.store(nullptr, std::memory_order_release);
    routeResetNeeded_.store(true, std::memory_order_release);
}

} // namespace aurelia

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeOpen(JNIEnv * /*env*/, jclass /*cls*/) {
    auto *engine = new (std::nothrow) aurelia::OboeAudioEngine();
    if (!engine) {
        return 0;
    }
    if (engine->open() != oboe::Result::OK) {
        delete engine;
        return 0;
    }
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(engine));
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeStart(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle,
    jlong audioHalfHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    auto *audio = reinterpret_cast<AudioHalf *>(static_cast<uintptr_t>(audioHalfHandle));
    if (!engine || !audio) {
        return AURELIA_ERR_INVALID_HANDLE;
    }
    return engine->start(audio) == oboe::Result::OK ? AURELIA_OK : AURELIA_ERR_INVALID_ARGUMENT;
}

JNIEXPORT void JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeStopAndDestroy(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    if (!engine) {
        return;
    }
    engine->stopAndClose();
    delete engine;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeGetSampleRate(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->getSampleRate() : 0;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeGetFramesPerBurst(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->getFramesPerBurst() : 0;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeGetBufferSizeInFrames(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->getBufferSizeInFrames() : 0;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeSetBufferSizeInFrames(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle,
    jint frames
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->setBufferSizeInFrames(frames) : -1;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeGetXRunCount(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->getXRunCount() : 0;
}

JNIEXPORT jint JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeTuneBufferForXRuns(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return engine ? engine->tuneBufferForXRuns() : 0;
}

JNIEXPORT jboolean JNICALL
Java_com_smacoustics_aurelia_OboeNative_nativeConsumeRouteReset(
    JNIEnv * /*env*/,
    jclass /*cls*/,
    jlong oboeHandle
) {
    auto *engine = reinterpret_cast<aurelia::OboeAudioEngine *>(static_cast<uintptr_t>(oboeHandle));
    return (engine && engine->consumeRouteResetNeeded()) ? JNI_TRUE : JNI_FALSE;
}

} // extern "C"
