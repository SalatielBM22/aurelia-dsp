# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later

cmake_minimum_required(VERSION 3.22.1)
project(aurelia_oboe LANGUAGES CXX)

find_package(oboe REQUIRED CONFIG)

set(AURELIA_JNI_SO "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libaurelia_jni.so")
if(NOT EXISTS "${AURELIA_JNI_SO}")
    message(FATAL_ERROR "Missing ${AURELIA_JNI_SO}. Run scripts/build_android_libs.sh first.")
endif()

add_library(aurelia_jni SHARED IMPORTED)
set_target_properties(aurelia_jni PROPERTIES IMPORTED_LOCATION "${AURELIA_JNI_SO}")

add_library(aurelia_oboe SHARED
    oboe_engine.cpp
)

target_include_directories(aurelia_oboe PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../crates/aurelia-jni/include"
)

target_link_libraries(aurelia_oboe
    aurelia_jni
    oboe::oboe
    log
    android
)
