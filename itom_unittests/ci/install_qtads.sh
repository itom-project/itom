#!/usr/bin/env bash
#
# Builds and installs the Qt Advanced Docking System (ADS), the docking system of the itom
# main window, for builds of itom without the 'external' project of itomProject (e.g. the CI).
#
# Usage: install_qtads.sh <install directory> [version]
#
# Afterwards, set the environment variable QTADS_ROOT to the install directory before the
# CMake configuration of itom. Nothing is done, if ADS is already installed there (cache).
#
# Requirements (Debian / Ubuntu): qt6-base-dev qt6-base-private-dev libxcb1-dev cmake git
#
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <install directory> [version]" >&2
    exit 2
fi

PREFIX="$1"
VERSION="${2:-5.1.1}"
CONFIG="${PREFIX}/lib/cmake/qtadvanceddocking-qt6/qtadvanceddocking-qt6Config.cmake"

if [[ -f "${CONFIG}" ]]; then
    echo "Qt Advanced Docking System is already installed in ${PREFIX}"
    exit 0
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

git clone --depth 1 --branch "v${VERSION}" \
    https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System.git "${WORK_DIR}/src"

cmake -S "${WORK_DIR}/src" -B "${WORK_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DQT_VERSION_MAJOR=6 \
    -DBUILD_STATIC=OFF \
    -DBUILD_EXAMPLES=OFF

cmake --build "${WORK_DIR}/build" --parallel "$(nproc)"
cmake --install "${WORK_DIR}/build"

if [[ ! -f "${CONFIG}" ]]; then
    echo "The installation of the Qt Advanced Docking System failed: ${CONFIG} not found" >&2
    exit 1
fi

echo "Qt Advanced Docking System ${VERSION} installed in ${PREFIX}"
