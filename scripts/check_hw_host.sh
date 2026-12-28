#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# CPU-only regression. Optionally pass the board support build directory for IQ tests.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
for test in isp_geometry capture_cadence pixel_layout blob_bounds usb_jpeg tensor_geometry tensor_rows yolo11 gc2093_mode; do
    "${CXX:-g++}" -std=c++17 -O1 -g -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined \
          -Wall -Wextra -pthread -Isrc "scripts/check_$test.cpp" -o "$work/$test"
    "$work/$test"
done
"${CXX:-g++}" -std=c++17 -g -fno-omit-frame-pointer -no-pie -O1 -fsanitize=address,undefined \
    -Wall -Wextra -pthread -Isrc -Iinclude scripts/check_touch.cpp src/modules/Touch.cpp \
    -Wl,--wrap=open,--wrap=close,--wrap=read,--wrap=__read_chk,--wrap=write,--wrap=ioctl -o "$work/touch"
"$work/touch"
if (( $# )); then
    file=gc2093_SIDA209300461_60IRC_F20.bin
    mkdir "$work/good" "$work/bad"
    for m in 720p90 540p120 480p126 640x640p105; do
        mkdir "$work/$m"
        cp "$1/iq/$m/$file" "$work/$m/"
    done
    cp "$1/iq/720p90/$file" "$work/good/"
    cp "$work/good/$file" "$work/bad/"
    printf '\x11\x06' >> "$work/bad/$file"
    "$work/gc2093_mode" "$work/good" "$work/bad" "$work"
    cp "$work/good/$file" "$work/bad/$file"
    touch "$work/bad/${file%.bin}.json"
    "$work/gc2093_mode" "$work/good" "$work/bad" "$work"
fi
