#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

CURRENT_DIR=$(dirname $(dirname $(readlink -f ${BASH_SOURCE[0]})))
WORK_DIR="${CANN_3RD_LIB_PATH:-${CURRENT_DIR}/third_party}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --3rd_party)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                echo "Error: --3rd_party requires a directory." >&2
                exit 1
            fi
            WORK_DIR="$2"
            shift 2
            ;;
        --3rd_party=*)
            WORK_DIR="${1#*=}"
            if [[ -z "${WORK_DIR}" ]]; then
                echo "Error: --3rd_party requires a directory." >&2
                exit 1
            fi
            shift
            ;;
        -h|--help)
            echo "Usage: bash scripts/download_3rd_party.sh [--3rd_party <directory>]"
            echo "Default: \$CANN_3RD_LIB_PATH or <repository root>/third_party; all patches are saved in <directory>/patch."
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

OBS_URL="https://cann-3rd.obs.cn-north-4.myhuaweicloud.com"
# Source: https://gitcode.com/cann/cmake/tree/master-066/third_party
# Tag commit: 554820eb5034fecde3a1b3bcc68023e8f6872cf4
# URLs and SHA256 values match cann/cmake master-066 and cmake/fetch_cann_cmake.cmake.
# Coverage: cmake/json/makeself(+patch) are required by --pkg/--full; googletest, boost, and
#           mockcpp(+patch) are additionally required by --ut/--st.
# Archives are stored at WORK_DIR; all patches are stored in its patch subdirectory.
# Format: "URL SHA256 Path relative to the third_party directory"
DOWNLOAD_LIST=(
    "${OBS_URL}/cmake/cmake-master-066.tar.gz dc3b4b2af23dfac66cf39760efc475181fc2d57844312d846c1dab5818c9e509 cmake-master-066.tar.gz"
    "${OBS_URL}/googletest/googletest-1.14.0.tar.gz 8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7 googletest-1.14.0.tar.gz"
    "${OBS_URL}/json/json-3.12.0.tar.gz 4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187 json-3.12.0.tar.gz"
    "${OBS_URL}/makeself/makeself-release-2.5.0.tar.gz 705d0376db9109a8ef1d4f3876c9997ee6bed454a23619e1dbc03d25033e46ea makeself-release-2.5.0.tar.gz"
    "${OBS_URL}/makeself/fix/makeself-2.5.0.patch 0ecac3fe200221353322626900d5257a59d98347f83653b98456e08475994486 patch/makeself-2.5.0.patch"
    "${OBS_URL}/boost/boost_1_87_0.tar.gz f55c340aa49763b1925ccf02b2e83f35fdcf634c9d5164a2acb87540173c741d boost_1_87_0.tar.gz"
    "${OBS_URL}/mockcpp/mockcpp-2.7.tar.gz 73ab0a8b6d1052361c2cebd85e022c0396f928d2e077bf132790ae3be766f603 mockcpp-2.7.tar.gz"
    "https://gitcode.com/cann-src-third-party/mockcpp/releases/download/v2.7-h5/mockcpp-2.7-h5.patch 65a2aac5e8ffe1a0eb983e4455972ef70b9850d4283ea7d4cc83e3cb97e98c5e patch/mockcpp-2.7-h5.patch"
)

TEMP_FILE=""
trap 'if [[ -n "${TEMP_FILE}" ]]; then rm -f -- "${TEMP_FILE}"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! command -v sha256sum >/dev/null 2>&1; then
    echo "Error: sha256sum is required." >&2
    exit 1
fi
# Keep wget as the default downloader to preserve the existing download behavior; fall back to curl
# when wget is absent (e.g. Windows Git Bash bundles curl but has no wget).
if command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
elif command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
else
    echo "Error: wget (preferred) or curl is required." >&2
    exit 1
fi

check_sha256() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}

download_file() {
    local URL="$1" DST="$2"
    # 证书校验失败（如企业网关代理重签名证书）时降级重试；文件完整性由 SHA256 校验保证
    if [[ "${DOWNLOADER}" == "wget" ]]; then
        if wget -q --show-progress --timeout=60 --tries=3 -O "${DST}" "${URL}"; then
            return 0
        fi
        echo "Warning: secure download failed, retrying without certificate check: ${URL}" >&2
        wget -q --no-check-certificate --show-progress --timeout=60 --tries=3 -O "${DST}" "${URL}"
    else
        if curl -fL --connect-timeout 60 --speed-limit 1 --speed-time 60 --retry 3 --progress-bar -o "${DST}" "${URL}"; then
            return 0
        fi
        echo "Warning: secure download failed, retrying without certificate check: ${URL}" >&2
        curl -kfL --connect-timeout 60 --speed-limit 1 --speed-time 60 --retry 3 --progress-bar -o "${DST}" "${URL}"
    fi
}

for ITEM in "${DOWNLOAD_LIST[@]}"; do
    read -r URL SHA256 FILE_NAME <<< "${ITEM}"
    FILE_PATH="${WORK_DIR}/${FILE_NAME}"

    if [[ -f "${FILE_PATH}" ]]; then
        if check_sha256 "${SHA256}" "${FILE_PATH}"; then
            echo "Verified cache, skipping: ${FILE_NAME}"
            continue
        fi
        echo "Cached SHA256 mismatch, downloading again: ${FILE_NAME}"
        rm -f -- "${FILE_PATH}"
    fi

    mkdir -p -- "$(dirname "${FILE_PATH}")"
    TEMP_FILE=$(mktemp -- "${FILE_PATH}.part.XXXXXX")
    echo "Download from ${URL} to ${FILE_PATH}"
    if ! download_file "${URL}" "${TEMP_FILE}"; then
        echo "Error: download failed: ${FILE_NAME}" >&2
        exit 1
    fi
    if ! check_sha256 "${SHA256}" "${TEMP_FILE}"; then
        echo "Error: SHA256 mismatch: ${FILE_NAME}" >&2
        exit 1
    fi
    mv -f -- "${TEMP_FILE}" "${FILE_PATH}"
    TEMP_FILE=""
    echo "Downloaded and verified: ${FILE_NAME}"
done

echo "All downloads verified. Files are saved in '${WORK_DIR}'."
