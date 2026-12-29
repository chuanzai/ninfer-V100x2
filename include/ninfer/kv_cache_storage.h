#pragma once

// Physical KV-cache storage formats (--kv-dtype). Kernels, the paged KV store and the Engine options
// share it; it depends on nothing else in the public interface.

#include <cstdint>

namespace ninfer {

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Fp8E4M3Row256,
    // RotorQuant rk8v4: rotated INT8 keys with a packed signed int4 value plane over a group-32
    // scale. Ported onto the kv_cache_append Op that owns KV quantization, and opt-in through
    // --kv-dtype rk8v4. See docs/cli.md, "Context and memory".
    RotatedInt8KeyInt4ValueGroup64,
    // NVFP4 e2m1, group-16 scale, both K and V planes packed two codes per byte.
    Nvfp4Group16,
    // K8V4: FP8 E4M3 key plane (same coding as Fp8E4M3Row256) paired with an NVFP4 value plane.
    Fp8KeyNvfp4Value,
    // rk4v4 (this fork only): rotated keys as 4-bit indices into a Lloyd-Max codebook with a
    // group-64 FP16 scale, paired with rk8v4's packed signed int4 group-32 value plane. Opt-in
    // through --kv-dtype rk4v4.
    RotatedLloyd4KeyInt4Value,
    // rk4v4-e8: rotated keys snapped per 8-dimension block to the E8 lattice and stored as packed
    // signed int4 over a group-64 scale, paired with the rk8v4 packed int4 value plane. Opt-in
    // through --kv-dtype rk4v4-e8. Appended last so the existing values keep their numbering.
    RotatedInt4KeyInt4ValueE8,
    // rk2v4-e8: rotated keys stored per 8-dimension block as the nearest E8 root, a log-radius and
    // a residual axis (two bytes per block) over a group-64 scale, paired with the rk8v4 packed
    // int4 value plane. Opt-in through --kv-dtype rk2v4-e8.
    RotatedE8RootKeyInt4Value,
    // bf16p: BF16's K and V values packed losslessly to 384 bytes and an 8-byte side record a D256
    // row (ops/kv_cache/bf16p_codec.cuh), 23% fewer bytes than BFloat16; a row with no packed form
    // ends its request as one with non-finite logits. Opt-in through --kv-dtype bf16p.
    Bf16Packed,
    // Native binary16 K/V, rounded directly from FP32 cache-producing operands (Flash-Next).
    Float16,
    // mxfp8 (Inkling 2): E4M3 values over one UE8M0 power-of-two scale per 32 dimensions, the
    // group's absolute maximum over 448 rounded up to a power of two (the release's MXFP8 rule),
    // the format Inkling 2's release trained its KV with and that family's default.
    Mxfp8,
    // sk4v4, sk4v2, sk2v2 (docs/maintainer/sealed-kv.md): pages of 64 rotated rows sealed whole,
    // their block means taken out and the residuals trellis-coded at 4 or 2 bits a key and value;
    // the first page and the last 64 to 127 rows of a sequence are read as INT8 rows. Opt-in
    // through --kv-dtype.
    SealedK4V4,
    SealedK4V2,
    SealedK2V2,
};

// Canonical serialized name used by request logs and the management console.
// Keep this beside the enum so every consumer reports the same physical format.
inline const char* kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return "bf16";
    case KvCacheStorage::Float16:
        return "fp16";
    case KvCacheStorage::Mxfp8:
        return "mxfp8";
    case KvCacheStorage::Int8Group64:
        return "int8-group64";
    case KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-row256";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return "rotated-k8g64-v4g32";
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return "rotated-lloyd4g64-v4g32";
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return "rotated-k4e8g64-v4g32";
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return "rotated-k2e8g64-v4g32";
    case KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case KvCacheStorage::Bf16Packed:
        return "bf16p";
    case KvCacheStorage::SealedK4V4:
        return "sk4v4";
    case KvCacheStorage::SealedK4V2:
        return "sk4v2";
    case KvCacheStorage::SealedK2V2:
        return "sk2v2";
    }
    return "unknown";
}

} // namespace ninfer
