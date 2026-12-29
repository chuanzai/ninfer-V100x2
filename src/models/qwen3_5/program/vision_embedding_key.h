#pragma once

#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "ninfer/engine_options.h"
#include "runtime/contract/vision_embedding_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace ninfer::models::qwen3_5 {

// An encoder of its own for each loaded model: one set of weights on one numeric path. Nothing
// matches across models or after a reload.
[[nodiscard]] inline runtime::VisionDigest vision_encoder_instance() noexcept {
    static std::atomic<std::uint64_t> next{1};
    const std::uint64_t instance = next.fetch_add(1, std::memory_order_relaxed);
    runtime::VisionDigest out{};
    for (std::size_t i = 0; i < sizeof(instance); ++i) {
        out[i] = static_cast<std::uint8_t>(instance >> (8 * i));
    }
    return out;
}

// Stable encoder identity: the artifact's content id and the model family (plus the key format
// version), so a disk-backed cache finds rows again after a restart but never across artifacts.
[[nodiscard]] inline runtime::VisionDigest
vision_encoder_digest(std::span<const std::byte> artifact_id, std::string_view family) noexcept {
    try {
        constexpr std::string_view domain = "ninfer.vision.encoder.v1:";
        std::array<std::uint8_t, 160> bytes{};
        std::size_t used = 0;
        const auto append = [&](const void* data, std::size_t size) {
            if (used + size > bytes.size()) { return false; }
            const auto* in = static_cast<const std::uint8_t*>(data);
            std::copy(in, in + size, bytes.begin() + static_cast<std::ptrdiff_t>(used));
            used += size;
            return true;
        };
        if (!append(domain.data(), domain.size()) ||
            !append(family.data(), family.size()) || !append("\0", 1) ||
            !append(artifact_id.data(), artifact_id.size())) {
            return {};
        }
        return frontend::sha256(std::span<const std::uint8_t>(bytes.data(), used));
    } catch (...) { return {}; }
}

// Names the embeddings of `rows` soft tokens an encoder makes of `item`'s patches from value
// `first` of its payload on. The item's content digest stands for the source bytes with every
// preprocessing setting, so that and the grid are the patches and the encoder's positions, without
// reading the patches. Where the prompt has the item is no part of the key. Empty (it matches
// nothing) without a content digest.
[[nodiscard]] inline runtime::VisionEmbeddingKey
vision_embedding_key(const runtime::VisionDigest& encoder, const VisionItem& item,
                     const PreparedMediaPayload& payload, std::uint64_t first, std::uint64_t rows,
                     std::uint64_t width) noexcept {
    if (std::all_of(item.content_digest.begin(), item.content_digest.end(),
                    [](std::uint8_t byte) { return byte == 0; })) {
        return {};
    }
    try {
        const std::array<std::uint64_t, 7> numbers{static_cast<std::uint64_t>(item.modality),
                                                   static_cast<std::uint64_t>(item.grid.temporal),
                                                   static_cast<std::uint64_t>(item.grid.height),
                                                   static_cast<std::uint64_t>(item.grid.width),
                                                   payload.backing_offset + first,
                                                   rows,
                                                   width};
        std::array<std::uint8_t, 32 + 8 * numbers.size()> bytes{};
        auto out = std::copy(item.content_digest.begin(), item.content_digest.end(), bytes.begin());
        for (const std::uint64_t number : numbers) {
            for (unsigned shift = 0; shift < 64; shift += 8) {
                *out++ = static_cast<std::uint8_t>(number >> shift);
            }
        }
        return {.encoder  = encoder,
                .input    = frontend::sha256(std::span<const std::uint8_t>(bytes)),
                .modality = item.modality == PromptModality::Image
                                ? runtime::VisionEmbeddingModality::Image
                                : runtime::VisionEmbeddingModality::Video,
                .rows     = rows,
                .width    = width};
    } catch (...) { return {}; }
}

// The cache of encoded media an Engine reads and fills, and its encoder's name in it; no cache
// where the options keep none.
struct VisionEmbeddings {
    runtime::VisionEmbeddingCache* cache = nullptr;
    runtime::VisionDigest encoder{};

    VisionEmbeddings() = default;

    VisionEmbeddings(runtime::VisionEmbeddingCache* frontend_cache, const EngineOptions& options)
        : cache(options.enable_vision && options.vision_embedding_cache &&
                        options.media_cache_bytes != 0
                    ? frontend_cache
                    : nullptr),
          encoder(vision_encoder_instance()) {}

    // With the loaded artifact's id the encoder's name is stable across restarts (disk cache).
    VisionEmbeddings(runtime::VisionEmbeddingCache* frontend_cache, const EngineOptions& options,
                     std::span<const std::byte> artifact_id, std::string_view family)
        : cache(options.enable_vision && options.vision_embedding_cache &&
                        options.media_cache_bytes != 0
                    ? frontend_cache
                    : nullptr),
          encoder(artifact_id.empty() ? vision_encoder_instance()
                                      : vision_encoder_digest(artifact_id, family)) {}

    // vision_embedding_key() of this encoder; empty without a cache.
    [[nodiscard]] runtime::VisionEmbeddingKey key(const VisionItem& item,
                                                  const PreparedMediaPayload& payload,
                                                  std::uint64_t first, std::uint64_t rows,
                                                  std::uint64_t width) const noexcept {
        return cache ? vision_embedding_key(encoder, item, payload, first, rows, width)
                     : runtime::VisionEmbeddingKey{};
    }
};

} // namespace ninfer::models::qwen3_5
