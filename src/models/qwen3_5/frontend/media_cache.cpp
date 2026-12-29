#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/digest.h"

#include "core/host_worker_pool.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Clock = std::chrono::steady_clock;

struct KeyHash {
    std::size_t operator()(const MediaCacheKey& key) const noexcept {
        std::size_t value = 0;
        for (std::uint8_t byte : key.digest) {
            value ^= static_cast<std::size_t>(byte) + 0x9e3779b9U + (value << 6U) + (value >> 2U);
        }
        return (value ^ static_cast<std::size_t>(key.modality)) +
               static_cast<std::size_t>(key.stage) * 0x9e3779b9U;
    }
};

struct MemoryAccount {
    explicit MemoryAccount(std::size_t limit_) : limit(limit_) {}

    bool try_reserve(std::size_t bytes) {
        std::lock_guard lock(mutex);
        if (bytes > limit || live > limit - bytes) { return false; }
        live += bytes;
        return true;
    }

    void release(std::size_t bytes) noexcept {
        {
            std::lock_guard lock(mutex);
            if (bytes > live) { std::terminate(); }
            live -= bytes;
        }
        changed.notify_all();
    }

    [[nodiscard]] std::size_t current() const {
        std::lock_guard lock(mutex);
        return live;
    }

    mutable std::mutex mutex;
    std::condition_variable changed;
    const std::size_t limit;
    std::size_t live = 0;
};

std::size_t payload_bytes(const PreparedMedia& media) {
    if (!media.payload) { throw std::logic_error("prepared media has no patch payload"); }
    if (media.payload->patch_elements >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw std::overflow_error("prepared media patch byte count overflows size_t");
    }
    return media.payload->patch_elements * sizeof(std::uint16_t);
}

std::uint32_t resolve_threads(std::uint32_t requested) {
    if (requested != 0) { return requested; }
    const unsigned detected = std::thread::hardware_concurrency();
    return std::min<std::uint32_t>(detected == 0 ? 1U : detected, 16U);
}

// Optional disk tier for final vision embeddings: one file per VisionEmbeddingKey under the
// configured directory, validated against the full key so stale or foreign files are misses.
// Writes are atomic (temporary file + rename) and the directory is pruned oldest-first to 3/4 of
// its budget when it grows past the limit. Only embeddings are persisted; prepared patches stay
// in RAM, since re-preprocessing them is cheap compared with the vision tower.
struct VisionDiskTier {
    static constexpr std::size_t kHeaderBytes = 96;
    static constexpr char kMagic[8]          = {'N', 'F', 'V', 'E', 'M', 'B', 'D', '1'};
    static constexpr std::uint32_t kVersion  = 1;

    static void put32(std::uint8_t* out, std::uint32_t value) {
        for (int i = 0; i < 4; ++i) { out[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
    }
    static void put64(std::uint8_t* out, std::uint64_t value) {
        for (int i = 0; i < 8; ++i) { out[i] = static_cast<std::uint8_t>(value >> (8 * i)); }
    }
    static std::uint32_t get32(const std::uint8_t* in) {
        return std::uint32_t(in[0]) | (std::uint32_t(in[1]) << 8) |
               (std::uint32_t(in[2]) << 16) | (std::uint32_t(in[3]) << 24);
    }
    static std::uint64_t get64(const std::uint8_t* in) {
        std::uint64_t value = 0;
        for (int i = 7; i >= 0; --i) { value = (value << 8) | in[i]; }
        return value;
    }
    static std::string hex(const std::array<std::uint8_t, 32>& digest) {
        static constexpr char digits[] = "0123456789abcdef";
        std::string text(64, '0');
        for (std::size_t i = 0; i < digest.size(); ++i) {
            text[2 * i]     = digits[digest[i] >> 4];
            text[2 * i + 1] = digits[digest[i] & 0xF];
        }
        return text;
    }

    void configure(std::string directory_text, std::size_t limit_bytes) {
        std::lock_guard lock(mutex);
        enabled_          = false;
        limit_bytes_      = limit_bytes;
        bytes_            = 0;
        directory_.clear();
        if (directory_text.empty() || limit_bytes == 0) { return; }
        std::error_code ec;
        std::filesystem::create_directories(directory_text, ec);
        if (ec) { return; }
        directory_ = std::filesystem::path(std::move(directory_text));
        enabled_   = true;
        prune_locked(true);
    }

    [[nodiscard]] bool enabled() const {
        std::lock_guard lock(mutex);
        return enabled_;
    }
    [[nodiscard]] std::size_t capacity_bytes() const {
        std::lock_guard lock(mutex);
        return enabled_ ? limit_bytes_ : 0;
    }

    [[nodiscard]] bool load(const runtime::VisionEmbeddingKey& key, const MediaCacheKey& media,
                            std::span<std::uint16_t> out) const {
        std::filesystem::path base;
        {
            std::lock_guard lock(mutex);
            if (!enabled_) { return false; }
            base = directory_;
        }
        if (key.elements() != out.size()) { return false; }
        std::ifstream in(base / (hex(media.digest) + ".emb"), std::ios::binary);
        if (!in) { return false; }
        std::array<std::uint8_t, kHeaderBytes> header{};
        if (!in.read(reinterpret_cast<char*>(header.data()),
                     static_cast<std::streamsize>(header.size()))) {
            return false;
        }
        if (std::memcmp(header.data(), kMagic, 8) != 0 ||
            get32(header.data() + 8) != kVersion ||
            get32(header.data() + 12) != static_cast<std::uint32_t>(key.modality) ||
            get64(header.data() + 16) != key.rows || get64(header.data() + 24) != key.width ||
            std::memcmp(header.data() + 32, key.encoder.data(), key.encoder.size()) != 0 ||
            std::memcmp(header.data() + 64, key.input.data(), key.input.size()) != 0) {
            return false;
        }
        return static_cast<bool>(
            in.read(reinterpret_cast<char*>(out.data()),
                    static_cast<std::streamsize>(out.size_bytes())));
    }

    void store(const runtime::VisionEmbeddingKey& key, const MediaCacheKey& media,
               std::span<const std::uint16_t> values) {
        if (key.elements() != values.size()) { return; }
        std::lock_guard lock(mutex);
        if (!enabled_) { return; }
        const std::filesystem::path path = directory_ / (hex(media.digest) + ".emb");
        std::array<std::uint8_t, kHeaderBytes> header{};
        std::memcpy(header.data(), kMagic, 8);
        put32(header.data() + 8, kVersion);
        put32(header.data() + 12, static_cast<std::uint32_t>(key.modality));
        put64(header.data() + 16, key.rows);
        put64(header.data() + 24, key.width);
        std::memcpy(header.data() + 32, key.encoder.data(), key.encoder.size());
        std::memcpy(header.data() + 64, key.input.data(), key.input.size());
        const std::filesystem::path temporary =
            path.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) { return; }
            out.write(reinterpret_cast<const char*>(header.data()),
                      static_cast<std::streamsize>(header.size()));
            out.write(reinterpret_cast<const char*>(values.data()),
                      static_cast<std::streamsize>(values.size_bytes()));
            out.close();
            if (!out) {
                std::error_code ec;
                std::filesystem::remove(temporary, ec);
                return;
            }
        }
        std::error_code ec;
        std::uintmax_t previous = 0;
        if (std::filesystem::exists(path, ec)) { previous = std::filesystem::file_size(path, ec); }
        if (ec) { previous = 0; }
        std::filesystem::rename(temporary, path, ec);
        if (ec) {
            std::error_code remove_ec;
            std::filesystem::remove(temporary, remove_ec);
            return;
        }
        bytes_ = bytes_ >= previous ? bytes_ - static_cast<std::size_t>(previous) : 0;
        bytes_ += values.size_bytes();
        if (bytes_ > limit_bytes_) { prune_locked(false); }
    }

    std::size_t bytes() const {
        std::lock_guard lock(mutex);
        return enabled_ ? bytes_ : 0;
    }

private:
    struct File {
        std::filesystem::file_time_type time;
        std::filesystem::path path;
        std::uintmax_t bytes;
    };
    void prune_locked(bool force) {
        if (!enabled_ || limit_bytes_ == 0) { return; }
        if (!force && bytes_ <= limit_bytes_) { return; }
        std::error_code ec;
        std::vector<File> files;
        std::uintmax_t total = 0;
        for (std::filesystem::directory_iterator it(directory_, ec), end; !ec && it != end;
             it.increment(ec)) {
            if (!it->is_regular_file(ec) || it->path().extension() != ".emb") { continue; }
            const auto size = it->file_size(ec);
            if (ec) { break; }
            files.push_back({it->last_write_time(ec), it->path(), size});
            total += size;
        }
        if (ec) { return; }
        bytes_ = static_cast<std::size_t>(total);
        if (total <= limit_bytes_) { return; }
        std::sort(files.begin(), files.end(),
                  [](const File& left, const File& right) { return left.time < right.time; });
        const std::uintmax_t target = static_cast<std::uintmax_t>(limit_bytes_ / 4 * 3);
        for (const File& file : files) {
            if (total <= target) { break; }
            std::error_code remove_ec;
            if (std::filesystem::remove(file.path, remove_ec)) { total -= file.bytes; }
        }
        bytes_ = static_cast<std::size_t>(total);
    }

    mutable std::mutex mutex;
    std::filesystem::path directory_;
    std::size_t limit_bytes_ = 0;
    std::size_t bytes_       = 0;
    bool enabled_            = false;
};

} // namespace

struct MediaCacheFlight {
    std::mutex mutex;
    std::condition_variable changed;
    PreparedMedia result;
    std::exception_ptr error;
    Clock::time_point started;
    Clock::time_point finished;
    std::size_t bytes = 0;
    bool done         = false;
};

// Requests preparing media hold the most patch bytes each may reference at once, together at most
// the live-byte capacity, so that every one of them can finish however the others fill the account.
// They take their bytes in arrival order: a request that needs more waits at the head, not behind
// a stream of smaller ones.
struct MediaPreparationGate {
    explicit MediaPreparationGate(std::size_t capacity_) : capacity(capacity_) {}

    std::mutex mutex;
    std::condition_variable changed;
    const std::size_t capacity;
    std::size_t held = 0;
    std::list<std::uint64_t> waiting;
    std::uint64_t next_ticket = 0;
};

MediaPreparationPermit::MediaPreparationPermit(std::shared_ptr<MediaPreparationGate> gate,
                                               std::size_t bytes) noexcept
    : gate_(std::move(gate)), bytes_(bytes) {}

void MediaPreparationPermit::release() noexcept {
    if (!gate_) { return; }
    {
        std::lock_guard lock(gate_->mutex);
        if (gate_->held < bytes_) { std::terminate(); }
        gate_->held -= bytes_;
    }
    gate_->changed.notify_all();
    gate_.reset();
    bytes_ = 0;
}

MediaPreparationPermit::~MediaPreparationPermit() { release(); }

MediaPreparationPermit::MediaPreparationPermit(MediaPreparationPermit&& other) noexcept
    : gate_(std::move(other.gate_)), bytes_(std::exchange(other.bytes_, 0)) {}

MediaPreparationPermit& MediaPreparationPermit::operator=(MediaPreparationPermit&& other) noexcept {
    if (this == &other) { return *this; }
    release();
    gate_  = std::move(other.gate_);
    bytes_ = std::exchange(other.bytes_, 0);
    return *this;
}

void check_preparation_control(const PreparationControl& control, std::string_view stage) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "inference request was cancelled during " + std::string(stage));
    }
    if (control.deadline != Clock::time_point{} && Clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired during " + std::string(stage));
    }
}

struct MediaPreprocessCache::Impl {
    struct Ready {
        PreparedMedia media;
        std::size_t bytes = 0;
        std::list<MediaCacheKey>::iterator lru;
    };

    struct State {
        State(std::size_t retained_capacity, std::size_t live_capacity)
            : capacity_bytes(retained_capacity),
              account(std::make_shared<MemoryAccount>(live_capacity)) {}

        bool evict_one_locked() {
            if (lru.empty()) { return false; }
            const MediaCacheKey key = lru.back();
            auto found              = ready.find(key);
            if (found == ready.end() || found->second.bytes > retained_bytes) { std::terminate(); }
            retained_bytes -= found->second.bytes;
            lru.pop_back();
            ready.erase(found);
            ++evictions;
            return true;
        }

        const std::size_t capacity_bytes;
        std::shared_ptr<MemoryAccount> account;
        mutable std::mutex mutex;
        std::list<MediaCacheKey> lru;
        std::unordered_map<MediaCacheKey, Ready, KeyHash> ready;
        std::unordered_map<MediaCacheKey, std::shared_ptr<MediaCacheFlight>, KeyHash> inflight;
        std::size_t retained_bytes       = 0;
        std::uint64_t hits               = 0;
        std::uint64_t misses             = 0;
        std::uint64_t singleflight_waits = 0;
        std::uint64_t evictions          = 0;
        std::uint64_t oversize_bypasses  = 0;
        std::uint64_t embedding_hits      = 0;
        std::uint64_t embedding_misses    = 0;
        std::uint64_t embedding_disk_hits = 0;
    };

    Impl(std::size_t capacity_bytes, std::size_t live_capacity_bytes,
         std::uint32_t requested_threads, std::string disk_directory = {},
         std::size_t disk_capacity_bytes = 0)
        : threads(resolve_threads(requested_threads)),
          state(std::make_shared<State>(capacity_bytes, live_capacity_bytes)),
          request_gate(std::make_shared<MediaPreparationGate>(live_capacity_bytes)),
          workers(std::make_shared<HostWorkerPool>(threads,
                                                   std::max<std::size_t>(64, threads * 8ULL))) {
        if (live_capacity_bytes == 0) {
            throw std::invalid_argument("media live-byte capacity must be nonzero");
        }
        if (threads == 0 || threads > 64) {
            throw std::invalid_argument("media preprocessing threads must be in [1,64]");
        }
        disk.configure(std::move(disk_directory), disk_capacity_bytes);
    }

    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    allocate_payload(std::size_t elements, const PreparationControl& control) {
        if (elements == 0) {
            throw std::invalid_argument("prepared media patch allocation must be nonzero");
        }
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
            throw std::overflow_error("prepared media patch allocation overflows size_t");
        }
        const std::size_t bytes = elements * sizeof(std::uint16_t);
        if (bytes > state->account->limit) {
            throw RequestError(
                RequestErrorKind::MediaBudgetExceeded,
                "one prepared media payload exceeds the configured live-byte capacity");
        }
        for (;;) {
            check_preparation_control(control);
            if (state->account->try_reserve(bytes)) { break; }
            bool evicted = false;
            {
                std::lock_guard lock(state->mutex);
                evicted = state->evict_one_locked();
            }
            if (evicted) { continue; }
            std::unique_lock lock(state->account->mutex);
            state->account->changed.wait_for(lock, std::chrono::milliseconds(10));
        }

        return make_reserved_payload(elements, bytes);
    }

    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    try_allocate_payload(std::size_t elements) {
        if (!elements ||
            elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
            return {};
        }
        const auto bytes = elements * sizeof(std::uint16_t);
        // No waiting here: the caller may itself own all the live patch bytes.
        // Leave the retained cache and the admission gate intact.
        if (!state->account->try_reserve(bytes)) { return {}; }
        try {
            return make_reserved_payload(elements, bytes);
        } catch (const std::bad_alloc&) { return {}; }
    }

    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    make_reserved_payload(std::size_t elements, std::size_t bytes) {
        qwen3_5::PreparedMediaPayload* payload = nullptr;
        try {
            payload                 = new qwen3_5::PreparedMediaPayload();
            payload->patches        = std::make_unique<std::uint16_t[]>(elements);
            payload->patch_elements = elements;
        } catch (...) {
            delete payload;
            state->account->release(bytes);
            throw;
        }
        auto account = state->account;
        return std::shared_ptr<qwen3_5::PreparedMediaPayload>(
            payload, [account = std::move(account), bytes](qwen3_5::PreparedMediaPayload* value) {
                delete value;
                account->release(bytes);
            });
    }

    // Retain an embedding loaded from disk in the same LRU and budget as freshly captured ones;
    // returns the payload even when it could not be retained.
    [[nodiscard]] std::shared_ptr<const qwen3_5::PreparedMediaPayload>
    retain_loaded_payload(const MediaCacheKey& key, const std::shared_ptr<const qwen3_5::PreparedMediaPayload>& payload) {
        auto& state_ref        = *state;
        const std::size_t bytes = payload->span().size_bytes();
        std::lock_guard lock(state_ref.mutex);
        ++state_ref.embedding_disk_hits;
        if (auto found = state_ref.ready.find(key); found != state_ref.ready.end()) {
            state_ref.lru.splice(state_ref.lru.begin(), state_ref.lru, found->second.lru);
            return found->second.media.payload;
        }
        if (bytes <= state_ref.capacity_bytes) {
            while (state_ref.retained_bytes > state_ref.capacity_bytes - bytes) {
                if (!state_ref.evict_one_locked()) { break; }
            }
            if (state_ref.retained_bytes <= state_ref.capacity_bytes - bytes) {
                state_ref.lru.push_front(key);
                try {
                    state_ref.ready.emplace(
                        key, Impl::Ready{PreparedMedia{.item = {}, .payload = payload}, bytes,
                                         state_ref.lru.begin()});
                    state_ref.retained_bytes += bytes;
                } catch (...) {
                    state_ref.lru.pop_front();
                    throw;
                }
            } else {
                ++state_ref.oversize_bypasses;
            }
        } else {
            ++state_ref.oversize_bypasses;
        }
        return payload;
    }

    const std::uint32_t threads;
    std::shared_ptr<State> state;
    std::shared_ptr<MediaPreparationGate> request_gate;
    std::shared_ptr<HostWorkerPool> workers;
    VisionDiskTier disk;
};

MediaPreprocessCache::MediaPreprocessCache(std::size_t capacity_bytes,
                                           std::size_t live_capacity_bytes,
                                           std::uint32_t preprocess_threads,
                                           std::string disk_directory,
                                           std::size_t disk_capacity_bytes)
    : impl_(std::make_unique<Impl>(capacity_bytes, live_capacity_bytes, preprocess_threads,
                                   std::move(disk_directory), disk_capacity_bytes)) {}

MediaPreprocessCache::~MediaPreprocessCache() = default;

std::shared_ptr<qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::allocate_payload(std::size_t elements, const PreparationControl& control) {
    return impl_->allocate_payload(elements, control);
}

std::shared_ptr<qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::try_allocate_payload(std::size_t elements) {
    return impl_->try_allocate_payload(elements);
}

MediaPreparationPermit MediaPreprocessCache::acquire_request(const PreparationControl& control,
                                                             std::size_t bytes) const {
    check_preparation_control(control);
    // A prompt without media prepares no patches: it does not wait behind requests that do.
    if (bytes == 0) { return MediaPreparationPermit(impl_->request_gate, 0); }
    MediaPreparationGate& gate = *impl_->request_gate;
    bytes                      = std::min(bytes, gate.capacity);
    std::unique_lock lock(gate.mutex);
    const auto turn = gate.waiting.insert(gate.waiting.end(), gate.next_ticket++);
    for (;;) {
        if (gate.waiting.begin() == turn && gate.held + bytes <= gate.capacity) {
            gate.waiting.erase(turn);
            gate.held += bytes;
            lock.unlock();
            gate.changed.notify_all();
            return MediaPreparationPermit(impl_->request_gate, bytes);
        }
        gate.changed.wait_for(lock, std::chrono::milliseconds(10));
        lock.unlock();
        try {
            check_preparation_control(control);
        } catch (...) {
            lock.lock();
            gate.waiting.erase(turn);
            lock.unlock();
            gate.changed.notify_all();
            throw;
        }
        lock.lock();
    }
}

PendingMedia MediaPreprocessCache::begin_prepare(const MediaCacheKey& key,
                                                 const PreparationControl& control,
                                                 Builder builder) {
    check_preparation_control(control);
    if (key.stage != MediaCacheStage::Patches) {
        throw std::invalid_argument("media preparation requires a patch cache key");
    }
    PendingMedia pending;
    {
        std::lock_guard lock(impl_->state->mutex);
        if (auto found = impl_->state->ready.find(key); found != impl_->state->ready.end()) {
            impl_->state->lru.splice(impl_->state->lru.begin(), impl_->state->lru,
                                     found->second.lru);
            ++impl_->state->hits;
            pending.disposition = MediaCacheDisposition::Hit;
            pending.ready       = found->second.media;
            return pending;
        }
        if (auto found = impl_->state->inflight.find(key); found != impl_->state->inflight.end()) {
            ++impl_->state->singleflight_waits;
            pending.disposition = MediaCacheDisposition::SingleflightWaiter;
            pending.flight      = found->second;
            return pending;
        }
        pending.flight = std::make_shared<MediaCacheFlight>();
        impl_->state->inflight.emplace(key, pending.flight);
        ++impl_->state->misses;
        pending.disposition = MediaCacheDisposition::Producer;
    }

    const auto checkpoint = [control] { check_preparation_control(control); };
    try {
        auto state  = impl_->state;
        auto flight = pending.flight;
        (void)impl_->workers->submit(
            [state = std::move(state), key, control, builder = std::move(builder),
             flight = std::move(flight)]() mutable {
                PreparedMedia built;
                std::exception_ptr error;
                flight->started = Clock::now();
                try {
                    built = builder();
                    check_preparation_control(control);
                    const std::size_t bytes = payload_bytes(built);
                    {
                        std::lock_guard lock(state->mutex);
                        if (bytes <= state->capacity_bytes) {
                            while (state->retained_bytes > state->capacity_bytes - bytes) {
                                if (!state->evict_one_locked()) { break; }
                            }
                            if (state->retained_bytes <= state->capacity_bytes - bytes) {
                                state->lru.push_front(key);
                                state->ready.emplace(key,
                                                     Impl::Ready{built, bytes, state->lru.begin()});
                                state->retained_bytes += bytes;
                            } else {
                                ++state->oversize_bypasses;
                            }
                        } else {
                            ++state->oversize_bypasses;
                        }
                    }
                    flight->bytes = bytes;
                } catch (...) { error = std::current_exception(); }
                const Clock::time_point finished = Clock::now();
                {
                    std::lock_guard lock(flight->mutex);
                    flight->result   = std::move(built);
                    flight->error    = error;
                    flight->finished = finished;
                    flight->done     = true;
                }
                {
                    std::lock_guard lock(state->mutex);
                    state->inflight.erase(key);
                }
                flight->changed.notify_all();
            },
            checkpoint);
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        {
            std::lock_guard lock(pending.flight->mutex);
            pending.flight->error    = error;
            pending.flight->started  = Clock::now();
            pending.flight->finished = pending.flight->started;
            pending.flight->done     = true;
        }
        {
            std::lock_guard lock(impl_->state->mutex);
            impl_->state->inflight.erase(key);
        }
        pending.flight->changed.notify_all();
        std::rethrow_exception(error);
    }
    return pending;
}

PreparedMedia MediaPreprocessCache::get_or_prepare(const MediaCacheKey& key,
                                                   const PreparationControl& control,
                                                   Builder builder,
                                                   MediaCacheRequestStats& request_stats) {
    return await(begin_prepare(key, control, std::move(builder)), control, request_stats);
}

PreparedMedia MediaPreprocessCache::await(const PendingMedia& pending,
                                          const PreparationControl& control,
                                          MediaCacheRequestStats& request_stats) const {
    check_preparation_control(control);
    if (pending.disposition == MediaCacheDisposition::Hit) {
        ++request_stats.hits;
        request_stats.reused_patch_bytes += payload_bytes(pending.ready);
        return pending.ready;
    }
    if (!pending.flight) { throw std::logic_error("pending media has no preprocessing flight"); }
    std::unique_lock lock(pending.flight->mutex);
    while (!pending.flight->done) {
        check_preparation_control(control);
        pending.flight->changed.wait_for(lock, std::chrono::milliseconds(10));
    }
    if (pending.flight->error) { std::rethrow_exception(pending.flight->error); }
    if (pending.disposition == MediaCacheDisposition::Producer) {
        ++request_stats.misses;
        request_stats.built_patch_bytes += pending.flight->bytes;
        request_stats.build_seconds +=
            std::chrono::duration<double>(pending.flight->finished - pending.flight->started)
                .count();
    } else {
        ++request_stats.singleflight_waits;
        request_stats.reused_patch_bytes += pending.flight->bytes;
    }
    return pending.flight->result;
}

std::shared_ptr<const qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::find_vision_embedding(const MediaCacheKey& key, std::size_t elements) {
    if (key.stage != MediaCacheStage::VisionEmbedding || !elements) { return {}; }
    auto& state = *impl_->state;
    std::lock_guard lock(state.mutex);
    const auto found = state.ready.find(key);
    if (found == state.ready.end() || !found->second.media.payload ||
        found->second.media.payload->patch_elements != elements) {
        ++state.embedding_misses;
        return {};
    }
    state.lru.splice(state.lru.begin(), state.lru, found->second.lru);
    ++state.embedding_hits;
    return found->second.media.payload;
}

std::shared_ptr<const qwen3_5::PreparedMediaPayload>
MediaPreprocessCache::capture_vision_embedding(const MediaCacheKey& key, std::size_t elements,
                                               const Writer& write) {
    auto& state = *impl_->state;
    if (key.stage != MediaCacheStage::VisionEmbedding || !elements ||
        elements > state.capacity_bytes / sizeof(std::uint16_t)) {
        return {};
    }
    const std::shared_ptr<qwen3_5::PreparedMediaPayload> payload =
        impl_->try_allocate_payload(elements);
    if (!payload) { return {}; }
    // Do not wait for the device with the cache locked. Publish only after a
    // successful copy. Another request may have finished the same key meanwhile.
    write(payload->mutable_span());
    const auto bytes = payload->span().size_bytes();
    std::lock_guard lock(state.mutex);
    if (auto found = state.ready.find(key); found != state.ready.end()) {
        state.lru.splice(state.lru.begin(), state.lru, found->second.lru);
        return payload;
    }
    try {
        // The same LRU and the same retained budget cover patches and outputs.
        while (state.retained_bytes > state.capacity_bytes - bytes) {
            if (!state.evict_one_locked()) { return payload; }
        }
        state.lru.push_front(key);
        try {
            state.ready.emplace(key, Impl::Ready{PreparedMedia{.item = {}, .payload = payload},
                                                 bytes, state.lru.begin()});
        } catch (...) {
            state.lru.pop_front();
            throw;
        }
        state.retained_bytes += bytes;
    } catch (const std::bad_alloc&) {}
    return payload;
}

namespace {

// Stable, domain-separated serialization: no native struct layout, pointers,
// machine endianness or process state. Shape is part of the identity.
MediaCacheKey embedding_media_key(const runtime::VisionEmbeddingKey& key) {
    constexpr std::string_view domain = "ninfer.vision.embedding.bf16.v1";
    std::array<std::uint8_t, domain.size() + 32 + 32 + 1 + 8 + 8> bytes{};
    auto out = std::copy(domain.begin(), domain.end(), bytes.begin());
    out      = std::copy(key.encoder.begin(), key.encoder.end(), out);
    out      = std::copy(key.input.begin(), key.input.end(), out);
    *out++   = static_cast<std::uint8_t>(key.modality);
    for (auto number : {key.rows, key.width}) {
        for (unsigned shift = 0; shift < 64; shift += 8) {
            *out++ = static_cast<std::uint8_t>(number >> shift);
        }
    }
    return MediaCacheKey{
        .digest   = sha256(bytes),
        .modality = key.modality == runtime::VisionEmbeddingModality::Image ? Modality::Image
                                                                            : Modality::Video,
        .stage    = MediaCacheStage::VisionEmbedding,
    };
}

} // namespace

namespace {

runtime::VisionEmbeddingLease
lease_of(std::shared_ptr<const qwen3_5::PreparedMediaPayload> payload) noexcept {
    if (!payload) { return {}; }
    const auto values = payload->span();
    return {std::shared_ptr<const std::uint16_t>(std::move(payload), values.data()), values.size()};
}

} // namespace

runtime::VisionEmbeddingLease
MediaPreprocessCache::lookup(const runtime::VisionEmbeddingKey& key) noexcept {
    const auto elements = key.elements();
    if (!elements) { return {}; }
    try {
        const MediaCacheKey media = embedding_media_key(key);
        if (auto hit = find_vision_embedding(media, elements)) { return lease_of(std::move(hit)); }
        if (!impl_->disk.enabled()) { return {}; }
        const std::shared_ptr<qwen3_5::PreparedMediaPayload> loaded =
            impl_->try_allocate_payload(elements);
        if (!loaded) { return {}; }
        if (!impl_->disk.load(key, media, loaded->mutable_span())) { return {}; }
        return lease_of(impl_->retain_loaded_payload(media, loaded));
    } catch (...) { return {}; }
}

runtime::VisionEmbeddingLease MediaPreprocessCache::capture(const runtime::VisionEmbeddingKey& key,
                                                            const Writer& write) {
    const auto elements = key.elements();
    if (!elements) { return {}; }
    MediaCacheKey media;
    try {
        media = embedding_media_key(key);
    } catch (const std::bad_alloc&) { return {}; }
    const auto payload = capture_vision_embedding(media, elements, write);
    if (payload && impl_->disk.enabled()) { impl_->disk.store(key, media, payload->span()); }
    return lease_of(payload);
}

void MediaPreprocessCache::clear() noexcept {
    const std::lock_guard lock(impl_->state->mutex);
    while (impl_->state->evict_one_locked()) {}
}

MediaCacheStats MediaPreprocessCache::stats() const {
    MediaCacheStats out;
    {
        std::lock_guard lock(impl_->state->mutex);
        out.capacity_bytes      = impl_->state->capacity_bytes;
        out.live_capacity_bytes = impl_->state->account->limit;
        out.retained_bytes      = impl_->state->retained_bytes;
        out.entries             = impl_->state->ready.size();
        out.inflight            = impl_->state->inflight.size();
        out.hits                = impl_->state->hits;
        out.misses              = impl_->state->misses;
        out.singleflight_waits  = impl_->state->singleflight_waits;
        out.evictions           = impl_->state->evictions;
        out.oversize_bypasses   = impl_->state->oversize_bypasses;
        out.embedding_hits      = impl_->state->embedding_hits;
        out.embedding_misses    = impl_->state->embedding_misses;
        out.embedding_disk_hits = impl_->state->embedding_disk_hits;
    }
    out.disk_capacity_bytes                = impl_->disk.capacity_bytes();
    out.live_bytes                         = impl_->state->account->current();
    const HostWorkerPool::Snapshot workers = impl_->workers->snapshot();
    out.preprocess_threads                 = workers.threads;
    out.queued_tasks                       = workers.queued;
    out.active_tasks                       = workers.active;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
