// Qualification of `StageLink`, the boundary transfer between pipeline stages.
//
// Three ranks are placed on device 0 so the protocol can be tested without a second card, with
// `force_staged` selecting the real pinned host path rather than the same-device shortcut. On a host
// with multiple physical cards, the cross-device cases also exercise Peer in both directions,
// including graph capture and the receiver-owned slot; without peer access they verify StagedHost.
//
// The reuse ordering is asserted on the captured graph rather than by racing two streams: a race
// harness has no power on Windows, where holding one stream also stalls the driver's submission of
// another stream's copies whether or not the fence exists. The graph states the dependency outright.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_parallel.h"
#include "core/stage_link.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

namespace {

using ninfer::test::cuda_unavailable;

int expect(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "expectation failed: " << label << '\n';
    return 1;
}

template <class Fn>
int expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) {
        return 0;
    }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    return 1;
}

std::vector<std::uint8_t> pattern(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t index = 0; index < bytes; ++index) {
        out[index] = static_cast<std::uint8_t>((index * 31U + seed * 97U + 1U) & 0xFFU);
    }
    return out;
}

int expect_payload(const std::vector<std::uint8_t>& actual, const std::vector<std::uint8_t>& want,
                   const char* label) {
    if (actual == want) { return 0; }
    std::size_t first = 0;
    while (first < want.size() && actual[first] == want[first]) { ++first; }
    std::cerr << "expectation failed: " << label << " (first difference at byte " << first
              << ": got " << static_cast<int>(actual[first]) << ", wanted "
              << static_cast<int>(want[first]) << ")\n";
    return 1;
}

class DeviceBytes {
public:
    explicit DeviceBytes(std::size_t bytes) : bytes_(bytes) {
        CUDA_CHECK(cudaGetDevice(&device_));
        ninfer::DeviceBinding bind(device_);
        CUDA_CHECK(cudaMalloc(&data_, bytes));
    }
    ~DeviceBytes() {
        if (data_ == nullptr) { return; }
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) { return; }
        if (cudaSetDevice(device_) == cudaSuccess) {
            (void)cudaFree(data_);
            (void)cudaSetDevice(previous);
        } else {
            (void)cudaGetLastError();
        }
    }
    DeviceBytes(const DeviceBytes&)            = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;

    [[nodiscard]] void* get() const noexcept { return data_; }
    void upload(const std::vector<std::uint8_t>& bytes) const {
        ninfer::DeviceBinding bind(device_);
        CUDA_CHECK(cudaMemcpy(data_, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    // cudaMemset is asynchronous with respect to the host and the rank streams are non-blocking, so
    // settle it before a transfer that would otherwise race the zeroing.
    void clear() const {
        ninfer::DeviceBinding bind(device_);
        CUDA_CHECK(cudaMemset(data_, 0, bytes_));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    [[nodiscard]] std::vector<std::uint8_t> download() const {
        ninfer::DeviceBinding bind(device_);
        std::vector<std::uint8_t> out(bytes_);
        CUDA_CHECK(cudaMemcpy(out.data(), data_, bytes_, cudaMemcpyDeviceToHost));
        return out;
    }

private:
    void* data_       = nullptr;
    std::size_t bytes_ = 0;
    int device_        = 0;
};

std::vector<cudaGraphNode_t> graph_nodes(cudaGraph_t graph) {
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    if (count != 0) { CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count)); }
    return nodes;
}

// The one memcpy node of `kind` that reads `source` or writes `destination`. Null if none matches
// or the identity is ambiguous.
cudaGraphNode_t find_memcpy(cudaGraph_t graph, cudaMemcpyKind kind, const void* source,
                            const void* destination) {
    cudaGraphNode_t found = nullptr;
    for (const cudaGraphNode_t node : graph_nodes(graph)) {
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeMemcpy) { continue; }
        cudaMemcpy3DParms params{};
        CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &params));
        if (params.kind != kind) { continue; }
        if (source != nullptr && params.srcPtr.ptr != source) { continue; }
        if (destination != nullptr && params.dstPtr.ptr != destination) { continue; }
        if (found != nullptr) { return nullptr; }
        found = node;
    }
    return found;
}

cudaGraphNode_t find_device_memcpy(cudaGraph_t graph, const void* source,
                                   const void* destination) {
    cudaGraphNode_t node = find_memcpy(graph, cudaMemcpyDeviceToDevice, source, destination);
    return node != nullptr ? node
                           : find_memcpy(graph, cudaMemcpyDefault, source, destination);
}

bool depends_on(cudaGraph_t graph, cudaGraphNode_t from, cudaGraphNode_t to) {
    std::size_t edges = 0;
    // CUDA 13 dropped the four-argument form: the edge-data array is passed explicitly.
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
#else
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, &edges));
#endif
    std::vector<cudaGraphNode_t> sources(edges);
    std::vector<cudaGraphNode_t> destinations(edges);
    if (edges != 0) {
#if CUDART_VERSION >= 13000
        CUDA_CHECK(cudaGraphGetEdges(graph, sources.data(), destinations.data(), nullptr, &edges));
#else
        CUDA_CHECK(cudaGraphGetEdges(graph, sources.data(), destinations.data(), &edges));
#endif
    }
    std::deque<cudaGraphNode_t> pending{from};
    std::vector<cudaGraphNode_t> seen{from};
    while (!pending.empty()) {
        const cudaGraphNode_t node = pending.front();
        pending.pop_front();
        if (node == to) { return true; }
        for (std::size_t edge = 0; edge < edges; ++edge) {
            if (sources[edge] != node) { continue; }
            const cudaGraphNode_t next = destinations[edge];
            if (std::find(seen.begin(), seen.end(), next) != seen.end()) { continue; }
            seen.push_back(next);
            pending.push_back(next);
        }
    }
    return false;
}

// Payloads below, at and above the pipelining threshold, and one that does not divide evenly into
// pieces.
constexpr std::size_t kSizes[] = {4096, 100U << 10, 1U << 20, (3U << 20) + 37};
constexpr std::size_t kSlotBytes = (3U << 20) + 4096;

// Every peer sends its input back and rank 0 keeps the replies side by side. Calls alternate between
// the two slots and between one piece and four, eagerly, inside one capture that is replayed, and
// eagerly again.
int check_expert_exchange(const ninfer::DeviceContext& ctx, bool force_staged,
                          bool graph_waits = false) {
    int failures = 0;
    constexpr std::size_t large = ninfer::kLinkMinimumPipelinedBytes + 13;
    constexpr std::size_t sizes[] = {large, 4096, 4096, large, large};
    ninfer::ExpertParallelExchange exchange(ctx, large, large, force_staged, graph_waits);
    const auto root = ctx.rank(0).stream;
    std::vector<std::unique_ptr<DeviceBytes>> inputs, outputs;
    for (const std::size_t bytes : sizes) {
        inputs.push_back(std::make_unique<DeviceBytes>(bytes));
        outputs.push_back(std::make_unique<DeviceBytes>((ctx.size() - 1) * bytes));
    }
    const auto fill = [&](std::uint32_t seed) {
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            inputs[call]->upload(pattern(sizes[call], seed + std::uint32_t(call)));
            outputs[call]->clear();
        }
        ctx.synchronize();
    };
    const auto queue = [&] {
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            const std::size_t bytes = sizes[call];
            const auto slot         = exchange.send(inputs[call]->get(), bytes, root);
            for (std::size_t rank = 1; rank < ctx.size(); ++rank) {
                ninfer::RankBinding bind(ctx, rank);
                const auto stream    = ctx.rank(rank).stream;
                const auto* received = exchange.receive(rank, bytes, slot, stream);
                CUDA_CHECK(cudaMemcpyAsync(exchange.part(rank), received, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                exchange.reply(rank, bytes, slot, stream);
            }
            const auto replies = exchange.collect(root);
            for (std::size_t peer = 0; peer < replies.size(); ++peer) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(outputs[call]->get()) + peer * bytes,
                    replies[peer], bytes, cudaMemcpyDeviceToDevice, root));
            }
        }
    };
    const auto check_round = [&](std::uint32_t seed, const char* label) {
        ctx.synchronize();
        for (std::size_t call = 0; call < inputs.size(); ++call) {
            const auto sent = pattern(sizes[call], seed + std::uint32_t(call));
            std::vector<std::uint8_t> want;
            for (std::size_t peer = 1; peer < ctx.size(); ++peer) {
                want.insert(want.end(), sent.begin(), sent.end());
            }
            failures += expect_payload(outputs[call]->download(), want, label);
        }
    };
    fill(200);
    queue();
    check_round(200, "an eager expert exchange delivers every peer's bytes");

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
    queue();
    const cudaError_t end = cudaStreamEndCapture(root, &graph);
    failures += expect(end == cudaSuccess && graph != nullptr,
                       "the calls of an expert exchange capture into one graph");
    if (end == cudaSuccess && graph != nullptr) {
        cudaGraphExec_t executable = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (const std::uint32_t seed : {300U, 400U}) {
            fill(seed);
            CUDA_CHECK(cudaGraphLaunch(executable, root));
            check_round(seed, "a replayed expert exchange delivers every peer's bytes");
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        (void)cudaGetLastError();
    }
    fill(500);
    queue();
    check_round(500, "an eager expert exchange after a capture delivers every peer's bytes");
    return failures;
}

// Check both directions on two physical cards. The automatic link must select Peer only when UVA
// and both directions of the UVA async peer probe are available; the forced link always uses the
// host fallback. Payloads cross the ring repeatedly, including the four-piece large-payload path.
int check_cross_device_link(const ninfer::DeviceContext& ctx) {
    int failures = 0;
    const auto check_direction = [&](std::size_t from, std::size_t to) {
        const bool peer = ctx.rank(from).props.unifiedAddressing &&
                          ctx.rank(to).props.unifiedAddressing && ctx.peer_access(from, to) &&
                          ctx.peer_access(to, from);
        const auto expected = peer ? ninfer::LinkTransport::Peer
                                   : ninfer::LinkTransport::StagedHost;
        ninfer::StageLink automatic(ctx, from, to, {.slot_bytes = kSlotBytes, .slots = 2});
        failures += expect(automatic.transport() == expected,
                           "cross-device transport follows UVA and bidirectional peer access");
        if (automatic.transport() == ninfer::LinkTransport::Peer) {
            std::cout << "stage link peer " << ctx.rank(from).device << "->"
                      << ctx.rank(to).device << '\n';
        }
        ninfer::StageLink staged(ctx, from, to,
                                 {.slot_bytes = kSlotBytes, .slots = 2, .force_staged = true});
        failures += expect(staged.transport() == ninfer::LinkTransport::StagedHost,
                           "force_staged keeps the cross-device host fallback");
        for (ninfer::StageLink* link : {&automatic, &staged}) {
            for (const std::size_t bytes : kSizes) {
                ninfer::RankBinding source_bind(ctx, from);
                DeviceBytes source(bytes);
                ninfer::RankBinding destination_bind(ctx, to);
                DeviceBytes destination(bytes);
                for (std::uint32_t round = 0; round < 4; ++round) {
                    const auto sent = pattern(
                        bytes, round + 1 + static_cast<std::uint32_t>(from * 10 + to));
                    source.upload(sent);
                    destination.clear();
                    const std::size_t slot = round % link->slots();
                    link->send(source.get(), bytes, slot, ctx.rank(from).stream);
                    link->recv(destination.get(), bytes, slot, ctx.rank(to).stream);
                    ctx.synchronize();
                    failures += expect_payload(
                        destination.download(), sent,
                        link->transport() == ninfer::LinkTransport::Peer
                            ? "peer cross-device transfer delivers its bytes"
                            : "cross-device staged transfer delivers its bytes");
                }
            }
        }
    };
    check_direction(0, 1);
    check_direction(1, 0);
    return failures;
}

// Capture one complete cross-device transfer into the sender's graph. For Peer, inspect the memcpy
// nodes as well as the bytes: the send must target a slot owned by the receiver and the receive must
// read that same slot, rather than silently becoming another host-staged path.
int check_cross_device_graph(const ninfer::DeviceContext& ctx) {
    int failures = 0;
    constexpr std::size_t from = 0;
    constexpr std::size_t to   = 1;
    ninfer::StageLink link(ctx, from, to, {.slot_bytes = kSlotBytes, .slots = 2});
    // One piece keeps the graph-node identity lookup unambiguous; the eager cases above cover the
    // four-piece path, and the expert-exchange graph cases replay large payloads too.
    constexpr std::size_t bytes = 4096;
    ninfer::RankBinding source_bind(ctx, from);
    DeviceBytes source(bytes);
    ninfer::RankBinding destination_bind(ctx, to);
    DeviceBytes destination(bytes);
    const auto sent = pattern(bytes, 1200);
    source.upload(sent);
    destination.clear();

    cudaEvent_t join = nullptr;
    {
        ninfer::RankBinding bind(ctx, to);
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    }
    cudaGraph_t graph = nullptr;
    {
        ninfer::RankBinding capture_bind(ctx, from);
        CUDA_CHECK(
            cudaStreamBeginCapture(ctx.rank(from).stream, cudaStreamCaptureModeThreadLocal));
        link.send(source.get(), bytes, 0, ctx.rank(from).stream);
        link.recv(destination.get(), bytes, 0, ctx.rank(to).stream);
        {
            ninfer::RankBinding bind(ctx, to);
            CUDA_CHECK(cudaEventRecord(join, ctx.rank(to).stream));
        }
        CUDA_CHECK(cudaStreamWaitEvent(ctx.rank(from).stream, join, 0));
        const cudaError_t end = cudaStreamEndCapture(ctx.rank(from).stream, &graph);
        failures += expect(end == cudaSuccess && graph != nullptr,
                           "a complete cross-device transfer captures into one graph");
        if (end == cudaSuccess && graph != nullptr) {
            if (link.transport() == ninfer::LinkTransport::Peer) {
                const cudaGraphNode_t send_node =
                    find_device_memcpy(graph, source.get(), nullptr);
                const cudaGraphNode_t recv_node =
                    find_device_memcpy(graph, nullptr, destination.get());
                failures += expect(send_node != nullptr && recv_node != nullptr,
                                   "peer capture contains the UVA send and local receive");
                if (send_node != nullptr && recv_node != nullptr) {
                    cudaMemcpy3DParms send_params{};
                    cudaMemcpy3DParms recv_params{};
                    CUDA_CHECK(cudaGraphMemcpyNodeGetParams(send_node, &send_params));
                    CUDA_CHECK(cudaGraphMemcpyNodeGetParams(recv_node, &recv_params));
                    failures += expect(
                        ninfer::memory_device(send_params.dstPtr.ptr) == ctx.rank(to).device,
                        "peer send writes the receiver-owned slot");
                    failures += expect(recv_params.srcPtr.ptr == send_params.dstPtr.ptr,
                                       "peer receive reads the same receiver-owned slot");
                }
            }
            cudaGraphExec_t executable = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(executable, ctx.rank(from).stream));
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent,
                                       "the captured cross-device transfer delivers its bytes");
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            (void)cudaGetLastError();
        }
    }
    {
        ninfer::RankBinding bind(ctx, to);
        CUDA_CHECK(cudaEventDestroy(join));
    }
    return failures;
}

// Payload halves captured into separate graphs, with fences issued eagerly between launches. This is
// the per-stage pipeline shape: no event crosses a graph. The helper is used on one card with
// StagedHost and on real card pairs with the automatically selected transport in both directions.
int check_separate_graphs(const ninfer::DeviceContext& ctx, std::size_t from_rank,
                          std::size_t to_rank, bool force_staged) {
    int failures = 0;
    ninfer::StageLink link(ctx, from_rank, to_rank,
                           {.slot_bytes = kSlotBytes, .force_staged = force_staged});
    constexpr std::size_t bytes = 1U << 20;
    ninfer::RankBinding source_bind(ctx, from_rank);
    DeviceBytes source(bytes);
    ninfer::RankBinding destination_bind(ctx, to_rank);
    DeviceBytes destination(bytes);
    const cudaStream_t from = ctx.rank(from_rank).stream;
    const cudaStream_t to   = ctx.rank(to_rank).stream;

    // One graph per slot: the slot index is baked into the memcpy node.
    cudaGraphExec_t send_exec[2]{};
    cudaGraphExec_t recv_exec[2]{};
    for (std::size_t slot = 0; slot < 2; ++slot) {
        cudaGraph_t send_graph = nullptr;
        {
            ninfer::RankBinding bind(ctx, from_rank);
            CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
            link.send_payload(source.get(), bytes, slot, from);
            CUDA_CHECK(cudaStreamEndCapture(from, &send_graph));
            CUDA_CHECK(cudaGraphInstantiate(&send_exec[slot], send_graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(send_graph));
        }
        cudaGraph_t recv_graph = nullptr;
        {
            ninfer::RankBinding bind(ctx, to_rank);
            CUDA_CHECK(cudaStreamBeginCapture(to, cudaStreamCaptureModeThreadLocal));
            link.recv_payload(destination.get(), bytes, slot, to);
            CUDA_CHECK(cudaStreamEndCapture(to, &recv_graph));
            CUDA_CHECK(cudaGraphInstantiate(&recv_exec[slot], recv_graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(recv_graph));
        }
    }

    for (std::uint32_t round = 0; round < 8; ++round) {
        const std::size_t slot = round % 2;
        const auto sent        = pattern(bytes, 500 + round);
        source.upload(sent);
        destination.clear();
        {
            ninfer::RankBinding bind(ctx, from_rank);
            link.wait_drained(slot, from);
            CUDA_CHECK(cudaGraphLaunch(send_exec[slot], from));
            link.mark_filled(slot, from);
        }
        {
            ninfer::RankBinding bind(ctx, to_rank);
            link.wait_filled(slot, to);
            CUDA_CHECK(cudaGraphLaunch(recv_exec[slot], to));
            link.mark_drained(slot, to);
        }
        ctx.synchronize();
        failures += expect_payload(destination.download(), sent,
                                   "payload halves delivered through separate graphs");
    }
    for (std::size_t slot = 0; slot < 2; ++slot) {
        {
            ninfer::RankBinding bind(ctx, from_rank);
            CUDA_CHECK(cudaGraphExecDestroy(send_exec[slot]));
        }
        {
            ninfer::RankBinding bind(ctx, to_rank);
            CUDA_CHECK(cudaGraphExecDestroy(recv_exec[slot]));
        }
    }
    return failures;
}

int run() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);
    CUDA_CHECK(cudaSetDevice(0));

    int failures = 0;

    // The context itself spans more than two ranks now.
    const int device_ids[3] = {0, 0, 0};
    ninfer::DeviceContext ctx(std::span<const int>(device_ids, 3));
    failures += expect(ctx.size() == 3, "a context holds three ranks");
    failures += expect(ctx.model_parallel(), "three ranks are model parallel");
    for (std::size_t rank = 0; rank < ctx.size(); ++rank) {
        failures += expect(ctx.rank(rank).index == rank, "a rank knows its own index");
        failures += expect(ctx.rank(rank).stream != nullptr, "each rank owns a compute stream");
    }
    failures += expect(ctx.rank(0).stream != ctx.rank(1).stream &&
                           ctx.rank(1).stream != ctx.rank(2).stream,
                       "ranks on one card still get distinct streams");
    failures += expect(ctx.same_physical_device(0, 2), "ranks sharing a card are grouped");
    failures += expect_throws([&] { (void)ctx.rank(3); }, "a rank past the end is rejected");

    // A ring of device slots past the card is refused as DeviceMemoryExhausted, which a load that
    // chose its own drafts takes as the cue to load again without them.
    {
        std::size_t free  = 0;
        std::size_t total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        bool exhausted = false;
        try {
            ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = total + (1ULL << 30)});
        } catch (const ninfer::DeviceMemoryExhausted&) {
            exhausted = true;
        }
        failures += expect(exhausted, "device slots past the card are DeviceMemoryExhausted");
        failures += expect(cudaGetLastError() == cudaSuccess, "the refusal leaves no last error");
    }

    // The expert exchange: three ranks of one card, by links and forced to the shared download, then
    // ranks over the cards of the host, where one on rank 0's card keeps its link beside the others'
    // download.
    failures += check_expert_exchange(ctx, false);
    failures += check_expert_exchange(ctx, true);
    // Captured calls whose replies rank 0's stream receives, as in a graph that waits for a host
    // service.
    failures += check_expert_exchange(ctx, false, true);
    failures += check_expert_exchange(ctx, true, true);
    if (count > 1) {
        const int spread[4] = {0, 1, 2, 0};
        for (const std::size_t ranks : {2U, 3U, 4U}) {
            if (ranks > 2 && count < 3) { continue; }
            ninfer::DeviceContext cards(std::span<const int>(spread, ranks));
            if (ranks == 2) {
                failures += check_cross_device_link(cards);
                failures += check_cross_device_graph(cards);
                failures += check_separate_graphs(cards, 0, 1, false);
                failures += check_separate_graphs(cards, 1, 0, false);
                failures += check_expert_exchange(cards, true);
                failures += check_expert_exchange(cards, true, true);
            }
            failures += check_expert_exchange(cards, false);
            failures += check_expert_exchange(cards, false, true);
        }
        CUDA_CHECK(cudaSetDevice(ctx.rank(0).device)); // the last context left another card current
    }

    // 1. Byte integrity, every transport and size, ring reused many times over.
    for (const bool force_staged : {true, false}) {
        ninfer::StageLink link(ctx, 0, 1,
                               {.slot_bytes = kSlotBytes, .slots = 2, .force_staged = force_staged});
        failures += expect(link.transport() == (force_staged ? ninfer::LinkTransport::StagedHost
                                                              : ninfer::LinkTransport::Local),
                           "transport follows the topology and the override");
        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        for (const std::size_t bytes : kSizes) {
            DeviceBytes source(bytes);
            DeviceBytes destination(bytes);
            for (std::uint32_t round = 0; round < 8; ++round) {
                const auto sent = pattern(bytes, round + 1);
                source.upload(sent);
                destination.clear();
                link.send(source.get(), bytes, round % link.slots(), from);
                link.recv(destination.get(), bytes, round % link.slots(), to);
                ctx.synchronize();
                failures += expect_payload(destination.download(), sent,
                                           force_staged ? "staged transfer delivers its bytes"
                                                        : "local transfer delivers its bytes");
            }
        }
    }

    // 2. Two hops, 0 -> 1 -> 2, which is a three-stage pipeline's boundaries.
    {
        ninfer::StageLink first(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        ninfer::StageLink second(ctx, 1, 2, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes a(bytes), b(bytes), c(bytes);
        const auto sent = pattern(bytes, 77);
        a.upload(sent);
        b.clear();
        c.clear();
        first.send(a.get(), bytes, 0, ctx.rank(0).stream);
        first.recv(b.get(), bytes, 0, ctx.rank(1).stream);
        second.send(b.get(), bytes, 0, ctx.rank(1).stream);
        second.recv(c.get(), bytes, 0, ctx.rank(2).stream);
        ctx.synchronize();
        failures += expect_payload(c.download(), sent, "a payload crosses two stage boundaries");
    }

    // 3. Payload halves captured into separate graphs, fences issued eagerly between launches.
    failures += check_separate_graphs(ctx, 0, 1, true);

    // 4. Reuse ordering, read off the graph. Two sends through the same slot with one receive
    //    between them: the second send's D2H must depend on the receive's H2D, or it could overwrite
    //    staging the receiver is still reading.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes first_source(bytes), second_source(bytes), first_destination(bytes),
            second_destination(bytes);
        const auto first  = pattern(bytes, 900);
        const auto second = pattern(bytes, 901);
        first_source.upload(first);
        second_source.upload(second);
        first_destination.clear();
        second_destination.clear();

        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        cudaEvent_t join        = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));

        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal));
        link.send(first_source.get(), bytes, 0, from);
        link.recv(first_destination.get(), bytes, 0, to);
        link.send(second_source.get(), bytes, 0, from);
        link.recv(second_destination.get(), bytes, 0, to);
        // The receiving rank forked into the capture through the fence; join it back so the
        // capture can close on its origin stream.
        CUDA_CHECK(cudaEventRecord(join, to));
        CUDA_CHECK(cudaStreamWaitEvent(from, join, 0));
        CUDA_CHECK(cudaStreamEndCapture(from, &graph));
        failures += expect(graph != nullptr, "two eager transfers capture into one graph");

        const cudaGraphNode_t first_upload =
            find_memcpy(graph, cudaMemcpyHostToDevice, nullptr, first_destination.get());
        const cudaGraphNode_t second_download =
            find_memcpy(graph, cudaMemcpyDeviceToHost, second_source.get(), nullptr);
        if (first_upload == nullptr || second_download == nullptr) {
            failures += expect(false, "the graph carries both transfers' first pieces");
        } else {
            failures += expect(depends_on(graph, first_upload, second_download),
                               "reusing a slot waits for the receiver to drain it");
        }

        cudaGraphExec_t executable = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, from));
        ctx.synchronize();
        failures += expect_payload(first_destination.download(), first,
                                   "the first captured transfer delivers its payload");
        failures += expect_payload(second_destination.download(), second,
                                   "the second captured transfer delivers its payload");
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaEventDestroy(join));
    }

    // 6. One slot used eagerly, then inside a capture, then eagerly again: the capture must not wait
    //    on an event that was last recorded outside it (cudaErrorStreamCaptureIsolation), and the
    //    eager use after it must still be ordered.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = kSlotBytes, .force_staged = true});
        const std::size_t bytes = 1U << 20;
        DeviceBytes source(bytes);
        DeviceBytes destination(bytes);
        const cudaStream_t from = ctx.rank(0).stream;
        const cudaStream_t to   = ctx.rank(1).stream;
        cudaEvent_t join        = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));

        const auto eager_round = [&](std::uint32_t seed, const char* label) {
            const auto sent = pattern(bytes, seed);
            source.upload(sent);
            destination.clear();
            link.send(source.get(), bytes, 0, from);
            link.recv(destination.get(), bytes, 0, to);
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent, label);
        };
        eager_round(700, "eager use before a capture delivers its bytes");

        cudaGraph_t graph = nullptr;
        const cudaError_t begin = cudaStreamBeginCapture(from, cudaStreamCaptureModeThreadLocal);
        failures += expect(begin == cudaSuccess, "capture begins after eager use of the slot");
        link.send(source.get(), bytes, 0, from);
        link.recv(destination.get(), bytes, 0, to);
        CUDA_CHECK(cudaEventRecord(join, to));
        CUDA_CHECK(cudaStreamWaitEvent(from, join, 0));
        const cudaError_t end = cudaStreamEndCapture(from, &graph);
        failures += expect(end == cudaSuccess && graph != nullptr,
                           "a capture over a slot last used eagerly does not wait on the eager fence");
        if (end == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            const auto sent = pattern(bytes, 701);
            source.upload(sent);
            destination.clear();
            CUDA_CHECK(cudaGraphLaunch(exec, from));
            ctx.synchronize();
            failures += expect_payload(destination.download(), sent,
                                       "the captured use delivers its bytes on replay");
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            (void)cudaGetLastError();
        }
        eager_round(702, "eager use after a capture delivers its bytes");
        CUDA_CHECK(cudaEventDestroy(join));
    }

    // 5. Misuse is refused rather than corrupting a neighbouring slot.
    {
        ninfer::StageLink link(ctx, 0, 1, {.slot_bytes = 4096, .slots = 2, .force_staged = true});
        DeviceBytes buffer(8192);
        failures += expect_throws(
            [&] { link.send(buffer.get(), 8192, 0, ctx.rank(0).stream); },
            "a payload larger than the slot is rejected");
        failures += expect_throws([&] { link.send(buffer.get(), 16, 2, ctx.rank(0).stream); },
                                  "a slot past the ring is rejected");
        failures += expect_throws(
            [&] {
                ninfer::StageLink bad(ctx, 0, 5, {.slot_bytes = 16});
            },
            "a rank outside the context is rejected");
        failures += expect_throws(
            [&] {
                ninfer::StageLink bad(ctx, 0, 1, {.slot_bytes = 0});
            },
            "an empty slot is rejected");
        ctx.synchronize();
    }

    if (failures != 0) { return 1; }
    std::cout << "stage link protocol holds\n";
    return 0;
}

} // namespace

int run_stage_link_test() {
    try {
        const auto shares = [](std::initializer_list<int> devices) {
            return ninfer::share_expert_input(std::span<const int>(devices.begin(), devices.size()));
        };
        int failures = expect(!shares({0, 1}), "one rank on another card has a link of its own");
        failures += expect(shares({0, 1, 2}), "two cards share a download");
        failures += expect(shares({0, 1, 1}), "two ranks of one other card share a download");
        failures += expect(!shares({0, 0, 0}), "ranks of one card have links of their own");
        failures += expect(!shares({0, 0, 1}), "a rank on rank 0's card does not count");
        failures += expect(shares({0, 0, 1, 2}), "two cards share beside a rank on rank 0's card");
        return failures + run();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
}
