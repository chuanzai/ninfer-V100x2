#include "serve/console_api.h"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::serve;

    ServeOptions options;
    options.max_context       = 524288;
    options.kv_cache          = KvCacheStorage::BFloat16;
    options.speculative.backend = SpeculativeBackend::None;
    options.speculative.automatic = true;
    options.build_version      = "untagged+0ec2ba3d4-dirty";
    options.build_toolchain    = "nvcc 12.8.93, 70";

    ConsoleEngineStats engine;
    engine.attached               = true;
    engine.model_id               = "NemoChonk-Nano-95B-A7B";
    engine.has_effective_options  = true;
    engine.kv_cache               = "fp8-e4m3-row256";
    engine.speculative_backend    = "mtp";
    engine.speculative_draft_tokens = 2;
    engine.sampling_defaults = ModelSamplingDefaults{};
    engine.sampling_defaults->thinking = SamplingPreset{
        .temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .min_p = 0.01F};
    engine.sampling_defaults->non_thinking = SamplingPreset{
        .temperature = 0.7F, .top_k = 20, .top_p = 0.8F,
        .presence_penalty = 1.5F};
    options.sampling_overrides.top_p = 0.75F;

    ConsoleApi api("");
    const auto body = api.overview(options, engine);
    int failures = 0;
    failures += check(body.at("engine").at("kv") == "fp8-e4m3-row256",
                      "console must report the resolved KV format");
    failures += check(body.at("engine").at("spec") == "mtp",
                      "console must report the resolved speculative backend");
    failures += check(body.at("engine").at("draft_tokens") == 2,
                      "console must report the resolved draft window");
    failures += check(body.at("version").at("build_id") == "0ec2ba3d4-dirty",
                      "console must expose the build id separately");
    failures += check(body.at("version").at("built") == "nvcc 12.8.93, 70",
                      "console must preserve the toolchain string");
    failures += check(body.at("sampling").at("available") == true,
                      "console must expose live model sampling defaults");
    failures += check(body.at("sampling").at("thinking").at("temperature") == 1.0F &&
                          body.at("sampling").at("thinking").at("top_p") == 0.75F,
                      "console must combine model presets with server sampling overrides");
    failures += check(body.at("sampling").at("non_thinking").at("presence_penalty") == 1.5F &&
                          body.at("sampling").at("overridden") == true,
                      "console must preserve mode-specific sampling and report overrides");

    options.greedy = true;
    const auto greedy_body = api.overview(options, engine);
    failures += check(greedy_body.at("sampling").at("thinking").at("temperature") == 0.0F &&
                          greedy_body.at("sampling").at("non_thinking").at("temperature") == 0.0F &&
                          greedy_body.at("sampling").at("greedy") == true,
                      "console must report forced greedy sampling in both modes");
    options.greedy = false;

    // Without a live service snapshot, explicit ServeOptions still provide a useful fallback.
    ConsoleEngineStats fallback;
    fallback.attached  = true;
    fallback.model_id  = "fallback-model";
    options.kv_cache   = KvCacheStorage::Fp8E4M3Row256;
    options.speculative.backend = SpeculativeBackend::DFlash2;
    options.speculative.draft_tokens = 7;
    const auto fallback_body = api.overview(options, fallback);
    failures += check(fallback_body.at("engine").at("kv") == "fp8-e4m3-row256",
                      "fallback must not collapse FP8 KV to BF16");
    failures += check(fallback_body.at("engine").at("spec") == "dflash2",
                      "fallback must preserve non-MTP speculative backends");
    failures += check(fallback_body.at("engine").at("draft_tokens") == 7,
                      "fallback must preserve the configured draft window");
    failures += check(fallback_body.at("sampling").at("available") == false,
                      "fallback must not invent sampling defaults without a live service");

    // Per-lane prefill progress and speed: prefilled_tokens comes from the engine snapshot and
    // its delta between polls gives the lane's live prefill tok/s.
    ConsoleEngineStats prefill_engine;
    prefill_engine.attached       = true;
    prefill_engine.model_id       = "prefill-model";
    prefill_engine.residency_state = "gpu";
    ConsoleEngineStats::LaneStats lane;
    lane.occupied         = true;
    lane.prefilling       = true;
    lane.prompt_tokens    = 1000;
    lane.prefilled_tokens = 100;
    lane.request_id       = 42;
    prefill_engine.lanes.push_back(lane);
    options.max_concurrency = 1;
    const auto first_prefill = api.overview(options, prefill_engine);
    failures += check(first_prefill.at("lanes").at(0).at("prefilled_tokens") == 100 &&
                          first_prefill.at("lanes").at(0).at("prompt_tokens") == 1000,
                      "console must expose prefill progress per lane");
    lane.prefilled_tokens = 400;
    prefill_engine.lanes[0].prefilled_tokens = 400;
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    const auto second_prefill = api.overview(options, prefill_engine);
    const auto& lane_body = second_prefill.at("lanes").at(0);
    failures += check(lane_body.at("prefill_tok_s").is_number() &&
                          lane_body.at("prefill_tok_s").get<double>() > 0.0,
                      "console must report a per-lane prefill speed from progress deltas");
    // A different request on the same lane resets the delta instead of reporting a bogus speed.
    prefill_engine.lanes[0].request_id       = 43;
    prefill_engine.lanes[0].prefilled_tokens = 10;
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    const auto third_prefill = api.overview(options, prefill_engine);
    failures += check(third_prefill.at("lanes").at(0).at("prefill_tok_s").is_null(),
                      "console must not report a prefill speed across different requests");

    if (failures == 0) { std::cout << "console api tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
