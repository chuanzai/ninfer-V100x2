#include "serve/console_api.h"

#include <iostream>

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
    options.max_context = 512000;
    options.kv_cache = KvCacheStorage::Int8Group64;
    options.speculative.backend = SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 4;
    options.sampling_overrides.top_p = 0.75F;

    ConsoleEngineStats engine;
    engine.attached = true;
    engine.model_id = "Qwen4-35B-A3B";
    engine.sampling_defaults = ModelSamplingDefaults{};
    engine.sampling_defaults->thinking = SamplingPreset{
        .temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .min_p = 0.01F};
    engine.sampling_defaults->non_thinking = SamplingPreset{
        .temperature = 0.7F, .top_k = 20, .top_p = 0.8F,
        .presence_penalty = 1.5F};

    ConsoleApi api("");
    const auto body = api.overview(options, engine);
    int failures = 0;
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

    ConsoleEngineStats fallback;
    fallback.attached = true;
    fallback.model_id = "fallback-model";
    const auto fallback_body = api.overview(options, fallback);
    failures += check(fallback_body.at("sampling").at("available") == false,
                      "fallback must not invent sampling defaults without a live service");

    if (failures == 0) { std::cout << "console api tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
