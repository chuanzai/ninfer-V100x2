#include "serve/console_api.h"

#include <iostream>
#include <string>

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

    if (failures == 0) { std::cout << "console api tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
