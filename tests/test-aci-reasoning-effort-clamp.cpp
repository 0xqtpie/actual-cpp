// Tests for common_chat_templates_clamp_reasoning_effort.
//
// Templates that validate reasoning_effort (e.g. tencent-Hy3 accepts only
// no_think/low/high) raise on values outside their native enum, turning a
// client knob into a hard request failure. The clamp maps rejected values to
// the nearest accepted rung instead.

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#undef NDEBUG
#include <cassert>

#include "chat.h"

static std::string read_file(const std::string & path) {
    std::ifstream fs(path, std::ios_base::binary);
    if (!fs.is_open()) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::stringstream ss;
    ss << fs.rdbuf();
    return ss.str();
}

static common_chat_templates_ptr load_template(const std::string & path) {
    return common_chat_templates_ptr(common_chat_templates_init(/* model = */ nullptr, read_file(path)));
}

static void expect_clamp(const common_chat_templates * tmpls,
                         const std::string &           requested,
                         const std::string &           expected) {
    const auto clamp = common_chat_templates_clamp_reasoning_effort(tmpls, requested);
    if (clamp.drop || clamp.value != expected) {
        std::cerr << "FAIL: requested '" << requested << "' expected '" << expected << "' got "
                  << (clamp.drop ? "<dropped>" : "'" + clamp.value + "'") << "\n";
        assert(false);
    }
}

static void expect_drop(const common_chat_templates * tmpls, const std::string & requested) {
    const auto clamp = common_chat_templates_clamp_reasoning_effort(tmpls, requested);
    if (!clamp.drop) {
        std::cerr << "FAIL: requested '" << requested << "' expected drop, got '" << clamp.value << "'\n";
        assert(false);
    }
}

int main() {
    // tencent-Hy3 validates: reasoning_effort must be no_think/low/high.
    {
        auto tmpls = load_template("models/templates/tencent-Hy3.jinja");

        // Native values pass through unchanged.
        expect_clamp(tmpls.get(), "no_think", "no_think");
        expect_clamp(tmpls.get(), "low", "low");
        expect_clamp(tmpls.get(), "high", "high");

        // Rejected ladder values map to the nearest accepted rung; ties
        // resolve toward the stronger value.
        expect_clamp(tmpls.get(), "none", "no_think");
        expect_clamp(tmpls.get(), "minimal", "low");
        expect_clamp(tmpls.get(), "medium", "high");
        expect_clamp(tmpls.get(), "xhigh", "high");
        expect_clamp(tmpls.get(), "ultra", "high");

        // Values off the ladder fall back to the template default.
        expect_drop(tmpls.get(), "banana");
    }

    // gpt-oss interpolates reasoning_effort without validating, so any value
    // is accepted and passes through unchanged.
    {
        auto tmpls = load_template("models/templates/openai-gpt-oss-120b.jinja");
        expect_clamp(tmpls.get(), "low", "low");
        expect_clamp(tmpls.get(), "ultra", "ultra");
    }

    // Templates that never reference reasoning_effort ignore the kwarg, so
    // every value renders and passes through unchanged.
    {
        auto tmpls = load_template("models/templates/google-gemma-2-2b-it.jinja");
        expect_clamp(tmpls.get(), "high", "high");
        expect_clamp(tmpls.get(), "ultra", "ultra");
    }

    std::cout << "test-aci-reasoning-effort-clamp: all tests passed\n";
    return 0;
}
