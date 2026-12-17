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
#include "nlohmann/json.hpp"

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

static common_chat_templates_ptr load_template_source(const std::string & source) {
    return common_chat_templates_ptr(common_chat_templates_init(/* model = */ nullptr, source));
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

static void expect_capabilities(const common_chat_templates * tmpls,
                                const std::vector<std::string> & efforts,
                                const std::optional<std::string> & default_effort,
                                bool can_disable) {
    const auto capabilities = common_chat_templates_reasoning_capabilities(tmpls);
    assert(capabilities.efforts == efforts);
    assert(capabilities.default_effort == default_effort);
    assert(capabilities.can_disable == can_disable);
}

int main() {
    // tencent-Hy3 validates: reasoning_effort must be no_think/low/high.
    {
        auto tmpls = load_template("models/templates/tencent-Hy3.jinja");

        expect_capabilities(tmpls.get(), { "low", "high" }, std::nullopt, true);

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
        expect_clamp(tmpls.get(), "max", "high");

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

    // A template that accepts the kwarg but never reads it has no effort
    // capabilities, even though all probes render successfully.
    {
        auto tmpls = load_template_source(
            "{{ messages[0].content }}{% if add_generation_prompt %}assistant{% endif %}");
        expect_capabilities(tmpls.get(), {}, std::nullopt, false);
    }

    // A permissive template exposes only values that change its output. The
    // one active value matching the omitted-effort baseline is its default.
    {
        auto tmpls = load_template_source(
            "{% set effort = reasoning_effort if reasoning_effort is defined else 'medium' %}"
            "{{ effort }}");
        expect_capabilities(tmpls.get(),
                            { "minimal", "low", "medium", "high", "xhigh", "ultra", "max" },
                            std::optional<std::string>("medium"), true);
    }

    // A strict template can still identify its native default when exactly one
    // accepted active candidate matches the omitted-effort render.
    {
        auto tmpls = load_template_source(
            "{% set effort = reasoning_effort if reasoning_effort is defined else 'xhigh' %}"
            "{% if effort not in ['low', 'medium', 'xhigh'] %}{{ raise_exception('unsupported') }}{% endif %}{{ effort }}");
        expect_capabilities(tmpls.get(), { "low", "medium", "xhigh" }, std::optional<std::string>("xhigh"), false);
    }

    // Validation alone is not enough to advertise a capability. If every
    // accepted enum value renders the same prompt, changing the selection has
    // no effect on inference.
    {
        auto tmpls = load_template_source(
            "{% set effort = reasoning_effort if reasoning_effort is defined else 'low' %}"
            "{% if effort not in ['low', 'high'] %}{{ raise_exception('unsupported') }}{% endif %}constant");
        expect_capabilities(tmpls.get(), {}, std::nullopt, false);
    }

    // The shared request normalizer is used by both the server and native FFI
    // session paths. Nested kwargs win, and rejected values are clamped.
    {
        auto tmpls = load_template_source(
            "{% set effort = reasoning_effort if reasoning_effort is defined else 'low' %}"
            "{% if effort not in ['low', 'high'] %}{{ raise_exception('unsupported') }}{% endif %}{{ effort }}");
        std::map<std::string, std::string> kwargs;
        common_chat_templates_normalize_reasoning_effort(
            tmpls.get(), nlohmann::ordered_json{{"reasoning", {{"effort", "max"}}}}, kwargs);
        assert(kwargs.at("reasoning_effort") == nlohmann::ordered_json("high").dump());

        kwargs["reasoning_effort"] = nlohmann::ordered_json("low").dump();
        common_chat_templates_normalize_reasoning_effort(
            tmpls.get(),
            nlohmann::ordered_json{
                {"reasoning_effort", "high"},
                {"chat_template_kwargs", {{"reasoning_effort", "low"}}},
            },
            kwargs);
        assert(kwargs.at("reasoning_effort") == nlohmann::ordered_json("low").dump());
    }

    std::cout << "test-actual-reasoning-effort-clamp: all tests passed\n";
    return 0;
}
