#include "llama-toks.h"

#include "llama-impl.h"

#ifdef LLAMA_USE_TOKS

#include "gguf.h"
#include "toks.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX  // keep windows.h from defining min / max over std::min / std::max
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace {

// The half of a tokenizer.json a GGUF does not carry, copied verbatim from the family's hf tokenizer.json.
// Add a family only after the toks challenge (tests/toks-fixtures) passes for it against hf tokenizers.
struct toks_family {
    const char * pre;             // tokenizer.ggml.pre as llama-vocab resolves it
    bool         added_in_vocab;  // hf also lists the added tokens in model.vocab
    bool         canary_special_text;  // native and hf agree on special-token text tokenized as text (canary)
    bool         space_to_metaspace;   // the GGUF stores hf's pure-U+2581 added tokens as space runs (see modern-bert)
    const char * model;           // model members other than vocab and merges
    const char * normalizer;
    const char * pre_tokenizer;
    const char * post_processor;
    const char * decoder;
    // hf's facts about the family's added tokens that the GGUF's token types and texts do not give: a JSON array of
    // [GGUF token text, letters] or [GGUF token text, letters, hf's spelling of the token]. Letters: l, r, w are hf's
    // lstrip, rstrip and single_word; v says the token is an ordinary vocabulary token in hf that llama-vocab re-typed
    // as a control token by its text (Qwen's "</s>"). With this member set, lstrip and rstrip come from it alone
    // (a token it does not name has neither) and llama-vocab's own LSTRIP / RSTRIP attributes are not read.
    const char * added = nullptr;
};

struct added_fact {
    bool        vocabulary  = false;  // v
    bool        lstrip      = false;  // l
    bool        rstrip      = false;  // r
    bool        single_word = false;  // w
    bool        respelled   = false;  // content is hf's spelling of the token
    std::string content;
};

using added_facts = std::unordered_map<std::string, added_fact>;

// reads toks_family::added; defined below, next to the JSON scanner it uses
bool family_added_facts(const toks_family & fam, added_facts & out, std::string & why);

const added_fact * added_fact_of(const added_facts & facts, const llama_vocab::token_data & t) {
    const auto it = facts.find(t.text);
    return it == facts.end() ? nullptr : &it->second;
}

// v applies only to a token that kept its NORMAL type: the GGUF file types it as an ordinary token and the loader
// added CONTROL. A vocab of the same family whose file types the token as control keeps it as an added token.
bool is_hf_vocabulary(const added_fact * fact, const llama_vocab::token_data & t) {
    return fact && fact->vocabulary && (t.attr & LLAMA_TOKEN_ATTR_NORMAL);
}

const toks_family k_families[] = {
    // Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 tokenizer.json, sha256 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3
    {
        "qwen35", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
    },
    // google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52 tokenizer.json, sha256 cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f
    {
        "gemma4", true, false, false,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false)json",
        R"json({"type":"Replace","pattern":{"String":" "},"content":"\u2581"})json",
        R"json({"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false})json",
        R"json({"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{}})json",
        R"json({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]})json",
    },
    // openai-community/gpt2@main tokenizer.json, sha256 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6
    {
        "gpt-2", true, true, false,
        R"json("dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true})json",
    },
    // tiiuae/falcon-7b@ec89142b67d748a1865ea4451372db8313ada0d8 tokenizer.json, sha256 d6c5cdac1421ea998722aa88ea1cb630b2a9ec63bf8a85331bb3d9d321507186
    {
        "falcon", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Punctuation","behavior":"Contiguous"},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},{"type":"Digits","individual_digits":false},{"type":"Split","pattern":{"Regex":"[0-9][0-9][0-9]"},"behavior":"Isolated","invert":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // One row for the Qwen 1.5, 2, 2.5 and 3 tokenizers (the same pre-tokenizer and NFC step; their tokenizer.json files
    // differ in the added tokens, which come from the GGUF, and in the post-processor, which llama_tokenize does not
    // run). k_verified lists the vocabs. "</s>" is an ordinary vocabulary token in all of them.
    // Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 tokenizer.json, sha256 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
    {
        "qwen2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json([["</s>","v"]])json",
    },
    // NousResearch/Meta-Llama-3-8B@315b2009 (mirror of meta-llama/Meta-Llama-3-8B) tokenizer.json, sha256 e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7
    {
        "llama-bpe", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // bigcode/starcoder2-3b@733247c5 tokenizer.json, sha256 6190a6649d90a7fe35bfed8bff990c3e7aafc3cfa5beea185045f03f0890402b
    {
        "starcoder", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // smallcloudai/Refact-1_6-base@main (mirror of smallcloudai/Refact-1_6B) tokenizer.json, sha256 42b5a37ba11199f024f2b8873e1ecba98da33166e16f700bf7cb2304b0a5583f
    {
        "refact", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // mosaicml/mpt-7b via TehVenom/MPT-7b-Apache-2.0@main tokenizer.json, sha256 3cf430678137c8491ca82fb7092ee49e44ad38857fffe1e4a4a5ed860139a5b8
    {
        "mpt", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
    },
    // deepseek-ai/deepseek-llm-7b-chat@afbda8b3 tokenizer.json, sha256 a08b02921f08548065a7b2ec13b2ffeed873231add60f9c3c7b08b04f2cc212a
    {
        "deepseek-llm", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[\r\n]"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\s?[!-/:-~！-／：-～‘-‟　-。]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\s+$"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥ࠀ-一가-퟿]+"},"behavior":"Isolated","invert":false},{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // deepseek-ai/deepseek-coder-6.7b-base@ce2207a8 tokenizer.json, sha256 ef48ebdc8546c2d8092349d321f1d162de804a1c8900df2b615c7dc8b02ce141
    {
        "deepseek-coder", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[\r\n]"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\s?\\p{L}+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\s?\\p{P}+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥ࠀ-一가-퟿]+"},"behavior":"Isolated","invert":false},{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // CohereForAI/c4ai-command-r-v01 via prince-canuma/c4ai-command-r-v01-tokenizer-chat-template@main tokenizer.json, sha256 0cc8a79eafcf1043fbfad77df083de446a61424b222284d602c4edee497ce1e4
    {
        "command-r", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<BOS_TOKEN>":{"id":"<BOS_TOKEN>","ids":[5],"tokens":["<BOS_TOKEN>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16@533d66230b6e75518bf32d2d7a7b95a24c3dd517 tokenizer.json, sha256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299
    {
        "pixtral", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // meta-models/Muse-Glimmer-30B@97c77dff50b2797bcc558fa2d909761dbc575c59 tokenizer.json, sha256 c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d
    {
        "llama4", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[200000],"tokens":["<|begin_of_text|>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b1d1fe23eabc4c98b48bffcef5a386062 tokenizer.json, sha256 8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf
    // model.vocab lists only 3 of the 1283 added tokens (BOS, EOS, pad at ids 0-2), so the rebuilt vocab lists all of
    // them to stay dense. No merge produces an added token and none clashes with another vocab string, so ids match.
    {
        "joyai-llm", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // modern-bert is also the pre name of real ModernBERT GGUFs (GPT-2 byte-level BPE); only Laya's fingerprint is
    // verified, so those stay native. Laya's GGUF stores hf's pure-U+2581 added tokens (ids 139-168) as space runs, and
    // its native tokenizer disagrees with hf, so this family maps spaces back and uses golden canary probes.
    // convaiinnovations/laya-multilingual@e4e9ddf21a7b1903b7acffd8814ad4307bf63a67 tokenizer.json, sha256 609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f
    {
        "modern-bert", true, true, true,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false)json",
        R"json({"type":"Replace","pattern":{"String":" "},"content":"▁"})json",
        R"json({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}],"pair":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]},"<eos>":{"id":"<eos>","ids":[1],"tokens":["<eos>"]}}})json",
        R"json({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]})json",
    },
    // BAAI/Aquila-7B@24caff099d1ed30850b0e8e3a40250af73f93346 tokenizer.json, sha256 eef940104e1e7fd2cba2f32330555b390d7f294a7bf93850cd93399e3ef601bd
    // model.vocab lists 1 of the 9 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // inclusionAI/Ling-lite@d80333a0f637caa11a37629af46e0c0cf387de45 tokenizer.json, sha256 e4263f84d1ae750eb427be937562c33737b5bb035fe107fd414d27c766d1f629
    {
        "bailingmoe", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // inclusionAI/Ling-mini-base-2.0@1b53ca4c4059624a5ec48c84670ef0299dc5bd7c tokenizer.json, sha256 23895938c755ebef359350a758831dc230a481428155d0f50a236d572e860b21
    {
        "bailingmoe2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // bigscience/bloom@7f10a99ce7c08f03c7719a586cb2cbda1433ac05 tokenizer.json, sha256 3fa39cd4b1500feb205bcce3b9703a4373414cafe4970e0657b413f7ddd2a9d3
    {
        "bloom", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?[^(\\s|[.,!?…。，、।۔،])]+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false})json",
    },
    // THUDM/glm-4-9b-hf@b44e98fcc8df0faba03a48b405356af6b91821e7 tokenizer.json, sha256 8a7269d6daa6328de533def0082ff9d3a825bb89036cbcc665c324f941f67fbf
    {
        "chatglm-bpe", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"[gMASK]","type_id":0}},{"SpecialToken":{"id":"<sop>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"[gMASK]","type_id":0}},{"SpecialToken":{"id":"<sop>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<sop>":{"id":"<sop>","ids":[151333],"tokens":["<sop>"]},"[gMASK]":{"id":"[gMASK]","ids":[151331],"tokens":["[gMASK]"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // WisdomShell/CodeShell-7B@1c79ab7fd316a62ab41d764facd3548a23fa5dee tokenizer.json, sha256 811b74a494b348ac44db9179a96aab92bbc8c5d5f3f5db98780ea20a60fa68ba
    {
        "codeshell", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // CohereLabs/North-Mini-Code-1.0@d11e61a842617a22dc328552fa5bb86231ee4f37 tokenizer.json, sha256 14bd1c49d7d11874921d324986713df4be21cd06060530c497dacef99919b7a5
    // model.vocab lists 5 of the 38 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "cohere2moe", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\d{1,3}(?=(?:\\d{3})*\\b)"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"add_prefix_space":true,"trim_offsets":false,"use_regex":true,"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}},{"SpecialToken":{"id":"<|END_OF_TURN_TOKEN|>","type_id":1}},{"SpecialToken":{"id":"<EOS_TOKEN>","type_id":1}}],"special_tokens":{"<BOS_TOKEN>":{"id":"<BOS_TOKEN>","ids":[2],"tokens":["<BOS_TOKEN>"]},"<EOS_TOKEN>":{"id":"<EOS_TOKEN>","ids":[3],"tokens":["<EOS_TOKEN>"]},"<|END_OF_TURN_TOKEN|>":{"id":"<|END_OF_TURN_TOKEN|>","ids":[255001],"tokens":["<|END_OF_TURN_TOKEN|>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // deepseek-ai/DeepSeek-V3@e815299b0bcbac849fa540c768ef21845365c9eb tokenizer.json, sha256 621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41
    // model.vocab lists 3 of the 818 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "deepseek-v3", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // domyn/Domyn-Edge-Teacher-IF@3f968ac6da88eedcb39c76b2cc1bbd46db84de20 tokenizer.json, sha256 b674b69c9a68226dc8ca2a88a161ee1fd917dafc0361c442f8ec3d4073e967d2
    {
        "domyn-edge", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // domyn/Domyn-Small-v1.0@5e1071ad685b8e7bc1fb9fa5637b377b817a1730 tokenizer.json, sha256 85c33485220c152141b14e438e9bf16141eb14ad4b17b6e9329ab35fc96d1137
    {
        "domyn-small", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false})json",
        R"json(null)json",
        R"json({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]})json",
    },
    // LGAI-EXAONE/K-EXAONE-236B-A23B@61e6d578eb102b578e5704e2916ac841df9eca0a tokenizer.json, sha256 610ef134648bb7fb21a2b8ab2f83ffb209baf4b8b31aeedb9725723e656b05de
    {
        "exaone-moe", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // LGAI-EXAONE/EXAONE-4.0-32B@a1d54d1c148c30881ed27e035b650da489b51b92 tokenizer.json, sha256 523b110391fc95d5c90ee3eaa05d65d21da1ef25b5766254307aceda9eb24a5b
    {
        "exaone4", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // tiiuae/Falcon-H1-0.5B-Base@59fb76e8c5d3fc7441b062be638e1ba0afd5c687 tokenizer.json, sha256 605c664925653e3fbf2f35ea063847db441ba5b7a6af04378880409c3ab311fc
    {
        "falcon-h1", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Punctuation","behavior":"Contiguous"},{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},{"type":"Split","pattern":{"Regex":"[0-9]"},"behavior":"Isolated","invert":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // RecursiveSI/flint@2a247be0c0aec895ccb0ac7ca92229ec6df37288 tokenizer.json, sha256 a263cce0b7e2b03f7ee07ce809783ef4b47f160c3f268a4ea1524f638da45b68
    {
        "flint", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // zai-org/GLM-4.5-Air@a24ceef6ce4f3536971efe9b778bdaa1bab18daa tokenizer.json, sha256 9340665016419c825c4bdabbcc9acc43b7ca2c68ce142724afa829abb1be5efd
    {
        "glm4", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // TurkuNLP/gpt3-finnish-small@20a19af481bf59f38610a2977b2b513e9df51e3a tokenizer.json, sha256 756356d07a56fafc3c7e4841d550b2ebef81123f854b8958250da8d417585277
    {
        "gpt3-finnish", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?[^(\\s|[.,!?…。，、।۔،])]+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false})json",
    },
    // ibm-granite/granite-docling-258M@cfc93c2fafd4b19bc7ea2f4206d4579d0ab9de6a tokenizer.json, sha256 673ef3c60759806916ebf37c5d9b79f7ffd53a1419f1ebd75bfec8f177c2b1b3
    {
        "granite-docling", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // alvarobartt/grok-2-tokenizer@3616abf9e105e26f992891af8853ba36238bd450 tokenizer.json, sha256 63e538a53de71acf0585603a7f1f62cc66c5e6fa5763d753d10ad071f5c5d4fe
    {
        "grok-2", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // tencent/Hunyuan-4B-Instruct@167d1128f3f49ab2b644afe494428526309f12cb tokenizer.json, sha256 74186d78208d63b25f33f91b9daac2900f29ae678a198b131c889e87710870e4
    {
        "hunyuan-dense", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // tencent/Hy4-preview@705d81ee51566a186d645b74c974d642ef2828fe tokenizer.json, sha256 ff67615de6e6ee073a20bd1fe3a776053e821573f4ae566aeb8e9d43de801201
    {
        "hy_v4", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // thinkingmachines/Inkling-2-Small@885d78bfca61a7e9a498e33cfa7ad35850533b8c tokenizer.json, sha256 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
    {
        "inkling2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // jinaai/jina-embeddings-v2-base-code@516f4baf13dec4ddddda8631e019b5737c8bc250 tokenizer.json, sha256 b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5
    {
        "jina-v2-code", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // jinaai/jina-embeddings-v2-base-de@3f9eede875721714945b6a99a3198299243cf2be tokenizer.json, sha256 376c53a06d6911569afc19f584002a11dbcd6b871afb6d96b8600eb3c4e7e7a7
    {
        "jina-v2-de", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // jinaai/jina-embeddings-v2-base-es@8e2d780d8fd38f81ca9123ee28e4c5a968aaf21e tokenizer.json, sha256 5cd8fa360a99a895a4afce83d98131bb74ec2e957ed238f6cdd6107358ca25dc
    {
        "jina-v2-es", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // kakaocorp/kanana-2-30b-a3b-instruct-2601@4a781fe5027da4af8d8208cb21bc5108b913bb62 tokenizer.json, sha256 f677910f98ff8282b4963d64444285af7c7f78dcdb688dcb4adc67c39e702d8d
    {
        "kanana2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]},"<|end_of_text|>":{"id":"<|end_of_text|>","ids":[128001],"tokens":["<|end_of_text|>"]},"<|im_end|>":{"id":"<|im_end|>","ids":[128010],"tokens":["<|im_end|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // KORMo-Team/KORMo-10B-sft@547fa40eeb8c69d3c5e278daf906d315c4f8e7ea tokenizer.json, sha256 af19e2b4875702a620b83a578382762fa5d63e73fe43857b9ead148394d82af1
    {
        "kormo", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|BOS|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|BOS|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|BOS|>","type_id":0}},{"Sequence":{"id":"B","type_id":0}}],"special_tokens":{"<|BOS|>":{"id":"<|BOS|>","ids":[125030],"tokens":["<|BOS|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
    },
    // poolside/Laguna-XS.2@a397bde04501591d0ac3d74a5d9d0a4ec298ffb8 tokenizer.json, sha256 807c53a95141e77c14e45f68c51db3f84d2ea6b555a6ea832bc99c88dae6a279
    {
        "laguna", true, true, false,
        R"json("type":"BPE","dropout":0.0,"unk_token":"[UNK]","continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?:\\r?\\n)+(?!\\r?\\n)"},"behavior":"MergedWithNext","invert":false},{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"〈|EOS|〉","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"〈|EOS|〉","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"〈|EOS|〉","type_id":0}},{"Sequence":{"id":"B","type_id":0}}],"special_tokens":{"〈|EOS|〉":{"id":"〈|EOS|〉","ids":[2],"tokens":["〈|EOS|〉"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // LiquidAI/LFM2.5-350M@9921cd4d82c0e3986887aa4b376f9446729ef8a3 tokenizer.json, sha256 df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd
    // model.vocab lists 507 of the 509 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "lfm2", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|startoftext|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|startoftext|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|startoftext|>","type_id":0}},{"Sequence":{"id":"B","type_id":0}}],"special_tokens":{"<|startoftext|>":{"id":"<|startoftext|>","ids":[1],"tokens":["<|startoftext|>"]}}}]})json",
        R"json({"type":"Sequence","decoders":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}]})json",
    },
    // Infinigence/Megrez-3B-Instruct@651de6318d0b166811f0da1bb51541425b6a1d87 tokenizer.json, sha256 494ad4f9e8a7fc843690a83f78e9c64573a5d673b6d535912e1a365e48c3cc87
    {
        "megrez", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
    },
    // JetBrains/Mellum-4b-base@83cce2605fbdf6a3868627e9b0a5924e0072b94d tokenizer.json, sha256 9fa1151bc9cc1c9f133845e8100c91fbd7746f9f4abe69888c2ddc9f771978b0
    {
        "mellum", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // JetBrains/Mellum2-12B-A2.5B-Base@271755e48ab6b2ed0ef224eaaabe2d25275fb8ee tokenizer.json, sha256 40764f672f6ed79562ad6dbd0faf40d86e4d1ba5231b3317a4da2d91fc110ba5
    {
        "mellum2", true, true, false,
        R"json("type":"BPE","dropout":0.0,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // K-intelligence/Midm-2.0-Base-Instruct@35479c5fc9a18a5db7cc6dbadcf1db68db7beab0 tokenizer.json, sha256 56af6093020d6923882ebc787e4c22b74ac26bce41cbdc0e7952dd70a91baad7
    {
        "midm-2.0", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // openbmb/MiniCPM5-1B@ac83f813ba7da263c51a9f3ec37c2072597e54af tokenizer.json, sha256 3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81
    // model.vocab lists 22 of the 510 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "minicpm5", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<s>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // MiniMaxAI/MiniMax-M2@2a6104622dd83ee7e424e7d218736021a56745bd tokenizer.json, sha256 757622126525aeeb131756849d93298070ff3f0319c455ec8c5bb0f6b1cebbe8
    {
        "minimax-m2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // allenai/OLMo-1.7-7B-hf@e3c82a0871580b424d74e68acee866bb007df7df tokenizer.json, sha256 b327c22ee5e26ee1ac5ae0228b7be4397e08122b95b11acea350d3541e42c0a4
    {
        "olmo", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{}})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
    },
    // microsoft/phi-2@810d367871c1d460086d9f82db8696f2e0a0fcd0 tokenizer.json, sha256 337da36be7a71a6e88aa9148967a7bc8736f4b47c7de8e19ba92b89e80734cfc
    // model.vocab lists 1 of the 39 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "phi-2", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // LumiOpen/Poro-34B-chat@ee6c811710fca78f7be364d3ff08565804f27b8a tokenizer.json, sha256 7945d4a8760c9bc48f87aa8020465cb00845d2381508c7b71bb18e99b9ca6358
    {
        "poro-chat", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?[^(\\s|[.,!?…。，、।۔،])]+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false})json",
        R"json([["<PRE>","v"]])json",
    },
    // ByteDance-Seed/Seed-Coder-8B-Base@049f843238b40ea67671836204f3d8585a679327 tokenizer.json, sha256 db6520146c388c495a98bbea62ff6d00c0a8935bed33622e33bb33ec71aaafed
    {
        "seed-coder", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\r\n]+|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // abacusai/Smaug-Llama-3-70B-Instruct@8f558d6211b9d8f1712b80df40c5b65bea0b56ea tokenizer.json, sha256 4f4a59c1e93395a75686bc7555d93b628af8dae7f203235607b61efe9dd21341
    {
        "smaug-bpe", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // HuggingFaceTB/SmolLM-135M@1d461723eec654e65efdc40cf49301c89c0c92f4 tokenizer.json, sha256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
    {
        "smollm", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // XHToken/Spark-X2.5-1.7B@7552f08b85980cb9fe68c29213554293cb79bc07 tokenizer.json, sha256 710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c
    {
        "spark2_5", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"Sequence","normalizers":[]})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // lewtun/talkie-1930-13b-it-hf@6311dedf518470856a8503f2080bb4b54fcb3323 tokenizer.json, sha256 cc3813d9d674cf0e86e4171579ba276879c66c2171d993e5776fc5615756a03b
    {
        "talkie", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // mistralai/Mistral-Nemo-Base-2407@a4477a2f977929a969745b69bbd62e03043551a5 tokenizer.json, sha256 e11c71726323d33da7b8d6f6f269f1988931c0a52b7122bcdd8c05042974e0db
    {
        "tekken", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<s>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"</s>":{"id":"</s>","ids":[2],"tokens":["</s>"]},"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // trillionlabs/Trillion-7B-preview@bc1650c5a954c7de0509d28c8dbc5bea560856e1 tokenizer.json, sha256 7f758407aa0ed1d31873db186585d937d5e911bfa4a86a2a3f59a6cb47fce883
    {
        "trillion", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // ufakai/ufakzeka-1@5c27a9a435eed8f90fe01367a3c4d60afd56900a tokenizer.json, sha256 596cef2574f5f7ed591d29ae32e7febbbe92262cb96958f18410ee73cd426109
    {
        "ufakzeka", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // LumiOpen/Viking-7B@efee9d2387fb39829f792aab1980016514e1291e tokenizer.json, sha256 e5520a35cf44aec70454497098c595a81e075409e5ca71e81bf4f7b2a31e4c7e
    {
        "viking", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":" ?[^(\\s|[.,!?…。，、।۔،])]+"},"behavior":"Isolated","invert":false},{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false})json",
    },
    // deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B@ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 tokenizer.json, sha256 88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773
    {
        "deepseek-r1-qwen", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json([["</s>","v"]])json",
    },
    // codefuse-ai/F2LLM-v2-4B@3e5652543fb453386a9bba24d82702da4f3a0427 tokenizer.json, sha256 7e295e5bb91a3d35335f92fa4294a6e4e0ab4aa586db853e14312a62135bfddc
    {
        "f2llmv2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_end|>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|im_end|>":{"id":"<|im_end|>","ids":[151645],"tokens":["<|im_end|>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json([["</s>","v"]])json",
    },
    // ai-sage/GigaChat-20B-A3B-instruct@d6a97fca83b088cb636756a0485242e05198998e tokenizer.json, sha256 6fc8146adda45ec7f4876d832f80b55e8dd3e1fa648fbd54d059a601ee73cea3
    // model.vocab lists 3 of the 5 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "gigachat", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"</s>":{"id":"</s>","ids":[2],"tokens":["</s>"]},"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]},"<unk>":{"id":"<unk>","ids":[0],"tokens":["<unk>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["</s>","v"]])json",
    },
    // sentence-transformers/stsb-roberta-base@32d471df2968a46d1fe447d66a9275e8e63fcf12 tokenizer.json, sha256 33465117406b9007673e8ba283f7f1383d9b5094df947481af60eec94ed7d7bd
    {
        "roberta-bpe", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true})json",
        R"json([["<mask>","l"],["<|endoftext|>","v"]])json",
    },
    // jinaai/jina-embeddings-v5-text-nano@8a7f00aac812071b69403df470f1038ec85f8925 tokenizer.json, sha256 98d4a1d32152d6cedf85b5e88f3b205106dca1fe72aaab34e0ac13c238421069
    {
        "jina-v5-nano", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|end_of_text|>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}},{"SpecialToken":{"id":"<|end_of_text|>","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]},"<|end_of_text|>":{"id":"<|end_of_text|>","ids":[128001],"tokens":["<|end_of_text|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["<|mask|>","l"]])json",
    },
    // ibm-granite/granite-embedding-311m-multilingual-r2@44399559930365213510b1ee2eb15ded83374f0e tokenizer.json, sha256 0087c868b33bad550a78a08d19798cfd7f713cde4f020803b8f51f405503e15f
    // model.vocab lists 6414 of the 6415 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "granite-embed-multi-311m", true, true, true,
        R"json("type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false)json",
        R"json({"type":"Replace","pattern":{"String":" "},"content":"▁"})json",
        R"json({"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<bos>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]}}})json",
        R"json({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]})json",
        R"json([["<mask>","l"]])json",
    },
    // microsoft/Phi-4-mini-instruct@cfbefacb99257ffa30c83adab238a50856ac3083 tokenizer.json, sha256 382cc235b56c725945e149cc25f191da667c836655efd0857b004320e90e91ea
    // model.vocab lists 2 of the 12 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "gpt-4o", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["<|assistant|>","r"],["<|end|>","r"],["<|user|>","r"],["<|system|>","r"],["<|tool|>","r"],["<|/tool|>","r"],["<|tool_call|>","r"],["<|/tool_call|>","r"],["<|tool_response|>","r"],["<|tag|>","r"]])json",
    },
    // tiiuae/Falcon3-7B-Base@bf3d7ed586cb22a921520e2d681a9d3d7642cde8 tokenizer.json, sha256 e2e711116dd552812f739848c8592d4a1938a6db8a64e63ef1ccbbd5d8786a52
    {
        "falcon3", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Punctuation","behavior":"Contiguous"},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},{"type":"Digits","individual_digits":true}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["\n","","Ċ"],["\t","","ĉ"]])json",
    },
    // upstage/Solar-Open-100B@1f591439b14055004d1a5d1a975608953a022fea tokenizer.json, sha256 b7a8c81670e4651cc290fbe0ab397e0357abfa933964b9b6f56f508557c04c19
    {
        "solar-open", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8 tokenizer.json, sha256 acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
    {
        "qwen4", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
    },
    // skt/A.X-4.0@fe9e3242a946f1a1f65ecbd7c67d8c2825b16ed3 tokenizer.json, sha256 122c8f51d1c0987c5e986b38cdb94739490f9b5e1652b27078f70e9691b213ea
    {
        "a.x-4.0", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // inclusionAI/LLaDA-MoE-7B-A1B-Instruct@783d3467f108d28ac0a78d3e41af16ab05cabd8d tokenizer.json, sha256 4dd5931b0a63e3f61cfc1bcde132cd0c314de2f8a011ac9dbf2ff5efc40d0cbd
    {
        "llada-moe", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // NousResearch/Meta-Llama-3-8B@315b20096dc791d381d514deb5f8bd9c8d6d3061 tokenizer.json, sha256 e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7
    {
        "llama-v3", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // NousResearch/Meta-Llama-3-8B@315b20096dc791d381d514deb5f8bd9c8d6d3061 tokenizer.json, sha256 e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7
    {
        "llama3", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct@553ea250b9a5317231459279d5847d6cf955b9aa tokenizer.json, sha256 7c7507fef57dd4daa4c37103fa656a793748e4cbceb03f808ef292d0324aab10
    {
        "exaone", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json({"type":"NFKC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // ElmehdiSMILI/jais-13b@8ae731bd5c5ab12ef6475f03c37c59ee63247930 tokenizer.json, sha256 0cb856e46b8f66f723d634fefba242eadd8d0fb87bbb1a1a00d6653081047ddf
    {
        "jais", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // yujiepan/dbrx-tiny-random@074f4c96afe9d47bc9004fd06cee7aa3691559e0 tokenizer.json, sha256 f82e166e546012c088426375eb10c6f1bf7c9ad04c2d1e7badefdd54fbf47c76
    // model.vocab lists 22 of the 24 added tokens; the rebuilt vocab lists all of them to stay dense
    {
        "dbrx", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // stabilityai/stablelm-2-zephyr-1_6b@2f275b1127d59fc31e4f7c7426d528768ada9ea4 tokenizer.json, sha256 4ce5f0768574d7224669ee2192ce9b45394b64df3d6e7ea7e36f8ee2d3a9d6d8
    {
        "stablelm2", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // merterbak/Kivilcim-Bilge-9B-Instruct-TR@bcabaa8f07a571d4229fd1db12691cab31740a38 tokenizer.json, sha256 a4dec2a3a50d29eadfda1e2a9ccf2d346dc91064045b0658662e97b4cd106ef1
    {
        "bilge", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_start|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|im_start|>":{"id":"<|im_start|>","ids":[0],"tokens":["<|im_start|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // NewEden-Forge/chameleon-7b@c3755e6aa8a3bc1715e3795b56482d819e71f562 tokenizer.json, sha256 b7b56bbd14f47aeab7561966629ed22d5d027441c99b05240a6120f97ee8dab3
    {
        "chameleon", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"<sentinel:[0-9]+>"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"([\t\n]|    |  )"},"behavior":"Isolated","invert":false},{"type":"Digits","individual_digits":true},{"type":"Punctuation","behavior":"Isolated"},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<s>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<s>":{"id":"<s>","ids":[0],"tokens":["<s>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // itssaharsh/relapse-tiny-aya-base-unlearn-bio@bf951b837512645ec9244202040bb9eff410e0f3 tokenizer.json, sha256 8f21f6c4f761c192f486ea2c5b06b62b3ef30819b33dc105bdf8b26c8e7974f6
    {
        "tiny_aya", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\d{1,3}(?=(?:\\d{3})*\\b)"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<BOS_TOKEN>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<BOS_TOKEN>":{"id":"<BOS_TOKEN>","ids":[2],"tokens":["<BOS_TOKEN>"]}}})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    },
    // jinaai/jina-embeddings-v2-base-de@3f9eede875721714945b6a99a3198299243cf2be tokenizer.json, sha256 376c53a06d6911569afc19f584002a11dbcd6b871afb6d96b8600eb3c4e7e7a7
    {
        "jina-de", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["<mask>","l"]])json",
    },
    // jinaai/jina-embeddings-v2-base-es@8e2d780d8fd38f81ca9123ee28e4c5a968aaf21e tokenizer.json, sha256 5cd8fa360a99a895a4afce83d98131bb74ec2e957ed238f6cdd6107358ca25dc
    {
        "jina-es", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
        R"json([["<mask>","l"]])json",
    },
};

constexpr uint32_t k_added_attrs = LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN;

// One pre-tokenizer name can cover tokenizers that differ elsewhere (Qwen 3.5 has no NFC step, Qwen 3.8 does), so a
// family serves only vocabs whose fingerprint was checked against hf tokenizers. Any other vocab stays native.
// The fingerprint covers the vocab, not the normalizer: a byte-identical vocab shipped with another normalizer would
// be served with this one. It also hashes llama's final token types, so an upstream change to those heuristics turns
// toks off for the vocab and the test-tokenizer-toks tests fail until it is re-verified.
struct toks_verified {
    const char * pre;
    uint64_t     fingerprint;  // llama_toks_fingerprint() of the GGUF's tokenizer metadata
    const char * source;
};

const toks_verified k_verified[] = {
    { "qwen35", 0xc2803fa7246573efull, "Qwen/Qwen3.8-27B@1d4bf0f2 GGUFs" },
    { "gemma4", 0xc1004f54932b0687ull, "models/ggml-vocab-gemma-4.gguf (google/gemma-4-26B-A4B-it@4d7ae498)" },
    { "gpt-2",  0x3cc0674518a1d2c3ull, "models/ggml-vocab-gpt-2.gguf (openai-community/gpt2)" },
    { "falcon", 0x8a82d6207909129eull, "models/ggml-vocab-falcon.gguf (tiiuae/falcon-7b@ec89142b)" },
    { "llama-bpe",      0x6c8a6956a5f3a2eeull, "models/ggml-vocab-llama-bpe.gguf (meta-llama/Meta-Llama-3-8B, NousResearch mirror)" },
    { "deepseek-llm",   0x6436d7ed1c6cf3e9ull, "models/ggml-vocab-deepseek-llm.gguf (deepseek-ai/deepseek-llm-7b-chat)" },
    { "deepseek-coder", 0x580aeebe3af0417eull, "models/ggml-vocab-deepseek-coder.gguf (deepseek-ai/deepseek-coder-6.7b-base)" },
    { "starcoder",      0x7eacc48c14ad5d08ull, "models/ggml-vocab-starcoder.gguf (bigcode/starcoder2-3b)" },
    { "refact",         0x11258902f71b3cc6ull, "models/ggml-vocab-refact.gguf (smallcloudai/Refact-1_6B)" },
    { "mpt",            0xde0dd17d38919797ull, "models/ggml-vocab-mpt.gguf (mosaicml/mpt-7b)" },
    { "command-r",      0x9f251d1c4c8c4c6eull, "models/ggml-vocab-command-r.gguf (CohereForAI/c4ai-command-r-v01)" },
    { "pixtral",        0x92775da7e7b8345cull, "models/ggml-vocab-nemotron-3.5-super-vl.gguf (nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16@533d6623; also Nemotron-3-Nano-Omni-30B-A3B@87c1afb6)" },
    { "pixtral",        0xa0974f198975fe58ull, "models/ggml-vocab-nemotron-3.5-lightning.gguf (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@33268dc8)" },
    { "llama4",         0x28f9ad8eea56335bull, "models/ggml-vocab-muse-glimmer.gguf (meta-models/Muse-Glimmer-30B@97c77dff)" },
    { "joyai-llm",      0xdb321c044d7117bbull, "models/ggml-vocab-deepseek-v4-flash.gguf (deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b)" },
    { "modern-bert",    0x02473e289ffda76cull, "models/ggml-vocab-laya-multilingual.gguf (convaiinnovations/laya-multilingual@e4e9ddf2)" },
    { "", 0x889a68178c096f02ull, "models/ggml-vocab-aquila.gguf (BAAI/Aquila-7B@24caff09)" },
    { "bailingmoe", 0x2c240b4c46e2a626ull, "ggml-vocab-bailingmoe.gguf sha256 f6c398a7abf00905 (inclusionAI/Ling-lite@d80333a0)" },
    { "bailingmoe2", 0x9ed7199f0f33b3f1ull, "ggml-vocab-bailingmoe2.gguf sha256 09b8bfb4b2748c3a (inclusionAI/Ling-mini-base-2.0@1b53ca4c)" },
    { "bloom", 0xb04e9a15af3c0589ull, "ggml-vocab-bloom.gguf sha256 ba6afb30b30f448a (bigscience/bloom@7f10a99c)" },
    { "chatglm-bpe", 0x8bbdbabc76142be6ull, "ggml-vocab-chatglm-bpe.gguf sha256 6d41c6e68c81248f (THUDM/glm-4-9b-hf@b44e98fc)" },
    { "codeshell", 0x385f319e13b149eaull, "ggml-vocab-codeshell.gguf sha256 03d7b500edecccda (WisdomShell/CodeShell-7B@1c79ab7f)" },
    { "cohere2moe", 0x3378dc5a362ce3e2ull, "ggml-vocab-cohere2moe.gguf sha256 8d5fe29ec8b389c5 (CohereLabs/North-Mini-Code-1.0@d11e61a8)" },
    { "deepseek-v3", 0x814dac52e0af7b95ull, "ggml-vocab-deepseek-v3.gguf sha256 92858ebf61689db7 (deepseek-ai/DeepSeek-V3@e815299b)" },
    { "domyn-edge", 0xf8d2f4f17d40a03full, "ggml-vocab-domyn-edge.gguf sha256 5d303113767aac42 (domyn/Domyn-Edge-Teacher-IF@3f968ac6)" },
    { "domyn-small", 0x87c2c61c6a0051b6ull, "ggml-vocab-domyn-small.gguf sha256 d5b6db47fb214c66 (domyn/Domyn-Small-v1.0@5e1071ad)" },
    { "exaone-moe", 0x3761c0dbef579c92ull, "ggml-vocab-exaone-moe.gguf sha256 628465f62c2d1963 (LGAI-EXAONE/K-EXAONE-236B-A23B@61e6d578)" },
    { "exaone4", 0x72daebdfd847556aull, "ggml-vocab-exaone4.gguf sha256 554c95d20177918c (LGAI-EXAONE/EXAONE-4.0-32B@a1d54d1c)" },
    { "falcon-h1", 0xff86cd1a7195c68full, "ggml-vocab-falcon-h1.gguf sha256 319d8e49d5f098ef (tiiuae/Falcon-H1-0.5B-Base@59fb76e8)" },
    { "flint", 0x8f968a19418100c3ull, "ggml-vocab-flint.gguf sha256 d345d5f348f2c8ad (RecursiveSI/flint@2a247be0)" },
    { "glm4", 0x67eb52de75681ab8ull, "ggml-vocab-glm4.gguf sha256 51f0606ad2c6aa40 (zai-org/GLM-4.5-Air@a24ceef6)" },
    { "gpt3-finnish", 0xcb29461605d0001aull, "ggml-vocab-gpt3-finnish.gguf sha256 028aba5df0c10d89 (TurkuNLP/gpt3-finnish-small@20a19af4)" },
    { "granite-docling", 0x9800acd91092143full, "ggml-vocab-granite-docling.gguf sha256 8ff5310d3d4a9156 (ibm-granite/granite-docling-258M@cfc93c2f)" },
    { "grok-2", 0x7e750eccc3eff445ull, "ggml-vocab-grok-2.gguf sha256 e971c675bcdd1d8f (alvarobartt/grok-2-tokenizer@3616abf9)" },
    { "hunyuan-dense", 0x9c67857a954dffdcull, "ggml-vocab-hunyuan-dense.gguf sha256 bc3170bf5092217a (tencent/Hunyuan-4B-Instruct@167d1128)" },
    { "hy_v4", 0xc998b3608aecf064ull, "ggml-vocab-hy_v4.gguf sha256 1d94580c9083da09 (tencent/Hy4-preview@705d81ee)" },
    { "inkling2", 0x70efe9935768c7acull, "ggml-vocab-inkling2.gguf sha256 ed9dc6da2b54978d (thinkingmachines/Inkling-2-Small@885d78bf)" },
    { "jina-v2-code", 0x71971c3222b98f3eull, "ggml-vocab-jina-v2-code.gguf sha256 854f6339af33e5ac (jinaai/jina-embeddings-v2-base-code@516f4baf)" },
    { "jina-v2-de", 0x071c250880372284ull, "ggml-vocab-jina-v2-de.gguf sha256 d57afef44c079e42 (jinaai/jina-embeddings-v2-base-de@3f9eede8)" },
    { "jina-v2-es", 0xd55629e7688e72ddull, "ggml-vocab-jina-v2-es.gguf sha256 f8fc101cbe6b3228 (jinaai/jina-embeddings-v2-base-es@8e2d780d)" },
    { "kanana2", 0xbebdb82157377c97ull, "ggml-vocab-kanana2.gguf sha256 ec0651796c3c8881 (kakaocorp/kanana-2-30b-a3b-instruct-2601@4a781fe5)" },
    { "kormo", 0x424849ece747023aull, "ggml-vocab-kormo.gguf sha256 3272c5975f757216 (KORMo-Team/KORMo-10B-sft@547fa40e)" },
    { "laguna", 0x56ebb91059a02b46ull, "ggml-vocab-laguna.gguf sha256 418205fb3ec9e146 (poolside/Laguna-XS.2@a397bde0)" },
    { "lfm2", 0x6acd5edfab711a62ull, "ggml-vocab-lfm2.gguf sha256 a48850473a313737 (LiquidAI/LFM2.5-350M@9921cd4d)" },
    { "megrez", 0x5a6ea9df4dce0997ull, "ggml-vocab-megrez.gguf sha256 1a925068c1266147 (Infinigence/Megrez-3B-Instruct@651de631)" },
    { "mellum", 0xd7a3deb075513a61ull, "ggml-vocab-mellum.gguf sha256 51917f35727733a5 (JetBrains/Mellum-4b-base@83cce260)" },
    { "mellum2", 0x4500a07d19db2c21ull, "ggml-vocab-mellum2.gguf sha256 9423382a20aaffd6 (JetBrains/Mellum2-12B-A2.5B-Base@271755e4)" },
    { "midm-2.0", 0x88497728de1ec808ull, "ggml-vocab-midm-2.0.gguf sha256 19c2739b7f429d65 (K-intelligence/Midm-2.0-Base-Instruct@35479c5f)" },
    { "minicpm5", 0xc955a11d225cd2eaull, "ggml-vocab-minicpm5.gguf sha256 9ce1f6afc2f1b9d2 (openbmb/MiniCPM5-1B@ac83f813)" },
    { "minimax-m2", 0x98a3ff56de5189ebull, "ggml-vocab-minimax-m2.gguf sha256 e4d514867c6ef043 (MiniMaxAI/MiniMax-M2@2a610462)" },
    { "olmo", 0x868af0660bde0fd9ull, "ggml-vocab-olmo.gguf sha256 bd7e33dabf88063c (allenai/OLMo-1.7-7B-hf@e3c82a08)" },
    { "phi-2", 0x78ac858fefadc7c6ull, "ggml-vocab-phi-2.gguf sha256 b93621db4cfb6dd8 (microsoft/phi-2@810d3678)" },
    { "poro-chat", 0xa814a06657e0d78eull, "ggml-vocab-poro-chat.gguf sha256 0c4d322071224f76 (LumiOpen/Poro-34B-chat@ee6c8117)" },
    { "seed-coder", 0xb362afd6d9a1e3abull, "ggml-vocab-seed-coder.gguf sha256 e1d4a083c10e13ac (ByteDance-Seed/Seed-Coder-8B-Base@049f8432)" },
    { "smaug-bpe", 0x4c4c7e4fcc86ff8cull, "ggml-vocab-smaug-bpe.gguf sha256 49e7eb7e793d3e79 (abacusai/Smaug-Llama-3-70B-Instruct@8f558d62)" },
    { "smollm", 0x7c95839978c1ff1cull, "ggml-vocab-smollm.gguf sha256 7e4f32ac6484d570 (HuggingFaceTB/SmolLM-135M@1d461723)" },
    { "spark2_5", 0x79826690696ece1dull, "ggml-vocab-spark2_5.gguf sha256 b71c11862713a859 (XHToken/Spark-X2.5-1.7B@7552f08b)" },
    { "talkie", 0x8c8075c56b698812ull, "ggml-vocab-talkie.gguf sha256 13deb272078db14f (lewtun/talkie-1930-13b-it-hf@6311dedf)" },
    { "tekken", 0xd06eaa80d792c2e5ull, "ggml-vocab-tekken.gguf sha256 13dd2ff21f40f813 (mistralai/Mistral-Nemo-Base-2407@a4477a2f)" },
    { "trillion", 0x5fb89ce0afd16203ull, "ggml-vocab-trillion.gguf sha256 ed42a3b233c694ed (trillionlabs/Trillion-7B-preview@bc1650c5)" },
    { "ufakzeka", 0x88e79ebbc6ece13cull, "ggml-vocab-ufakzeka.gguf sha256 582cf21ef9e87469 (ufakai/ufakzeka-1@5c27a9a4)" },
    { "viking", 0xd91ba0776ff56088ull, "ggml-vocab-viking.gguf sha256 fbd11a07bfc55556 (LumiOpen/Viking-7B@efee9d23)" },
    { "qwen2", 0xdc0191711bca8f23ull, "models/ggml-vocab-qwen2.gguf (Qwen/Qwen2-7B@453ed157)" },
    { "qwen2", 0xc64648967949f18dull, "ggml-vocab-qwen1.5.gguf sha256 eb1ed33dc11ae1ce (Qwen/Qwen1.5-7B-Chat@5f4f5e69)" },
    { "qwen2", 0x77bc4c2e219e755dull, "ggml-vocab-qwen2.5.gguf sha256 21a083c7eecee266 (Qwen/Qwen2.5-7B-Instruct@a09a3545)" },
    { "qwen2", 0x37fb58255b3b2f9eull, "ggml-vocab-qwen3-embedding.gguf sha256 9033c8b3eb02f06e (Qwen/Qwen3-Embedding-0.6B@97b0c614)" },
    { "qwen2", 0x3b9a7a96ed3b4cfbull, "ggml-vocab-qwen3.gguf sha256 4bc8a82949ba7a1f (Qwen/Qwen3-8B@b968826d)" },
    { "deepseek-r1-qwen", 0xd0578fb9b176fe8aull, "ggml-vocab-deepseek-r1-qwen.gguf sha256 2b0aa059ee8c6258 (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B@ad9f0ae0)" },
    { "f2llmv2", 0xda7b5f0f7012d24bull, "ggml-vocab-f2llmv2.gguf sha256 dd1df8dded2629bb (codefuse-ai/F2LLM-v2-4B@3e565254)" },
    { "gigachat", 0xa27105ed07a50dcbull, "ggml-vocab-gigachat.gguf sha256 bb831be5338ca27b (ai-sage/GigaChat-20B-A3B-instruct@d6a97fca)" },
    { "roberta-bpe", 0x93a7d2d54c3950f3ull, "ggml-vocab-roberta-bpe.gguf sha256 f5e9a2cef03462b9 (sentence-transformers/stsb-roberta-base@32d471df)" },
    { "jina-v5-nano", 0xf9df182d7fb9ec11ull, "ggml-vocab-jina-v5-nano.gguf sha256 2a107843650916e8 (jinaai/jina-embeddings-v5-text-nano@8a7f00aa)" },
    { "granite-embed-multi-311m", 0x9a78a8c06023806aull, "ggml-vocab-granite-embed-multi-311m.gguf sha256 237d37232e07ca95 (ibm-granite/granite-embedding-311m-multilingual-r2@44399559)" },
    { "gpt-4o", 0x9cbdc76e3b69386eull, "ggml-vocab-gpt-4o.gguf sha256 a68f5aa5d40964f5 (microsoft/Phi-4-mini-instruct@cfbefacb)" },
    { "falcon3", 0x8a4c217619cc5fadull, "ggml-vocab-falcon3.gguf sha256 b2cfc6b6d8908ffd (tiiuae/Falcon3-7B-Base@bf3d7ed5)" },
    { "solar-open", 0x99b1729ba0244bfcull, "ggml-vocab-solar-open.gguf sha256 5ef0fdf9f16b33c0 (upstage/Solar-Open-100B@1f591439)" },
    { "qwen4", 0x858fa09a695c91cfull, "ggml-vocab-qwen4.gguf sha256 fe8ce2b7504a1721 (Qwen/Qwen4-35B-A3B@c93e56b8)" },
    { "glm4", 0x7edf086dc5e6a47aull, "ggml-vocab-glm-5.3.gguf sha256 8e002a645d1d663b (zai-org/GLM-5.3@ba32f8c1)" },
    { "deepseek-v3", 0x857d4cc3f700490cull, "ggml-vocab-deepseek-v3.1.gguf sha256 fa2e252eb5795296 (deepseek-ai/DeepSeek-V3.1@c0781d03)" },
    { "deepseek-v3", 0x26640403ee1cf5bcull, "ggml-vocab-deepseek-v3.2.gguf sha256 bfede73e8d15227a (deepseek-ai/DeepSeek-V3.2@a7e62ac0)" },
    { "deepseek-v3", 0xbc1275000f2dcdd3ull, "ggml-vocab-deepseek-r1.gguf sha256 c591bbcbf9467427 (deepseek-ai/DeepSeek-R1@56d4cbbb)" },
    { "lfm2", 0x7b90609b3b0d353full, "ggml-vocab-lfm2-350m.gguf sha256 fb7896ecba639c69 (LiquidAI/LFM2-350M@f37d3f5c)" },
    { "lfm2", 0xea12a74a86151da2ull, "ggml-vocab-lfm2-2.6b.gguf sha256 8739542944db0240 (LiquidAI/LFM2-2.6B@36ed799f)" },
    { "lfm2", 0xa861c221be2e603aull, "ggml-vocab-lfm2-8b-a1b.gguf sha256 707730ea6de11ee1 (LiquidAI/LFM2-8B-A1B@7ed1404f)" },
    { "lfm2", 0x831741cc3a647712ull, "ggml-vocab-lfm2-24b-a2b.gguf sha256 13db8ffc526b0abd (LiquidAI/LFM2-24B-A2B@20052c41)" },
    { "lfm2", 0xa81ef8cbfa4ff789ull, "ggml-vocab-lfm2-vl-450m.gguf sha256 398547ff63c2ee55 (LiquidAI/LFM2-VL-450M@d355d88b)" },
    { "lfm2", 0xbacdb8094071bffdull, "ggml-vocab-lfm2.5-2.6b.gguf sha256 c65ba1e82a5d64e2 (LiquidAI/LFM2.5-2.6B@3048f290)" },
    { "lfm2", 0xc8206539ca57b28cull, "ggml-vocab-lfm3-1.7b.gguf sha256 7808db4af546ed10 (LiquidAI/LFM3-1.7B@f72dfe95)" },
    { "falcon-h1", 0xf7db4c23c73e24cbull, "ggml-vocab-falcon-h1-0.5b-instruct.gguf sha256 2a387d28fb1496a8 (tiiuae/Falcon-H1-0.5B-Instruct@8f2587ca)" },
    { "falcon-h1", 0x3c3fdc1ada04513full, "ggml-vocab-falcon-h1-1.5b-base.gguf sha256 0b7af6b012d64590 (tiiuae/Falcon-H1-1.5B-Base@06d73302)" },
    { "falcon-h1", 0x40cb439301daaa89ull, "ggml-vocab-falcon-h1-1.5b-instruct.gguf sha256 1c4dc0cf385c25d0 (tiiuae/Falcon-H1-1.5B-Instruct@80ebc50d)" },
    { "falcon-h1", 0xfc593c57ba929c29ull, "ggml-vocab-falcon-h1-7b-base.gguf sha256 650956b95992d5a0 (tiiuae/Falcon-H1-7B-Base@c9a4cbb9)" },
    { "falcon-h1", 0x5d7085ace010c0f5ull, "ggml-vocab-falcon-h1-7b-instruct.gguf sha256 39fe9d4657fbd96e (tiiuae/Falcon-H1-7B-Instruct@41e72f27)" },
    { "falcon-h1", 0x7347e780311b74bbull, "ggml-vocab-falcon-h1-34b-base.gguf sha256 d3375dda530c8585 (tiiuae/Falcon-H1-34B-Base@db4eb5f3)" },
    { "falcon-h1", 0xf310b11017508903ull, "ggml-vocab-falcon-h1-34b-instruct.gguf sha256 374a8ae106e30337 (tiiuae/Falcon-H1-34B-Instruct@6e6890e2)" },
    { "falcon-h1", 0x001d78f02760591dull, "ggml-vocab-falcon-h1r-7b.gguf sha256 e7f87c2330e78d59 (tiiuae/Falcon-H1R-7B@a6f74bf1)" },
    { "falcon-h1", 0x5587581fd5238ed7ull, "ggml-vocab-falcon-h1-tiny-90m-instruct.gguf sha256 51106816ec52b2d9 (tiiuae/Falcon-H1-Tiny-90M-Instruct@e6389502)" },
    { "a.x-4.0", 0xf835f37265766c1cull, "ggml-vocab-a.x-4.0.gguf sha256 3356fff95bca2654 (skt/A.X-4.0@fe9e3242)" },
    { "llada-moe", 0xe0ffff37e8fb28dbull, "ggml-vocab-llada-moe.gguf sha256 2a226edda4425145 (inclusionAI/LLaDA-MoE-7B-A1B-Instruct@783d3467)" },
    { "bailingmoe2", 0xad30a7bcb5134098ull, "ggml-vocab-llada-moe-bailingmoe2.gguf sha256 b34a95c7f3055251 (inclusionAI/LLaDA-MoE-7B-A1B-Instruct@783d3467)" },
    { "llama-v3", 0x8974746f871b1ec6ull, "ggml-vocab-llama-v3.gguf sha256 7ba1c6ae2c15f3f4 (NousResearch/Meta-Llama-3-8B@315b2009)" },
    { "llama3", 0x65d954d656c1655full, "ggml-vocab-llama3-alias.gguf sha256 97496908e84b576e (NousResearch/Meta-Llama-3-8B@315b2009)" },
    { "", 0xcf40d237bf328a11ull, "ggml-vocab-llama3-no-pre.gguf sha256 309c8ea802c4b929 (NousResearch/Meta-Llama-3-8B@315b2009)" },
    { "exaone", 0x7e7705721861ee29ull, "ggml-vocab-exaone.gguf sha256 bb0032857b2d8156 (LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct@553ea250)" },
    { "jais", 0x32952e3dd930ee14ull, "ggml-vocab-jais.gguf sha256 7262cf080b959821 (ElmehdiSMILI/jais-13b@8ae731bd)" },
    { "dbrx", 0xd3a9d4b5640d6a57ull, "ggml-vocab-dbrx.gguf sha256 37c41a3666d611d4 (yujiepan/dbrx-tiny-random@074f4c96)" },
    { "stablelm2", 0x59e4611184439553ull, "ggml-vocab-stablelm2.gguf sha256 cb43eba2cb379735 (stabilityai/stablelm-2-zephyr-1_6b@2f275b11)" },
    { "bilge", 0x8b65d12413ac47eaull, "ggml-vocab-bilge.gguf sha256 4b9b496a9f1f17ea (merterbak/Kivilcim-Bilge-9B-Instruct-TR@bcabaa8f)" },
    { "llama-bpe", 0x0e3c51ad2dc087f0ull, "ggml-vocab-bilge-llama-bpe.gguf sha256 c1055233bc7e9e4f (merterbak/Kivilcim-Bilge-9B-Instruct-TR@bcabaa8f)" },
    { "chameleon", 0xcc06a672de012578ull, "ggml-vocab-chameleon.gguf sha256 777deec2b7e7e035 (NewEden-Forge/chameleon-7b@c3755e6a)" },
    { "tiny_aya", 0xceefcfc3a082ade7ull, "ggml-vocab-tiny_aya.gguf sha256 51c7c6593d27f493 (itssaharsh/relapse-tiny-aya-base-unlearn-bio@bf951b83)" },
    { "jina-de", 0xe5c9bb8daffb48b3ull, "ggml-vocab-jina-de.gguf sha256 7e2c043f0b15bf22 (jinaai/jina-embeddings-v2-base-de@3f9eede8)" },
    { "jina-es", 0x51d7d4ea57210766ull, "ggml-vocab-jina-es.gguf sha256 949da727e2ce78ac (jinaai/jina-embeddings-v2-base-es@8e2d780d)" },
};

// hf tokenizers 0.23.2 ids for the canary probes (llama-vocab.cpp k_toks_probes), for vocabs whose native tokenizer is
// known to disagree with hf: their canary checks toks against these instead of the native tokenizer
struct toks_golden {
    uint64_t              fingerprint;
    bool                  parse_special;
    const char          * text;
    std::vector<uint32_t> ids;
};

const std::vector<toks_golden> k_golden = {
    { 0x02473e289ffda76cull, true,  "Hello world",
      { 25957, 2134 } },
    { 0x02473e289ffda76cull, false, "Hello world",
      { 25957, 2134 } },
    { 0x02473e289ffda76cull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 25957, 3855, 235341, 235248, 235274, 235284, 235304, 235248, 235310, 235308, 235318, 235324, 235248, 235321, 235315, 235276, 235274, 235284, 777, 529, 777, 524, 777, 478, 777, 235256, 777, 235251, 777, 235262, 777, 235258, 222360, 235303, 235256 } },
    { 0x02473e289ffda76cull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 25957, 3855, 235341, 235248, 235274, 235284, 235304, 235248, 235310, 235308, 235318, 235324, 235248, 235321, 235315, 235276, 235274, 235284, 777, 529, 777, 524, 777, 478, 777, 235256, 777, 235251, 777, 235262, 777, 235258, 222360, 235303, 235256 } },
    { 0x02473e289ffda76cull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 109, 235248, 226, 235248, 1141, 589, 15044, 235278, 2191, 235309, 235274, 3013, 963, 612, 43937, 235292, 664, 592, 235297, 66553, 235248, 2722, 108, 235248, 235248 } },
    { 0x02473e289ffda76cull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 109, 235248, 226, 235248, 1141, 589, 15044, 235278, 2191, 235309, 235274, 3013, 963, 612, 43937, 235292, 664, 592, 235297, 66553, 235248, 2722, 108, 235248, 235248 } },
    { 0x02473e289ffda76cull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 1211, 1872, 235278, 635, 31548, 235269, 1524, 5231, 29524, 235275, 612, 2203, 31548, 1562, 235248, 235274, 1654, 235248, 235276, 865, 728, 235274, 235289, 1117, 2723, 498, 1641 } },
    { 0x02473e289ffda76cull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 1211, 1872, 235278, 635, 31548, 235269, 1524, 5231, 29524, 235275, 612, 2203, 31548, 1562, 235248, 235274, 1654, 235248, 235276, 865, 728, 235274, 235289, 1117, 2723, 498, 1641 } },
    { 0x02473e289ffda76cull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 235248, 235248, 235248, 191999, 108, 235248, 226, 703, 235248, 675, 235248, 235248, 14130, 110 } },
    { 0x02473e289ffda76cull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 235248, 235248, 235248, 191999, 108, 235248, 226, 703, 235248, 675, 235248, 235248, 14130, 110 } },
    { 0x02473e289ffda76cull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 235248, 235304, 235265, 235274, 235310, 235274, 235308, 235315, 235248, 235274, 235269, 235276, 235276, 235276, 235269, 235276, 235276, 235276, 235248, 235276, 235297, 235274, 235311, 235248, 235284, 235276, 235284, 235318, 235290, 235274, 235276, 235290, 235276, 235324, 235279, 235274, 235284, 235292, 235276, 235276, 235292, 235276, 235276, 235382, 2425, 235348, 7310, 235265, 872, 4009, 1336, 7310, 235265, 872, 235283, 235250, 235336, 235268, 235293, 235260, 235343, 235258, 235293, 235249 } },
    { 0x02473e289ffda76cull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 235248, 235304, 235265, 235274, 235310, 235274, 235308, 235315, 235248, 235274, 235269, 235276, 235276, 235276, 235269, 235276, 235276, 235276, 235248, 235276, 235297, 235274, 235311, 235248, 235284, 235276, 235284, 235318, 235290, 235274, 235276, 235290, 235276, 235324, 235279, 235274, 235284, 235292, 235276, 235276, 235292, 235276, 235276, 235382, 2425, 235348, 7310, 235265, 872, 4009, 1336, 7310, 235265, 872, 235283, 235250, 235336, 235268, 235293, 235260, 235343, 235258, 235293, 235249 } },
    { 0x889a68178c096f02ull, true,  "Hello world",
      { 22299, 3117 } },
    { 0x889a68178c096f02ull, false, "Hello world",
      { 22299, 3117 } },
    { 0x889a68178c096f02ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 51980, 7067, 1, 20876, 9991, 4196, 1741, 2338, 1100, 1378, 1173, 1378, 386, 1378, 268, 1378, 83, 1378, 84, 1378, 77, 1378, 68, 21309, 4720, 47, 699 } },
    { 0x889a68178c096f02ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 51980, 7067, 1, 20876, 9991, 4196, 1741, 2338, 1100, 1378, 1173, 1378, 386, 1378, 268, 1378, 83, 1378, 84, 1378, 77, 1378, 68, 21309, 4720, 47, 699 } },
    { 0x889a68178c096f02ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 13479, 221, 2599, 681, 36074, 8, 4076, 59, 17, 6485, 1033, 1023, 65963, 26, 490, 545, 88, 25312, 257, 28775 } },
    { 0x889a68178c096f02ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 13479, 221, 2599, 681, 36074, 8, 4076, 59, 17, 6485, 1033, 1023, 65963, 26, 490, 545, 88, 25312, 257, 28775 } },
    { 0x889a68178c096f02ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 1057, 4109, 8, 1057, 98993, 12, 2085, 2952, 80246, 9, 1023, 2256, 98993, 4610, 464, 7458, 836, 2440, 675, 17, 27, 1514, 2940, 283, 6422 } },
    { 0x889a68178c096f02ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 1057, 4109, 8, 1057, 98993, 12, 2085, 2952, 80246, 9, 1023, 2256, 98993, 4610, 464, 7458, 836, 2440, 675, 17, 27, 1514, 2940, 283, 6422 } },
    { 0x889a68178c096f02ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 475, 1622, 13910, 199, 198, 2628, 221, 476, 257, 15819, 5430 } },
    { 0x889a68178c096f02ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 475, 1622, 13910, 199, 198, 2628, 221, 476, 257, 15819, 5430 } },
    { 0x889a68178c096f02ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 19, 14, 1556, 23932, 464, 12, 1457, 12, 1457, 836, 88, 17, 38, 2791, 2289, 13, 865, 13, 4707, 52, 1100, 26, 431, 26, 431, 58, 5187, 32, 22146, 14, 1312, 10710, 2724, 22146, 14, 1312, 15, 65, 31, 66, 29, 67, 6, 68, 29, 69 } },
    { 0x889a68178c096f02ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 19, 14, 1556, 23932, 464, 12, 1457, 12, 1457, 836, 88, 17, 38, 2791, 2289, 13, 865, 13, 4707, 52, 1100, 26, 431, 26, 431, 58, 5187, 32, 22146, 14, 1312, 10710, 2724, 22146, 14, 1312, 15, 65, 31, 66, 29, 67, 6, 68, 29, 69 } },
    { 0x9c67857a954dffdcull, true,  "Hello world",
      { 16883, 2385 } },
    { 0x9c67857a954dffdcull, false, "Hello world",
      { 16883, 2385 } },
    { 0x9c67857a954dffdcull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 40450, 5401, 0, 206, 7827, 206, 18695, 22, 206, 39898, 814, 945, 1055, 945, 329, 945, 247, 945, 82, 945, 83, 945, 76, 945, 67, 85121, 5112, 665 } },
    { 0x9c67857a954dffdcull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 40450, 5401, 0, 206, 7827, 206, 18695, 22, 206, 39898, 814, 945, 1055, 945, 329, 945, 247, 945, 82, 945, 83, 945, 76, 945, 67, 85121, 5112, 665 } },
    { 0x9c67857a954dffdcull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 286, 33683, 1025, 324, 29103, 4654, 276, 58, 16, 7307, 496, 508, 95072, 25, 478, 392, 87, 13082, 26, 4468, 242 } },
    { 0x9c67857a954dffdcull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 286, 33683, 1025, 324, 29103, 4654, 276, 58, 16, 7307, 496, 508, 95072, 25, 478, 392, 87, 13082, 26, 4468, 242 } },
    { 0x9c67857a954dffdcull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 632, 1888, 6290, 47451, 11, 1677, 1970, 40349, 8, 508, 901, 47451, 1955, 206, 16, 3987, 206, 15, 1532, 397, 16, 26, 637, 1104, 258, 2283 } },
    { 0x9c67857a954dffdcull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 632, 1888, 6290, 47451, 11, 1677, 1970, 40349, 8, 508, 901, 47451, 1955, 206, 16, 3987, 206, 15, 1532, 397, 16, 26, 637, 1104, 258, 2283 } },
    { 0x9c67857a954dffdcull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 300, 1353, 18471, 185, 184, 2020, 206, 413, 242, 10004, 2243 } },
    { 0x9c67857a954dffdcull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 300, 1353, 18471, 185, 184, 2020, 206, 413, 242, 10004, 2243 } },
    { 0x9c67857a954dffdcull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 11729, 5148, 206, 16, 11, 1545, 11, 1545, 206, 15, 87, 16, 37, 206, 1717, 21, 12, 605, 12, 5751, 51, 814, 25, 439, 25, 439, 57, 2388, 31402, 3048, 9594, 2969, 14233, 3048, 21457, 30, 65, 27871, 5, 67, 53689 } },
    { 0x9c67857a954dffdcull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 11729, 5148, 206, 16, 11, 1545, 11, 1545, 206, 15, 87, 16, 37, 206, 1717, 21, 12, 605, 12, 5751, 51, 814, 25, 439, 25, 439, 57, 2388, 31402, 3048, 9594, 2969, 14233, 3048, 21457, 30, 65, 27871, 5, 67, 53689 } },
    { 0x56ebb91059a02b46ull, true,  "Hello world",
      { 6352, 3078 } },
    { 0x56ebb91059a02b46ull, false, "Hello world",
      { 6352, 3078 } },
    { 0x56ebb91059a02b46ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 16331, 6072, 70, 290, 86, 87, 88, 290, 89, 90, 91, 92, 290, 93, 94, 85, 86, 87, 553, 755, 553, 602, 553, 332, 553, 152, 553, 153, 553, 146, 553, 137, 14330, 90181, 604 } },
    { 0x56ebb91059a02b46ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 16331, 6072, 70, 290, 86, 87, 88, 290, 89, 90, 91, 92, 290, 93, 94, 85, 86, 87, 553, 755, 553, 602, 553, 332, 553, 152, 553, 153, 553, 146, 553, 137, 14330, 90181, 604 } },
    { 0x56ebb91059a02b46ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 350, 7077, 854, 384, 12397, 62882, 128, 86, 1520, 585, 439, 42638, 95, 444, 434, 157, 30468, 328, 489, 328 } },
    { 0x56ebb91059a02b46ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 350, 7077, 854, 384, 12397, 62882, 128, 86, 1520, 585, 439, 42638, 95, 444, 434, 157, 30468, 328, 489, 328 } },
    { 0x56ebb91059a02b46ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 530, 1972, 2326, 22003, 81, 1266, 447, 20098, 78, 439, 658, 22003, 981, 290, 86, 1877, 290, 85, 745, 419, 86, 96, 479, 671, 339, 1044 } },
    { 0x56ebb91059a02b46ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 530, 1972, 2326, 22003, 81, 1266, 447, 20098, 78, 439, 658, 22003, 981, 290, 86, 1877, 290, 85, 745, 419, 86, 96, 479, 671, 339, 1044 } },
    { 0x56ebb91059a02b46ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 341, 44828, 268, 40254, 290, 466, 328, 6840, 1434 } },
    { 0x56ebb91059a02b46ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 341, 44828, 268, 40254, 290, 466, 328, 6840, 1434 } },
    { 0x56ebb91059a02b46ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 88, 83, 86, 89, 86, 90, 94, 290, 86, 81, 85, 85, 85, 81, 85, 85, 85, 290, 85, 157, 86, 107, 290, 87, 85, 87, 91, 82, 86, 85, 82, 85, 92, 121, 86, 87, 95, 85, 85, 95, 85, 85, 127, 989, 14913, 863, 4632, 775, 4575, 863, 7935, 100, 135, 13131, 75, 137, 34175 } },
    { 0x56ebb91059a02b46ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 88, 83, 86, 89, 86, 90, 94, 290, 86, 81, 85, 85, 85, 81, 85, 85, 85, 290, 85, 157, 86, 107, 290, 87, 85, 87, 91, 82, 86, 85, 82, 85, 92, 121, 86, 87, 95, 85, 85, 95, 85, 85, 127, 989, 14913, 863, 4632, 775, 4575, 863, 7935, 100, 135, 13131, 75, 137, 34175 } },
    { 0xc64648967949f18dull, true,  "Hello world",
      { 9707, 1879 } },
    { 0xc64648967949f18dull, false, "Hello world",
      { 9707, 1879 } },
    { 0xc64648967949f18dull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xc64648967949f18dull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xc64648967949f18dull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xc64648967949f18dull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xc64648967949f18dull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xc64648967949f18dull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xc64648967949f18dull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xc64648967949f18dull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xc64648967949f18dull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xc64648967949f18dull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x77bc4c2e219e755dull, true,  "Hello world",
      { 9707, 1879 } },
    { 0x77bc4c2e219e755dull, false, "Hello world",
      { 9707, 1879 } },
    { 0x77bc4c2e219e755dull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x77bc4c2e219e755dull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x77bc4c2e219e755dull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x77bc4c2e219e755dull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x77bc4c2e219e755dull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x77bc4c2e219e755dull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x77bc4c2e219e755dull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x77bc4c2e219e755dull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x77bc4c2e219e755dull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x77bc4c2e219e755dull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x37fb58255b3b2f9eull, true,  "Hello world",
      { 9707, 1879 } },
    { 0x37fb58255b3b2f9eull, false, "Hello world",
      { 9707, 1879 } },
    { 0x37fb58255b3b2f9eull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x37fb58255b3b2f9eull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x37fb58255b3b2f9eull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x37fb58255b3b2f9eull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x37fb58255b3b2f9eull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x37fb58255b3b2f9eull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x37fb58255b3b2f9eull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x37fb58255b3b2f9eull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x37fb58255b3b2f9eull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x37fb58255b3b2f9eull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x3b9a7a96ed3b4cfbull, true,  "Hello world",
      { 9707, 1879 } },
    { 0x3b9a7a96ed3b4cfbull, false, "Hello world",
      { 9707, 1879 } },
    { 0x3b9a7a96ed3b4cfbull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x3b9a7a96ed3b4cfbull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0x3b9a7a96ed3b4cfbull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x3b9a7a96ed3b4cfbull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0x3b9a7a96ed3b4cfbull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x3b9a7a96ed3b4cfbull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0x3b9a7a96ed3b4cfbull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x3b9a7a96ed3b4cfbull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0x3b9a7a96ed3b4cfbull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0x3b9a7a96ed3b4cfbull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xd0578fb9b176fe8aull, true,  "Hello world",
      { 9707, 1879 } },
    { 0xd0578fb9b176fe8aull, false, "Hello world",
      { 9707, 1879 } },
    { 0xd0578fb9b176fe8aull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xd0578fb9b176fe8aull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xd0578fb9b176fe8aull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xd0578fb9b176fe8aull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xd0578fb9b176fe8aull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xd0578fb9b176fe8aull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xd0578fb9b176fe8aull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xd0578fb9b176fe8aull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xd0578fb9b176fe8aull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xd0578fb9b176fe8aull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xda7b5f0f7012d24bull, true,  "Hello world",
      { 9707, 1879 } },
    { 0xda7b5f0f7012d24bull, false, "Hello world",
      { 9707, 1879 } },
    { 0xda7b5f0f7012d24bull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xda7b5f0f7012d24bull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 21927, 4337, 0, 220, 16, 17, 18, 220, 19, 20, 21, 22, 220, 23, 24, 15, 16, 17, 364, 654, 364, 586, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 37657, 1593, 594 } },
    { 0xda7b5f0f7012d24bull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xda7b5f0f7012d24bull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3677, 856, 284, 15229, 54630, 58, 16, 2467, 488, 314, 42573, 25, 330, 446, 87, 9207, 26, 10419, 256 } },
    { 0xda7b5f0f7012d24bull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xda7b5f0f7012d24bull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1887, 1548, 11844, 11, 1161, 3070, 10213, 8, 314, 470, 11844, 861, 220, 16, 937, 220, 15, 549, 481, 16, 26, 335, 442, 272, 1027 } },
    { 0xda7b5f0f7012d24bull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xda7b5f0f7012d24bull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1257, 15864, 198, 27109, 220, 448, 256, 12621, 1406 } },
    { 0xda7b5f0f7012d24bull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xda7b5f0f7012d24bull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16, 19, 16, 20, 24, 220, 16, 11, 15, 15, 15, 11, 15, 15, 15, 220, 15, 87, 16, 37, 220, 17, 15, 17, 21, 12, 16, 15, 12, 15, 22, 51, 16, 17, 25, 15, 15, 25, 15, 15, 57, 1196, 35487, 905, 3703, 1110, 8687, 905, 14186, 30, 65, 19535, 5, 67, 40391 } },
    { 0xa27105ed07a50dcbull, true,  "Hello world",
      { 16656, 3621 } },
    { 0xa27105ed07a50dcbull, false, "Hello world",
      { 16656, 3621 } },
    { 0xa27105ed07a50dcbull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 52467, 7382, 3, 223, 19, 20, 21, 223, 22, 23, 24, 25, 223, 26, 27, 18, 19, 20, 405, 778, 405, 1206, 405, 274, 405, 85, 405, 86, 405, 79, 405, 70, 608, 5127, 2167, 1111 } },
    { 0xa27105ed07a50dcbull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 52467, 7382, 3, 223, 19, 20, 21, 223, 22, 23, 24, 25, 223, 26, 27, 18, 19, 20, 405, 778, 405, 1206, 405, 274, 405, 85, 405, 86, 405, 79, 405, 70, 608, 5127, 2167, 1111 } },
    { 0xa27105ed07a50dcbull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 127825, 2640, 1018, 298, 24506, 53749, 61, 19, 63, 11, 666, 358, 54162, 28, 372, 544, 90, 13137, 29, 127762, 204, 201, 127762 } },
    { 0xa27105ed07a50dcbull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 127825, 2640, 1018, 298, 24506, 53749, 61, 19, 3836, 666, 358, 54162, 28, 372, 544, 90, 13137, 29, 127762, 204, 201, 127762 } },
    { 0xa27105ed07a50dcbull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 478, 3184, 3263, 27845, 14, 1760, 4292, 23419, 11, 358, 636, 27845, 1372, 223, 19, 2104, 223, 18, 524, 488, 19, 29, 752, 591, 293, 1855 } },
    { 0xa27105ed07a50dcbull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 478, 3184, 3263, 27845, 14, 1760, 4292, 23419, 11, 358, 636, 27845, 1372, 223, 19, 2104, 223, 18, 524, 488, 19, 29, 752, 591, 293, 1855 } },
    { 0xa27105ed07a50dcbull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 127763, 3150, 25357, 201, 46577, 223, 613, 127762, 17375, 127826 } },
    { 0xa27105ed07a50dcbull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 127763, 3150, 25357, 201, 46577, 223, 613, 127762, 17375, 127826 } },
    { 0xa27105ed07a50dcbull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 21, 16, 19, 22, 19, 23, 27, 223, 19, 14, 18, 18, 18, 14, 18, 18, 18, 223, 18, 90, 19, 40, 223, 20, 18, 20, 24, 15, 19, 18, 15, 18, 25, 54, 19, 20, 28, 18, 18, 28, 18, 18, 60, 1586, 42031, 1660, 7101, 1942, 13409, 1660, 26286, 33, 68, 30878, 8, 70, 70147 } },
    { 0xa27105ed07a50dcbull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 21, 16, 19, 22, 19, 23, 27, 223, 19, 14, 18, 18, 18, 14, 18, 18, 18, 223, 18, 90, 19, 40, 223, 20, 18, 20, 24, 15, 19, 18, 15, 18, 25, 54, 19, 20, 28, 18, 18, 28, 18, 18, 60, 1586, 42031, 1660, 7101, 1942, 13409, 1660, 26286, 33, 68, 30878, 8, 70, 70147 } },
    { 0x93a7d2d54c3950f3ull, true,  "Hello world",
      { 31414, 232 } },
    { 0x93a7d2d54c3950f3ull, false, "Hello world",
      { 31414, 232 } },
    { 0x93a7d2d54c3950f3ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 20920, 623, 328, 17072, 2248, 4111, 8572, 37524, 128, 890, 128, 548, 128, 241, 128, 29, 128, 90, 128, 119, 128, 417, 39072, 673, 18 } },
    { 0x93a7d2d54c3950f3ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 20920, 623, 328, 17072, 2248, 4111, 8572, 37524, 128, 890, 128, 548, 128, 241, 128, 29, 128, 90, 128, 119, 128, 417, 39072, 673, 18 } },
    { 0x93a7d2d54c3950f3ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 50140, 50117, 1437, 3023, 5457, 48769, 1640, 4901, 10975, 134, 45587, 2055, 25522, 428, 1222, 35, 22, 2253, 1178, 113, 49423, 1437, 1437, 50121, 50118, 1437, 1437 } },
    { 0x93a7d2d54c3950f3ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 50140, 50117, 1437, 3023, 5457, 48769, 1640, 4901, 10975, 134, 45587, 2055, 25522, 428, 1222, 35, 22, 2253, 1178, 113, 49423, 1437, 1437, 50121, 50118, 1437, 1437 } },
    { 0x93a7d2d54c3950f3ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 2544, 1049, 1640, 2544, 29480, 438, 6, 16224, 13540, 29480, 705, 43, 25522, 671, 29480, 438, 8061, 112, 17487, 321, 4832, 111, 134, 131, 35524, 21277, 740, 42964 } },
    { 0x93a7d2d54c3950f3ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 2544, 1049, 1640, 2544, 29480, 438, 6, 16224, 13540, 29480, 705, 43, 25522, 671, 29480, 438, 8061, 112, 17487, 321, 4832, 111, 134, 131, 35524, 21277, 740, 42964 } },
    { 0x93a7d2d54c3950f3ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 1437, 1437, 1437, 9473, 9663, 50118, 50117, 1902, 1437, 19, 1437, 1437, 5938, 50140, 50118 } },
    { 0x93a7d2d54c3950f3ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 1437, 1437, 1437, 9473, 9663, 50118, 50117, 1902, 1437, 19, 1437, 1437, 5938, 50140, 50118 } },
    { 0x93a7d2d54c3950f3ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 246, 4, 1570, 27129, 112, 6, 151, 6, 151, 321, 1178, 134, 597, 291, 2481, 12, 698, 12, 3570, 565, 1092, 35, 612, 35, 612, 1301, 3018, 1039, 46781, 4, 175, 1205, 640, 46781, 4, 175, 73, 102, 116, 428, 5214, 438, 947, 417, 5214, 242 } },
    { 0x93a7d2d54c3950f3ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 246, 4, 1570, 27129, 112, 6, 151, 6, 151, 321, 1178, 134, 597, 291, 2481, 12, 698, 12, 3570, 565, 1092, 35, 612, 35, 612, 1301, 3018, 1039, 46781, 4, 175, 1205, 640, 46781, 4, 175, 73, 102, 116, 428, 5214, 438, 947, 417, 5214, 242 } },
    { 0x9cbdc76e3b69386eull, true,  "Hello world",
      { 13225, 2375 } },
    { 0x9cbdc76e3b69386eull, false, "Hello world",
      { 13225, 2375 } },
    { 0x9cbdc76e3b69386eull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 32949, 5922, 0, 220, 7633, 220, 19354, 22, 220, 38518, 899, 461, 680, 461, 737, 461, 264, 461, 82, 461, 83, 461, 76, 461, 67, 58527, 2699, 885 } },
    { 0x9cbdc76e3b69386eull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 32949, 5922, 0, 220, 7633, 220, 19354, 22, 220, 38518, 899, 461, 680, 461, 737, 461, 264, 461, 82, 461, 83, 461, 76, 461, 67, 58527, 2699, 885 } },
    { 0x9cbdc76e3b69386eull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 279, 7758, 1215, 314, 30551, 106832, 58, 16, 4636, 659, 354, 91457, 25, 392, 351, 87, 18583, 26, 18668, 256 } },
    { 0x9cbdc76e3b69386eull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 279, 7758, 1215, 314, 30551, 106832, 58, 16, 4636, 659, 354, 91457, 25, 392, 351, 87, 18583, 26, 18668, 256 } },
    { 0x9cbdc76e3b69386eull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 491, 2758, 2742, 29300, 11, 1826, 6240, 24843, 8, 354, 622, 29300, 1424, 220, 16, 1423, 220, 15, 712, 533, 16, 26, 388, 602, 274, 1748 } },
    { 0x9cbdc76e3b69386eull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 491, 2758, 2742, 29300, 11, 1826, 6240, 24843, 8, 354, 622, 29300, 1424, 220, 16, 1423, 220, 15, 712, 533, 16, 26, 388, 602, 274, 1748 } },
    { 0x9cbdc76e3b69386eull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 271, 1383, 23537, 198, 57584, 220, 483, 256, 18608, 2499 } },
    { 0x9cbdc76e3b69386eull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 271, 1383, 23537, 198, 57584, 220, 483, 256, 18608, 2499 } },
    { 0x9cbdc76e3b69386eull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16926, 4621, 220, 16, 11, 1302, 11, 1302, 220, 15, 87, 16, 37, 220, 1323, 21, 12, 702, 12, 3173, 51, 899, 25, 504, 25, 504, 57, 1825, 81309, 1136, 5918, 1684, 18582, 1136, 23839, 30, 65, 43473, 5, 67, 88454 } },
    { 0x9cbdc76e3b69386eull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 16926, 4621, 220, 16, 11, 1302, 11, 1302, 220, 15, 87, 16, 37, 220, 1323, 21, 12, 702, 12, 3173, 51, 899, 25, 504, 25, 504, 57, 1825, 81309, 1136, 5918, 1684, 18582, 1136, 23839, 30, 65, 43473, 5, 67, 88454 } },
    { 0xa814a06657e0d78eull, true,  "Hello world",
      { 17720, 2166 } },
    { 0xa814a06657e0d78eull, false, "Hello world",
      { 17720, 2166 } },
    { 0xa814a06657e0d78eull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 27620, 4473, 24, 28592, 8093, 3946, 21558, 67060, 468, 481, 468, 760, 8735, 10309, 23492, 16818, 12269, 44731, 2557, 515 } },
    { 0xa814a06657e0d78eull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 27620, 4473, 24, 28592, 8093, 3946, 21558, 67060, 468, 481, 468, 760, 8735, 10309, 23492, 16818, 12269, 44731, 2557, 515 } },
    { 0xa814a06657e0d78eull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 96593, 1372, 355, 16893, 31, 3161, 3536, 32, 754, 395, 81616, 49, 126015, 16944, 2842, 267, 9759 } },
    { 0xa814a06657e0d78eull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 96593, 1372, 355, 16893, 31, 3161, 3536, 32, 754, 395, 81616, 49, 126015, 16944, 2842, 267, 9759 } },
    { 0xa814a06657e0d78eull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 523, 1636, 31, 523, 40316, 35, 1828, 2523, 29908, 32, 395, 692, 40316, 1395, 376, 2076, 456, 688, 13640, 449, 701, 93076 } },
    { 0xa814a06657e0d78eull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 523, 1636, 31, 523, 40316, 35, 1828, 2523, 29908, 32, 395, 692, 40316, 1395, 376, 2076, 456, 688, 13640, 449, 701, 93076 } },
    { 0xa814a06657e0d78eull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 299, 1566, 19494, 538, 1266, 231, 477, 267, 15368, 2280 } },
    { 0xa814a06657e0d78eull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 299, 1566, 19494, 538, 1266, 231, 477, 267, 15368, 2280 } },
    { 0xa814a06657e0d78eull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 42, 37, 1581, 31554, 376, 35, 1035, 35, 1035, 104542, 125203, 3985, 7818, 75, 1041, 17926, 81, 2253, 9599, 37, 545, 2835, 4275, 37, 76466, 54, 89, 36032, 96026, 104450 } },
    { 0xa814a06657e0d78eull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 42, 37, 1581, 31554, 376, 35, 1035, 35, 1035, 104542, 125203, 3985, 7818, 75, 1041, 17926, 81, 2253, 9599, 37, 545, 2835, 4275, 37, 76466, 54, 89, 36032, 96026, 104450 } },
    { 0xcf40d237bf328a11ull, true,  "Hello world",
      { 9906, 1917 } },
    { 0xcf40d237bf328a11ull, false, "Hello world",
      { 9906, 1917 } },
    { 0xcf40d237bf328a11ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 22691, 4435, 0, 220, 4513, 220, 10961, 22, 220, 21381, 717, 364, 657, 364, 588, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 38757, 1623, 596 } },
    { 0xcf40d237bf328a11ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 22691, 4435, 0, 220, 4513, 220, 10961, 22, 220, 21381, 717, 364, 657, 364, 588, 364, 265, 364, 82, 364, 83, 364, 76, 364, 67, 38757, 1623, 596 } },
    { 0xcf40d237bf328a11ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3762, 865, 284, 15586, 55730, 58, 16, 2526, 489, 314, 43673, 25, 330, 447, 87, 9388, 26, 10636, 256 } },
    { 0xcf40d237bf328a11ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 271, 3762, 865, 284, 15586, 55730, 58, 16, 2526, 489, 314, 43673, 25, 330, 447, 87, 9388, 26, 10636, 256 } },
    { 0xcf40d237bf328a11ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1925, 1577, 12107, 11, 1181, 3146, 10424, 8, 314, 471, 12107, 871, 220, 16, 949, 220, 15, 551, 482, 16, 26, 335, 443, 272, 1044 } },
    { 0xcf40d237bf328a11ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 396, 1925, 1577, 12107, 11, 1181, 3146, 10424, 8, 314, 471, 12107, 871, 220, 16, 949, 220, 15, 551, 482, 16, 26, 335, 443, 272, 1044 } },
    { 0xcf40d237bf328a11ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1280, 16243, 198, 28208, 220, 449, 256, 12908, 1432 } },
    { 0xcf40d237bf328a11ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 262, 1280, 16243, 198, 28208, 220, 449, 256, 12908, 1432 } },
    { 0xcf40d237bf328a11ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 9335, 2946, 220, 16, 11, 931, 11, 931, 220, 15, 87, 16, 37, 220, 2366, 21, 12, 605, 12, 2589, 51, 717, 25, 410, 25, 410, 57, 1217, 36587, 916, 3788, 1129, 8858, 916, 14520, 30, 65, 20105, 5, 67, 41491 } },
    { 0xcf40d237bf328a11ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 18, 13, 9335, 2946, 220, 16, 11, 931, 11, 931, 220, 15, 87, 16, 37, 220, 2366, 21, 12, 605, 12, 2589, 51, 717, 25, 410, 25, 410, 57, 1217, 36587, 916, 3788, 1129, 8858, 916, 14520, 30, 65, 20105, 5, 67, 41491 } },
    { 0xe5c9bb8daffb48b3ull, true,  "Hello world",
      { 17964, 1568 } },
    { 0xe5c9bb8daffb48b3ull, false, "Hello world",
      { 17964, 1568 } },
    { 0xe5c9bb8daffb48b3ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 29546, 3519, 5, 27602, 5511, 6828, 991, 4898, 1575, 1268, 304, 1268, 368, 1268, 279, 1268, 87, 1268, 88, 1268, 81, 1268, 72, 359, 13292, 51, 507 } },
    { 0xe5c9bb8daffb48b3ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 29546, 3519, 5, 27602, 5511, 6828, 991, 4898, 1575, 1268, 304, 1268, 368, 1268, 279, 1268, 87, 1268, 88, 1268, 81, 1268, 72, 359, 13292, 51, 507 } },
    { 0xe5c9bb8daffb48b3ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 203, 203, 202, 225, 2286, 3887, 286, 2898, 12, 986, 63, 21, 42243, 2628, 9907, 70, 854, 30, 492, 479, 92, 6, 97, 31, 6733, 206, 203, 6733 } },
    { 0xe5c9bb8daffb48b3ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 203, 203, 202, 225, 2286, 3887, 286, 2898, 12, 986, 63, 21, 42243, 2628, 9907, 70, 854, 30, 492, 479, 92, 6, 97, 31, 6733, 206, 203, 6733 } },
    { 0xe5c9bb8daffb48b3ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 2370, 1911, 12, 2370, 5466, 71, 16, 2196, 27471, 5466, 90, 13, 9907, 3171, 5466, 71, 2886, 387, 4985, 885, 1673, 485, 21, 31, 16506, 12473, 299, 11190 } },
    { 0xe5c9bb8daffb48b3ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 2370, 1911, 12, 2370, 5466, 71, 16, 2196, 27471, 5466, 90, 13, 9907, 3171, 5466, 71, 2886, 387, 4985, 885, 1673, 485, 21, 31, 16506, 12473, 299, 11190 } },
    { 0xe5c9bb8daffb48b3ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 53448, 295, 455, 550, 203, 202, 754, 225, 423, 6733, 13319, 203, 203, 203 } },
    { 0xe5c9bb8daffb48b3ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 53448, 295, 455, 550, 203, 202, 754, 225, 423, 6733, 13319, 203, 203, 203 } },
    { 0xe5c9bb8daffb48b3ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 23, 18, 2237, 41260, 387, 16, 1170, 16, 1170, 885, 92, 21, 42, 449, 3218, 17, 1156, 17, 3040, 56, 1575, 30, 505, 30, 505, 62, 4568, 36, 2342, 2517, 18, 904, 3900, 1537, 2342, 2517, 18, 904, 19, 69, 35, 70, 33, 71, 10, 72, 33, 73 } },
    { 0xe5c9bb8daffb48b3ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 23, 18, 2237, 41260, 387, 16, 1170, 16, 1170, 885, 92, 21, 42, 449, 3218, 17, 1156, 17, 3040, 56, 1575, 30, 505, 30, 505, 62, 4568, 36, 2342, 2517, 18, 904, 3900, 1537, 2342, 2517, 18, 904, 19, 69, 35, 70, 33, 71, 10, 72, 33, 73 } },
    { 0x51d7d4ea57210766ull, true,  "Hello world",
      { 17184, 1566 } },
    { 0x51d7d4ea57210766ull, false, "Hello world",
      { 17184, 1566 } },
    { 0x51d7d4ea57210766ull, true,  " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 28915, 3639, 5, 28212, 5863, 7373, 1016, 5970, 1861, 1049, 663, 1049, 396, 1049, 280, 1049, 87, 1049, 88, 1049, 81, 1049, 72, 40978, 5512, 485 } },
    { 0x51d7d4ea57210766ull, false, " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
      { 28915, 3639, 5, 28212, 5863, 7373, 1016, 5970, 1861, 1049, 663, 1049, 396, 1049, 280, 1049, 87, 1049, 88, 1049, 81, 1049, 72, 40978, 5512, 485 } },
    { 0x51d7d4ea57210766ull, true,  "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 203, 203, 202, 225, 2608, 4471, 289, 3724, 12, 1489, 63, 21, 51260, 3289, 10191, 70, 977, 30, 477, 300, 92, 6, 97, 31, 7630, 206, 203, 7630 } },
    { 0x51d7d4ea57210766ull, false, "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
      { 203, 203, 202, 225, 2608, 4471, 289, 3724, 12, 1489, 63, 21, 51260, 3289, 10191, 70, 977, 30, 477, 300, 92, 6, 97, 31, 7630, 206, 203, 7630 } },
    { 0x51d7d4ea57210766ull, true,  "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 660, 2170, 12, 660, 4300, 71, 16, 1701, 26372, 4300, 90, 13, 10191, 3378, 4300, 71, 3143, 389, 6997, 1027, 2037, 556, 21, 31, 16326, 14071, 269, 21215 } },
    { 0x51d7d4ea57210766ull, false, "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
      { 660, 2170, 12, 660, 4300, 71, 16, 1701, 26372, 4300, 90, 13, 10191, 3378, 4300, 71, 3143, 389, 6997, 1027, 2037, 556, 21, 31, 16326, 14071, 269, 21215 } },
    { 0x51d7d4ea57210766ull, true,  "    indented\n\tline  with   spaces\n\n\n",
      { 55433, 787, 17224, 203, 202, 1052, 225, 418, 7630, 12612, 203, 203, 203 } },
    { 0x51d7d4ea57210766ull, false, "    indented\n\tline  with   spaces\n\n\n",
      { 55433, 787, 17224, 203, 202, 1052, 225, 418, 7630, 12612, 203, 203, 203 } },
    { 0x51d7d4ea57210766ull, true,  "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 23, 18, 2445, 43709, 389, 16, 1183, 16, 1183, 1027, 92, 21, 42, 59243, 17, 1208, 17, 4246, 56, 1861, 30, 506, 30, 506, 62, 4527, 36, 1410, 28170, 18, 737, 4367, 1675, 1410, 28170, 18, 737, 19, 69, 35, 70, 33, 71, 10, 72, 33, 73 } },
    { 0x51d7d4ea57210766ull, false, "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
      { 23, 18, 2445, 43709, 389, 16, 1183, 16, 1183, 1027, 92, 21, 42, 59243, 17, 1208, 17, 4246, 56, 1861, 30, 506, 30, 506, 62, 4527, 36, 1410, 28170, 18, 737, 4367, 1675, 1410, 28170, 18, 737, 19, 69, 35, 70, 33, 71, 10, 72, 33, 73 } },
};

uint64_t fnv1a(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

uint8_t token_class(uint32_t attr) {
    if (attr & LLAMA_TOKEN_ATTR_UNKNOWN)      { return 2; }
    if (attr & LLAMA_TOKEN_ATTR_UNUSED)       { return 5; }
    if (attr & LLAMA_TOKEN_ATTR_CONTROL)      { return 3; }
    if (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) { return 4; }
    if (attr & LLAMA_TOKEN_ATTR_BYTE)         { return 6; }
    if (attr & LLAMA_TOKEN_ATTR_NORMAL)       { return 1; }
    return 0;
}

// pre-tokenizer, every token's text and type, and every merge, in order
uint64_t llama_toks_fingerprint(
        const std::string                          & pre,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const gguf_context                         * gguf,
        int64_t                                      merges_id) {
    const char nul = 0;
    uint64_t h = 0xcbf29ce484222325ull;
    h = fnv1a(h, pre.data(), pre.size());
    h = fnv1a(h, &nul, 1);
    for (const auto & t : id_to_token) {
        const uint8_t cls = token_class(t.attr);
        h = fnv1a(h, t.text.data(), t.text.size());
        h = fnv1a(h, &nul, 1);
        h = fnv1a(h, &cls, 1);
    }
    const size_t n_merges = gguf_get_arr_n(gguf, merges_id);
    for (size_t i = 0; i < n_merges; ++i) {
        const char * m = gguf_get_arr_str(gguf, merges_id, i);
        h = fnv1a(h, m, strlen(m));
        h = fnv1a(h, &nul, 1);
    }
    return h;
}

// One pre-tokenizer name can be shared by tokenizer.json files that differ outside the vocab (GLM 4.5 and GLM 5 have
// different post-processors, a base model another BPE setting than its chat model). k_families has one template per
// name; a verified vocab whose own file differs from it is listed here with the template of its own file, and
// llama_toks_init takes it by fingerprint. Append new entries at the end.
struct toks_variant {
    uint64_t    fingerprint;
    toks_family family;
};

const std::vector<toks_variant> k_variants = {
    // zai-org/GLM-5.3@ba32f8c19c8738e2c57c71798c601d477a7bf844 tokenizer.json, sha256 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d
    { 0x7edf086dc5e6a47aull, {
        "glm4", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    } },
    // LiquidAI/LFM2.5-2.6B@3048f2902ed66200b45e63a9610e026785fc3607 tokenizer.json, sha256 695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41
    { 0xbacdb8094071bffdull, {
        "lfm2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    } },
    // LiquidAI/LFM3-1.7B@f72dfe953f534820b0cbbbff63b003fd2d43ced5 tokenizer.json, sha256 7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701
    { 0xc8206539ca57b28cull, {
        "lfm2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    } },
    // NousResearch/Meta-Llama-3-8B@315b20096dc791d381d514deb5f8bd9c8d6d3061 tokenizer.json, sha256 e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7
    { 0xcf40d237bf328a11ull, {
        "", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":true)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[128000],"tokens":["<|begin_of_text|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    } },
    // merterbak/Kivilcim-Bilge-9B-Instruct-TR@bcabaa8f07a571d4229fd1db12691cab31740a38 tokenizer.json, sha256 a4dec2a3a50d29eadfda1e2a9ccf2d346dc91064045b0658662e97b4cd106ef1
    { 0x0e3c51ad2dc087f0ull, {
        "llama-bpe", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false)json",
        R"json(null)json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]})json",
        R"json({"type":"Sequence","processors":[{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_start|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|im_start|>":{"id":"<|im_start|>","ids":[0],"tokens":["<|im_start|>"]}}}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true})json",
    } },
};

const toks_family * toks_variant_family(uint64_t fingerprint, const toks_family * fam) {
    for (const auto & v : k_variants) {
        if (v.fingerprint == fingerprint && strcmp(v.family.pre, fam->pre) == 0) {
            return &v.family;
        }
    }
    return fam;
}

void append_json_string(std::string & out, std::string_view s) {
    static const char k_hex[] = "0123456789abcdef";
    out.push_back('"');
    const char * p   = s.data();
    const char * end = p + s.size();
    const char * run = p;
    while (p < end) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\' || c < 0x20) {
            if (p > run) {
                out.append(run, (size_t) (p - run));
            }
            if (c == '"') {
                out.append("\\\"", 2);
            } else if (c == '\\') {
                out.append("\\\\", 2);
            } else {
                const char esc[6] = { '\\', 'u', '0', '0', k_hex[c >> 4], k_hex[c & 0xf] };
                out.append(esc, 6);
            }
            run = ++p;
        } else {
            ++p;
        }
    }
    if (p > run) {
        out.append(run, (size_t) (p - run));
    }
    out.push_back('"');
}

void append_uint(std::string & out, size_t v) {
    char buf[24];
    char * p = buf + sizeof(buf);
    do {
        *--p = char('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    out.append(p, (size_t) ((buf + sizeof(buf)) - p));
}

// Uninitialized 2 MiB-aligned OS mapping for a toks scratch. Unlike std::vector::resize(),
// untouched tail regions (work, bounce, norm) fault zero physical pages, and 2 MiB alignment
// lets Linux back the 2 MiB piece cache and 4 MiB segment memo with transparent huge pages.
struct scratch_buf {
    uint8_t * data = nullptr;
    uint64_t  size = 0;

    scratch_buf() = default;
    ~scratch_buf() { release(); }
    scratch_buf(const scratch_buf &) = delete;
    scratch_buf & operator=(const scratch_buf &) = delete;

    scratch_buf(scratch_buf && o) noexcept : data(o.data), size(o.size) {
        o.data = nullptr;
        o.size = 0;
    }
    scratch_buf & operator=(scratch_buf && o) noexcept {
        if (this != &o) {
            release();
            data   = o.data;
            size   = o.size;
            o.data = nullptr;
            o.size = 0;
        }
        return *this;
    }

    bool alloc(uint64_t n) {
        release();
        if (n == 0) {
            return false;
        }
#if defined(_WIN32)
        void * p = VirtualAlloc(nullptr, (SIZE_T) n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) {
            return false;
        }
        data = static_cast<uint8_t *>(p);
        size = n;
        return true;
#else
        const long sc = sysconf(_SC_PAGESIZE);
        const size_t pg = sc > 0 ? (size_t) sc : (size_t) 4096u;
        const size_t hp = pg > 0x200000u ? pg : (size_t) 0x200000u;
        if (n > (uint64_t) SIZE_MAX - 2u * hp) {
            return false;
        }
        const size_t z     = ((size_t) n + pg - 1u) & ~(pg - 1u);
        const size_t total = z + hp;
#  if defined(MAP_ANONYMOUS)
        constexpr int k_anon = MAP_ANONYMOUS;
#  else
        constexpr int k_anon = MAP_ANON;
#  endif
        void * m = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | k_anon, -1, 0);
        if (m == MAP_FAILED) {
            return false;
        }
        uint8_t * base = static_cast<uint8_t *>(m);
        const size_t head = (size_t) ((hp - ((uintptr_t) base & (hp - 1u))) & (hp - 1u));
        uint8_t * p = base + head;
        if (head != 0 && munmap(base, head) != 0) {
            munmap(base, total);
            return false;
        }
        if (hp - head != 0 && munmap(p + z, hp - head) != 0) {
            munmap(p, z + (hp - head));
            return false;
        }
#  if defined(MADV_HUGEPAGE)
        (void) madvise(p, z, MADV_HUGEPAGE);
        // First touch is a write so Linux allocates a 2 MiB frame rather than splitting the huge zero page on read.
        *(volatile uint8_t *) p = 0;
#  endif
        data = p;
        size = (uint64_t) z;
        return true;
#endif
    }

    void release() {
        if (!data) {
            return;
        }
#if defined(_WIN32)
        VirtualFree(data, 0, MEM_RELEASE);
#else
        munmap(data, (size_t) size);
#endif
        data = nullptr;
        size = 0;
    }
};

// Fixed-size per-vocab lock-free scratch pool. A call that finds no other running takes slot 0, so
// sequential requests bouncing across an HTTP worker thread pool keep hitting the same warm piece cache
// and 4 MiB segment memo while allocating only one scratch. Calls at the same moment take further slots
// (slot_take_any), each allocated when it is first taken: the pool holds as many scratches as calls ever
// overlapped, at most k_scratch_pool_slots, and model unload frees them. Which slots are taken is one word
// (llama_toks::slots_taken), so taking one costs the same however many are in use; a slot's fields
// belong to the call that holds its bit. With every slot taken a call maps a scratch for itself.
constexpr size_t k_scratch_pool_slots = 64;

struct alignas(64) scratch_slot {
    scratch_buf buf;
    uint64_t    init_count = 0;
};

// hf's text for a GGUF token: modern-bert GGUFs store hf's pure-U+2581 added tokens as space runs
std::string_view hf_token_text_view(const toks_family & fam, const std::string & text, std::string & scratch) {
    if (!fam.space_to_metaspace || text.find(' ') == std::string::npos) {
        return text;
    }
    scratch.clear();
    scratch.reserve(text.size() * 3);
    for (const char c : text) {
        if (c == ' ') {
            scratch.append("\xe2\x96\x81", 3);
        } else {
            scratch.push_back(c);
        }
    }
    return scratch;
}

// texts longer than this are encoded in parts (ACI_TOKS_CHUNK_BYTES overrides it, for tests).
// 256 KiB keeps multi-turn conversations unsplit while keeping each part's memo record (~512 KiB)
// well under half the 4 MiB segment memo ring (~1.94 MiB).
constexpr uint64_t k_chunk_bytes = 256ull << 10;

// a pool slot keeps a scratch up to this virtual size (untouched tail pages use zero RSS);
// a larger one lives for one call only
constexpr uint64_t k_scratch_keep_max = 64ull << 20;

// A call that would need more scratch than this tokenizes natively. The scratch is about 35 bytes per text byte
// (108 with an NFC normalizer) and only a text without certified cuts needs one for its whole length. The native
// tokenizers hold 34 to 78 bytes per text byte for the same text and run it 100 times slower (sentencepiece: 2.7
// MB/s), so a low limit saves no memory: it only moves the text to a slower path with, outside BPE, other ids.
// An allocation the system refuses also ends on the native path.
constexpr uint64_t k_scratch_call_max = 4096ull << 20;

// slack added to chunk_bytes when sizing a slot's initial scratch so certified cut offsets
// (+/- TOKS_SPLIT_D = 4096 B) never trigger a mid-pass re-init
constexpr uint64_t k_chunk_split_slack = 8192;

// single-input threshold for lazy toks_par: prompts under 2 MiB fit in the 4 MiB segment memo
// and stay on the single-slot warm path (14-18 GB/s warm); >= 2 MiB overflows the memo anyway
// and wins across cold, pass, and warm with toks_par.
constexpr uint64_t k_par_single_min     = 2ull << 20;
// toks_par keeps what a call made it allocate: about 4 bytes of staging per id of a split text, and each worker's
// scratch at the size of its largest unit. After a text longer than this the pool is destroyed, and created again
// (a few ms) by the next call that qualifies, so that one huge text does not hold its memory until the model unloads.
constexpr uint64_t k_par_keep_max       = 32ull << 20;
constexpr size_t   k_par_batch_min_n    = 4;
constexpr uint64_t k_par_batch_min_b    = 64ull << 10;
constexpr uint64_t k_par_batch_item_max = 1ull << 20;
constexpr uint32_t k_par_max_workers    = 4;

} // namespace

struct llama_toks {
    toks_ctx  * ctx                   = nullptr;
    uint64_t    chunk_bytes           = k_chunk_bytes;
    uint64_t    initial_scratch_len   = k_chunk_bytes + k_chunk_split_slack;
    uint64_t    initial_scratch_bytes = 0;
    uint64_t    cut_reach             = 0;      // see toks_cut_reach
    bool        canary_special_text   = true;
    uint64_t    fingerprint           = 0;
    uint32_t    encode_flags          = 0;      // TOKS_* flags added to every encode call
    bool        canary_recorded       = false;  // embedded route: passed against the hf ids the GGUF records
    std::string canary_source;
    std::string family;
    std::string backend;

    mutable scratch_slot          slots[k_scratch_pool_slots];
    mutable std::atomic<uint64_t> slots_taken{0};   // bit i: slot i is held
    mutable std::atomic<uint64_t> once_count{0};

    // Lazy toks_par pool (created on first qualifying large/batch call, never during model load).
    // par_max_threads: 0 = auto (min(4, fast cores)), 1 = disabled (single-threaded), 2..4 = cap.
    mutable std::atomic<uint32_t>   par_max_threads{0};
    mutable std::atomic<uint32_t>   par_active{0};
    mutable std::atomic<toks_par *> par_pool{nullptr};
    mutable uint32_t                par_pool_cap = 0;   // par_max_threads when par_pool was created; under par_active
    mutable std::atomic<bool>       par_failed{false};

    ~llama_toks() {
        toks_par_destroy(par_pool.load(std::memory_order_acquire));
        for (auto & s : slots) {
            s.buf.release();
        }
        toks_unload(ctx);
    }
};

void llama_toks_deleter::operator()(llama_toks * t) const {
    delete t;
}

namespace {

// Sizes the parts of a long text and the scratch a pool slot starts with (ACI_TOKS_CHUNK_BYTES, for tests).
void toks_set_chunking(llama_toks & t);

} // namespace

// The tier toks bound at load, for the load log: the asm kernels in use (neon, avx2, avx512), or scalar with the
// reason, so a build or a machine on the slow tier says so. ACI_TOKS_BUILD is what cmake/toks.cmake compiled.
static std::string toks_tier_label(uint32_t tier) {
    static const char * tiers[] = { "auto", "scalar", "neon", "avx2", "avx512" };
    if (tier >= sizeof(tiers) / sizeof(tiers[0])) {
        return "unknown tier";
    }
    if (tier != TOKS_TIER_SCALAR) {
        return std::string(tiers[tier]) + " kernels";
    }
#ifdef ACI_TOKS_BUILD
    if (strcmp(ACI_TOKS_BUILD, "portable") == 0) {
        return "scalar: SLOW, portable build without asm kernels";
    }
#endif
    return getenv("TOKS_TIER") ? "scalar: SLOW, asked for with TOKS_TIER" : "scalar: SLOW, this cpu lacks the features the asm kernels need";
}

llama_toks_ptr llama_toks_init(
        const std::string                          & tokenizer_pre,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const gguf_context                         * gguf,
        const std::string                          & merges_key,
        std::string                                & why) {
    const char * env = getenv("ACI_TOKS");
    if (env && strcmp(env, "0") == 0) {
        why = "disabled by ACI_TOKS=0";
        return nullptr;
    }

    const toks_family * fam = nullptr;
    for (const auto & f : k_families) {
        if (tokenizer_pre == f.pre) {
            fam = &f;
        }
    }
    if (!fam) {
        why = "no verified toks family for pre-tokenizer '" + tokenizer_pre + "'";
        return nullptr;
    }

    const int64_t merges_id = gguf_find_key(gguf, merges_key.c_str());
    if (merges_id < 0) {
        why = "the GGUF has no " + merges_key;
        return nullptr;
    }
    const size_t n_merges = gguf_get_arr_n(gguf, merges_id);

    const uint64_t fingerprint = llama_toks_fingerprint(tokenizer_pre, id_to_token, gguf, merges_id);
    bool verified = false;
    for (const auto & v : k_verified) {
        verified = verified || (tokenizer_pre == v.pre && fingerprint == v.fingerprint);
    }
    if (!verified) {
        char buf[160];
        snprintf(buf, sizeof(buf), "vocab fingerprint 0x%016llx is not verified for toks family %s",
                (unsigned long long) fingerprint, fam->pre);
        why = buf;
        return nullptr;
    }
    fam = toks_variant_family(fingerprint, fam);

    added_facts facts;
    if (!family_added_facts(*fam, facts, why)) {
        return nullptr;
    }

    std::string json;
    json.reserve(32 * id_to_token.size() + 24 * n_merges + 4096);
    std::string text_tmp;

    json += R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[)";
    bool first = true;
    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const auto & t = id_to_token[id];
        if (!(t.attr & k_added_attrs)) {
            continue;
        }
        const added_fact * fact = facts.empty() ? nullptr : added_fact_of(facts, t);
        if (is_hf_vocabulary(fact, t)) {
            continue;
        }
        json += first ? "{\"id\":" : ",{\"id\":";
        first = false;
        append_uint(json, id);
        json += ",\"content\":";
        append_json_string(json, fact && fact->respelled ? std::string_view(fact->content) : hf_token_text_view(*fam, t.text, text_tmp));
        json += ",\"single_word\":";
        json += (fact && fact->single_word) ? "true" : "false";
        json += ",\"lstrip\":";
        json += (fam->added ? fact && fact->lstrip : (bool) (t.attr & LLAMA_TOKEN_ATTR_LSTRIP)) ? "true" : "false";
        json += ",\"rstrip\":";
        json += (fam->added ? fact && fact->rstrip : (bool) (t.attr & LLAMA_TOKEN_ATTR_RSTRIP)) ? "true" : "false";
        // llama.cpp's parse_special == false still matches user-defined tokens: they are hf's non-special ones
        json += ",\"normalized\":false,\"special\":";
        json += (t.attr & LLAMA_TOKEN_ATTR_USER_DEFINED) ? "false}" : "true}";
    }

    json += "],\"normalizer\":";
    json += fam->normalizer;
    json += ",\"pre_tokenizer\":";
    json += fam->pre_tokenizer;
    json += ",\"post_processor\":";
    json += fam->post_processor;
    json += ",\"decoder\":";
    json += fam->decoder;
    json += ",\"model\":{";
    json += fam->model;
    json += ",\"vocab\":{";

    // Flat open-addressed hash table for duplicate-text detection (avoids ~250k per-node heap allocations).
    size_t ht_cap = 16;
    while (ht_cap < id_to_token.size() * 2) {
        ht_cap <<= 1;
    }
    const size_t ht_mask = ht_cap - 1;
    std::vector<uint32_t> ht(ht_cap, UINT32_MAX);
    // Only populated when a token's hf text differs from its GGUF text: a space_to_metaspace rewrite, or a
    // respelling recorded in the family's added-token facts.
    std::string           rewritten_buf;
    std::vector<uint32_t> rewritten_off;
    std::vector<uint32_t> rewritten_len;
    if (fam->space_to_metaspace || !facts.empty()) {
        rewritten_off.assign(id_to_token.size(), UINT32_MAX);
        rewritten_len.assign(id_to_token.size(), 0);
    }

    auto token_view_at = [&](uint32_t prev_id) -> std::string_view {
        if (!rewritten_off.empty() && rewritten_off[prev_id] != UINT32_MAX) {
            return std::string_view(rewritten_buf.data() + rewritten_off[prev_id], rewritten_len[prev_id]);
        }
        return id_to_token[prev_id].text;
    };

    first = true;
    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const auto & t = id_to_token[id];
        const added_fact * fact = facts.empty() ? nullptr : added_fact_of(facts, t);
        const bool added   = (t.attr & k_added_attrs) && !is_hf_vocabulary(fact, t);
        const bool regular = t.attr & (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_BYTE);
        if (!regular && !(added && fam->added_in_vocab)) {
            continue;
        }
        const std::string_view text = fact && fact->respelled && added ? std::string_view(fact->content) : hf_token_text_view(*fam, t.text, text_tmp);
        if (!rewritten_off.empty() && text.data() != t.text.data()) {
            rewritten_off[id] = (uint32_t) rewritten_buf.size();
            rewritten_len[id] = (uint32_t) text.size();
            rewritten_buf.append(text.data(), text.size());
        }
        const uint64_t h = fnv1a(0xcbf29ce484222325ull, text.data(), text.size());
        size_t slot = (size_t) h & ht_mask;
        for (;;) {
            const uint32_t cur = ht[slot];
            if (cur == UINT32_MAX) {
                ht[slot] = (uint32_t) id;
                break;
            }
            if (token_view_at(cur) == text) {
                why = "token id " + std::to_string(id) + " repeats another token's text";
                return nullptr;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (!first) {
            json.push_back(',');
        }
        first = false;
        append_json_string(json, text);
        json.push_back(':');
        append_uint(json, id);
    }

    json += "},\"merges\":[";
    for (size_t i = 0; i < n_merges; ++i) {
        const char * word = gguf_get_arr_str(gguf, merges_id, i);
        const size_t wlen = strlen(word);
        const char * sep  = wlen > 1 ? static_cast<const char *>(memchr(word + 1, ' ', wlen - 1)) : nullptr; // the split llama-vocab uses for bpe_ranks
        if (!sep) {
            why = "merge " + std::to_string(i) + " has no separator";
            return nullptr;
        }
        json.append(i ? ",[" : "[", i ? 2 : 1);
        append_json_string(json, std::string_view(word, (size_t) (sep - word)));
        json.push_back(',');
        append_json_string(json, std::string_view(sep + 1, (size_t) ((word + wlen) - (sep + 1))));
        json.push_back(']');
    }
    json += "]}}";

    toks_diag diag = {};
    toks_load_opts opts = {};
    opts.size = sizeof(opts);
    opts.tier = TOKS_TIER_AUTO;
    opts.diag = &diag;

    toks_ctx * ctx = nullptr;
    if (toks_load_mem_copy(&ctx, json.data(), json.size(), &opts) != 0) {
        why = std::string("toks refused the rebuilt tokenizer: ") + diag.what;
        return nullptr;
    }

    toks_info info = {};
    info.size = sizeof(info);
    const bool have_info = toks_get_info(ctx, &info) == 0;

    const std::string tier = have_info ? toks_tier_label(info.tier) : "unknown tier";

    llama_toks_ptr t(new llama_toks);
    t->ctx                 = ctx;
    t->canary_special_text = fam->canary_special_text;
    t->fingerprint         = fingerprint;
    t->family              = fam->pre;
    // toks runs a pre-tokenizer it has no compiled template for on its generic engine, which is far slower
    const char * engine = have_info && !(info.paths & TOKS_PATH_SCAN) ? ", generic engine" : "";
    t->backend = std::string("toks ") + toks_version() + " (" + tier + ", family " + fam->pre + ", " +
                 std::to_string(info.n_ids) + " ids" + engine + ")";

    toks_set_chunking(*t);
    return t;
}

namespace {

// How far from a cut toks reads to certify it: its rules look at the longest added token plus 16 bytes on either
// side (vendor/toks/src/core/split.h). plan_cuts asks toks about a window of the text and keeps a cut only when
// the window holds the whole of that reach, so that the answer is the one toks gives for the whole text.
uint64_t toks_cut_reach(const toks_ctx * ctx) {
    uint64_t longest = 0;
    for (uint32_t i = 0;; ++i) {
        const void * content = nullptr;
        uint64_t     len     = 0;
        uint32_t     id      = 0;
        if (toks_added(ctx, i, &content, &len, &id) < 0) {
            break;
        }
        longest = std::max(longest, len);
    }
    return longest + 64;
}

// Plan certified cut points when len > t.chunk_bytes.
// For production chunk sizes (>= 4 KiB), cut at prefix-stable targets pos + stride using a symmetric
// local window around the target: toks_split_points decides each cut from at most (longest_added + 16)
// bytes around it, so earlier cuts stay byte-identical as a conversation or document grows.
bool plan_cuts(const llama_toks & t, const char * data, uint64_t len, uint32_t flags, std::vector<uint64_t> & cuts) {
    if (len <= t.chunk_bytes) {
        return true;
    }
    const uint64_t stride = t.chunk_bytes;
    if (stride < 4096) {
        const uint64_t n_want = (len + stride - 1) / stride;
        cuts.resize(n_want);
        const int64_t n_cuts = toks_split_points(t.ctx, data, len, flags, (uint32_t) n_want,
                                                 cuts.data(), cuts.size(), nullptr);
        if (n_cuts < 0) {
            return false;
        }
        cuts.resize((size_t) n_cuts);
        return true;
    }

    uint64_t pos = 0;
    cuts.reserve((size_t) (len / stride + 1));
    while (len - pos > stride + 1024) {
        const uint64_t target = pos + stride;
        const uint64_t half   = std::min<uint64_t>(16384, std::min<uint64_t>(stride, len - target));
        uint64_t rel = 0;
        const int64_t got = toks_split_points(t.ctx, data + (target - half), 2 * half, flags, 2, &rel, 1, nullptr);
        if (got < 0) {
            return false;
        }
        // toks saw data[target - half, target + half) only: the cut stands for the whole text when what toks read
        // around it lies inside that window, or the window ends where the text ends
        if (got == 1 && rel >= t.cut_reach && (2 * half - rel >= t.cut_reach || target + half == len)) {
            const uint64_t abs_cut = (target - half) + rel;
            if (abs_cut > pos && abs_cut < len) {
                cuts.push_back(abs_cut);
                pos = abs_cut;
                continue;
            }
        }
        // No certified cut in this local window (e.g., family without cut rules, or an unbroken > 8 KiB run):
        // ask toks_split_points across the remaining tail once and stop.
        const uint64_t rem    = len - pos;
        const uint64_t n_want = (rem + stride - 1) / stride;
        std::vector<uint64_t> tail((size_t) n_want);
        const int64_t nc = toks_split_points(t.ctx, data + pos, rem, flags, (uint32_t) n_want,
                                             tail.data(), tail.size(), nullptr);
        if (nc < 0) {
            return false;
        }
        for (int64_t j = 0; j < nc; ++j) {
            // data + pos is where the text starts only for pos == 0: a cut too near it is dropped
            if (pos == 0 || tail[(size_t) j] >= t.cut_reach) {
                cuts.push_back(pos + tail[(size_t) j]);
            }
        }
        break;
    }
    return true;
}

void toks_set_chunking(llama_toks & t) {
    const char * chunk = getenv("ACI_TOKS_CHUNK_BYTES");
    if (chunk && strtoull(chunk, nullptr, 10) >= 256) {
        t.chunk_bytes = strtoull(chunk, nullptr, 10);
    }
    t.initial_scratch_len   = std::max<uint64_t>(t.chunk_bytes + k_chunk_split_slack, 64ull << 10);
    const uint64_t ib       = toks_scratch_bytes(t.ctx, t.initial_scratch_len, 0);
    t.initial_scratch_bytes = ib <= k_scratch_keep_max ? ib : 0;
    t.cut_reach             = toks_cut_reach(t.ctx);
}

// The slot a thread last took while other calls were running on the vocab.
struct slot_hint {
    const llama_toks * owner = nullptr;
    int                index = -1;
};

thread_local slot_hint t_slot_hint;

// Takes a slot; -1 when all are held. A call that finds none taken gets slot 0: requests that arrive one at a time
// share its warm scratch whichever thread they run on. A call that finds others running goes back to the slot its
// thread held the last time that happened, if it is free, and to the lowest free one otherwise: threads that
// tokenize at the same moment then keep a scratch each, which stays in their own core's cache instead of moving
// between cores with every call.
int slot_take_any(const llama_toks & t) {
    static_assert(k_scratch_pool_slots == 64, "slots_taken has one bit per slot");
    uint64_t taken = 0;
    if (t.slots_taken.compare_exchange_strong(taken, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
        return 0;
    }
    slot_hint & hint = t_slot_hint;
    if (hint.owner == &t) {
        const uint64_t bit = 1ull << hint.index;
        if (!(taken & bit) && !(t.slots_taken.fetch_or(bit, std::memory_order_acquire) & bit)) {
            return hint.index;
        }
        taken = t.slots_taken.load(std::memory_order_relaxed);
    }
    for (;;) {
        if (taken == UINT64_MAX) {
            return -1;
        }
        int i = 0;
        for (uint64_t m = taken; m & 1; m >>= 1) {
            i++;
        }
        if (t.slots_taken.compare_exchange_weak(taken, taken | (1ull << i), std::memory_order_acquire, std::memory_order_relaxed)) {
            hint.owner = &t;
            hint.index = i;
            return i;
        }
    }
}

// Takes slot i, waiting for the call that holds it (the test and benchmark hooks only).
void slot_take(const llama_toks & t, size_t i) {
    const uint64_t bit = 1ull << i;
    while (t.slots_taken.fetch_or(bit, std::memory_order_acquire) & bit) {
        std::this_thread::yield();
    }
}

void slot_release(const llama_toks & t, size_t i) {
    t.slots_taken.fetch_and(~(1ull << i), std::memory_order_release);
}

struct scratch_lease {
    const llama_toks * owner = nullptr;
    int                index = -1;
    scratch_buf        temp;
    void             * scr   = nullptr;

    ~scratch_lease() {
        if (index >= 0) {
            slot_release(*owner, (size_t) index);
        }
    }

    bool acquire(const llama_toks & t, uint64_t need) {
        if (need <= k_scratch_keep_max) {
            owner = &t;
            index = slot_take_any(t);
            if (index >= 0) {
                scratch_slot & s = t.slots[index];
                if (s.buf.size < need) {
                    const uint64_t init_bytes = t.initial_scratch_bytes > 0
                        ? t.initial_scratch_bytes
                        : std::min<uint64_t>(k_scratch_keep_max, toks_scratch_bytes(t.ctx, 64ull << 10, 0));
                    const uint64_t target = s.buf.size == 0
                        ? std::max<uint64_t>(need, init_bytes)
                        : std::min<uint64_t>(k_scratch_keep_max, std::max<uint64_t>(need, s.buf.size * 2));
                    scratch_buf nb;
                    if (!nb.alloc(target) || toks_scratch_init(t.ctx, nb.data, nb.size, 0) != 0) {
                        return false;
                    }
                    s.buf = std::move(nb);
                    s.init_count++;
                }
                scr = s.buf.data;
                return true;
            }
        }
        t.once_count.fetch_add(1, std::memory_order_relaxed);
        if (!temp.alloc(need) || toks_scratch_init(t.ctx, temp.data, temp.size, 0) != 0) {
            return false;
        }
        scr = temp.data;
        return true;
    }
};

// Returns true if another thread is currently inside a serial or parallel encode on this vocab.
// Checked only on qualifying >= 2 MiB / batch calls (zero overhead on the small-call fast path).
bool other_encode_busy(const llama_toks & t) {
    return t.par_active.load(std::memory_order_relaxed) > 0 || t.slots_taken.load(std::memory_order_relaxed) != 0;
}

// The caller holds par_active (par_active_guard), so nothing else reads or replaces the pool meanwhile.
void destroy_par(const llama_toks & t) {
    toks_par * p = t.par_pool.exchange(nullptr, std::memory_order_acq_rel);
    if (p) {
        toks_par_destroy(p);
    }
}

// The caller holds par_active. nullptr when the pool is turned off (llama_vocab_set_tokenize_threads(vocab, 1))
// or cannot be created.
toks_par * get_or_create_par(const llama_toks & t) {
    const uint32_t cap_t = t.par_max_threads.load(std::memory_order_relaxed);
    toks_par * p = t.par_pool.load(std::memory_order_acquire);
    if (p && t.par_pool_cap != cap_t) {
        // the thread limit changed since the pool was made
        destroy_par(t);
        p = nullptr;
    }
    if (cap_t == 1) {
        return nullptr;
    }
    if (p) {
        return p;
    }
    if (t.par_failed.load(std::memory_order_relaxed)) {
        return nullptr;
    }
    // Default flags (0) enable each worker's 2 MiB piece cache and 4 MiB segment memo so repeated
    // batches and shared prefixes stay warm while untouched scratch tail pages cost zero RSS.
    if (toks_par_create(&p, t.ctx, cap_t, 0) != 0 || !p) {
        t.par_failed.store(true, std::memory_order_relaxed);
        return nullptr;
    }
    t.par_pool_cap = cap_t;
    t.par_pool.store(p, std::memory_order_release);
    return p;
}

struct par_active_guard {
    const llama_toks & t;
    bool               acquired = false;

    explicit par_active_guard(const llama_toks & tok) : t(tok) {
        uint32_t expected = 0;
        if (t.par_active.compare_exchange_strong(expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            acquired = true;
        }
    }
    ~par_active_guard() {
        if (acquired) {
            t.par_active.store(0, std::memory_order_release);
        }
    }
};

} // namespace

// added is the TOKS_ADDED_* mode: which added tokens are recognized.
// Writes directly into caller's out[0..cap) with zero copies and zero heap allocations on the common path.
static int64_t toks_encode_mode_into(
        const llama_toks & t,
        const char       * text,
        size_t             len,
        uint32_t           added,
        llama_token      * out,
        size_t             cap) {
    static_assert(sizeof(llama_token) == sizeof(uint32_t), "toks writes uint32_t ids into llama_token storage");

    if (len > TOKS_MAX_TEXT) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }

    const uint32_t flags = TOKS_NO_POSTPROCESS | t.encode_flags | added;

    // Fast path: input fits in one chunk (<= 256 KiB by default). Zero allocations, zero copies.
    if (len <= t.chunk_bytes) {
        const uint64_t need = (len <= t.initial_scratch_len && t.initial_scratch_bytes > 0)
            ? t.initial_scratch_bytes
            : toks_scratch_bytes(t.ctx, len, 0);
        if (need > k_scratch_call_max) {
            return -1;
        }
        scratch_lease lease;
        if (!lease.acquire(t, need)) {
            return -1;
        }
        const uint64_t out_cap = out != nullptr ? (uint64_t) cap : 0u;
        uint32_t * dst = out_cap > 0 ? reinterpret_cast<uint32_t *>(out) : nullptr;
        const int64_t n = toks_encode(t.ctx, text, len, flags, dst, out_cap, lease.scr);
        return n < 0 ? -1 : n;
    }

    try {
        std::vector<uint64_t> cuts;
        if (!plan_cuts(t, text, len, flags, cuts)) {
            return -1;
        }

        uint64_t largest = 0;
        for (size_t i = 0, start = 0; i <= cuts.size(); ++i) {
            const uint64_t end = i < cuts.size() ? cuts[i] : len;
            largest = std::max<uint64_t>(largest, end - start);
            start = end;
        }

        // A very long text (>= 2 MiB) is spread over the thread pool when no other call is encoding on this vocab.
        // toks_par cuts the text itself, at the same certified offsets, and its workers keep a scratch as large
        // as their largest part. So it gets the text only when the plan above found a cut at every target: then no
        // stretch of about a part's size is without one, and the pool's parts stay near its own 1 MiB bound. A text
        // with a longer unbroken stretch is encoded here, where the scratch limit applies.
        if (len >= k_par_single_min && t.chunk_bytes >= 32768 && out != nullptr && cap > 0 &&
            largest <= t.chunk_bytes + k_chunk_split_slack && !other_encode_busy(t)) {
            par_active_guard pg(t);
            if (pg.acquired) {
                if (toks_par * par = get_or_create_par(t)) {
                    const int64_t n = toks_par_encode(par, text, len, flags, reinterpret_cast<uint32_t *>(out), cap);
                    if (len > k_par_keep_max) {
                        destroy_par(t);
                    }
                    if (n >= 0) {
                        return n;
                    }
                }
            }
        }

        const uint64_t need = toks_scratch_bytes(t.ctx, largest, 0);
        if (need > k_scratch_call_max) {
            return -1;
        }

        scratch_lease lease;
        if (!lease.acquire(t, need)) {
            return -1;
        }
        void * scr = lease.scr;

        uint64_t total = 0;
        for (size_t i = 0, start = 0; i <= cuts.size(); ++i) {
            const uint64_t end      = i < cuts.size() ? cuts[i] : len;
            const uint64_t part_len = end - start;
            const uint32_t f        = flags | (i > 0 ? TOKS_CONTINUATION : 0);
            const uint64_t avail    = (out != nullptr && total < cap) ? (uint64_t) cap - total : 0u;
            uint32_t * dst = avail > 0 ? reinterpret_cast<uint32_t *>(out + total) : nullptr;
            const int64_t n = toks_encode(t.ctx, text + start, part_len, f, dst, avail, scr);
            if (n < 0) {
                return -1;
            }
            total += (uint64_t) n;
            start = end;
        }
        return (int64_t) total;
    } catch (const std::bad_alloc &) {
        return -1;
    }
}

// added is the TOKS_ADDED_* mode: which added tokens are recognized
static bool toks_encode_mode(const llama_toks & t, const std::string & text, uint32_t added, std::vector<llama_token> & out) {
    const size_t base = out.size();
    if (text.empty()) {
        return true;
    }
    try {
        // Start with half-length + 64 for large inputs to avoid zeroing 4x the final size; small inputs get len + 64.
        size_t cap = text.size() > 128 ? (text.size() / 2 + 64) : (text.size() + 64);
        for (int attempt = 0; attempt < 2; ++attempt) {
            out.resize(base + cap);
            const int64_t n = toks_encode_mode_into(t, text.data(), text.size(), added, out.data() + base, cap);
            if (n < 0) {
                out.resize(base);
                return false;
            }
            if ((uint64_t) n <= cap) {
                out.resize(base + (size_t) n);
                return true;
            }
            cap = (size_t) n;
        }
        out.resize(base);
        return false;
    } catch (const std::bad_alloc &) {
        out.resize(base);
        return false;
    }
}

bool llama_toks_encode(const llama_toks & t, const std::string & text, bool parse_special, std::vector<llama_token> & out) {
    return toks_encode_mode(t, text, parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL, out);
}

int64_t llama_toks_encode_into(
        const llama_toks & t,
        const char       * text,
        size_t             len,
        bool               parse_special,
        llama_token      * out,
        size_t             cap) {
    return toks_encode_mode_into(t, text, len, parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL, out, cap);
}

bool llama_toks_encode_batch(
        const llama_toks    & t,
        const char * const  * texts,
        const size_t        * lens,
        size_t                n_items,
        bool                  parse_special,
        llama_token * const * outs,
        const size_t        * caps,
        int64_t             * n_out) {
    static_assert(sizeof(llama_token) == sizeof(uint32_t), "toks writes uint32_t ids into llama_token storage");

    if (n_items < k_par_batch_min_n || other_encode_busy(t)) {
        return false;
    }

    uint64_t total_bytes = 0;
    size_t   n_qual      = 0;
    for (size_t i = 0; i < n_items; ++i) {
        const size_t l = lens[i];
        if (l > 0 && l <= k_par_batch_item_max) {
            total_bytes += l;
            n_qual++;
        }
    }
    if (n_qual < k_par_batch_min_n || total_bytes < k_par_batch_min_b) {
        return false;
    }

    par_active_guard pg(t);
    if (!pg.acquired) {
        return false;
    }
    toks_par * par = get_or_create_par(t);
    if (!par) {
        return false;
    }

    try {
        std::vector<toks_par_item> items;
        std::vector<size_t>        orig_idx;
        items.reserve(n_qual);
        orig_idx.reserve(n_qual);

        for (size_t i = 0; i < n_items; ++i) {
            const size_t l = lens[i];
            if (l == 0) {
                n_out[i] = 0;
                continue;
            }
            if (l > k_par_batch_item_max ||
                toks_scratch_bytes(t.ctx, l, 0) > k_scratch_keep_max) {
                n_out[i] = -1;
                continue;
            }
            const uint64_t out_cap = outs[i] != nullptr ? (uint64_t) caps[i] : 0u;
            toks_par_item it;
            it.text = texts[i];
            it.len  = l;
            it.out  = out_cap > 0 ? reinterpret_cast<uint32_t *>(outs[i]) : nullptr;
            it.cap  = out_cap;
            it.n    = -1;
            items.push_back(it);
            orig_idx.push_back(i);
        }

        if (items.size() < k_par_batch_min_n) {
            return false;
        }

        const uint32_t flags = TOKS_NO_POSTPROCESS | t.encode_flags |
                               (parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);
        if (toks_par_encode_batch(par, items.data(), items.size(), flags) != 0) {
            return false;
        }

        for (size_t k = 0; k < items.size(); ++k) {
            n_out[orig_idx[k]] = items[k].n >= 0 ? items[k].n : -1;
        }
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

void llama_toks_set_n_threads(const llama_toks & t, int32_t n_threads) {
    uint32_t cap = 0;
    if (n_threads <= 0) {
        cap = 0; // auto: min(4, fast cores)
    } else if (n_threads == 1) {
        cap = 1; // single-threaded: disable toks_par
    } else {
        cap = std::min<uint32_t>((uint32_t) n_threads, k_par_max_workers);
    }
    t.par_max_threads.store(cap, std::memory_order_relaxed);
}

bool llama_toks_canary_special_text(const llama_toks & t) {
    return t.canary_special_text;
}

bool llama_toks_has_golden(const llama_toks & t) {
    for (const auto & g : k_golden) {
        if (g.fingerprint == t.fingerprint) {
            return true;
        }
    }
    return false;
}

bool llama_toks_golden_probe(const llama_toks & t, const std::string & text, bool parse_special, std::vector<llama_token> & out) {
    for (const auto & g : k_golden) {
        if (g.fingerprint == t.fingerprint && g.parse_special == parse_special && text == g.text) {
            out.assign(g.ids.begin(), g.ids.end());
            // tests: a wrong golden id must turn toks off for the vocab
            const char * corrupt = getenv("ACI_TOKS_CORRUPT_GOLDEN");
            if (corrupt && strcmp(corrupt, "1") == 0 && !out.empty()) {
                out[0] ^= 1;
            }
            return true;
        }
    }
    return false;
}

std::string llama_toks_describe(const llama_toks & t) {
    return t.backend;
}

// ---- the embedded route: the GGUF carries its model's own tokenizer.json --------------------------------------------
//
// Nothing here reads k_families, k_verified or k_golden. What makes the route trustworthy without an allowlist:
//   1. the file is scanned here, independently of toks, and every GGUF token must be the file's token of the same id
//   2. toks loads the file (refusing whatever it cannot reproduce) and must report the same added tokens
//   3. toks must reproduce the hf ids the converter recorded in the GGUF for the probe texts, or, when the GGUF
//      records none, the native tokenizer on them (llama-vocab.cpp)

namespace {

struct hf_added {
    int64_t     id          = -1;
    std::string content;
    bool        special     = false;
    size_t      special_off = 0;  // byte offset of the special flag's true / false
    bool        has_id      = false;
    bool        has_content = false;
    bool        has_special = false;
};

// what the consistency checks read from a tokenizer.json: every id's string and the added tokens.
// Vocabulary strings live in one flat arena to avoid hundreds of thousands of per-token heap allocations.
struct hf_json {
    std::string           vocab_buf;    // concatenated hf-spelled model.vocab tokens
    std::vector<uint32_t> vocab_off;
    std::vector<uint32_t> vocab_len;
    std::vector<uint8_t>  in_vocab;
    std::vector<hf_added> added;

    std::string_view vocab_view(size_t id) const {
        return std::string_view(vocab_buf.data() + vocab_off[id], vocab_len[id]);
    }
};

// A one-pass scanner, not a DOM: a 30 MB tokenizer.json is read once without building its tree, and each added
// token's special flag keeps its byte offset so the flag can be rewritten in place. It reads only the members named
// in hf_json and skips every other value by its brackets; toks validates the whole file when it loads it.
struct hf_scanner {
    const char * begin;
    const char * p;
    const char * end;
    std::string  err;

    hf_scanner(const char * data, size_t len) : begin(data), p(data), end(data + len) {}

    bool fail(const std::string & what) {
        if (err.empty()) {
            err = what + " at byte " + std::to_string(p - begin);
        }
        return false;
    }

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
            ++p;
        }
    }

    bool peek(char c) {
        ws();
        return p < end && *p == c;
    }

    bool eat(char c) {
        if (peek(c)) {
            ++p;
            return true;
        }
        return false;
    }

    bool hex4(uint32_t & v) {
        if (end - p < 4) {
            return fail("truncated \\u escape");
        }
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= c - '0';
            } else if (c >= 'a' && c <= 'f') {
                v |= c - 'a' + 10;
            } else if (c >= 'A' && c <= 'F') {
                v |= c - 'A' + 10;
            } else {
                return fail("bad \\u escape");
            }
        }
        return true;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) {
            out += (char) cp;
        } else if (cp < 0x800) {
            out += (char) (0xc0 | (cp >> 6));
            out += (char) (0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
            out += (char) (0xe0 | (cp >> 12));
            out += (char) (0x80 | ((cp >> 6) & 0x3f));
            out += (char) (0x80 | (cp & 0x3f));
        } else {
            out += (char) (0xf0 | (cp >> 18));
            out += (char) (0x80 | ((cp >> 12) & 0x3f));
            out += (char) (0x80 | ((cp >> 6) & 0x3f));
            out += (char) (0x80 | (cp & 0x3f));
        }
    }

    // out == nullptr skips the string
    bool string(std::string * out) {
        ws();
        if (p >= end || *p != '"') {
            return fail("expected a string");
        }
        ++p;
        if (out) {
            out->clear();
        }
        while (p < end) {
            const char * q = p;
            while (q < end && *q != '"' && *q != '\\') {
                ++q;
            }
            if (out) {
                out->append(p, q - p);
            }
            p = q;
            if (p >= end) {
                break;
            }
            if (*p++ == '"') {
                return true;
            }
            if (p >= end) {
                break;
            }
            const char e = *p++;
            uint32_t cp = 0;
            switch (e) {
                case '"':  cp = '"';  break;
                case '\\': cp = '\\'; break;
                case '/':  cp = '/';  break;
                case 'b':  cp = '\b'; break;
                case 'f':  cp = '\f'; break;
                case 'n':  cp = '\n'; break;
                case 'r':  cp = '\r'; break;
                case 't':  cp = '\t'; break;
                case 'u': {
                    if (!hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        uint32_t lo = 0;
                        if (end - p < 2 || p[0] != '\\' || p[1] != 'u') {
                            return fail("lone surrogate");
                        }
                        p += 2;
                        if (!hex4(lo)) {
                            return false;
                        }
                        if (lo < 0xdc00 || lo > 0xdfff) {
                            return fail("lone surrogate");
                        }
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        return fail("lone surrogate");
                    }
                } break;
                default:
                    return fail("bad escape");
            }
            if (out) {
                append_utf8(*out, cp);
            }
        }
        return fail("unterminated string");
    }

    bool integer(int64_t & v) {
        ws();
        const char * q = p;
        if (q < end && *q == '-') {
            ++q;
        }
        const char * digits = q;
        uint64_t u = 0;
        while (q < end && *q >= '0' && *q <= '9' && q - digits < 18) {
            u = u * 10 + (uint64_t) (*q - '0');
            ++q;
        }
        if (q == digits || (q < end && ((*q >= '0' && *q <= '9') || *q == '.' || *q == 'e' || *q == 'E'))) {
            return fail("expected an integer");
        }
        v = *p == '-' ? -(int64_t) u : (int64_t) u;
        p = q;
        return true;
    }

    bool boolean(bool & v) {
        ws();
        if (end - p >= 4 && memcmp(p, "true", 4) == 0) {
            v = true;
            p += 4;
            return true;
        }
        if (end - p >= 5 && memcmp(p, "false", 5) == 0) {
            v = false;
            p += 5;
            return true;
        }
        return fail("expected true or false");
    }

    bool skip_value() {
        ws();
        if (p >= end) {
            return fail("unexpected end");
        }
        if (*p == '"') {
            return string(nullptr);
        }
        if (*p == '{' || *p == '[') {
            size_t depth = 0;
            while (p < end) {
                const char c = *p;
                if (c == '"') {
                    if (!string(nullptr)) {
                        return false;
                    }
                    continue;
                }
                ++p;
                if (c == '{' || c == '[') {
                    depth++;
                } else if ((c == '}' || c == ']') && --depth == 0) {
                    return true;
                }
            }
            return fail("unterminated value");
        }
        const char * q = p;
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            ++p;
        }
        return p > q || fail("expected a value");
    }

    // on_member(key) reads the member's value
    template <typename F>
    bool object(F && on_member) {
        if (!eat('{')) {
            return fail("expected an object");
        }
        if (eat('}')) {
            return true;
        }
        std::string key;
        for (;;) {
            if (!string(&key)) {
                return false;
            }
            if (!eat(':')) {
                return fail("expected ':'");
            }
            if (!on_member(key)) {
                return false;
            }
            if (eat(',')) {
                continue;
            }
            return eat('}') || fail("expected ',' or '}'");
        }
    }

    // on_element(index) reads the element
    template <typename F>
    bool array(F && on_element) {
        if (!eat('[')) {
            return fail("expected an array");
        }
        if (eat(']')) {
            return true;
        }
        for (size_t i = 0;; ++i) {
            if (!on_element(i)) {
                return false;
            }
            if (eat(',')) {
                continue;
            }
            return eat(']') || fail("expected ',' or ']'");
        }
    }
};

bool hf_json_scan(const char * data, size_t len, size_t n_vocab, hf_json & out, std::string & why) {
    hf_scanner s(data, len);
    out.vocab_buf.clear();
    out.vocab_buf.reserve(n_vocab * 10);
    out.vocab_off.assign(n_vocab, 0);
    out.vocab_len.assign(n_vocab, 0);
    out.in_vocab.assign(n_vocab, 0);

    const auto set_vocab = [&](int64_t id, std::string_view sv) {
        if (id < 0 || (uint64_t) id >= n_vocab) {
            return s.fail("vocabulary id " + std::to_string(id) + " is beyond the GGUF's " + std::to_string(n_vocab) + " tokens");
        }
        if (out.in_vocab[id]) {
            return s.fail("two vocabulary tokens share id " + std::to_string(id));
        }
        out.in_vocab[id]  = 1;
        out.vocab_off[id] = (uint32_t) out.vocab_buf.size();
        out.vocab_len[id] = (uint32_t) sv.size();
        out.vocab_buf.append(sv.data(), sv.size());
        return true;
    };

    bool seen_added = false;
    bool seen_model = false;
    bool seen_vocab = false;
    std::string text;

    const bool ok = s.object([&](const std::string & key) {
        if (key == "added_tokens" && s.peek('[')) {
            if (seen_added) {
                return s.fail("added_tokens repeats");
            }
            seen_added = true;
            return s.array([&](size_t) {
                hf_added a;
                const bool read = s.object([&](const std::string & k) {
                    if (k == "id") {
                        return !a.has_id && (a.has_id = true) && s.integer(a.id);
                    }
                    if (k == "content") {
                        return !a.has_content && (a.has_content = true) && s.string(&a.content);
                    }
                    if (k == "special") {
                        s.ws();
                        a.special_off = s.p - s.begin;
                        return !a.has_special && (a.has_special = true) && s.boolean(a.special);
                    }
                    return s.skip_value();
                });
                if (!read || !a.has_id || !a.has_content || !a.has_special) {
                    return s.fail("an added token without one id, content and special flag");
                }
                out.added.push_back(std::move(a));
                return true;
            });
        }
        if (key == "model" && s.peek('{')) {
            if (seen_model) {
                return s.fail("model repeats");
            }
            seen_model = true;
            return s.object([&](const std::string & k) {
                if (k != "vocab") {
                    return s.skip_value();
                }
                if (seen_vocab) {
                    return s.fail("model.vocab repeats");
                }
                seen_vocab = true;
                if (s.peek('{')) {
                    // BPE, WordPiece: { token: id }
                    return s.object([&](const std::string & token) {
                        int64_t id = -1;
                        return s.integer(id) && set_vocab(id, token);
                    });
                }
                // Unigram: [ [ piece, score ], ... ], the id is the position
                return s.array([&](size_t id) {
                    return s.array([&](size_t i) {
                        if (i > 0) {
                            return s.skip_value();
                        }
                        return s.string(&text) && set_vocab((int64_t) id, text);
                    });
                });
            });
        }
        return s.skip_value();
    });

    if (ok) {
        s.ws();
        if (s.p != s.end) {
            s.fail("bytes after the document");
        } else if (!seen_model || !seen_vocab) {
            s.fail("no model.vocab");
        }
    }
    if (!s.err.empty()) {
        why = "the embedded tokenizer.json is not usable: " + s.err;
        return false;
    }
    return true;
}

bool family_added_facts(const toks_family & fam, added_facts & out, std::string & why) {
    out.clear();
    if (!fam.added) {
        return true;
    }
    hf_scanner s(fam.added, strlen(fam.added));
    std::string text;
    std::string letters;
    const bool ok = s.array([&](size_t) {
        added_fact f;
        size_t n = 0;
        const bool read = s.array([&](size_t i) {
            n = i + 1;
            return i == 0 ? s.string(&text) : i == 1 ? s.string(&letters) : i == 2 ? s.string(&f.content) : s.fail("a fourth member");
        });
        if (!read || n < 2) {
            return s.fail("a fact needs a token and its letters");
        }
        f.respelled = n == 3;
        for (const char c : letters) {
            switch (c) {
                case 'v': f.vocabulary  = true; break;
                case 'l': f.lstrip      = true; break;
                case 'r': f.rstrip      = true; break;
                case 'w': f.single_word = true; break;
                default:  return s.fail("an unknown letter");
            }
        }
        return out.emplace(text, std::move(f)).second || s.fail("a token named twice");
    });
    s.ws();
    if (!ok || s.p != s.end) {
        s.fail("bytes after the array");
        why = std::string("the added-token facts of toks family ") + fam.pre + " are malformed: " + s.err;
        return false;
    }
    return true;
}

// "[PAD<n>]": the filler the converter writes for an id whose token it did not find, either because hf defines none
// or because it did not read the added tokens (a T5 vocab's <extra_id_N>). n is not always the id (XLM-R vocabs are
// shifted by one after they are filled).
bool is_pad_filler(const std::string & t) {
    if (t.size() < 6 || t.compare(0, 4, "[PAD") != 0 || t.back() != ']') {
        return false;
    }
    return std::all_of(t.begin() + 4, t.end() - 1, [](char c) { return c >= '0' && c <= '9'; });
}

const char k_metaspace[] = "\xe2\x96\x81";  // U+2581

// the converter stores a user-defined added token with spaces for its U+2581s
std::string despace(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 3, k_metaspace) == 0) {
            out += ' ';
            i += 3;
        } else {
            out += s[i++];
        }
    }
    return out;
}

// the converter stores a WordPiece vocab with phantom spaces: "##ing" as "ing", "the" as "\u2581the"
std::string phantom(std::string_view s) {
    if (s.size() >= 2 && s[0] == '#' && s[1] == '#') {
        return std::string(s.substr(2));
    }
    std::string out;
    out.reserve(3 + s.size());
    out.append(k_metaspace, 3);
    out.append(s.data(), s.size());
    return out;
}

// a sentencepiece byte token is "<0xHH>" in the GGUF; Gemma's tokenizer.json spells the one for a tab as the tab itself
bool is_byte_token_of(const std::string & gguf_text, std::string_view file_text) {
    static const char hex[] = "0123456789ABCDEF";
    return file_text.size() == 1 && gguf_text.size() == 6 && gguf_text.compare(0, 3, "<0x") == 0 && gguf_text[5] == '>' &&
           gguf_text[3] == hex[(uint8_t) file_text[0] >> 4] && gguf_text[4] == hex[(uint8_t) file_text[0] & 15];
}

std::string quoted(std::string_view s) {
    std::string out;
    if (s.size() <= 48) {
        append_json_string(out, s);
    } else {
        std::string tmp(s.substr(0, 48));
        tmp += "...";
        append_json_string(out, tmp);
    }
    return out;
}

// Every GGUF token must be the embedded tokenizer's token of the same id. Only the converter's own rewrites are
// accepted as the same token: spaces for U+2581 in an added token, the phantom-space spelling of a WordPiece vocab,
// and [PAD<n>] filler, which stands for whatever the tokenizer has at the id. added_of maps an id to its hf.added
// index, or -1.
bool embedded_vocab_matches(
        enum llama_vocab_type                        type,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const int32_t                              * file_types,  // tokenizer.ggml.token_type, or nullptr
        const hf_json                              & hf,
        std::vector<int32_t>                       & added_of,
        std::string                                & why) {
    const size_t n = id_to_token.size();
    added_of.assign(n, -1);
    for (size_t k = 0; k < hf.added.size(); ++k) {
        const hf_added & a = hf.added[k];
        if (a.id < 0 || (uint64_t) a.id >= n) {
            why = "embedded added token " + quoted(a.content) + " has id " + std::to_string(a.id) + ", beyond the GGUF's " +
                  std::to_string(n) + " tokens";
            return false;
        }
        if (added_of[a.id] >= 0) {
            why = "two embedded added tokens share id " + std::to_string(a.id);
            return false;
        }
        if (hf.in_vocab[a.id] && hf.vocab_view(a.id) != a.content) {
            why = "embedded added token " + quoted(a.content) + " and vocabulary token " + quoted(hf.vocab_view(a.id)) +
                  " share id " + std::to_string(a.id);
            return false;
        }
        added_of[a.id] = (int32_t) k;
    }

    for (size_t id = 0; id < n; ++id) {
        const auto & g     = id_to_token[id];
        const bool   added = added_of[id] >= 0;
        if (is_pad_filler(g.text)) {
            continue;
        }
        if (!added && !hf.in_vocab[id]) {
            why = "GGUF token " + std::to_string(id) + " " + quoted(g.text) + " is not in the embedded tokenizer";
            return false;
        }
        const std::string_view j = added ? std::string_view(hf.added[added_of[id]].content) : hf.vocab_view(id);
        bool same = g.text == j;
        if (!same && added) {
            same = g.text == despace(j);
        }
        if (!same && type == LLAMA_VOCAB_TYPE_WPM) {
            same = g.text == phantom(j) || (added && g.text == phantom(despace(j)));
        }
        if (!same && type == LLAMA_VOCAB_TYPE_SPM) {
            same = is_byte_token_of(g.text, j);
        }
        if (!same) {
            why = "token " + std::to_string(id) + " is " + quoted(g.text) + " in the GGUF and " + quoted(j) +
                  " in the embedded tokenizer";
            return false;
        }
        // A token the GGUF file types as unknown (2), control (3) or user-defined (4) is one the converter took for
        // an added token: natively it is matched in the text before anything else, which hf does for added tokens
        // only. A token the file types as normal and the loader retyped by its text (Qwen's vocabulary token "</s>")
        // is no reason to refuse: hf tokenizes its text like any other.
        if (!added && file_types && file_types[id] >= 2 && file_types[id] <= 4) {
            why = "GGUF special token " + std::to_string(id) + " " + quoted(g.text) +
                  " is not an added token in the embedded tokenizer";
            return false;
        }
    }
    return true;
}

// llama.cpp's parse_special == false matches user-defined tokens only, so the token type the loader ended up with
// decides each added token's special flag (the rebuilt route writes the same flags). Filler is special whatever its
// type: its text is not the token's. A token of another type keeps the file's flag.
bool want_special(const llama_vocab::token_data & token, bool file_special) {
    const uint32_t attr = token.attr;
    if (is_pad_filler(token.text) ||
        (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_UNUSED))) {
        return true;
    }
    if (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) {
        return false;
    }
    return file_special;
}

// the hf ids the converter recorded: canary.texts is the probe texts, canary.ids is, for each text in order, the count
// and the ids with every added token recognized, then the count and the ids with no added token recognized. Neither
// depends on which added tokens are special, which the loader decides (want_special), not the file.
// Returns 0 when the GGUF records none, 1 when read, -1 when malformed.
int read_recorded_canary(
        const gguf_context                    * gguf,
        const llama_toks_embedded_keys        & keys,
        std::vector<std::string>              & texts,
        std::vector<std::vector<llama_token>> & ids,   // 2 per text: every added token recognized, then none
        std::string                           & why) {
    const int64_t texts_id = gguf_find_key(gguf, keys.canary_texts.c_str());
    const int64_t ids_id   = gguf_find_key(gguf, keys.canary_ids.c_str());
    if (texts_id < 0 && ids_id < 0) {
        return 0;
    }
    why = "the hf canary recorded in the GGUF is malformed";
    if (texts_id < 0 || ids_id < 0 ||
        gguf_get_kv_type(gguf, texts_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf, texts_id) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf, ids_id) != GGUF_TYPE_ARRAY ||
        (gguf_get_arr_type(gguf, ids_id) != GGUF_TYPE_INT32 && gguf_get_arr_type(gguf, ids_id) != GGUF_TYPE_UINT32)) {
        return -1;
    }
    const size_t     n_texts = gguf_get_arr_n(gguf, texts_id);
    const size_t     n_flat  = gguf_get_arr_n(gguf, ids_id);
    const uint32_t * flat    = static_cast<const uint32_t *>(gguf_get_arr_data(gguf, ids_id));
    size_t off = 0;
    for (size_t i = 0; i < n_texts; ++i) {
        texts.emplace_back(gguf_get_arr_str(gguf, texts_id, i));
        for (int mode = 0; mode < 2; ++mode) {
            if (off >= n_flat || flat[off] > n_flat - off - 1) {
                return -1;
            }
            const uint32_t k = flat[off++];
            ids.emplace_back(flat + off, flat + off + k);
            off += k;
        }
    }
    if (off != n_flat) {
        return -1;
    }
    why.clear();
    return 1;
}

} // namespace

bool llama_toks_disabled() {
    const char * env = getenv("ACI_TOKS");
    return env && strcmp(env, "0") == 0;
}

llama_toks_ptr llama_toks_init_embedded(
        enum llama_vocab_type                        type,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const gguf_context                         * gguf,
        const llama_toks_embedded_keys             & keys,
        const std::vector<std::string>             & required_probes,
        std::string                                & why) {
    if (llama_toks_disabled()) {
        why = "disabled by ACI_TOKS=0";
        return nullptr;
    }
    const int64_t json_id = gguf_find_key(gguf, keys.json.c_str());
    if (json_id < 0) {
        why = "the GGUF has no " + keys.json;
        return nullptr;
    }
    if (gguf_get_kv_type(gguf, json_id) != GGUF_TYPE_STRING) {
        why = keys.json + " is not a string";
        return nullptr;
    }
    const char * json     = gguf_get_val_str(gguf, json_id);
    const size_t json_len = strlen(json);
    if (json_len > TOKS_MAX_SOURCE_BYTES || id_to_token.size() > TOKS_MAX_IDS) {
        why = "the tokenizer is beyond toks's limits";
        return nullptr;
    }

    const int32_t * file_types = nullptr;
    const int64_t   types_id   = gguf_find_key(gguf, keys.token_type.c_str());
    if (types_id >= 0 && gguf_get_kv_type(gguf, types_id) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(gguf, types_id) == GGUF_TYPE_INT32 && gguf_get_arr_n(gguf, types_id) == id_to_token.size()) {
        file_types = static_cast<const int32_t *>(gguf_get_arr_data(gguf, types_id));
    }

    hf_json hf;
    std::vector<int32_t> added_of;
    if (!hf_json_scan(json, json_len, id_to_token.size(), hf, why) ||
        !embedded_vocab_matches(type, id_to_token, file_types, hf, added_of, why)) {
        return nullptr;
    }

    // set each added token's special flag from its GGUF type; the file's bytes are used as they are when none differs
    std::vector<uint8_t> special(hf.added.size());
    std::vector<size_t>  flips;
    for (size_t k = 0; k < hf.added.size(); ++k) {
        special[k] = want_special(id_to_token[hf.added[k].id], hf.added[k].special);
        if ((bool) special[k] != hf.added[k].special) {
            flips.push_back(k);
        }
    }
    std::string patched;
    if (!flips.empty()) {
        std::sort(flips.begin(), flips.end(), [&](size_t a, size_t b) { return hf.added[a].special_off < hf.added[b].special_off; });
        patched.reserve(json_len + flips.size());
        size_t at = 0;
        for (const size_t k : flips) {
            const hf_added & a = hf.added[k];
            patched.append(json + at, a.special_off - at);
            patched += special[k] ? "true" : "false";
            at = a.special_off + (a.special ? 4 : 5);
        }
        patched.append(json + at, json_len - at);
    }

    toks_diag diag = {};
    toks_load_opts opts = {};
    opts.size = sizeof(opts);
    opts.tier = TOKS_TIER_AUTO;
    opts.diag = &diag;

    toks_ctx * ctx = nullptr;
    if (toks_load_mem_copy(&ctx, flips.empty() ? json : patched.data(), flips.empty() ? json_len : patched.size(), &opts) != 0) {
        why = std::string("toks refused the embedded tokenizer.json: ") + diag.what;
        return nullptr;
    }

    llama_toks_ptr t(new llama_toks);
    t->ctx          = ctx;
    t->family       = "embedded";
    // an embedded file can carry truncation and padding settings; llama_tokenize returns the text's own ids
    t->encode_flags = TOKS_NO_TRUNCATE | TOKS_NO_PAD;

    toks_info info = {};
    info.size = sizeof(info);
    if (toks_get_info(ctx, &info) != 0 || info.n_ids > id_to_token.size()) {
        why = "toks reports " + std::to_string(info.n_ids) + " ids for the embedded tokenizer, the GGUF has " +
              std::to_string(id_to_token.size());
        return nullptr;
    }

    // toks must have read the same added tokens, at the same ids, with the flags set above
    size_t n_added = 0;
    for (uint32_t i = 0;; ++i) {
        const void * content = nullptr;
        uint64_t     len     = 0;
        uint32_t     id      = 0;
        const int64_t flags = toks_added(ctx, i, &content, &len, &id);
        if (flags < 0) {
            break;
        }
        const int32_t k = id < added_of.size() ? added_of[id] : -1;
        if (k < 0 || hf.added[k].content != std::string_view(static_cast<const char *>(content), len) ||
            (bool) (flags & TOKS_ID_SPECIAL) != (bool) special[k]) {
            why = "toks reads added token " + std::to_string(id) + " of the embedded tokenizer differently";
            return nullptr;
        }
        n_added++;
    }
    if (n_added != hf.added.size()) {
        why = "toks reads " + std::to_string(n_added) + " added tokens in the embedded tokenizer, the file lists " +
              std::to_string(hf.added.size());
        return nullptr;
    }

    toks_set_chunking(*t);

    std::vector<std::string>              texts;
    std::vector<std::vector<llama_token>> want;
    const int recorded = read_recorded_canary(gguf, keys, texts, want, why);
    if (recorded < 0) {
        return nullptr;
    }
    if (recorded > 0) {
        for (const auto & probe : required_probes) {
            if (std::find(texts.begin(), texts.end(), probe) == texts.end()) {
                why = "the hf canary recorded in the GGUF lacks a required probe text";
                return nullptr;
            }
        }
        // parse_special == false recognizes the added tokens the GGUF types leave non-special, a set hf never saw; on
        // a text where recognizing every added token and none give the same ids, it must give them too
        for (size_t i = 0; i < texts.size(); ++i) {
            const std::vector<llama_token> & every = want[2 * i];
            const std::vector<llama_token> & none  = want[2 * i + 1];
            std::vector<llama_token> got_every;
            std::vector<llama_token> got_none;
            std::vector<llama_token> got_nonspecial;
            if (!toks_encode_mode(*t, texts[i], TOKS_ADDED_ALL, got_every) || got_every != every ||
                !toks_encode_mode(*t, texts[i], TOKS_ADDED_NONE, got_none) || got_none != none ||
                !toks_encode_mode(*t, texts[i], TOKS_ADDED_NONSPECIAL, got_nonspecial) ||
                (every == none && got_nonspecial != every)) {
                why = "toks disagrees with the hf ids recorded in the GGUF on probe " + std::to_string(i);
                return nullptr;
            }
        }
        t->canary_recorded = true;
        const int64_t source_id = gguf_find_key(gguf, keys.canary_source.c_str());
        if (source_id >= 0 && gguf_get_kv_type(gguf, source_id) == GGUF_TYPE_STRING) {
            t->canary_source = gguf_get_val_str(gguf, source_id);
        }
    }

    static const char * algos[] = { "unknown", "byte-level bpe", "sentencepiece bpe", "unigram", "wordpiece" };
    const std::string tier = toks_tier_label(info.tier);
    const char * algo = info.algorithm < sizeof(algos) / sizeof(algos[0]) ? algos[info.algorithm] : "unknown";
    t->backend = std::string("toks ") + toks_version() + " (" + tier + ", embedded tokenizer.json, " + algo + ", " +
                 std::to_string(info.n_ids) + " ids, " + std::to_string(flips.size()) + " special flags from the GGUF)";
    return t;
}

bool llama_toks_canary_recorded(const llama_toks & t) {
    return t.canary_recorded;
}

std::string llama_toks_canary_source(const llama_toks & t) {
    return t.canary_source;
}

std::string llama_toks_fallback_reason(const llama_toks & /*t*/, const std::string & text) {
    if (text.size() > TOKS_MAX_TEXT) {
        return "longer than toks's limit of " + std::to_string(TOKS_MAX_TEXT) + " bytes";
    }
    return "over the scratch limit of " + std::to_string(k_scratch_call_max >> 20) + " MiB per call, a scratch the system "
           "refused, or a toks error";
}

const toks_ctx * llama_toks_raw_ctx(const llama_toks & t) {
    return t.ctx;
}

bool llama_toks_reinit_scratch(const llama_toks & t) {
    bool any = false;
    for (size_t i = 0; i < k_scratch_pool_slots; ++i) {
        slot_take(t, i);
        scratch_slot & s = t.slots[i];
        if (s.buf.data && s.buf.size > 0 && toks_scratch_init(t.ctx, s.buf.data, s.buf.size, 0) == 0) {
            any = true;
        }
        slot_release(t, i);
    }
    return any;
}

void llama_toks_clear_scratch(const llama_toks & t) {
    for (size_t i = 0; i < k_scratch_pool_slots; ++i) {
        slot_take(t, i);
        t.slots[i].buf.release();
        t.slots[i].init_count = 0;
        slot_release(t, i);
    }
    t.once_count.store(0, std::memory_order_relaxed);
}

llama_toks_scratch_stats llama_toks_scratch_stats_get(const llama_toks & t) {
    llama_toks_scratch_stats st;
    st.once_count = t.once_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < k_scratch_pool_slots; ++i) {
        // a slot's fields belong to whoever holds it: wait for an encode that is using it
        slot_take(t, i);
        const scratch_slot & s = t.slots[i];
        st.init_count += s.init_count;
        if (s.buf.data && s.buf.size > 0) {
            st.active_slots++;
            st.scratch_bytes += s.buf.size;
            if (i == 0) {
                st.scratch_ptr = s.buf.data;
            }
        }
        slot_release(t, i);
    }
    return st;
}

#else // LLAMA_USE_TOKS

struct llama_toks {};

void llama_toks_deleter::operator()(llama_toks * t) const {
    delete t;
}

llama_toks_ptr llama_toks_init(
        const std::string                          & /*tokenizer_pre*/,
        const std::vector<llama_vocab::token_data> & /*id_to_token*/,
        const gguf_context                         * /*gguf*/,
        const std::string                          & /*merges_key*/,
        std::string                                & why) {
    why = "built without toks";
    return nullptr;
}

bool llama_toks_disabled() {
    return false;
}

llama_toks_ptr llama_toks_init_embedded(
        enum llama_vocab_type                        /*type*/,
        const std::vector<llama_vocab::token_data> & /*id_to_token*/,
        const gguf_context                         * /*gguf*/,
        const llama_toks_embedded_keys             & /*keys*/,
        const std::vector<std::string>             & /*required_probes*/,
        std::string                                & why) {
    why = "built without toks";
    return nullptr;
}

bool llama_toks_canary_recorded(const llama_toks &) {
    return false;
}

std::string llama_toks_canary_source(const llama_toks &) {
    return "";
}

bool llama_toks_encode(const llama_toks &, const std::string &, bool, std::vector<llama_token> &) {
    return false;
}

int64_t llama_toks_encode_into(const llama_toks &, const char *, size_t, bool, llama_token *, size_t) {
    return -1;
}

bool llama_toks_encode_batch(const llama_toks &, const char * const *, const size_t *, size_t, bool, llama_token * const *, const size_t *, int64_t *) {
    return false;
}

void llama_toks_set_n_threads(const llama_toks &, int32_t) {
}

bool llama_toks_canary_special_text(const llama_toks &) {
    return false;
}

bool llama_toks_has_golden(const llama_toks &) {
    return false;
}

bool llama_toks_golden_probe(const llama_toks &, const std::string &, bool, std::vector<llama_token> &) {
    return false;
}

std::string llama_toks_describe(const llama_toks &) {
    return "native";
}

std::string llama_toks_fallback_reason(const llama_toks &, const std::string &) {
    return "toks is not built in";
}

const toks_ctx * llama_toks_raw_ctx(const llama_toks &) {
    return nullptr;
}

bool llama_toks_reinit_scratch(const llama_toks &) {
    return false;
}

void llama_toks_clear_scratch(const llama_toks &) {
}

llama_toks_scratch_stats llama_toks_scratch_stats_get(const llama_toks &) {
    return {};
}

#endif // LLAMA_USE_TOKS

// ---- texts that fell back to the native tokenizer (both builds) ------------------------------------------------------

#include <atomic>

static std::atomic<uint64_t> g_fallbacks{0};

uint64_t llama_toks_note_fallback() {
    return g_fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
}

uint64_t llama_toks_fallback_count() {
    return g_fallbacks.load(std::memory_order_relaxed);
}

bool llama_toks_fallback_logged(uint64_t count) {
    return count <= 3 || (count & (count - 1)) == 0;
}
