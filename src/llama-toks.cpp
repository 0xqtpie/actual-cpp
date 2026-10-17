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
#include <string_view>
#include <unordered_set>

namespace {

// The half of a tokenizer.json a GGUF does not carry, copied verbatim from the family's hf tokenizer.json.
// Add a family only after the toks challenge (tests/toks-challenge) passes for it against hf tokenizers.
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
};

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
    // Qwen/Qwen2-7B@453ed157 (Qwen1.5/2/2.5/Qwen3-Embedding tokenizer) tokenizer.json, sha256 f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8
    {
        "qwen2", false, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false)json",
        R"json({"type":"NFC"})json",
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})json",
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
    // BAAI/Aquila-7B@main tokenizer.json, sha256 eef940104e1e7fd2cba2f32330555b390d7f294a7bf93850cd93399e3ef601bd
    {
        "aquila", true, true, false,
        R"json("type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false)json",
        R"json(null)json",
        R"json({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true})json",
        R"json({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true})json",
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

void append_json_string(std::string & out, const std::string & s) {
    out += '"';
    for (const unsigned char c : s) {
        if (c == '"') {
            out += "\\\"";
        } else if (c == '\\') {
            out += "\\\\";
        } else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += (char) c;
        }
    }
    out += '"';
}

// per-thread scratch, rebound whenever the thread switches to another vocab
struct toks_scratch {
    uint64_t             owner = 0;
    std::vector<uint8_t> buf;
};

thread_local toks_scratch t_scratch;

std::atomic<uint64_t> g_next_owner{1};

// hf's text for a GGUF token: modern-bert GGUFs store hf's pure-U+2581 added tokens as space runs
std::string hf_token_text(const toks_family & fam, const std::string & text) {
    if (!fam.space_to_metaspace || text.find(' ') == std::string::npos) {
        return text;
    }
    std::string out;
    out.reserve(text.size() * 3);
    for (const char c : text) {
        if (c == ' ') {
            out += "\xe2\x96\x81";
        } else {
            out += c;
        }
    }
    return out;
}

// texts longer than this are encoded in parts (ACI_TOKS_CHUNK_BYTES overrides it, for tests)
constexpr uint64_t k_chunk_bytes = 32ull << 10;

// a thread keeps a scratch up to this size; a larger one lives for one call only
constexpr uint64_t k_scratch_keep_max = 32ull << 20;

// a call that would need more scratch than this tokenizes natively
constexpr uint64_t k_scratch_call_max = 128ull << 20;

} // namespace

struct llama_toks {
    toks_ctx  * ctx                 = nullptr;
    uint64_t    owner               = 0;
    uint64_t    chunk_bytes         = k_chunk_bytes;
    bool        canary_special_text = true;
    uint64_t    fingerprint         = 0;
    std::string family;
    std::string backend;

    ~llama_toks() {
        toks_unload(ctx);
    }
};

void llama_toks_deleter::operator()(llama_toks * t) const {
    delete t;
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

    std::string json;
    json.reserve(32 * id_to_token.size() + 24 * n_merges + 4096);

    json += R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[)";
    bool first = true;
    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const auto & t = id_to_token[id];
        if (!(t.attr & k_added_attrs)) {
            continue;
        }
        json += first ? "{\"id\":" : ",{\"id\":";
        first = false;
        json += std::to_string(id);
        json += ",\"content\":";
        append_json_string(json, hf_token_text(*fam, t.text));
        json += ",\"single_word\":false,\"lstrip\":";
        json += (t.attr & LLAMA_TOKEN_ATTR_LSTRIP) ? "true" : "false";
        json += ",\"rstrip\":";
        json += (t.attr & LLAMA_TOKEN_ATTR_RSTRIP) ? "true" : "false";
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

    std::unordered_set<std::string> seen;
    seen.reserve(id_to_token.size());
    first = true;
    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const auto & t = id_to_token[id];
        const bool added   = t.attr & k_added_attrs;
        const bool regular = t.attr & (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_BYTE);
        if (!regular && !(added && fam->added_in_vocab)) {
            continue;
        }
        std::string text = hf_token_text(*fam, t.text);
        if (!seen.insert(text).second) {
            why = "token id " + std::to_string(id) + " repeats another token's text";
            return nullptr;
        }
        if (!first) {
            json += ',';
        }
        first = false;
        append_json_string(json, text);
        json += ':';
        json += std::to_string(id);
    }

    json += "},\"merges\":[";
    for (size_t i = 0; i < n_merges; ++i) {
        const std::string word = gguf_get_arr_str(gguf, merges_id, i);
        const size_t pos = word.find(' ', 1); // the split llama-vocab uses for bpe_ranks
        if (pos == std::string::npos) {
            why = "merge " + std::to_string(i) + " has no separator";
            return nullptr;
        }
        json += i ? ",[" : "[";
        append_json_string(json, word.substr(0, pos));
        json += ',';
        append_json_string(json, word.substr(pos + 1));
        json += ']';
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

    static const char * tiers[] = { "auto", "scalar", "neon", "avx2", "avx512" };
    const char * tier = have_info && info.tier < sizeof(tiers) / sizeof(tiers[0]) ? tiers[info.tier] : "unknown";

    llama_toks_ptr t(new llama_toks);
    t->ctx                 = ctx;
    t->owner               = g_next_owner.fetch_add(1);
    t->canary_special_text = fam->canary_special_text;
    t->fingerprint         = fingerprint;
    t->family              = fam->pre;
    t->backend = std::string("toks ") + toks_version() + " (" + tier + ", family " + fam->pre + ", " +
                 std::to_string(info.n_ids) + " ids)";

    const char * chunk = getenv("ACI_TOKS_CHUNK_BYTES");
    if (chunk && strtoull(chunk, nullptr, 10) >= 256) {
        t->chunk_bytes = strtoull(chunk, nullptr, 10);
    }
    return t;
}

bool llama_toks_encode(const llama_toks & t, const std::string & text, bool parse_special, std::vector<llama_token> & out) {
    static_assert(sizeof(llama_token) == sizeof(uint32_t), "toks writes uint32_t ids into llama_token storage");

    if (text.size() > TOKS_MAX_TEXT) {
        return false;
    }

    const uint32_t flags = TOKS_NO_POSTPROCESS | (parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);
    const size_t   base  = out.size();

    try {
        // a long text is encoded in parts split at toks's certified cut points: their ids concatenate to the whole
        // text's (the first part as is, the rest with TOKS_CONTINUATION), and the scratch only has to fit a part
        std::vector<uint64_t> cuts;
        if (text.size() > t.chunk_bytes) {
            const uint64_t n_want = (text.size() + t.chunk_bytes - 1) / t.chunk_bytes;
            cuts.resize(n_want);
            const int64_t n_cuts = toks_split_points(t.ctx, text.data(), text.size(), flags, (uint32_t) n_want,
                                                     cuts.data(), cuts.size(), nullptr);
            if (n_cuts < 0) {
                return false;
            }
            cuts.resize(n_cuts);
        }

        uint64_t largest = 0;
        for (size_t i = 0, start = 0; i <= cuts.size(); ++i) {
            const uint64_t end = i < cuts.size() ? cuts[i] : text.size();
            largest = std::max<uint64_t>(largest, end - start);
            start = end;
        }

        // a family without certified cuts (falcon) or a text without cut points can need a scratch of ~111 bytes per
        // text byte: past the call limit the native tokenizer is the cheaper path
        const uint64_t need = toks_scratch_bytes(t.ctx, largest, 0);
        if (need > k_scratch_call_max) {
            return false;
        }

        std::vector<uint8_t> once;
        void * scr = nullptr;
        if (need > k_scratch_keep_max) {
            once.resize(need);
            if (toks_scratch_init(t.ctx, once.data(), once.size(), 0) != 0) {
                return false;
            }
            scr = once.data();
        } else {
            toks_scratch & s = t_scratch;
            if (s.owner != t.owner || s.buf.size() < need) {
                s.owner = 0;
                s.buf.resize(std::max<size_t>(need, s.buf.size()));
                if (toks_scratch_init(t.ctx, s.buf.data(), s.buf.size(), 0) != 0) {
                    return false;
                }
                s.owner = t.owner;
            }
            scr = s.buf.data();
        }

        for (size_t i = 0, start = 0; i <= cuts.size(); ++i) {
            const uint64_t end  = i < cuts.size() ? cuts[i] : text.size();
            const uint64_t len  = end - start;
            const uint32_t f    = flags | (i > 0 ? TOKS_CONTINUATION : 0);
            const size_t   at   = out.size();
            uint64_t       cap  = len + 64;
            bool           done = false;
            for (int attempt = 0; attempt < 2 && !done; ++attempt) {
                out.resize(at + cap);
                const int64_t n = toks_encode(t.ctx, text.data() + start, len, f,
                                              reinterpret_cast<uint32_t *>(out.data() + at), cap, scr);
                if (n < 0) {
                    break;
                }
                if ((uint64_t) n <= cap) {
                    out.resize(at + n);
                    done = true;
                } else {
                    cap = (uint64_t) n;
                }
            }
            if (!done) {
                out.resize(base);
                return false;
            }
            start = end;
        }
        return true;
    } catch (const std::bad_alloc &) {
        out.resize(base);
        return false;
    }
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

bool llama_toks_encode(const llama_toks &, const std::string &, bool, std::vector<llama_token> &) {
    return false;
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

#endif // LLAMA_USE_TOKS
