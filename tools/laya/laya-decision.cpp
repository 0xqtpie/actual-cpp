#include "laya-decision.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

static const char * QTYPE_NAMES[] = { "choice", "score", "noul" };

// ---- JSON helpers (ports of laya/common.py) ----
// Python's json.dumps uses ", " / ": " separators and ensure_ascii=False;
// nlohmann's compact dump() removes the separator spaces, so a small
// serializer is needed to reproduce the reference's serialize_state /
// render_criterion byte-for-byte.

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// Python json.dumps prints the shortest round-trip repr of a float, preferring
// fixed notation for 1e-4 <= |x| < 1e16 and ".0" for integral values, with a
// two-digit exponent in scientific form. C's "%.17g" prints the full 17-digit
// expansion (763.4 -> "763.39999999999998"), which diverges from the reference,
// so reproduce Python's algorithm here.
static std::string python_float_repr(double d) {
    if (std::isnan(d)) return "NaN";
    if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";

    const bool neg = std::signbit(d);
    if (neg) d = -d;

    // shortest significant digits + decimal exponent (like Python repr)
    char buf[64];
    int  prec = 0;
    for (; prec <= 17; ++prec) {
        snprintf(buf, sizeof(buf), "%.*e", prec, d);
        if (std::strtod(buf, nullptr) == d) {
            break;
        }
    }
    // parse "d.dddde±XX" (optional sign, mantissa, exponent)
    const char * p = buf;
    if (*p == '-') ++p;
    std::string digits(1, *p++);       // first mantissa digit
    if (*p == '.') {
        for (++p; *p != 'e' && *p != 'E' && *p != '\0'; ++p) {
            digits += *p;
        }
    }
    int exp = 0;
    bool exp_neg = false;
    if (*p == 'e' || *p == 'E') {
        ++p;
        if (*p == '-') { exp_neg = true; ++p; }
        else if (*p == '+') ++p;
        for (; *p >= '0' && *p <= '9'; ++p) {
            exp = exp * 10 + (*p - '0');
        }
    }
    if (exp_neg) exp = -exp;
    // strip trailing zeros (e.g. "1.0e+05" -> "1")
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }

    std::string out;
    if (neg) out += '-';
    const int decpos = exp + 1; // decimal point goes after `decpos` significant digits
    if (exp >= -4 && exp <= 15) {
        // fixed notation (Python: 1e-4..1e15 fixed, 1e-5 and 1e16 scientific)
        if (decpos <= 0) {
            out += "0.";
            for (int i = 0; i < -decpos; ++i) out += '0';
            out += digits;
        } else if ((int) digits.size() <= decpos) {
            out += digits;
            out.append(decpos - (int) digits.size(), '0');
            out += ".0";
        } else {
            out += digits.substr(0, decpos);
            out += '.';
            out += digits.substr(decpos);
        }
    } else {
        // scientific: d.ddd e±XX (>= 2 exponent digits)
        out += digits[0];
        if (digits.size() > 1) {
            out += '.';
            out += digits.substr(1);
        }
        out += 'e';
        char e[16];
        snprintf(e, sizeof(e), "%+03d", exp);
        out += e;
    }
    return out;
}

static std::string python_dump(const common_json & v) {
    if (v.is_string()) {
        return "\"" + json_escape((std::string) v) + "\"";
    }
    if (v.is_array()) {
        std::string out = "[";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += python_dump(*it);
        }
        out += "]";
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += "\"" + json_escape(it.key()) + "\": " + python_dump(it.value());
        }
        out += "}";
        return out;
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_null()) {
        return "null";
    }
    if (v.is_number_unsigned()) {
        return std::to_string(v.get<unsigned long long>());
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<long long>());
    }
    if (v.is_number_float()) {
        return python_float_repr(v.get<double>());
    }
    return "null";
}

static std::string serialize_state(const common_json & state) {
    if (state.is_string()) {
        return (std::string) state;
    }
    return python_dump(state);
}

static std::string render_criterion(const common_json & value) {
    if (value.is_string()) {
        return (std::string) value;
    }
    return python_dump(value);
}

static std::vector<std::string> render_options(const common_json & q) {
    std::vector<std::string> opts;
    const std::string t = q["type"];
    const common_json crit = q.contains("criteria") ? q["criteria"] : common_json::object();
    if (t == "choice") {
        for (auto it = crit.begin(); it != crit.end(); ++it) {
            const std::string k = it.key();
            const std::string v = render_criterion(it.value());
            opts.push_back(v.empty() || it.value().is_null() ? k : k + ": " + v);
        }
    } else if (t == "score") {
        int32_t i = 0;
        for (auto it = crit.begin(); it != crit.end(); ++it, ++i) {
            opts.push_back("level " + std::to_string(i) + ": " + render_criterion(it.value()));
        }
    } else { // noul
            const common_json & fc = crit.contains("false") ? crit["false"] : common_json();
            const common_json & tc = crit.contains("true")  ? crit["true"]  : common_json();
            const std::string fcs = fc.is_null() ? "" : render_criterion(fc);
            const std::string tcs = tc.is_null() ? "" : render_criterion(tc);
            opts.push_back("false: " + (fcs.empty() ? "no, the statement does not hold" : fcs));
            opts.push_back("true: "  + (tcs.empty() ? "yes, the statement holds"          : tcs));
    }
    return opts;
}

static std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.length(), to);
        pos += to.length();
    }
    return s;
}

// ---- build_sequence port (laya/common.py) ----
// Format: [CLS] <type> instructions [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP]
struct Seq {
    std::vector<llama_token> ids;
    std::vector<int32_t>     markers;
    int32_t                  qtype = 0;
};

static Seq build_sequence(
        const laya_model * model,
        llama_token cls_token_id,
        llama_token sep_token_id,
        llama_token mask_token_id,
        const common_json & state,
        const common_json & q,
        int32_t max_len,
        int32_t head_max_len) {
    const std::string t    = q["type"];
    const std::string mask_str = laya_vocab_mask_token(model);
    const std::string ins  = replace_all((std::string) q["instructions"], mask_str, " ");

    std::vector<std::string> opts = render_options(q);

    const auto tokenize = [&](const std::string & text) {
        return laya_tokenize(model, text);
    };

    // head_ids = tokenizer("%s question: %s" % (t, ins), add_special_tokens=False)
    std::vector<llama_token> head_ids = tokenize(t + " question: " + ins);

    // opt_ids = [ [mask] + tokenizer(" " + opt)[:48] ... ]
    std::vector<std::vector<llama_token>> opt_ids;
    for (const auto & opt : opts) {
        std::vector<llama_token> o = { mask_token_id };
        std::vector<llama_token> tok = tokenize(" " + replace_all(opt, mask_str, " "));
        if (tok.size() > 48) {
            tok.resize(48);
        }
        o.insert(o.end(), tok.begin(), tok.end());
        opt_ids.push_back(o);
    }

    int32_t opt_budget = head_max_len;
    for (const auto & o : opt_ids) {
        opt_budget -= (int32_t) o.size();
    }
    if (opt_budget < 16) {
        const int32_t per = std::max(4, (head_max_len - 16) / std::max(1, (int32_t) opt_ids.size()));
        for (auto & o : opt_ids) {
            if ((int32_t) o.size() > per) o.resize(per);
        }
        opt_budget = head_max_len;
        for (const auto & o : opt_ids) {
            opt_budget -= (int32_t) o.size();
        }
    }
    if ((int32_t) head_ids.size() > std::max(8, opt_budget)) {
        head_ids.resize(std::max(8, opt_budget));
    }

    std::vector<llama_token> ids = { cls_token_id };
    ids.insert(ids.end(), head_ids.begin(), head_ids.end());
    ids.push_back(sep_token_id);

    std::vector<int32_t> markers;
    for (const auto & o : opt_ids) {
        markers.push_back((int32_t) ids.size());
        ids.insert(ids.end(), o.begin(), o.end());
    }
    ids.push_back(sep_token_id);

    const int32_t room = std::max(0, max_len - (int32_t) ids.size() - 1);
    std::vector<llama_token> st = tokenize(replace_all(serialize_state(state), mask_str, " "));
    if ((int32_t) st.size() > room) {
        throw std::invalid_argument("Laya state exceeds the remaining context budget; shorten the state or question");
    }
    ids.insert(ids.end(), st.begin(), st.end());
    ids.push_back(sep_token_id);

    if ((int32_t) ids.size() > max_len) {
        ids.resize(max_len);
    }

    Seq seq;
    seq.ids = ids;
    for (int32_t m : markers) {
        if (m < max_len) {
            seq.markers.push_back(m);
        }
    }
    return seq;
}

// ---- temperature / confidence (ports of laya/common.py + agent.py) ----

static float clamp_temperature(float t) {
    if (std::isnan(t) || std::isinf(t)) {
        return 1.0f;
    }
    return std::min(5.0f, std::max(0.5f, t));
}

// temperature_by_options is not persisted in the GGUF, so only the base
// per-qtype temperature applies (like the reference when the map is empty).
static float temperature_for_qtype(const std::vector<float> & temperature, int32_t qtype) {
    if (temperature.empty()) {
        return 1.0f;
    }
    return clamp_temperature(temperature[qtype % (int32_t) temperature.size()]);
}

static float confidence_from_probs(const std::vector<float> & p) {
    const int k = (int) p.size();
    if (k < 2) {
        return 1.0f;
    }
    float ent = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (p[i] > 0.0f) {
            ent -= p[i] * std::log(p[i]);
        }
    }
    return std::min(1.0f, std::max(0.0f, 1.0f - ent / std::log((float) k)));
}


void laya_validate_request(const common_json & input) {
    if (!input.is_object() || !input.contains("state") || !input.contains("questions")) {
        throw std::invalid_argument("Laya requires a JSON object containing state and questions");
    }
    if (input.size() != 2 || !(input["state"].is_string() || input["state"].is_object() || input["state"].is_array())) {
        throw std::invalid_argument("Laya accepts only state (text/object/array) and questions");
    }
    const auto & questions = input["questions"];
    if (!questions.is_object() || questions.empty() || questions.size() > 4 || input.dump().size() > 65536) {
        throw std::invalid_argument("Laya supports 1-4 questions and at most 64 KiB of input");
    }
    for (const auto & q : questions) {
        if (!q.is_object() || !q.contains("type") || !q["type"].is_string() ||
                !q.contains("instructions") || !q["instructions"].is_string()) {
            throw std::invalid_argument("each question requires string type and instructions");
        }
        for (auto it = q.begin(); it != q.end(); ++it) {
            if (it.key() != "type" && it.key() != "instructions" && it.key() != "criteria") {
                throw std::invalid_argument("unsupported Laya question field: " + it.key());
            }
        }
        const auto type = q["type"].get<std::string>();
        if (type != "choice" && type != "score" && type != "noul") {
            throw std::invalid_argument("question type must be choice, score, or noul");
        }
        if (type == "noul") {
            if (q.contains("criteria")) {
                if (!q["criteria"].is_object()) throw std::invalid_argument("noul criteria must be an object");
                for (auto it = q["criteria"].begin(); it != q["criteria"].end(); ++it) {
                    if (it.key() != "false" && it.key() != "true") throw std::invalid_argument("noul criteria keys must be false or true");
                }
            }
        } else if (!q.contains("criteria") ||
                (type == "choice" ? !q["criteria"].is_object() : !q["criteria"].is_array()) ||
                q["criteria"].size() < 2 || q["criteria"].size() > LAYA_MAX_MARKERS) {
            throw std::invalid_argument("choice requires an object and score an array of 2-20 criteria");
        }
    }
}

common_json laya_decide(const laya_model * model, laya_context * ctx, const common_json & input) {
    laya_validate_request(input);
    const auto & hp = laya_model_hparams(model);
    const common_json & state = input["state"];
    const common_json & questions = input["questions"];

    // one sequence per question
    const int32_t max_len      = hp.max_len > 0 ? hp.max_len : 1024;
    const int32_t head_max_len = hp.head_max_len > 0 ? hp.head_max_len : 256;

    std::vector<Seq> seqs;
    for (auto it = questions.begin(); it != questions.end(); ++it) {
        const common_json & q = it.value();
        const std::string t = q["type"];
        int32_t qtype = 0;
        for (int i = 0; i < 3; ++i) {
            if (t == QTYPE_NAMES[i]) {
                qtype = i;
            }
        }
        Seq seq = build_sequence(model, laya_vocab_bos(model), laya_vocab_sep(model),
                                 laya_vocab_mask(model), state, q, max_len, head_max_len);
        seq.qtype = qtype;
        seqs.push_back(std::move(seq));
    }

    const int32_t n_seqs = (int32_t) seqs.size();
    if (n_seqs == 0) {
        throw std::invalid_argument("no questions");
    }

    for (int32_t s = 0; s < n_seqs; ++s) {
        if ((int32_t) seqs[s].markers.size() > LAYA_MAX_MARKERS) {
            throw std::invalid_argument("too many options");
        }
    }

    // pack all sequences into one batch
    int32_t n_tokens = 0;
    for (const auto & s : seqs) {
        n_tokens += (int32_t) s.ids.size();
    }

    std::vector<int32_t> tokens(n_tokens);
    std::vector<int32_t> positions(n_tokens);
    std::vector<int32_t> seq_id(n_tokens);
    std::vector<int32_t> qtype(n_tokens);
    std::vector<int32_t> marker_pos(LAYA_MAX_MARKERS * n_seqs, 0);
    std::vector<int32_t> marker_mask(LAYA_MAX_MARKERS * n_seqs, 0);
    std::vector<int32_t> seq_start(n_seqs);

    int32_t t = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        const Seq & seq = seqs[s];
        seq_start[s] = t;
        for (size_t i = 0; i < seq.ids.size(); ++i) {
            tokens[t]   = seq.ids[i];
            positions[t] = (int32_t) i;
            seq_id[t]   = s;
            qtype[t]    = seq.qtype;
            ++t;
        }
        const int32_t k = (int32_t) seq.markers.size();
        for (int32_t j = 0; j < k && j < LAYA_MAX_MARKERS; ++j) {
            // row-major [n_markers_max, n_seqs]: index = m + n_markers_max * s
            // marker positions are sequence-local; the flattened encoder output
            // concatenates the sequences, so offset by this sequence's start.
            marker_pos[j + LAYA_MAX_MARKERS * s]  = seq_start[s] + seq.markers[j];
            marker_mask[j + LAYA_MAX_MARKERS * s] = 1;
        }
    }

    laya_batch batch;
    batch.n_tokens   = n_tokens;
    batch.n_seqs     = n_seqs;
    batch.tokens     = tokens.data();
    batch.positions  = positions.data();
    batch.seq_id     = seq_id.data();
    batch.qtype      = qtype.data();
    batch.marker_pos = marker_pos.data();
    batch.marker_mask = marker_mask.data();
    batch.seq_start  = seq_start.data();

    laya_result result;
    if (laya_encode(ctx, batch, result) != 0) throw std::runtime_error("Laya forward pass failed");
    const int32_t n_markers_max = result.n_markers_max;
    const int32_t n_act         = result.n_act;
    const std::vector<float> & temperature = hp.temperature;

    // per-question answers
    common_json answers = common_json::object();
    common_json per_question = common_json::object();

    int32_t qid = 0;
    for (auto it = questions.begin(); it != questions.end(); ++it, ++qid) {
        const std::string qid_name = it.key();
        const common_json & q = it.value();
        const std::string t = q["type"];
        const Seq & seq = seqs[qid];
        const int32_t k = (int32_t) seq.markers.size();
        const int32_t qt = seq.qtype;

        const float t_scale = temperature_for_qtype(temperature, qt);
        std::vector<float> logits_k(k);
        for (int32_t j = 0; j < k; ++j) {
            logits_k[j] = result.logits[qid*n_markers_max + j] / t_scale;
        }

        // softmax
        std::vector<float> p(k);
        float max_l = logits_k[0];
        for (int32_t j = 1; j < k; ++j) {
            max_l = std::max(max_l, logits_k[j]);
        }
        float sum = 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            p[j] = std::exp(logits_k[j] - max_l);
            sum += p[j];
        }
        for (int32_t j = 0; j < k; ++j) {
            p[j] /= sum;
        }

        const float conf = confidence_from_probs(p);

        // action head softmax
        std::vector<float> act(n_act);
        float amax = result.act_logits[qid*n_act];
        for (int32_t j = 0; j < n_act; ++j) {
            act[j] = result.act_logits[qid*n_act + j];
            amax = std::max(amax, act[j]);
        }
        float asum = 0.0f;
        for (int32_t j = 0; j < n_act; ++j) {
            act[j] = std::exp(act[j] - amax);
            asum += act[j];
        }
        for (int32_t j = 0; j < n_act; ++j) {
            act[j] /= asum;
        }
        const float act_probability = act[0];

        common_json ans = common_json::object();
        ans["type"] = t;
        ans["confidence"] = (double) std::round(conf*10000.0)/10000.0;
        ans["answer_confidence"] = std::round(*std::max_element(p.begin(), p.end()) * 10000.0) / 10000.0;
        ans["action"] = common_json::object();
        ans["action"]["act_probability"] = (double) std::round(act_probability*10000.0)/10000.0;

        if (t == "choice") {
            const common_json & crit = q["criteria"];
            std::vector<std::string> keys;
            for (auto itc = crit.begin(); itc != crit.end(); ++itc) {
                keys.push_back(itc.key());
            }
            int argmax = 0;
            for (int32_t j = 1; j < k; ++j) {
                if (p[j] > p[argmax]) {
                    argmax = j;
                }
            }
            ans["choice"] = keys[argmax];
            common_json probs = common_json::object();
            for (int32_t j = 0; j < k; ++j) {
                probs[keys[j]] = (double) std::round(p[j]*10000.0)/10000.0;
            }
            ans["probabilities"] = probs;
        } else if (t == "score") {
            float exp_score = 0.0f;
            for (int32_t j = 0; j < k; ++j) {
                exp_score += j * p[j];
            }
            ans["score"] = (double) std::round(exp_score*10000.0)/10000.0;
            common_json legend = common_json::object();
            common_json probs = common_json::object();
            for (int32_t j = 0; j < k; ++j) {
                legend[std::to_string(j)] = q["criteria"][j];
                probs[std::to_string(j)]  = (double) std::round(p[j]*10000.0)/10000.0;
            }
            ans["legend"] = legend;
            ans["probabilities"] = probs;
        } else { // noul
            ans["noul"] = (double) std::round(p[1]*10000.0)/10000.0;
            ans["confidence"] = ans["answer_confidence"];
        }

        answers[qid_name] = ans;

        // per-question raw outputs (for comparison with golden fixtures)
        common_json pq = common_json::object();
        pq["qtype"] = t;
        common_json opt_arr = common_json::array();
        for (const auto & o : render_options(q)) {
            opt_arr.push_back(o);
        }
        pq["options"] = opt_arr;
        common_json ids_arr = common_json::array();
        for (auto tok : seq.ids) {
            ids_arr.push_back((int64_t) tok);
        }
        pq["input_ids"] = ids_arr;
        common_json mk_arr = common_json::array();
        for (auto m : seq.markers) {
            mk_arr.push_back((int64_t) m);
        }
        pq["marker_pos"] = mk_arr;
        common_json rl_arr = common_json::array();
        for (int32_t j = 0; j < k; ++j) {
            rl_arr.push_back((double) result.logits[qid*n_markers_max + j]);
        }
        pq["raw_logits"] = rl_arr;
        common_json al_arr = common_json::array();
        for (int32_t j = 0; j < n_act; ++j) {
            al_arr.push_back((double) result.act_logits[qid*n_act + j]);
        }
        pq["act_logits"] = al_arr;
        pq["act_probability"] = (double) act_probability;
        per_question[qid_name] = pq;
    }

    return {{"answers", answers}, {"per_question", per_question}, {"input_tokens", n_tokens}};
}
