#include "tokenizer/bpe.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <iterator>
#include <sstream>

#include <nlohmann/json.hpp>

#include "tokenizer/unicode_tables.h"

namespace engine {

namespace {

// ---- UTF-8 ---------------------------------------------------------------------------
// vocab.json is UTF-8, and its tokens are written with GPT-2's byte -> character table,
// which uses code points up to U+0143. So decoding needs to walk UTF-8 code points.

std::string utf8_encode(char32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

// Read one code point starting at s[i]; advances i. Returns nullopt (and leaves i
// alone) for invalid UTF-8: bad lead or continuation bytes, a truncated sequence,
// overlong encodings, UTF-16 surrogates, or values above U+10FFFF.
std::optional<char32_t> utf8_next(std::string_view s, size_t& i) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    const int len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3 : (b0 >> 3) == 0x1E ? 4 : 0;
    if (len == 0 || i + static_cast<size_t>(len) > s.size()) return std::nullopt;
    char32_t cp = len == 1 ? b0 : len == 2 ? (b0 & 0x1F) : len == 3 ? (b0 & 0x0F) : (b0 & 0x07);
    for (int k = 1; k < len; ++k) {
        const auto b = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((b >> 6) != 0x2) return std::nullopt;
        cp = (cp << 6) | (b & 0x3F);
    }
    static constexpr char32_t kMinForLength[5] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < kMinForLength[len] || (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF)
        return std::nullopt;
    i += static_cast<size_t>(len);
    return cp;
}

// ---- Character classes of GPT-2's pre-tokenizer regex ---------------------------------

enum class CharClass : uint8_t { Letter, Number, Space, Other };

template <size_t N>
bool in_table(const unicode_tables::Range (&table)[N], char32_t cp) {
    // First range whose upper end is >= cp; cp is in it if it's also >= its lower end.
    const auto* it = std::lower_bound(std::begin(table), std::end(table), cp,
                                      [](const unicode_tables::Range& r, char32_t c) { return r.hi < c; });
    return it != std::end(table) && it->lo <= cp;
}

CharClass classify(char32_t cp) {
    if (cp < 0x80) {  // fast path for ASCII (same answers as the tables)
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return CharClass::Letter;
        if (cp >= '0' && cp <= '9') return CharClass::Number;
        if (cp == ' ' || (cp >= '\t' && cp <= '\r')) return CharClass::Space;
        return CharClass::Other;
    }
    if (in_table(unicode_tables::kLetter, cp)) return CharClass::Letter;
    if (in_table(unicode_tables::kNumber, cp)) return CharClass::Number;
    if (in_table(unicode_tables::kSpace, cp)) return CharClass::Space;
    return CharClass::Other;
}

// ---- GPT-2's byte <-> printable character table ---------------------------------------
// A direct port of bytes_to_unicode() in OpenAI's gpt-2/src/encoder.py.

struct ByteTable {
    std::array<char32_t, 256> byte_to_cp{};
    std::array<std::string, 256> byte_to_str;
    std::unordered_map<char32_t, uint8_t> cp_to_byte;

    ByteTable() {
        auto printable = [](int b) {
            return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        };
        char32_t next = 256;  // the non-printable bytes get U+0100, U+0101, ... in byte order
        for (int b = 0; b < 256; ++b) {
            byte_to_cp[b] = printable(b) ? static_cast<char32_t>(b) : next++;
            byte_to_str[b] = utf8_encode(byte_to_cp[b]);
            cp_to_byte[byte_to_cp[b]] = static_cast<uint8_t>(b);
        }
    }
};

const ByteTable& byte_table() {
    static const ByteTable table;  // built once, thread-safe (C++11 static init)
    return table;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw TokenizerError("can't open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return std::move(ss).str();  // C++20: hands over the stream's buffer instead of copying it
}

}  // namespace

// ---- Loading ---------------------------------------------------------------------------

BpeTokenizer::BpeTokenizer(const std::string& vocab_json_path,
                           const std::string& merges_txt_path) {
    load_vocab(vocab_json_path);
    load_merges(merges_txt_path);
}

BpeTokenizer BpeTokenizer::from_dir(const std::string& dir) {
    const std::string d = (dir.empty() || dir.back() == '/') ? dir : dir + "/";
    return BpeTokenizer(d + "vocab.json", d + "merges.txt");
}

void BpeTokenizer::load_vocab(const std::string& path) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(read_file(path));
    } catch (const nlohmann::json::parse_error& e) {
        throw TokenizerError(path + ": invalid JSON: " + e.what());
    }
    if (!j.is_object() || j.empty())
        throw TokenizerError(path + ": expected a JSON object of token -> id");

    // Ids must be exactly 0 .. N-1, each used once, so they can index a vector.
    const size_t n = j.size();
    id_to_token_.assign(n, std::string());
    id_to_bytes_.assign(n, std::string());
    std::vector<bool> seen(n, false);
    token_to_id_.reserve(n);
    const ByteTable& table = byte_table();

    for (const auto& [token, value] : j.items()) {
        if (!value.is_number_integer())
            throw TokenizerError(path + ": id of token '" + token + "' is not an integer");
        const int64_t id = value.get<int64_t>();
        if (id < 0 || id >= static_cast<int64_t>(n))
            throw TokenizerError(path + ": token '" + token + "' has id " + std::to_string(id) +
                                 ", but ids must be 0.." + std::to_string(n - 1));
        if (seen[static_cast<size_t>(id)])
            throw TokenizerError(path + ": id " + std::to_string(id) + " is used twice");
        seen[static_cast<size_t>(id)] = true;

        // Decode the token's characters back to bytes once, now, so decoding later
        // is just string concatenation. Any character outside the 256-entry table
        // means this isn't a GPT-2 style byte-level vocabulary.
        std::string bytes;
        for (size_t i = 0; i < token.size();) {
            const auto cp = utf8_next(token, i);
            const auto it = cp ? table.cp_to_byte.find(*cp) : table.cp_to_byte.end();
            if (it == table.cp_to_byte.end())
                throw TokenizerError(path + ": token '" + token +
                                     "' contains a character that isn't in GPT-2's byte table");
            bytes += static_cast<char>(it->second);
        }
        if (bytes.empty()) throw TokenizerError(path + ": empty token string");

        id_to_token_[static_cast<size_t>(id)] = token;
        id_to_bytes_[static_cast<size_t>(id)] = std::move(bytes);
        token_to_id_.emplace(token, static_cast<int32_t>(id));
    }

    // Encoding starts every piece as single bytes, so all 256 need a token.
    for (int b = 0; b < 256; ++b) {
        const auto it = token_to_id_.find(table.byte_to_str[b]);
        if (it == token_to_id_.end())
            throw TokenizerError(path + ": no token for byte " + std::to_string(b) +
                                 " ('" + table.byte_to_str[b] + "'), so some text couldn't be encoded");
        byte_ids_[b] = it->second;
    }
}

void BpeTokenizer::load_merges(const std::string& path) {
    std::istringstream lines(read_file(path));  // the file's text is moved in, not copied
    std::string line;
    std::string joined;  // "left" + "right", reused for every line
    int64_t line_no = 0;
    while (std::getline(lines, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();  // Windows line endings
        if (line.empty() || line.rfind("#version", 0) == 0) continue;

        // "left right": exactly one space (tokens never contain a real space, since
        // GPT-2 writes the space byte as 'Ġ').
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 == line.size() ||
            line.find(' ', sp + 1) != std::string::npos)
            throw TokenizerError(path + ":" + std::to_string(line_no) +
                                 ": expected 'left right', got '" + line + "'");
        const std::string_view left(line.data(), sp), right(line.data() + sp + 1, line.size() - sp - 1);

        // Every merge must produce a token that exists in the vocabulary; otherwise
        // encode would create ids that don't exist. Checking here catches a
        // vocab.json and merges.txt from different models.
        // (find() takes the string_views directly: see StringHash in bpe.h.)
        joined.assign(left).append(right);
        const auto l = token_to_id_.find(left);
        const auto r = token_to_id_.find(right);
        const auto m = token_to_id_.find(joined);
        if (l == token_to_id_.end() || r == token_to_id_.end() || m == token_to_id_.end())
            throw TokenizerError(path + ":" + std::to_string(line_no) + ": merge '" + line +
                                 "' uses or produces a token that isn't in vocab.json");

        const Merge merge{static_cast<int32_t>(merges_.size()), m->second};
        if (!merges_.emplace(pair_key(l->second, r->second), merge).second)
            throw TokenizerError(path + ":" + std::to_string(line_no) + ": duplicate merge '" + line + "'");
    }
    if (merges_.empty()) throw TokenizerError(path + ": no merge rules found");
}

// ---- Lookups and decoding ----------------------------------------------------------------

void BpeTokenizer::check_id(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size()))
        throw std::out_of_range("token id " + std::to_string(id) + " is outside 0.." +
                                std::to_string(id_to_token_.size() - 1));
}

const std::string& BpeTokenizer::token_bytes(int32_t id) const {
    check_id(id);
    return id_to_bytes_[static_cast<size_t>(id)];
}

const std::string& BpeTokenizer::token_string(int32_t id) const {
    check_id(id);
    return id_to_token_[static_cast<size_t>(id)];
}

std::optional<int32_t> BpeTokenizer::token_id(std::string_view token_string) const {
    const auto it = token_to_id_.find(token_string);  // no temporary std::string
    if (it == token_to_id_.end()) return std::nullopt;
    return it->second;
}

std::optional<int32_t> BpeTokenizer::merge_rank(std::string_view left, std::string_view right) const {
    const auto l = token_id(left), r = token_id(right);
    if (!l || !r) return std::nullopt;
    const auto it = merges_.find(pair_key(*l, *r));
    if (it == merges_.end()) return std::nullopt;
    return it->second.rank;
}

std::string BpeTokenizer::decode(std::span<const int32_t> ids) const {
    for (int32_t id : ids) check_id(id);  // check everything first: no partial output on error
    std::string out;
    for (int32_t id : ids) out += id_to_bytes_[static_cast<size_t>(id)];
    return out;
}

// ---- Encoding ------------------------------------------------------------------------------

std::vector<std::string_view> BpeTokenizer::pre_tokenize(std::string_view text) {
    // Decode the text into characters once: code point class + byte offset.
    // Invalid UTF-8 bytes become one "Other" character each (Python can't even hold
    // such text, so any consistent choice is fine; this keeps every byte).
    struct Char {
        char32_t cp;
        CharClass cls;
        size_t offset;
    };
    std::vector<Char> cs;
    cs.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const size_t at = i;
        if (auto cp = utf8_next(text, i)) {
            cs.push_back({*cp, classify(*cp), at});
        } else {
            cs.push_back({0xFFFD, CharClass::Other, at});
            ++i;
        }
    }
    const size_t n = cs.size();
    auto byte_pos = [&](size_t k) { return k < n ? cs[k].offset : text.size(); };
    auto is = [&](size_t k, CharClass c) { return k < n && cs[k].cls == c; };

    std::vector<std::string_view> pieces;
    size_t i = 0;
    while (i < n) {
        size_t end = i;  // one past the last character of the match at i

        // The regex's alternatives, tried in order; the first that matches wins.
        //   's|'t|'re|'ve|'m|'ll|'d   (ASCII apostrophe, lower-case only)
        if (cs[i].cp == U'\'' && i + 1 < n) {
            const char32_t a = cs[i + 1].cp;
            const char32_t b = i + 2 < n ? cs[i + 2].cp : 0;
            if (a == U's' || a == U't' || a == U'm' || a == U'd')
                end = i + 2;
            else if ((a == U'r' && b == U'e') || (a == U'v' && b == U'e') || (a == U'l' && b == U'l'))
                end = i + 3;
        }
        //   ' ?\p{L}+'   ' ?\p{N}+'   ' ?[^\s\p{L}\p{N}]+'
        //   An optional single U+0020 space, then a run of one class.
        for (CharClass c : {CharClass::Letter, CharClass::Number, CharClass::Other}) {
            if (end != i) break;
            const size_t run = (cs[i].cp == U' ' && is(i + 1, c)) ? i + 1 : i;
            if (is(run, c)) {
                end = run;
                while (is(end, c)) ++end;
            }
        }
        //   '\s+(?!\S)'   then   '\s+'
        //   A whitespace run that ends the text is taken whole. One followed by
        //   something else leaves its LAST character behind (it then starts the next
        //   piece, e.g. the space in " name"); a single whitespace char is taken alone.
        if (end == i) {
            end = i;
            while (is(end, CharClass::Space)) ++end;
            if (end < n && end - i >= 2) --end;
        }

        pieces.push_back(text.substr(byte_pos(i), byte_pos(end) - byte_pos(i)));
        i = end;
    }
    return pieces;
}

void BpeTokenizer::bpe(std::string_view piece, std::vector<int32_t>& out) const {
    // Start from single bytes.
    std::vector<int32_t> syms;
    syms.reserve(piece.size());
    for (char ch : piece) syms.push_back(byte_ids_[static_cast<unsigned char>(ch)]);

    std::vector<int32_t> next;
    while (syms.size() > 1) {
        // Find the adjacent pair whose merge rule was learned first (lowest rank).
        int32_t best_rank = INT32_MAX, left = -1, right = -1, result = -1;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            const auto it = merges_.find(pair_key(syms[k], syms[k + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                left = syms[k];
                right = syms[k + 1];
                result = it->second.result;
            }
        }
        if (result < 0) break;  // no pair can be merged: done

        // Merge every occurrence of that pair, scanning left to right (as OpenAI's
        // encoder.py does): "a a a" with rule (a, a) -> "aa a".
        next.clear();
        for (size_t k = 0; k < syms.size();) {
            if (k + 1 < syms.size() && syms[k] == left && syms[k + 1] == right) {
                next.push_back(result);
                k += 2;
            } else {
                next.push_back(syms[k]);
                k += 1;
            }
        }
        syms.swap(next);
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 3 + 1);  // GPT-2 averages roughly 4 bytes per token of English
    for (std::string_view piece : pre_tokenize(text)) bpe(piece, ids);
    return ids;
}

const std::string& BpeTokenizer::byte_to_string(uint8_t byte) {
    return byte_table().byte_to_str[byte];
}

}  // namespace engine