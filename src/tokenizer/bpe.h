#pragma once
// bpe.h — GPT-2's byte-level BPE tokenizer.
//
//   load vocab.json + merges.txt   (Day 10)
//   decode: token ids -> text       (Day 10)
//   encode: text -> token ids       (Day 11)
//
// How GPT-2's vocabulary is stored
// --------------------------------
// GPT-2 works on BYTES, not characters, so any text (any language, emoji, binary
// junk) can be tokenized with no "unknown token". But some bytes are invisible or
// awkward in a text file (space, newline, control bytes), so before training, OpenAI
// mapped each of the 256 byte values to a printable Unicode character:
//
//     printable bytes ('!' .. '~', and most of 0xA1 .. 0xFF)  -> the same character
//     every other byte (space, \n, \t, 0x00, 0x7F, ...)       -> U+0100, U+0101, ...
//
// So byte 0x20 (space) is stored as 'Ġ' (U+0120), and byte 0x0A ('\n') as 'Ċ' (U+010A).
// vocab.json maps these printable strings to ids:  "Ġname": 1438  means the token
// " name". Decoding undoes the mapping: each character of the token string goes back
// to its byte, and the bytes are concatenated.
//
// merges.txt lists the 50,000 merge rules in the order they were learned:
//     #version: 0.2
//     Ġ t           <- rank 0: the first (most frequent) merge
//     Ġ a           <- rank 1
//     ...
//
// How encode works
// ----------------
// 1. Pre-tokenize: split the text into pieces with GPT-2's regex
//        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//    e.g. "Hello, my name" -> "Hello" "," " my" " name". Merges never cross pieces.
// 2. BPE each piece: start from its single bytes; repeatedly find the adjacent pair
//    with the LOWEST rank in merges.txt and merge every occurrence of it (left to
//    right), until no adjacent pair has a rule. Each remaining symbol is a token.
//        " name" -> Ġ n a m e -> ... -> Ġname -> [1438]
//
// "<|endoftext|>" inside the text is treated as ordinary text (split into '<', '|',
// 'end', ...), as in OpenAI's original tokenizer. To put the special token into a
// prompt, append eos_id() to the ids yourself.

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine {

class TokenizerError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class BpeTokenizer {
public:
    // Load from the two files Hugging Face ships with GPT-2.
    BpeTokenizer(const std::string& vocab_json_path, const std::string& merges_txt_path);
    // Same, from a directory containing vocab.json and merges.txt (e.g. "models/gpt2").
    static BpeTokenizer from_dir(const std::string& dir);

    int64_t vocab_size() const { return static_cast<int64_t>(id_to_token_.size()); }
    size_t num_merges() const { return merges_.size(); }

    // Text -> token ids. Any bytes are accepted: invalid UTF-8 is tokenized byte by
    // byte, so decode(encode(text)) == text always holds.
    std::vector<int32_t> encode(std::string_view text) const;
    // Step 1 of encode on its own: the pieces GPT-2's regex splits text into
    // (views into `text`). Exposed so tests can check splitting separately from BPE.
    static std::vector<std::string_view> pre_tokenize(std::string_view text);

    // Token ids -> text. Returns the exact bytes the tokens stand for. Normally that's
    // valid UTF-8; ids that cut a multi-byte character in half give the raw bytes.
    std::string decode(std::span<const int32_t> ids) const;
    // The bytes of a single token, e.g. 1438 -> " name". Used when streaming output.
    const std::string& token_bytes(int32_t id) const;
    // The token exactly as written in vocab.json, e.g. 1438 -> "Ġname".
    const std::string& token_string(int32_t id) const;
    // vocab.json lookup: "Ġname" -> 1438.
    std::optional<int32_t> token_id(std::string_view token_string) const;
    // Rank of the merge rule "left right" (0 = learned first), or nullopt if no such rule.
    std::optional<int32_t> merge_rank(std::string_view left, std::string_view right) const;
    // "<|endoftext|>" (50256 for GPT-2), if the vocabulary has it.
    std::optional<int32_t> eos_id() const { return token_id("<|endoftext|>"); }

    // GPT-2's byte -> printable character table, as UTF-8 strings: byte_to_string(0x20) == "Ġ".
    static const std::string& byte_to_string(uint8_t byte);

private:
    // A merge rule, looked up by the ids of its two halves.
    struct Merge {
        int32_t rank;    // position in merges.txt (lower = applied first)
        int32_t result;  // id of the merged token
    };

    void load_vocab(const std::string& path);
    void load_merges(const std::string& path);
    void check_id(int32_t id) const;
    void bpe(std::string_view piece, std::vector<int32_t>& out) const;
    static uint64_t pair_key(int32_t left, int32_t right) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
               static_cast<uint32_t>(right);
    }

    // Hash that accepts std::string and std::string_view alike ("transparent"). With it
    // and std::equal_to<>, token_to_id_.find(string_view) works directly, without first
    // building a temporary std::string (one heap allocation per lookup).
    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    std::vector<std::string> id_to_token_;  // "Ġname"   (as in vocab.json)
    std::vector<std::string> id_to_bytes_;  // " name"   (what it decodes to)
    std::unordered_map<std::string, int32_t, StringHash, std::equal_to<>> token_to_id_;
    std::unordered_map<uint64_t, Merge> merges_;  // (id "Ġ", id "t") -> {rank 0, id "Ġt"}
    std::array<int32_t, 256> byte_ids_{};          // id of each single-byte token
};

}  // namespace engine