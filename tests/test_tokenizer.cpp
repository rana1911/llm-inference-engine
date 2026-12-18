// test_tokenizer.cpp — tests for tokenizer/bpe.h.
//
// Part 1 (always runs): GPT-2's byte table, the pre-tokenizer split, a small
//         hand-made vocabulary (encode + decode), and every way the files can be broken.
// Part 2 (needs files): the real GPT-2 vocabulary vs Hugging Face + OpenAI's tokenizer.
//         Needs vocab.json, merges.txt and tokenizer_reference.json, made by:
//             python tools/dump_reference.py                       (downloads the files)
//             python tools/dump_tokenizer_reference.py models/gpt2
//         Looks in $ENGINE_GPT2_DIR, or <repo>/models/gpt2; SKIPPED if missing.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <random>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer/bpe.h"

using namespace engine;
namespace fs = std::filesystem;

// =====================================================================================
// Part 1a: GPT-2's byte -> printable character table
// =====================================================================================

TEST(ByteTable, PrintableBytesMapToThemselves) {
    EXPECT_EQ(BpeTokenizer::byte_to_string('a'), "a");
    EXPECT_EQ(BpeTokenizer::byte_to_string('!'), "!");
    EXPECT_EQ(BpeTokenizer::byte_to_string('~'), "~");
    EXPECT_EQ(BpeTokenizer::byte_to_string(0xE9), "é");  // é: printable Latin-1
}

TEST(ByteTable, OtherBytesGetCodePointsFrom256InOrder) {
    // The 68 non-printable bytes, in byte order, get U+0100, U+0101, ...
    EXPECT_EQ(BpeTokenizer::byte_to_string(0x00), "Ā");  // Ā  (1st)
    EXPECT_EQ(BpeTokenizer::byte_to_string('\n'), "Ċ");  // Ċ  newline
    EXPECT_EQ(BpeTokenizer::byte_to_string(' '), "Ġ");   // Ġ  space (33rd)
    EXPECT_EQ(BpeTokenizer::byte_to_string(0x7F), "ġ");  // ġ  DEL
    EXPECT_EQ(BpeTokenizer::byte_to_string(0xAD), "Ń");  // Ń  soft hyphen (68th, last)
}

TEST(ByteTable, IsAOneToOneMapping) {
    std::set<std::string> seen;
    for (int b = 0; b < 256; ++b) seen.insert(BpeTokenizer::byte_to_string(static_cast<uint8_t>(b)));
    EXPECT_EQ(seen.size(), 256u);  // no two bytes share a character, so decoding is unambiguous
}

// =====================================================================================
// Part 1b: the pre-tokenizer (GPT-2's regex split)
// =====================================================================================

namespace {
std::vector<std::string> split(std::string_view text) {
    std::vector<std::string> out;
    for (std::string_view p : BpeTokenizer::pre_tokenize(text)) out.emplace_back(p);
    return out;
}
using Pieces = std::vector<std::string>;
}  // namespace

// Expected values from Python: regex.findall(GPT-2's pattern, text).
TEST(PreTokenize, WordsPunctuationAndLeadingSpaces) {
    EXPECT_EQ(split("Hello, my name is"), (Pieces{"Hello", ",", " my", " name", " is"}));
    EXPECT_EQ(split("naïve café"), (Pieces{"naïve", " café"}));  // é is a letter
    EXPECT_EQ(split("!!! ok"), (Pieces{"!!!", " ok"}));
    EXPECT_EQ(split("x=1"), (Pieces{"x", "=", "1"}));
}

TEST(PreTokenize, Contractions) {
    EXPECT_EQ(split("I'm here"), (Pieces{"I", "'m", " here"}));
    EXPECT_EQ(split("DON'T"), (Pieces{"DON", "'", "T"}));  // upper case: not a contraction
    EXPECT_EQ(split("'sun"), (Pieces{"'s", "un"}));        // the regex doesn't check word ends
}

TEST(PreTokenize, NumbersAreSeparateFromLetters) {
    EXPECT_EQ(split("123abc"), (Pieces{"123", "abc"}));
    EXPECT_EQ(split(" 123"), (Pieces{" 123"}));
}

TEST(PreTokenize, WhitespaceRuns) {
    // A run followed by text leaves its last char to start the next piece.
    EXPECT_EQ(split("a  b"), (Pieces{"a", " ", " b"}));
    EXPECT_EQ(split("a\t b"), (Pieces{"a", "\t", " b"}));
    EXPECT_EQ(split("\n\nx"), (Pieces{"\n", "\n", "x"}));  // only U+0020 joins a word
    // A run at the end of the text is taken whole.
    EXPECT_EQ(split("trailing   "), (Pieces{"trailing", "   "}));
    EXPECT_EQ(split("  "), (Pieces{"  "}));
    EXPECT_EQ(split(""), Pieces{});
}

TEST(PreTokenize, PiecesCoverEveryByteInOrder) {
    // Includes invalid UTF-8 (0xFF, a lone continuation byte, a truncated 3-byte char).
    const std::string text = "ok \xff\x80 then \xe4\xb8 end 中文 😀!";
    std::string joined;
    for (const auto& p : split(text)) joined += p;
    EXPECT_EQ(joined, text);
}

// =====================================================================================
// Part 1c: a small vocabulary: 256 byte tokens + a few merges
// =====================================================================================

namespace {

class TinyVocab : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("engine_tok_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    // All 256 single-byte tokens (ids 0..255, in byte order) plus `extra` tokens.
    static std::string vocab_json(const std::vector<std::string>& extra = kExtra) {
        nlohmann::json j = nlohmann::json::object();
        for (int b = 0; b < 256; ++b) j[BpeTokenizer::byte_to_string(static_cast<uint8_t>(b))] = b;
        int id = 256;
        for (const auto& t : extra) j[t] = id++;
        return j.dump();
    }

    BpeTokenizer load(const std::string& vocab = vocab_json(), const std::string& merges = kMerges) {
        std::ofstream(dir_ / "vocab.json", std::ios::binary) << vocab;
        std::ofstream(dir_ / "merges.txt", std::ios::binary) << merges;
        return BpeTokenizer::from_dir(dir_.string());
    }
    std::string error(const std::string& vocab, const std::string& merges = kMerges) {
        try {
            load(vocab, merges);
        } catch (const TokenizerError& e) {
            return e.what();
        }
        return "(no error)";
    }

    // Merges in rank order. "e l" is learned LAST (rank 4), after "l l" (rank 1).
    static inline const std::vector<std::string> kExtra = {"he", "ll", "hell", "Ġhell", "el"};
    static inline const std::string kMerges = "#version: 0.2\nh e\nl l\nhe ll\nĠ hell\ne l\n";
    fs::path dir_;
};

}  // namespace

TEST_F(TinyVocab, LoadsVocabAndMerges) {
    BpeTokenizer t = load();
    EXPECT_EQ(t.vocab_size(), 261);
    EXPECT_EQ(t.num_merges(), 5u);
    EXPECT_EQ(t.token_id("hell"), 258);
    EXPECT_EQ(t.token_id("h"), 'h');  // byte tokens have their byte value as id here
    EXPECT_EQ(t.token_id("nope"), std::nullopt);
    EXPECT_EQ(t.token_string(259), "Ġhell");
    EXPECT_EQ(t.eos_id(), std::nullopt);  // this vocabulary has no <|endoftext|>
}

TEST_F(TinyVocab, MergeRanksFollowFileOrder) {
    BpeTokenizer t = load();
    EXPECT_EQ(t.merge_rank("h", "e"), 0);
    EXPECT_EQ(t.merge_rank("l", "l"), 1);
    EXPECT_EQ(t.merge_rank("he", "ll"), 2);
    EXPECT_EQ(t.merge_rank("Ġ", "hell"), 3);
    EXPECT_EQ(t.merge_rank("e", "l"), 4);
    EXPECT_EQ(t.merge_rank("l", "e"), std::nullopt);  // order matters
    EXPECT_EQ(t.merge_rank("hel", "l"), std::nullopt);
    EXPECT_EQ(t.merge_rank("zzz", "l"), std::nullopt);  // not even a token
}

TEST_F(TinyVocab, EncodeAppliesMerges) {
    BpeTokenizer t = load();
    // "hello" -> h e l l o -> he l l o -> he ll o -> hell o
    EXPECT_EQ(t.encode("hello"), (std::vector<int32_t>{258, 'o'}));
    // " hello" -> Ġ h e l l o -> ... -> Ġhell o
    EXPECT_EQ(t.encode("hello hello"), (std::vector<int32_t>{258, 'o', 259, 'o'}));
    EXPECT_EQ(t.encode(""), std::vector<int32_t>{});
    EXPECT_EQ(t.encode("xyz"), (std::vector<int32_t>{'x', 'y', 'z'}));  // no merges apply
}

TEST_F(TinyVocab, LowestRankWinsNotLeftmost) {
    BpeTokenizer t = load();
    // "ell": pairs (e,l) rank 4 and (l,l) rank 1. Rank 1 wins although it's further
    // right: e + ll. A "merge the leftmost pair" bug would give el + l.
    EXPECT_EQ(t.encode("ell"), (std::vector<int32_t>{'e', 257}));
}

TEST_F(TinyVocab, MergesEveryOccurrenceLeftToRight) {
    BpeTokenizer t = load();
    // "lll": the rule (l,l) merges the first two; the third l is left alone.
    EXPECT_EQ(t.encode("lll"), (std::vector<int32_t>{257, 'l'}));
    EXPECT_EQ(t.encode("llll"), (std::vector<int32_t>{257, 257}));
}

TEST_F(TinyVocab, DecodeTurnsGBackIntoSpacesAndCIntoNewlines) {
    BpeTokenizer t = load();
    EXPECT_EQ(t.token_bytes(259), " hell");
    EXPECT_EQ(t.token_bytes('\n'), "\n");
    const std::vector<int32_t> ids = {258, 'o', 259, 'o', '\n'};
    EXPECT_EQ(t.decode(ids), "hello hello\n");
    EXPECT_EQ(t.decode(std::vector<int32_t>{}), "");
}

TEST_F(TinyVocab, RoundTripsAnyBytesIncludingInvalidUtf8) {
    BpeTokenizer t = load();
    std::mt19937 rng(11);
    for (int i = 0; i < 300; ++i) {
        std::string s(static_cast<size_t>(rng() % 40), '\0');
        for (char& c : s) c = static_cast<char>(rng() % 256);
        EXPECT_EQ(t.decode(t.encode(s)), s) << "case " << i;
    }
}

TEST_F(TinyVocab, DecodeRejectsUnknownIdsWithoutPartialOutput) {
    BpeTokenizer t = load();
    EXPECT_THROW(t.decode(std::vector<int32_t>{0, 261}), std::out_of_range);
    EXPECT_THROW(t.decode(std::vector<int32_t>{-1}), std::out_of_range);
    EXPECT_THROW(t.token_bytes(999), std::out_of_range);
}

TEST_F(TinyVocab, WindowsLineEndingsInMergesWork) {
    BpeTokenizer t = load(vocab_json(), "#version: 0.2\r\nh e\r\nl l\r\nhe ll\r\nĠ hell\r\ne l\r\n");
    EXPECT_EQ(t.merge_rank("he", "ll"), 2);
}

TEST_F(TinyVocab, BrokenVocabErrors) {
    auto has = [](const std::string& msg, const char* part) {
        return msg.find(part) != std::string::npos;
    };
    EXPECT_TRUE(has(error("{not json"), "invalid JSON"));
    EXPECT_TRUE(has(error("[1, 2]"), "JSON object"));
    EXPECT_TRUE(has(error("{}"), "JSON object"));
    EXPECT_TRUE(has(error(R"({"h": "zero"})"), "not an integer"));
    EXPECT_TRUE(has(error(R"({"h": 0, "e": 5})"), "ids must be 0..1"));  // gap
    EXPECT_TRUE(has(error(R"({"h": 0, "e": 0})"), "used twice"));
    EXPECT_TRUE(has(error(R"({"h": 0, "中": 1})"), "isn't in GPT-2's byte table"));
    EXPECT_TRUE(has(error(R"({"h": 0, "": 1})"), "empty token"));
    EXPECT_TRUE(has(error(R"({"h": 0, "e": 1})"), "no token for byte"));  // can't encode all text
}

TEST_F(TinyVocab, BrokenMergesErrors) {
    auto has = [](const std::string& msg, const char* part) {
        return msg.find(part) != std::string::npos;
    };
    const std::string v = vocab_json();
    EXPECT_TRUE(has(error(v, "#version: 0.2\nhe\n"), "merges.txt:2: expected 'left right'"));
    EXPECT_TRUE(has(error(v, "h e l\n"), "expected 'left right'"));
    EXPECT_TRUE(has(error(v, " h\n"), "expected 'left right'"));
    EXPECT_TRUE(has(error(v, "o o\n"), "isn't in vocab.json"));  // "oo" not a token
    EXPECT_TRUE(has(error(v, "h e\nh e\n"), "duplicate merge"));
    EXPECT_TRUE(has(error(v, "#version: 0.2\n"), "no merge rules"));
}

TEST_F(TinyVocab, MissingFiles) {
    EXPECT_THROW(BpeTokenizer::from_dir((dir_ / "nowhere").string()), TokenizerError);
}

// =====================================================================================
// Part 2: the real GPT-2 vocabulary
// =====================================================================================

namespace {

std::string from_hex(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2)
        out += static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16));
    return out;
}

class Gpt2Vocab : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const char* env = std::getenv("ENGINE_GPT2_DIR");
        dir_ = env ? env : std::string(ENGINE_SOURCE_DIR) + "/models/gpt2";
        for (const char* f : {"vocab.json", "merges.txt", "tokenizer_reference.json"})
            if (!fs::exists(fs::path(dir_) / f)) return;
        tok_ = std::make_unique<BpeTokenizer>(BpeTokenizer::from_dir(dir_));
        ref_ = std::make_unique<nlohmann::json>(
            nlohmann::json::parse(std::ifstream(fs::path(dir_) / "tokenizer_reference.json")));
    }
    static void TearDownTestSuite() {
        tok_.reset();
        ref_.reset();
    }
    void SetUp() override {
        if (!tok_)
            GTEST_SKIP() << "need vocab.json, merges.txt and tokenizer_reference.json in " << dir_
                         << " (see the top of this file)";
    }
    static std::string dir_;
    static std::unique_ptr<BpeTokenizer> tok_;
    static std::unique_ptr<nlohmann::json> ref_;
};
std::string Gpt2Vocab::dir_;
std::unique_ptr<BpeTokenizer> Gpt2Vocab::tok_;
std::unique_ptr<nlohmann::json> Gpt2Vocab::ref_;

}  // namespace

TEST_F(Gpt2Vocab, SizesAndSpecialToken) {
    EXPECT_EQ(tok_->vocab_size(), 50257);
    EXPECT_EQ(tok_->num_merges(), 50000u);
    EXPECT_EQ(tok_->vocab_size(), (*ref_)["vocab_size"].get<int64_t>());
    EXPECT_EQ(tok_->eos_id(), 50256);
    EXPECT_EQ(tok_->merge_rank("Ġ", "t"), 0);  // the most frequent pair in GPT-2's data
}

TEST_F(Gpt2Vocab, EveryTokenDecodesToTheSameBytesAsPython) {
    const auto& expected = (*ref_)["token_bytes_hex"];
    ASSERT_EQ(static_cast<int64_t>(expected.size()), tok_->vocab_size());
    int64_t wrong = 0;
    for (int32_t id = 0; id < tok_->vocab_size(); ++id)
        if (tok_->token_bytes(id) != from_hex(expected[id].get<std::string>()) && wrong++ < 5)
            ADD_FAILURE() << "token " << id << " ('" << tok_->token_string(id) << "') decodes wrong";
    EXPECT_EQ(wrong, 0);
}

TEST_F(Gpt2Vocab, DecodesAllReferenceStringsExactly) {
    const auto& cases = (*ref_)["cases"];
    ASSERT_EQ(cases.size(), 100u);
    for (const auto& c : cases) {
        const std::vector<int32_t> ids = c["ids"].get<std::vector<int32_t>>();
        EXPECT_EQ(tok_->decode(ids), c["text"].get<std::string>());
    }
}

TEST_F(Gpt2Vocab, KnownTokens) {
    EXPECT_EQ(tok_->token_string(1438), "Ġname");
    EXPECT_EQ(tok_->token_bytes(1438), " name");
    // The ids from the Day 9 logits check: "Hello, my name is" -> GPT-2's top guess.
    const std::vector<int32_t> prompt = {15496, 11, 616, 1438, 318};
    EXPECT_EQ(tok_->decode(prompt), "Hello, my name is");
    EXPECT_EQ(tok_->token_bytes(1757), " John");
    EXPECT_EQ(tok_->token_bytes(50256), "<|endoftext|>");
}

namespace {
void check_cases(const BpeTokenizer& tok, const nlohmann::json& cases, const char* label) {
    int64_t wrong_split = 0, wrong_ids = 0;
    for (const auto& c : cases) {
        const std::string text = c["text"].get<std::string>();
        const auto pieces = c["pieces"].get<std::vector<std::string>>();
        const auto expected = c["ids"].get<std::vector<int32_t>>();

        std::vector<std::string> ours;
        for (std::string_view p : BpeTokenizer::pre_tokenize(text)) ours.emplace_back(p);
        if (ours != pieces && wrong_split++ < 3)
            ADD_FAILURE() << label << ": split of " << nlohmann::json(text).dump()
                          << " is " << nlohmann::json(ours).dump() << ", expected "
                          << nlohmann::json(pieces).dump();

        const std::vector<int32_t> ids = tok.encode(text);
        if (ids != expected && wrong_ids++ < 3)
            ADD_FAILURE() << label << ": encode(" << nlohmann::json(text).dump() << ") = "
                          << nlohmann::json(ids).dump() << ", expected " << nlohmann::json(expected).dump();
        EXPECT_EQ(tok.decode(ids), text);
    }
    EXPECT_EQ(wrong_split, 0) << label << ": strings split differently from Python";
    EXPECT_EQ(wrong_ids, 0) << label << ": strings encoded differently from Hugging Face";
}
}  // namespace

TEST_F(Gpt2Vocab, EncodesThe100ReferenceStringsLikeHuggingFace) {
    check_cases(*tok_, (*ref_)["cases"], "reference");
}

TEST_F(Gpt2Vocab, EncodesThe300FuzzStringsLikeHuggingFace) {
    if (!ref_->contains("fuzz_cases"))
        GTEST_SKIP() << "tokenizer_reference.json is older: run dump_tokenizer_reference.py again";
    check_cases(*tok_, (*ref_)["fuzz_cases"], "fuzz");
}

TEST_F(Gpt2Vocab, EncodesTheDay9Prompt) {
    EXPECT_EQ(tok_->encode("Hello, my name is"), (std::vector<int32_t>{15496, 11, 616, 1438, 318}));
    EXPECT_EQ(tok_->encode(" John"), (std::vector<int32_t>{1757}));
}

TEST_F(Gpt2Vocab, ThroughputOnAboutOneMegabyte) {
    // Not a pass/fail speed limit, just a number to know (and to compare after changes).
    std::string text;
    for (const auto& c : (*ref_)["cases"]) text += c["text"].get<std::string>() + "\n";
    while (text.size() < (1 << 20)) text += text;
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tok_->encode(text);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_EQ(tok_->decode(ids), text);
    std::cout << "  encoded " << text.size() / 1e6 << " MB into " << ids.size() << " tokens in "
              << s * 1e3 << " ms (" << text.size() / 1e6 / s << " MB/s)\n";
}