#include "gemma4/tokenizer_json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::ext::gemma4_fitq {
namespace {

using models::gemma4::TokenId;
using models::gemma4::Tokenizer;
using models::gemma4::TokenType;

// Exact 7 Gemma 4 structural markup tokens marked USER_DEFINED in GGUF so
// TokenText(tok, false) renders channel/tool delimiters while control tokens
// (<pad>, <bos>, <eos>, <|turn>, <turn|>, etc.) stay hidden.
constexpr std::array<std::string_view, 7> kUserDefinedTokens = {
    "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
    "<|\"|>",       "<|channel>",   "<channel|>",
};

bool IsUserDefinedMarkup(std::string_view s) noexcept {
  for (std::string_view u : kUserDefinedTokens) {
    if (s == u)
      return true;
  }
  return false;
}

bool IsByteToken(std::string_view s) noexcept {
  if (s.size() != 6 || s.substr(0, 3) != "<0x" || s[5] != '>')
    return false;
  for (std::size_t i = 3; i < 5; ++i) {
    const char c = s[i];
    const bool hex = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') ||
                     (c >= 'a' && c <= 'f');
    if (!hex)
      return false;
  }
  return true;
}

void AppendUtf8Codepoint(std::uint32_t cp, std::string* out) {
  if (cp < 0x80U) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800U) {
    out->push_back(static_cast<char>(0xC0U | (cp >> 6)));
    out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp < 0x10000U) {
    out->push_back(static_cast<char>(0xE0U | (cp >> 12)));
    out->push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out->push_back(static_cast<char>(0xF0U | (cp >> 18)));
    out->push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

struct TokJsonScan {
  const char* p;
  const char* end;
  std::string err;

  bool Fail(std::string msg) {
    if (err.empty())
      err = std::move(msg);
    return false;
  }

  void SkipWs() noexcept {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
      ++p;
  }

  bool Expect(char ch) {
    SkipWs();
    if (p >= end || *p != ch)
      return Fail(std::string("expected '") + ch + "' in tokenizer.json");
    ++p;
    return true;
  }

  bool ReadHex4(std::uint32_t* out) {
    if (end - p < 4)
      return Fail("truncated \\u escape in tokenizer.json");
    std::uint32_t code = 0;
    for (int i = 0; i < 4; ++i) {
      const char h = *p++;
      std::uint32_t v = 0;
      if (h >= '0' && h <= '9') v = static_cast<std::uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') v = static_cast<std::uint32_t>(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') v = static_cast<std::uint32_t>(h - 'A' + 10);
      else return Fail("invalid hex digit in \\u escape");
      code = (code << 4) | v;
    }
    *out = code;
    return true;
  }

  bool ReadString(std::string* out) {
    SkipWs();
    if (p >= end || *p != '"')
      return Fail("expected string in tokenizer.json");
    ++p;
    if (out != nullptr)
      out->clear();
    const char* start = p;
    while (p < end) {
      const char c = *p++;
      if (c == '"') {
        if (out != nullptr && start < p - 1)
          out->append(start, static_cast<std::size_t>((p - 1) - start));
        return true;
      }
      if (c == '\\') {
        if (out != nullptr && start < p - 1)
          out->append(start, static_cast<std::size_t>((p - 1) - start));
        if (p >= end)
          return Fail("unterminated escape in tokenizer.json");
        const char e = *p++;
        char decoded = 0;
        switch (e) {
          case '"': decoded = '"'; break;
          case '\\': decoded = '\\'; break;
          case '/': decoded = '/'; break;
          case 'b': decoded = '\b'; break;
          case 'f': decoded = '\f'; break;
          case 'n': decoded = '\n'; break;
          case 'r': decoded = '\r'; break;
          case 't': decoded = '\t'; break;
          case 'u': {
            std::uint32_t cp = 0;
            if (!ReadHex4(&cp))
              return false;
            if (cp >= 0xD800U && cp <= 0xDBFFU && end - p >= 6 &&
                p[0] == '\\' && p[1] == 'u') {
              p += 2;
              std::uint32_t lo = 0;
              if (!ReadHex4(&lo))
                return false;
              if (lo >= 0xDC00U && lo <= 0xDFFFU) {
                cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
              }
            }
            if (out != nullptr)
              AppendUtf8Codepoint(cp, out);
            start = p;
            continue;
          }
          default:
            return Fail("unknown escape in tokenizer.json");
        }
        if (out != nullptr)
          out->push_back(decoded);
        start = p;
      }
    }
    return Fail("unterminated string in tokenizer.json");
  }

  bool ReadInt64(std::int64_t* out) {
    SkipWs();
    if (p >= end)
      return Fail("expected integer in tokenizer.json");
    const char* s = p;
    if (*p == '-')
      ++p;
    if (p >= end || *p < '0' || *p > '9')
      return Fail("expected integer digits in tokenizer.json");
    while (p < end && *p >= '0' && *p <= '9')
      ++p;
    std::int64_t val = 0;
    const auto res = std::from_chars(s, p, val);
    if (res.ec != std::errc{} || res.ptr != p)
      return Fail("integer out of range in tokenizer.json");
    *out = val;
    return true;
  }

  bool ReadBool(bool* out) {
    SkipWs();
    if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
      p += 4;
      *out = true;
      return true;
    }
    if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
      p += 5;
      *out = false;
      return true;
    }
    return Fail("expected boolean in tokenizer.json");
  }

  bool SkipValue() {
    SkipWs();
    if (p >= end)
      return Fail("unexpected end of tokenizer.json");
    const char c = *p;
    if (c == '"')
      return ReadString(nullptr);
    if (c == '{') {
      ++p;
      SkipWs();
      if (p < end && *p == '}') {
        ++p;
        return true;
      }
      for (;;) {
        if (!ReadString(nullptr) || !Expect(':') || !SkipValue())
          return false;
        SkipWs();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        return Expect('}');
      }
    }
    if (c == '[') {
      ++p;
      SkipWs();
      if (p < end && *p == ']') {
        ++p;
        return true;
      }
      for (;;) {
        if (!SkipValue())
          return false;
        SkipWs();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        return Expect(']');
      }
    }
    if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
      p += 4;
      return true;
    }
    if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
      p += 5;
      return true;
    }
    if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
      p += 4;
      return true;
    }
    if (*p == '-')
      ++p;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-'))
      ++p;
    return true;
  }
};

struct AddedToken {
  TokenId id{-1};
  std::string content;
  bool special{false};
};

}  // namespace

std::unique_ptr<Tokenizer> LoadGemma4TokenizerFromJsonText(
    std::string_view text, std::string* error) {
  auto fail = [&](std::string msg) -> std::unique_ptr<Tokenizer> {
    if (error != nullptr)
      *error = std::move(msg);
    return nullptr;
  };
  if (text.empty())
    return fail("tokenizer.json is empty");

  TokJsonScan s{text.data(), text.data() + text.size(), {}};
  if (!s.Expect('{'))
    return fail(s.err);

  std::vector<AddedToken> added_tokens;
  std::vector<std::pair<TokenId, std::string>> vocab_entries;
  std::vector<std::string> merges;
  TokenId max_id = -1;

  std::string top_key;
  s.SkipWs();
  if (s.p < s.end && *s.p == '}') {
    ++s.p;
  } else {
    for (;;) {
      if (!s.ReadString(&top_key) || !s.Expect(':'))
        return fail(s.err);
      if (top_key == "added_tokens") {
        if (!s.Expect('['))
          return fail(s.err);
        s.SkipWs();
        if (s.p < s.end && *s.p == ']') {
          ++s.p;
        } else {
          for (;;) {
            if (!s.Expect('{'))
              return fail(s.err);
            AddedToken at;
            std::string k;
            s.SkipWs();
            if (s.p < s.end && *s.p == '}') {
              ++s.p;
            } else {
              for (;;) {
                if (!s.ReadString(&k) || !s.Expect(':'))
                  return fail(s.err);
                if (k == "id") {
                  std::int64_t v = -1;
                  if (!s.ReadInt64(&v))
                    return fail(s.err);
                  at.id = static_cast<TokenId>(v);
                } else if (k == "content") {
                  if (!s.ReadString(&at.content))
                    return fail(s.err);
                } else if (k == "special") {
                  if (!s.ReadBool(&at.special))
                    return fail(s.err);
                } else {
                  if (!s.SkipValue())
                    return fail(s.err);
                }
                s.SkipWs();
                if (s.p < s.end && *s.p == ',') {
                  ++s.p;
                  continue;
                }
                if (!s.Expect('}'))
                  return fail(s.err);
                break;
              }
            }
            if (at.id >= 0) {
              max_id = std::max(max_id, at.id);
              added_tokens.push_back(std::move(at));
            }
            s.SkipWs();
            if (s.p < s.end && *s.p == ',') {
              ++s.p;
              continue;
            }
            if (!s.Expect(']'))
              return fail(s.err);
            break;
          }
        }
      } else if (top_key == "model") {
        if (!s.Expect('{'))
          return fail(s.err);
        s.SkipWs();
        if (s.p < s.end && *s.p == '}') {
          ++s.p;
        } else {
          std::string mk;
          for (;;) {
            if (!s.ReadString(&mk) || !s.Expect(':'))
              return fail(s.err);
            if (mk == "vocab") {
              if (!s.Expect('{'))
                return fail(s.err);
              s.SkipWs();
              if (s.p < s.end && *s.p == '}') {
                ++s.p;
              } else {
                vocab_entries.reserve(262144);
                std::string piece;
                for (;;) {
                  std::int64_t id = -1;
                  if (!s.ReadString(&piece) || !s.Expect(':') ||
                      !s.ReadInt64(&id))
                    return fail(s.err);
                  if (id < 0 || id > 0x7fffffff)
                    return fail("invalid token id in tokenizer.json");
                  max_id = std::max(max_id, static_cast<TokenId>(id));
                  vocab_entries.emplace_back(static_cast<TokenId>(id),
                                             std::move(piece));
                  s.SkipWs();
                  if (s.p < s.end && *s.p == ',') {
                    ++s.p;
                    continue;
                  }
                  if (!s.Expect('}'))
                    return fail(s.err);
                  break;
                }
              }
            } else if (mk == "merges") {
              if (!s.Expect('['))
                return fail(s.err);
              s.SkipWs();
              if (s.p < s.end && *s.p == ']') {
                ++s.p;
              } else {
                merges.reserve(524288);
                std::string left;
                std::string right;
                for (;;) {
                  s.SkipWs();
                  if (s.p < s.end && *s.p == '[') {
                    ++s.p;
                    if (!s.ReadString(&left) || !s.Expect(',') ||
                        !s.ReadString(&right) || !s.Expect(']'))
                      return fail(s.err);
                    std::string pair;
                    pair.reserve(left.size() + 1 + right.size());
                    pair.append(left);
                    pair.push_back(' ');
                    pair.append(right);
                    merges.push_back(std::move(pair));
                  } else {
                    if (!s.ReadString(&left))
                      return fail(s.err);
                    merges.push_back(std::move(left));
                  }
                  s.SkipWs();
                  if (s.p < s.end && *s.p == ',') {
                    ++s.p;
                    continue;
                  }
                  if (!s.Expect(']'))
                    return fail(s.err);
                  break;
                }
              }
            } else {
              if (!s.SkipValue())
                return fail(s.err);
            }
            s.SkipWs();
            if (s.p < s.end && *s.p == ',') {
              ++s.p;
              continue;
            }
            if (!s.Expect('}'))
              return fail(s.err);
            break;
          }
        }
      } else {
        if (!s.SkipValue())
          return fail(s.err);
      }
      s.SkipWs();
      if (s.p < s.end && *s.p == ',') {
        ++s.p;
        continue;
      }
      if (!s.Expect('}'))
        return fail(s.err);
      break;
    }
  }

  if (max_id < 0 || vocab_entries.empty())
    return fail("tokenizer.json missing model.vocab");

  const auto vocab_size = static_cast<std::size_t>(max_id) + 1U;
  Tokenizer::Vocabulary v;
  v.tokens.resize(vocab_size);
  v.types.assign(vocab_size, TokenType::kNormal);
  v.merges = std::move(merges);
  for (auto& [id, piece] : vocab_entries) {
    v.tokens[static_cast<std::size_t>(id)] = std::move(piece);
  }
  for (std::size_t i = 0; i < vocab_size; ++i) {
    if (IsByteToken(v.tokens[i]))
      v.types[i] = TokenType::kByte;
  }
  for (const AddedToken& at : added_tokens) {
    const auto idx = static_cast<std::size_t>(at.id);
    if (!at.content.empty())
      v.tokens[idx] = at.content;
    if (IsUserDefinedMarkup(v.tokens[idx])) {
      v.types[idx] = TokenType::kUserDefined;
    } else if (at.special) {
      v.types[idx] = TokenType::kControl;
    } else {
      v.types[idx] = TokenType::kUserDefined;
    }
  }

  auto find_id = [&](std::string_view tok) -> TokenId {
    for (std::size_t i = 0; i < vocab_size; ++i) {
      if (v.tokens[i] == tok)
        return static_cast<TokenId>(i);
    }
    return -1;
  };
  v.pad = find_id("<pad>");
  v.eos = find_id("<eos>");
  v.bos = find_id("<bos>");
  v.unknown = find_id("<unk>");
  v.add_bos = true;

  return Tokenizer::Create(std::move(v), error);
}

std::unique_ptr<Tokenizer> LoadGemma4Tokenizer(const FitqFile& file,
                                               std::string* error) {
  const std::string text = file.ReadSidecarText("tokenizer.json");
  if (text.empty()) {
    if (error != nullptr)
      *error = "missing tokenizer.json beside " + file.FilePath().string();
    return nullptr;
  }
  return LoadGemma4TokenizerFromJsonText(text, error);
}

}  // namespace gufo::ext::gemma4_fitq
