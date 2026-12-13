#pragma once

// Header-only implementation of `BasicFitqFile<Tag>` and FITQ path/probe
// helpers. Include ONLY from an extension's `fitq/container.cpp`.

#include <fitq_common/container.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/sha256.hpp>
#include <initializer_list>
#include <sstream>
#include <system_error>

namespace gufo::fitq::detail {

inline void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

inline std::string ReadTextFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline bool IsHex64(std::string_view s) noexcept {
  if (s.size() != 64)
    return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  }
  return true;
}

// Fast, zero-DOM streaming JSON scanner tailored to canonical/UTF-8 FITQ headers.
struct JsonScan {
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
      return Fail(std::string("expected '") + ch + "' in FITQ header");
    ++p;
    return true;
  }

  bool ReadString(std::string* out) {
    SkipWs();
    if (p >= end || *p != '"')
      return Fail("expected JSON string");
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
          return Fail("unterminated escape in JSON string");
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
            if (end - p < 4)
              return Fail("truncated \\u escape");
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = *p++;
              unsigned v = 0;
              if (h >= '0' && h <= '9') v = static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') v = static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') v = static_cast<unsigned>(h - 'A' + 10);
              else return Fail("bad hex digit in \\u escape");
              code = (code << 4) | v;
            }
            if (out != nullptr) {
              if (code < 0x80U) {
                out->push_back(static_cast<char>(code));
              } else if (code < 0x800U) {
                out->push_back(static_cast<char>(0xC0U | (code >> 6)));
                out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
              } else {
                out->push_back(static_cast<char>(0xE0U | (code >> 12)));
                out->push_back(static_cast<char>(0x80U | ((code >> 6) & 0x3FU)));
                out->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
              }
            }
            start = p;
            continue;
          }
          default:
            return Fail("unknown escape in JSON string");
        }
        if (out != nullptr)
          out->push_back(decoded);
        start = p;
      }
    }
    return Fail("unterminated JSON string");
  }

  bool ReadInt64(std::int64_t* out) {
    SkipWs();
    if (p >= end)
      return Fail("expected integer");
    const char* s = p;
    if (*p == '-')
      ++p;
    if (p >= end || *p < '0' || *p > '9')
      return Fail("expected integer digits");
    while (p < end && *p >= '0' && *p <= '9')
      ++p;
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E'))
      return Fail("expected integer, got real");
    std::int64_t val = 0;
    const auto res = std::from_chars(s, p, val);
    if (res.ec != std::errc{} || res.ptr != p)
      return Fail("integer out of range");
    *out = val;
    return true;
  }

  bool ReadUInt64(std::uint64_t* out) {
    SkipWs();
    if (p >= end || *p < '0' || *p > '9')
      return Fail("expected unsigned integer");
    const char* s = p;
    while (p < end && *p >= '0' && *p <= '9')
      ++p;
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E'))
      return Fail("expected unsigned integer, got real");
    std::uint64_t val = 0;
    const auto res = std::from_chars(s, p, val);
    if (res.ec != std::errc{} || res.ptr != p)
      return Fail("unsigned integer out of range");
    *out = val;
    return true;
  }

  bool ReadDouble(double* out) {
    SkipWs();
    if (p >= end)
      return Fail("expected number");
    const char* s = p;
    if (*p == '-')
      ++p;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-')) {
      if ((*p == '+' || *p == '-') && p > s && p[-1] != 'e' && p[-1] != 'E')
        break;
      ++p;
    }
    const std::string tmp(s, static_cast<std::size_t>(p - s));
    char* ep = nullptr;
    const double val = std::strtod(tmp.c_str(), &ep);
    if (ep != tmp.c_str() + tmp.size() || !std::isfinite(val))
      return Fail("invalid JSON number");
    *out = val;
    return true;
  }

  bool SkipValue() {
    SkipWs();
    if (p >= end)
      return Fail("unexpected end of JSON");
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
    double dummy = 0.0;
    return ReadDouble(&dummy);
  }

  bool CaptureRawValue(std::string_view* raw_out) {
    SkipWs();
    const char* start = p;
    if (!SkipValue())
      return false;
    *raw_out = std::string_view(start, static_cast<std::size_t>(p - start));
    return true;
  }
};

inline bool ParsePartPair(JsonScan& s, std::uint64_t payload_start,
                          FitqPart* out) {
  std::uint64_t rel = 0;
  std::uint64_t nb = 0;
  if (!s.Expect('[') || !s.ReadUInt64(&rel) || !s.Expect(',') ||
      !s.ReadUInt64(&nb) || !s.Expect(']'))
    return false;
  out->offset = payload_start + rel;
  out->nbytes = nb;
  return true;
}

inline bool ParseTensorRecord(JsonScan& s, std::string name,
                              std::uint64_t payload_start, FitqRecord* rec) {
  rec->name = std::move(name);
  if (!s.Expect('{'))
    return false;
  s.SkipWs();
  if (s.p < s.end && *s.p == '}') {
    ++s.p;
    return s.Fail("empty tensor record: " + rec->name);
  }
  std::string key;
  std::string sval;
  for (;;) {
    if (!s.ReadString(&key) || !s.Expect(':'))
      return false;
    if (key == "kind") {
      if (!s.ReadString(&sval))
        return false;
      rec->kind = ParseKind(sval);
    } else if (key == "role") {
      if (!s.ReadString(&rec->role))
        return false;
    } else if (key == "layer") {
      std::int64_t v = -1;
      if (!s.ReadInt64(&v))
        return false;
      rec->layer = static_cast<std::int32_t>(v);
    } else if (key == "shape") {
      if (!s.Expect('['))
        return false;
      s.SkipWs();
      if (s.p < s.end && *s.p == ']') {
        ++s.p;
      } else {
        for (;;) {
          std::uint64_t dim = 0;
          if (!s.ReadUInt64(&dim))
            return false;
          rec->shape.push_back(dim);
          s.SkipWs();
          if (s.p < s.end && *s.p == ',') {
            ++s.p;
            continue;
          }
          if (!s.Expect(']'))
            return false;
          break;
        }
      }
    } else if (key == "parts") {
      if (!s.Expect('{'))
        return false;
      s.SkipWs();
      if (s.p < s.end && *s.p == '}') {
        ++s.p;
      } else {
        std::string pkey;
        for (;;) {
          if (!s.ReadString(&pkey) || !s.Expect(':'))
            return false;
          FitqPart part;
          if (!ParsePartPair(s, payload_start, &part))
            return false;
          if (pkey == "data") rec->data = part;
          else if (pkey == "bits") rec->bits = part;
          else if (pkey == "streams") rec->streams = part;
          else if (pkey == "u8") rec->u8 = part;
          else if (pkey == "s_row") rec->s_row = part;
          else if (pkey == "scale") rec->scale = part;
          else if (pkey == "out_signs") rec->out_signs = part;
          s.SkipWs();
          if (s.p < s.end && *s.p == ',') {
            ++s.p;
            continue;
          }
          if (!s.Expect('}'))
            return false;
          break;
        }
      }
    } else if (key == "code") {
      if (!s.ReadString(&sval))
        return false;
      rec->code = ParseCode(sval);
    } else if (key == "dtype") {
      if (!s.ReadString(&sval))
        return false;
      rec->dtype = ParseExactDType(sval);
    } else if (key == "unit") {
      if (!s.ReadDouble(&rec->unit))
        return false;
    } else if (key == "rot_in") {
      std::uint64_t v = 1;
      if (!s.ReadUInt64(&v))
        return false;
      rec->rot_in = static_cast<std::uint32_t>(v);
    } else if (key == "rot_out") {
      std::uint64_t v = 1;
      if (!s.ReadUInt64(&v))
        return false;
      rec->rot_out = static_cast<std::uint32_t>(v);
    } else if (key == "sign_in") {
      s.SkipWs();
      if (s.p < s.end && *s.p == 'n') {
        if (!s.SkipValue())
          return false;
        rec->sign_in.clear();
      } else if (!s.ReadString(&rec->sign_in)) {
        return false;
      }
    } else if (key == "n") {
      if (!s.ReadUInt64(&rec->sign_n))
        return false;
    } else if (key == "block") {
      std::uint64_t v = 1;
      if (!s.ReadUInt64(&v))
        return false;
      rec->sign_block = static_cast<std::uint32_t>(v);
    } else {
      if (!s.SkipValue())
        return false;
    }
    s.SkipWs();
    if (s.p < s.end && *s.p == ',') {
      ++s.p;
      continue;
    }
    return s.Expect('}');
  }
}

inline bool VerifyHeaderSignature(std::string_view json_text,
                                  std::string_view expected_sig,
                                  std::string* error) {
  if (!IsHex64(expected_sig)) {
    SetError(error, "malformed meta.signature in FITQ header");
    return false;
  }
  constexpr std::string_view kNeedle = "\"signature\":\"";
  const std::size_t pos = json_text.find(kNeedle);
  if (pos == std::string_view::npos ||
      json_text.find(kNeedle, pos + 1) != std::string_view::npos) {
    SetError(error, "FITQ header must contain exactly one \"signature\":\"");
    return false;
  }
  const std::size_t hex_start = pos + kNeedle.size();
  if (hex_start + 64 > json_text.size()) {
    SetError(error, "truncated signature in FITQ header");
    return false;
  }
  ::gufo::crypto::Sha256Hasher h;
  h.Update({reinterpret_cast<const std::uint8_t*>(json_text.data()), hex_start});
  std::uint8_t zeros[64];
  std::memset(zeros, '0', sizeof(zeros));
  h.Update({zeros, sizeof(zeros)});
  const std::size_t tail_start = hex_start + 64;
  h.Update({reinterpret_cast<const std::uint8_t*>(json_text.data() + tail_start),
            json_text.size() - tail_start});
  const std::string actual = h.FinishHex();
  if (actual != expected_sig) {
    SetError(error, "FITQ header signature mismatch");
    return false;
  }
  return true;
}

inline bool ResolveFitqPathImpl(const std::filesystem::path& path,
                                std::filesystem::path* dir_out,
                                std::filesystem::path* file_out,
                                std::string* error = nullptr) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    if (path.extension() != ".fitq") {
      SetError(error, "not a .fitq file: " + path.string());
      return false;
    }
    if (dir_out != nullptr)
      *dir_out = path.parent_path();
    if (file_out != nullptr)
      *file_out = path;
    return true;
  }
  if (!std::filesystem::is_directory(path, ec)) {
    SetError(error, "FITQ path does not exist: " + path.string());
    return false;
  }
  std::vector<std::filesystem::path> found;
  for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".fitq")
      found.push_back(entry.path());
  }
  if (ec || found.size() != 1) {
    SetError(error, found.empty()
                        ? "no .fitq file found in " + path.string()
                        : "ambiguous folder with multiple .fitq files: " +
                              path.string());
    return false;
  }
  if (dir_out != nullptr)
    *dir_out = path;
  if (file_out != nullptr)
    *file_out = found[0];
  return true;
}

inline bool FitqMatchesModelImpl(
    const std::filesystem::path& path,
    std::initializer_list<std::string_view> model_types,
    std::initializer_list<std::string_view> architectures) {
  std::filesystem::path dir;
  std::filesystem::path file;
  if (!ResolveFitqPathImpl(path, &dir, &file))
    return false;
  std::ifstream in(file, std::ios::binary);
  if (!in)
    return false;
  char magic[8]{};
  if (!in.read(magic, 8))
    return false;
  std::uint32_t ver = 0;
  std::memcpy(&ver, magic + 4, 4);
  if (std::memcmp(magic, "FITQ", 4) != 0 || ver != kFitqContainerVersion)
    return false;
  const std::string cfg_text = ReadTextFile(dir / "config.json");
  if (cfg_text.empty())
    return false;
  auto match_any = [](std::string_view val,
                      std::initializer_list<std::string_view> allowed) {
    for (std::string_view candidate : allowed) {
      if (val == candidate)
        return true;
    }
    return false;
  };
  try {
    const ::gufo::json::Value cfg = ::gufo::json::parse(cfg_text);
    if (match_any(cfg.member_str("model_type"), model_types))
      return true;
    if (const ::gufo::json::Value* tc = cfg.find("text_config"); tc != nullptr) {
      if (match_any(tc->member_str("model_type"), model_types))
        return true;
    }
    if (const ::gufo::json::Value* archs = cfg.find("architectures");
        archs != nullptr && archs->is_array()) {
      for (const auto& a : archs->items()) {
        if (a.is_string() && match_any(a.str(), architectures))
          return true;
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  return false;
}

inline std::uint32_t FitqContextLengthImpl(const std::filesystem::path& path) {
  std::filesystem::path dir;
  std::filesystem::path file;
  if (!ResolveFitqPathImpl(path, &dir, &file))
    return 0;
  const std::string cfg_text = ReadTextFile(dir / "config.json");
  if (cfg_text.empty())
    return 0;
  try {
    const ::gufo::json::Value cfg = ::gufo::json::parse(cfg_text);
    const ::gufo::json::Value* tc = cfg.find("text_config");
    const ::gufo::json::Value& t = (tc != nullptr && tc->is_object()) ? *tc : cfg;
    return static_cast<std::uint32_t>(t.member_size("max_position_embeddings"));
  } catch (const std::exception&) {
    return 0;
  }
}

}  // namespace gufo::fitq::detail

namespace gufo::fitq {

template <typename Tag>
std::unique_ptr<BasicFitqFile<Tag>> BasicFitqFile<Tag>::Open(
    const std::filesystem::path& path, std::string* error) {
  std::unique_ptr<BasicFitqFile<Tag>> out(new BasicFitqFile<Tag>());
  if (!detail::ResolveFitqPathImpl(path, &out->directory_, &out->file_path_,
                                   error))
    return nullptr;

  std::string map_err;
  out->mapped_ =
      ::gufo::platform::ReadOnlyMappedFile::Open(out->file_path_, &map_err);
  if (!out->mapped_.valid()) {
    detail::SetError(error, "cannot map FITQ file " + out->file_path_.string() +
                                ": " + map_err);
    return nullptr;
  }
  if (out->mapped_.size() < 16) {
    detail::SetError(error, "truncated FITQ file: " + out->file_path_.string());
    return nullptr;
  }
  out->region_[0] = {out->mapped_.data(), out->mapped_.size(),
                     out->mapped_.PlatformHandle()};

  const std::uint8_t* base = out->mapped_.data();
  if (std::memcmp(base, "FITQ", 4) != 0) {
    detail::SetError(error, "bad FITQ magic in " + out->file_path_.string());
    return nullptr;
  }
  std::uint32_t version = 0;
  std::uint64_t header_len = 0;
  std::memcpy(&version, base + 4, 4);
  std::memcpy(&header_len, base + 8, 8);
  if (version != kFitqContainerVersion) {
    detail::SetError(error, "unsupported FITQ container version");
    return nullptr;
  }
  if (header_len == 0 || ((16ULL + header_len) % kFitqAlignment) != 0 ||
      header_len > out->mapped_.size() - 16ULL) {
    detail::SetError(error, "invalid FITQ header length");
    return nullptr;
  }
  const std::uint64_t payload_start = 16ULL + header_len;

  std::size_t trimmed_len = static_cast<std::size_t>(header_len);
  while (trimmed_len > 0 && base[16 + trimmed_len - 1] == ' ')
    --trimmed_len;
  const std::size_t pad_bytes =
      static_cast<std::size_t>(header_len) - trimmed_len;
  if (trimmed_len == 0 || pad_bytes >= kFitqAlignment) {
    detail::SetError(error, "invalid FITQ header padding");
    return nullptr;
  }
  const std::string_view json_text(reinterpret_cast<const char*>(base + 16),
                                   trimmed_len);

  detail::JsonScan s{json_text.data(), json_text.data() + json_text.size(), {}};
  if (!s.Expect('{')) {
    detail::SetError(error, s.err);
    return nullptr;
  }
  std::string format_val;
  std::int64_t json_version = -1;
  std::string signature;
  std::string_view model_config_raw;
  std::string_view tensor_sha256_raw;
  std::string_view tensors_raw;
  bool has_names = false;
  bool has_tensors = false;

  std::string top_key;
  for (;;) {
    if (!s.ReadString(&top_key) || !s.Expect(':')) {
      detail::SetError(error, s.err);
      return nullptr;
    }
    if (top_key == "format") {
      if (!s.ReadString(&format_val)) {
        detail::SetError(error, s.err);
        return nullptr;
      }
    } else if (top_key == "version") {
      if (!s.ReadInt64(&json_version)) {
        detail::SetError(error, s.err);
        return nullptr;
      }
    } else if (top_key == "meta") {
      if (!s.Expect('{')) {
        detail::SetError(error, s.err);
        return nullptr;
      }
      s.SkipWs();
      if (s.p < s.end && *s.p == '}') {
        ++s.p;
      } else {
        std::string mkey;
        for (;;) {
          if (!s.ReadString(&mkey) || !s.Expect(':')) {
            detail::SetError(error, s.err);
            return nullptr;
          }
          if (mkey == "signature") {
            if (!s.ReadString(&signature)) {
              detail::SetError(error, s.err);
              return nullptr;
            }
          } else if (mkey == "weights_sha256") {
            if (!s.ReadString(&out->weights_sha256_)) {
              detail::SetError(error, s.err);
              return nullptr;
            }
          } else if (mkey == "tensor_sha256") {
            if (!s.CaptureRawValue(&tensor_sha256_raw)) {
              detail::SetError(error, s.err);
              return nullptr;
            }
          } else if (mkey == "names") {
            has_names = true;
            if (!s.Expect('{')) {
              detail::SetError(error, s.err);
              return nullptr;
            }
            std::string nkey;
            for (;;) {
              if (!s.ReadString(&nkey) || !s.Expect(':')) {
                detail::SetError(error, s.err);
                return nullptr;
              }
              std::string nval;
              s.SkipWs();
              if (s.p < s.end && *s.p == 'n') {
                if (!s.SkipValue()) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
              } else if (!s.ReadString(&nval)) {
                detail::SetError(error, s.err);
                return nullptr;
              }
              if (nkey == "layers") out->names_.layers = std::move(nval);
              else if (nkey == "experts") out->names_.experts = std::move(nval);
              else if (nkey == "embedding") out->names_.embedding = std::move(nval);
              else if (nkey == "head") out->names_.head = std::move(nval);
              s.SkipWs();
              if (s.p < s.end && *s.p == ',') {
                ++s.p;
                continue;
              }
              if (!s.Expect('}')) {
                detail::SetError(error, s.err);
                return nullptr;
              }
              break;
            }
          } else if (mkey == "model") {
            if (!s.Expect('{')) {
              detail::SetError(error, s.err);
              return nullptr;
            }
            s.SkipWs();
            if (s.p < s.end && *s.p == '}') {
              ++s.p;
            } else {
              std::string mmkey;
              for (;;) {
                if (!s.ReadString(&mmkey) || !s.Expect(':')) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
                if (mmkey == "config") {
                  if (!s.CaptureRawValue(&model_config_raw)) {
                    detail::SetError(error, s.err);
                    return nullptr;
                  }
                } else {
                  if (!s.SkipValue()) {
                    detail::SetError(error, s.err);
                    return nullptr;
                  }
                }
                s.SkipWs();
                if (s.p < s.end && *s.p == ',') {
                  ++s.p;
                  continue;
                }
                if (!s.Expect('}')) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
                break;
              }
            }
          } else if (mkey == "drafter") {
            if (!s.Expect('{')) {
              detail::SetError(error, s.err);
              return nullptr;
            }
            s.SkipWs();
            if (s.p < s.end && *s.p == '}') {
              ++s.p;
            } else {
              std::string dkey;
              for (;;) {
                if (!s.ReadString(&dkey) || !s.Expect(':')) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
                if (dkey == "source") {
                  if (!s.Expect('{')) {
                    detail::SetError(error, s.err);
                    return nullptr;
                  }
                  s.SkipWs();
                  if (s.p < s.end && *s.p == '}') {
                    ++s.p;
                  } else {
                    std::string skey;
                    for (;;) {
                      if (!s.ReadString(&skey) || !s.Expect(':')) {
                        detail::SetError(error, s.err);
                        return nullptr;
                      }
                      if (skey == "config" && model_config_raw.empty()) {
                        if (!s.CaptureRawValue(&model_config_raw)) {
                          detail::SetError(error, s.err);
                          return nullptr;
                        }
                      } else if (!s.SkipValue()) {
                        detail::SetError(error, s.err);
                        return nullptr;
                      }
                      s.SkipWs();
                      if (s.p < s.end && *s.p == ',') {
                        ++s.p;
                        continue;
                      }
                      if (!s.Expect('}')) {
                        detail::SetError(error, s.err);
                        return nullptr;
                      }
                      break;
                    }
                  }
                } else if (!s.SkipValue()) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
                s.SkipWs();
                if (s.p < s.end && *s.p == ',') {
                  ++s.p;
                  continue;
                }
                if (!s.Expect('}')) {
                  detail::SetError(error, s.err);
                  return nullptr;
                }
                break;
              }
            }
          } else {
            if (!s.SkipValue()) {
              detail::SetError(error, s.err);
              return nullptr;
            }
          }
          s.SkipWs();
          if (s.p < s.end && *s.p == ',') {
            ++s.p;
            continue;
          }
          if (!s.Expect('}')) {
            detail::SetError(error, s.err);
            return nullptr;
          }
          break;
        }
      }
    } else if (top_key == "tensors") {
      has_tensors = true;
      s.SkipWs();
      const char* t_start = s.p;
      if (!s.Expect('{')) {
        detail::SetError(error, s.err);
        return nullptr;
      }
      s.SkipWs();
      if (s.p < s.end && *s.p == '}') {
        ++s.p;
      } else {
        out->records_.reserve(16384);
        std::string tname;
        for (;;) {
          if (!s.ReadString(&tname) || !s.Expect(':')) {
            detail::SetError(error, s.err);
            return nullptr;
          }
          FitqRecord rec;
          if (!detail::ParseTensorRecord(s, std::move(tname), payload_start,
                                         &rec)) {
            detail::SetError(error, s.err);
            return nullptr;
          }
          out->records_.push_back(std::move(rec));
          s.SkipWs();
          if (s.p < s.end && *s.p == ',') {
            ++s.p;
            continue;
          }
          if (!s.Expect('}')) {
            detail::SetError(error, s.err);
            return nullptr;
          }
          break;
        }
      }
      tensors_raw =
          std::string_view(t_start, static_cast<std::size_t>(s.p - t_start));
    } else {
      detail::SetError(error,
                       "unexpected top-level key in FITQ header: " + top_key);
      return nullptr;
    }
    s.SkipWs();
    if (s.p < s.end && *s.p == ',') {
      ++s.p;
      continue;
    }
    if (!s.Expect('}')) {
      detail::SetError(error, s.err);
      return nullptr;
    }
    break;
  }

  if (format_val != "FITQ" || json_version != 1 || !has_tensors ||
      out->records_.empty()) {
    detail::SetError(error, "invalid FITQ header format/version/tensors");
    return nullptr;
  }
  if (!has_names || out->names_.layers.empty() || out->names_.embedding.empty()) {
    detail::SetError(error, "missing or incomplete meta.names in FITQ header");
    return nullptr;
  }
  if (!detail::VerifyHeaderSignature(json_text, signature, error))
    return nullptr;

  if (!detail::IsHex64(out->weights_sha256_) || tensor_sha256_raw.empty() ||
      tensors_raw.empty()) {
    detail::SetError(
        error, "missing weights_sha256 or tensor_sha256 in FITQ header");
    return nullptr;
  }
  {
    ::gufo::crypto::Sha256Hasher wh;
    constexpr std::string_view p1 = "{\"tensor_sha256\":";
    constexpr std::string_view p2 = ",\"tensors\":";
    constexpr std::string_view p3 = "}";
    wh.Update({reinterpret_cast<const std::uint8_t*>(p1.data()), p1.size()});
    wh.Update({reinterpret_cast<const std::uint8_t*>(tensor_sha256_raw.data()),
               tensor_sha256_raw.size()});
    wh.Update({reinterpret_cast<const std::uint8_t*>(p2.data()), p2.size()});
    wh.Update({reinterpret_cast<const std::uint8_t*>(tensors_raw.data()),
               tensors_raw.size()});
    wh.Update({reinterpret_cast<const std::uint8_t*>(p3.data()), p3.size()});
    if (wh.FinishHex() != out->weights_sha256_) {
      detail::SetError(error, "FITQ weights_sha256 mismatch");
      return nullptr;
    }
  }

  // Build hash index over records_ (stable pointers since records_ is done).
  out->index_.reserve(out->records_.size() * 2);
  for (std::size_t i = 0; i < out->records_.size(); ++i) {
    if (!out->index_.emplace(out->records_[i].name, i).second) {
      detail::SetError(
          error, "duplicate tensor in FITQ header: " + out->records_[i].name);
      return nullptr;
    }
  }

  // Parse config.json from sidecar (preferred) or embedded meta.model.config.
  const std::string sidecar_cfg =
      detail::ReadTextFile(out->directory_ / "config.json");
  try {
    if (!sidecar_cfg.empty()) {
      out->config_ = ::gufo::json::parse(sidecar_cfg);
    } else if (!model_config_raw.empty()) {
      out->config_ = ::gufo::json::parse(model_config_raw);
    }
  } catch (const std::exception& e) {
    detail::SetError(error, std::string("invalid config.json: ") + e.what());
    return nullptr;
  }

  return out;
}

template <typename Tag>
const FitqRecord* BasicFitqFile<Tag>::Find(std::string_view name) const noexcept {
  const auto it = index_.find(name);
  return it != index_.end() ? &records_[it->second] : nullptr;
}

template <typename Tag>
bool BasicFitqFile<Tag>::ReadBytes(std::uint64_t file_offset,
                                   std::size_t nbytes, void* dst,
                                   std::string* error) const {
  if (file_offset > mapped_.size() || nbytes > mapped_.size() - file_offset) {
    detail::SetError(error, "FITQ read out of file bounds");
    return false;
  }
  auto* out = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  std::error_code ec;
  while (done < nbytes) {
    const std::size_t got = ::gufo::platform::ReadAt(
        region_[0].file_descriptor, file_offset + done, out + done,
        nbytes - done, ec);
    if (got == 0 && ec == std::errc::interrupted)
      continue;
    if (got == 0) {
      detail::SetError(error, "FITQ ReadAt failed: " + ec.message());
      return false;
    }
    done += got;
  }
  return true;
}

template <typename Tag>
std::string BasicFitqFile<Tag>::ReadSidecarText(
    const std::string& filename) const {
  return detail::ReadTextFile(directory_ / filename);
}

}  // namespace gufo::fitq
