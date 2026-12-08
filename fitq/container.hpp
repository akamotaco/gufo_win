#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "fitq/format.hpp"

namespace gufo::ext::qwen38_flash_next_fitq {

struct FitqPart {
  std::uint64_t offset{0};  // file offset (payload_start + relative_offset)
  std::uint64_t nbytes{0};
};

struct FitqRecord {
  std::string name;
  FitqKind kind{FitqKind::kUnknown};
  std::string role;
  std::int32_t layer{-1};
  std::vector<std::uint64_t> shape;

  // Kind-specific metadata
  FitqCode code{FitqCode::kUnknown};
  FitqExactDType dtype{FitqExactDType::kUnknown};
  double unit{0.0};
  std::uint32_t rot_in{1};
  std::uint32_t rot_out{1};
  std::string sign_in;
  std::uint64_t sign_n{0};
  std::uint32_t sign_block{1};

  // Named parts (only the parts defined by §5 for this kind)
  FitqPart data;       // exact
  FitqPart bits;       // signs
  FitqPart streams;    // packed, packedrow
  FitqPart u8;         // plain8, int8row
  FitqPart s_row;      // packed, plain8
  FitqPart scale;      // int8row, packedrow
  FitqPart out_signs;  // packed, plain8 (when rot_out > 1)

  [[nodiscard]] std::uint64_t Elements() const noexcept {
    std::uint64_t n = 1;
    for (std::uint64_t d : shape)
      n *= d;
    return n;
  }
};

struct FitqNames {
  std::string layers;
  std::string experts;
  std::string embedding;
  std::string head;
};

/// Fast probe of a model directory or `.fitq` file without parsing the full
/// tensor table: checks FITQ magic/version and config.json model_type.
bool IsFlashNextFitq(const std::filesystem::path& path);

/// Native context length from config.json beside the `.fitq` file; 0 on failure.
std::uint32_t FitqContextLength(const std::filesystem::path& path);

/// Resolves a directory (holding exactly one `*.fitq` file) or direct `.fitq`
/// file path into `(directory, fitq_file)`.
bool ResolveFitqPath(const std::filesystem::path& path,
                     std::filesystem::path* dir_out,
                     std::filesystem::path* file_out,
                     std::string* error = nullptr);

class FitqFile {
public:
  /// Opens a FITQ model folder or standalone `.fitq` file, parses its header,
  /// verifies container layout and header signature, and indexes every record.
  static std::unique_ptr<FitqFile> Open(const std::filesystem::path& path,
                                        std::string* error = nullptr);

  [[nodiscard]] const std::filesystem::path& Directory() const noexcept {
    return directory_;
  }
  [[nodiscard]] const std::filesystem::path& FilePath() const noexcept {
    return file_path_;
  }
  [[nodiscard]] const FitqNames& Names() const noexcept { return names_; }
  [[nodiscard]] const json::Value& ConfigJson() const noexcept {
    return config_;
  }
  [[nodiscard]] const json::Value& TextConfig() const noexcept {
    const json::Value* tc = config_.find("text_config");
    return tc != nullptr && tc->is_object() ? *tc : config_;
  }
  [[nodiscard]] const std::string& Identity() const noexcept {
    return weights_sha256_;
  }
  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions()
      const noexcept {
    return region_;
  }
  [[nodiscard]] platform::PlatformFile FileHandle() const noexcept {
    return region_[0].file_descriptor;
  }
  [[nodiscard]] const std::uint8_t* MappedBase() const noexcept {
    return mapped_.data();
  }
  [[nodiscard]] std::uint64_t FileSize() const noexcept {
    return mapped_.size();
  }

  [[nodiscard]] const FitqRecord* Find(std::string_view name) const noexcept;
  [[nodiscard]] const std::vector<FitqRecord>& Records() const noexcept {
    return records_;
  }

  /// Reads exact `nbytes` from `file_offset` into `dst` using ReadAt (avoids
  /// dirtying mapped working set for one-shot reads).
  bool ReadBytes(std::uint64_t file_offset, std::size_t nbytes, void* dst,
                 std::string* error = nullptr) const;

  /// Reads a sidecar text file (e.g. tokenizer.json) from Directory().
  std::string ReadSidecarText(const std::string& filename) const;

private:
  FitqFile() = default;

  std::filesystem::path directory_;
  std::filesystem::path file_path_;
  platform::ReadOnlyMappedFile mapped_;
  core::GgufMappedRegion region_[1]{};
  FitqNames names_;
  json::Value config_;
  std::string weights_sha256_;
  std::vector<FitqRecord> records_;
  std::unordered_map<std::string_view, std::size_t> index_;
};

}  // namespace gufo::ext::qwen38_flash_next_fitq
