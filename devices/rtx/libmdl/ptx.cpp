// Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "ptx.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

using namespace std::string_literals;
using namespace std::string_view_literals;

namespace visrtx::libmdl {

namespace {

// PTX `.version M.m` as a numeric (major, minor) key. `v` is the whole
// directive (".version 8.5"), so scan to the first digit before parsing.
// Lexicographic string compare would pick "8.5" over "10.0" ('8' > '1'); this
// keeps the higher ISA.
std::pair<int, int> ptxVersionKey(std::string_view v)
{
  auto isDigit = [](char c) {
    return std::isdigit(static_cast<unsigned char>(c));
  };
  auto it = std::find_if(cbegin(v), cend(v), isDigit);

  int major = 0;
  for (; it != cend(v) && isDigit(*it); ++it)
    major = major * 10 + (*it - '0');

  int minor = 0;
  if (it != cend(v) && *it == '.')
    for (++it; it != cend(v) && isDigit(*it); ++it)
      minor = minor * 10 + (*it - '0');

  return {major, minor};
}

// PTX `.target sm_NN[suffix]` as the numeric arch NN. Lexicographic string
// compare would pick "sm_52" over "sm_100" ('5' > '1'); this keeps the higher
// arch. Non-sm targets sort below any sm_ target.
int ptxTargetKey(std::string_view t)
{
  static constexpr auto smPrefix = "sm_"sv;
  auto pos = t.find(smPrefix);
  if (pos == std::string_view::npos)
    return -1;
  int arch = 0;
  for (pos += size(smPrefix);
      pos < size(t) && std::isdigit(static_cast<unsigned char>(t[pos]));
      ++pos)
    arch = arch * 10 + (t[pos] - '0');
  return arch;
}

// Write the new indices into a separate buffer. Inserting an extra digit
// into the input for every .loc would repeatedly move the rest of the PTX.
template <typename Remap>
void renumberIndices(std::vector<char> &blob,
    std::string_view prefix,
    bool separated,
    Remap remap)
{
  const std::string_view text(blob.data(), blob.size());
  std::vector<char> result;
  size_t copied = 0;
  for (size_t pos = 0; (pos = text.find(prefix, pos)) != text.npos;) {
    pos += prefix.size();
    if (separated) {
      if (pos == text.size()
          || !std::isspace(static_cast<unsigned char>(text[pos])))
        continue;
      while (pos < text.size()
          && std::isspace(static_cast<unsigned char>(text[pos])))
        ++pos;
    }
    const size_t first = pos;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9')
      ++pos;
    if (first == pos || pos == text.size())
      continue;
    unsigned index = 0;
    const auto parsed =
        std::from_chars(text.data() + first, text.data() + pos, index);
    if (parsed.ec != std::errc{})
      throw std::out_of_range("PTX debug index");
    const unsigned replacement = remap(index, text[pos]);
    if (replacement == index)
      continue;
    if (result.empty())
      result.reserve(blob.size());
    result.insert(result.end(), text.data() + copied, text.data() + first);
    char digits[std::numeric_limits<unsigned>::digits10 + 1];
    const auto end =
        std::to_chars(std::begin(digits), std::end(digits), replacement).ptr;
    result.insert(result.end(), digits, end);
    copied = pos;
  }
  if (copied) {
    result.insert(
        result.end(), text.data() + copied, text.data() + text.size());
    blob.swap(result);
  }
}

} // namespace

std::vector<char> stitchPTXs(
    nonstd::span<const nonstd::span<const char>> ptxBlobs)
{
  std::vector<std::vector<char>> fixedBlobs;
  fixedBlobs.reserve(size(ptxBlobs));
  std::size_t totalSize = 0;

  // As we are blending multiple separate compilation unit PTXs, make sure
  // headers are not conflicting.
  std::string version;
  std::string target;
  std::string addressSize = ".address_size 64";

  // For disambiguating symbol names
  int uniquifyIdx = 0;
  // For removing latter instances of weak and extern symbols
  std::set<std::string> previouslySeenWeak;
  std::set<std::string> previouslySeenExtern;

  // For disambiguating info strings
  std::uint32_t infoStringBaseIndex = 0;
  // For disambiguating file ids
  std::uint32_t fileBaseIndex = 0;

  // Debug line info (`.file`/`.loc`/`$L__info_string`) is only emitted under
  // -lineinfo/-G. When absent, the renumbering passes below are pure overhead,
  // so detect it once and skip them for release blobs. Match the bare `.file`
  // directive (indented, tab-separated) exactly as the renumbering does — no
  // PTX identifier can be `.file`, so this only hits the debug directive.
  //
  // Scan the bytes rather than infer from the CMake build type: (1) the build
  // is Ninja Multi-Config, so the config (hence -lineinfo) is picked at build
  // time, not configure time; (2) libmdl is standalone from the device and must
  // not assume its build config; (3) one blob is the MDL backend's runtime PTX,
  // whose debug info is governed by MDL exec-context options, not our CUDA
  // flags. The scan is one pass, run once per target-code build — effectively
  // free next to the multi-pass renumbering it gates.
  static constexpr const auto dotFileKw = ".file"sv;
  const bool hasDebugInfo =
      std::any_of(std::cbegin(ptxBlobs), std::cend(ptxBlobs), [](const auto &s) {
        return std::search(std::cbegin(s),
                   std::cend(s),
                   std::cbegin(dotFileKw),
                   std::cend(dotFileKw))
            != std::cend(s);
      });

  for (const auto &s : ptxBlobs) {
    std::vector<char> blob(std::cbegin(s), std::cend(s));

    // Handle version, target and addressSize metadata
    {
      static constexpr const auto versionKw = "\n.version "sv;
      static constexpr const auto targetKw = "\n.target "sv;
      static constexpr const auto addressSizeKw = "\n.address_size "sv;

      for (auto dotkword : {versionKw, targetKw, addressSizeKw}) {
        auto it = std::search(
            begin(blob), end(blob), cbegin(dotkword), cend(dotkword));

        auto eolIt = std::find(++it, end(blob), '\n');
        std::string sub(it, eolIt);

        blob.erase(it, eolIt);

        if (dotkword == versionKw) { // .version
          if (version.empty() || ptxVersionKey(sub) > ptxVersionKey(version))
            version = sub;
        } else if (dotkword == targetKw) { //.target
          if (target.empty() || ptxTargetKey(sub) > ptxTargetKey(target))
            target = sub;
        }
      }
    }

    {
      // Same cleanup with forward decls possibly conflicting with actual
      // declarations.
      static constexpr const auto externPrefix = "\n.extern .func "sv;
      static constexpr const std::string_view declsToKeep[] = {"vprintf"sv};

      for (auto it = std::search(begin(blob),
               end(blob),
               cbegin(externPrefix),
               cend(externPrefix));
          it != end(blob);) {
        auto semiColonIt = std::find(it, end(blob), ';');

        if (semiColonIt != end(blob)) {
          for (const auto &decl : declsToKeep) {
            if (std::search(it, semiColonIt, cbegin(decl), cend(decl))
                != semiColonIt) {
              // This is a decl that might need to be kept. Check if we
              // already did so.
              std::string decl(it, semiColonIt);

              if (previouslySeenExtern.insert(decl).second) {
                // First time. Skip it and move on.
                it = semiColonIt;
              } // If not the first occurrence, then it will be erased.
              break;
            }
          }

          it = blob.erase(it, ++semiColonIt);
        }
        it = std::search(
            it, end(blob), cbegin(externPrefix), cend(externPrefix));
      }
    }

    // And ditto with colliding symbol names (focusing on constant strings for
    // now).
    {
      std::string prefix = "uniquify_" + std::to_string(uniquifyIdx++);
      static const std::string strPrefix = "$str";
      for (auto it = std::search(
               begin(blob), end(blob), cbegin(strPrefix), cend(strPrefix));
          it != end(blob);) {
        // Insertion might invalidate the iterator. Make sure to get the after
        // insertion value.
        it = blob.insert(++it, cbegin(prefix), cend(prefix));
        // And search for next occurrence from there. Note that current $str has
        // been broken to $_something_str and is not a match anymore for the
        // search, so we can resume at current position.
        it = std::search(it, end(blob), cbegin(strPrefix), cend(strPrefix));
      }
    }

    // Remove .visible qualifier from of all functions but OptiX semantic entry
    // points.
    {
      static constexpr std::string_view dotVisible = "\n.visible ";
      static constexpr std::string_view directCallableSemantic =
          "__direct_callable__";

      for (auto it = std::search(
               begin(blob), end(blob), cbegin(dotVisible), cend(dotVisible));
          it != end(blob);) {
        it = next(it); // Skip the new line.
        auto eolIt = std::find(it, end(blob), '\n');
        if (std::search(it,
                eolIt,
                cbegin(directCallableSemantic),
                cend(directCallableSemantic))
            == eolIt) {
          it = blob.erase(it, it + size(dotVisible) - 1);
        }
        // And search for next occurrence from there. Note that current $str has
        // been broken to $_something_str and is not a match anymore for the
        // search, so we can resume at current position.
        it = std::search(it, end(blob), cbegin(dotVisible), cend(dotVisible));
      }
    }

    // Next remove duplicates weak symbols
    {
      static constexpr const std::string_view weakGlobalPrefix[] = {
          ".weak .global"sv,
          ".weak .const"sv,
      };
      for (const auto &prefix : weakGlobalPrefix) {
        for (auto it = std::search(
                 begin(blob), end(blob), cbegin(prefix), cend(prefix));
            it != end(blob);) {
          auto equalSignIt = std::find(it, end(blob), '=');
          if (equalSignIt == end(blob))
            break;

          std::string decl(it, equalSignIt);
          if (previouslySeenWeak.insert(decl).second) {
            it = equalSignIt;
          } else {
            // Remove duplicate.
            auto eraseTillIt = std::find(it, end(blob), '\n');
            if (eraseTillIt != end(blob))
              ++eraseTillIt;
            it = blob.erase(it, eraseTillIt);
          }

          it = std::search(it, end(blob), cbegin(prefix), cend(prefix));
        }
      }
    }

    // Debug-only line-info renumbering (gated: see hasDebugInfo above).
    if (hasDebugInfo) {
      renumberIndices(
          blob, "$L__info_string"sv, false, [&](unsigned index, char next) {
            return next == ':' ? infoStringBaseIndex++
                               : index + infoStringBaseIndex;
          });
      if (fileBaseIndex) {
        const auto shift = [&](unsigned index, char) {
          return index + fileBaseIndex;
        };
        renumberIndices(blob, " inlined_at"sv, true, shift);
        renumberIndices(blob, ".loc"sv, true, shift);
      }
      renumberIndices(blob, ".file"sv, true, [&](unsigned, char) {
        return ++fileBaseIndex;
      });
    } // if (hasDebugInfo)

    fixedBlobs.push_back(std::move(blob));
    totalSize += size(s);
  }

  // Finally join all the fixed blobs
  const std::string header =
      "// Generated\n" + version + "\n" + target + "\n" + addressSize + "\n\n";
  std::vector<char> result;
  result.reserve(size(header) + totalSize);
  result.insert(begin(result), cbegin(header), cend(header));
  for (const auto &blob : fixedBlobs) {
    result.insert(end(result), std::cbegin(blob), std::cend(blob));
  }

  return result;
}
} // namespace visrtx::libmdl
