#pragma once
// Irodori-TTS v5: text normalization and the tag-aware duration layout.
// Ports of upstream irodori_tts.text_normalization.normalize_text(preserve_tags=True)
// and irodori_tts.duration_units.build_duration_token_layout (one unpadded row).
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace irodori_v5 {

inline NSString *ReplaceAll(NSString *text, NSString *pattern, NSString *replacement) {
  NSRegularExpression *expression = [NSRegularExpression regularExpressionWithPattern:pattern
    options:0 error:nil];
  return [expression stringByReplacingMatchesInString:text options:0
    range:NSMakeRange(0, text.length) withTemplate:replacement];
}

// upstream strip_outer_brackets: remove pairs that enclose the whole text.
inline NSString *StripOuterBrackets(NSString *text) {
  static NSDictionary<NSString *, NSString *> *pairs = @{
    @"「": @"」", @"『": @"』", @"（": @"）", @"【": @"】", @"(": @")"};
  while (text.length >= 2) {
    NSString *first = [text substringToIndex:1];
    NSString *last = [text substringFromIndex:text.length - 1];
    if (![pairs[first] isEqualToString:last]) break;
    const unichar open = [first characterAtIndex:0], close = [last characterAtIndex:0];
    NSInteger depth = 0;
    bool enclosing = true;
    for (NSUInteger i = 0; i < text.length; ++i) {
      const unichar c = [text characterAtIndex:i];
      if (c == open) ++depth;
      else if (c == close) --depth;
      if (depth == 0 && i < text.length - 1) { enclosing = false; break; }
    }
    if (!(enclosing && depth == 0)) break;
    text = [text substringWithRange:NSMakeRange(1, text.length - 2)];
  }
  return text;
}

// normalize_text(text, preserve_tags=True) followed by str.strip(), as the transcript
// the model is conditioned on. Complete [descriptions] and <tags> are kept verbatim.
inline NSString *NormalizeText(NSString *source) {
  unichar markerCode = 0xE000;
  while ([source rangeOfString:[NSString stringWithCharacters:&markerCode length:1]].location !=
         NSNotFound) {
    ++markerCode;
  }
  NSString *marker = [NSString stringWithCharacters:&markerCode length:1];
  NSRegularExpression *tagPattern = [NSRegularExpression
    regularExpressionWithPattern:@"\\[[^\\[\\]]*\\]|<[^<>]*>" options:0 error:nil];
  NSMutableArray<NSString *> *tags = [NSMutableArray array];
  NSMutableString *text = [NSMutableString string];
  NSUInteger cursor = 0;
  for (NSTextCheckingResult *match in [tagPattern matchesInString:source options:0
         range:NSMakeRange(0, source.length)]) {
    [text appendString:[source substringWithRange:NSMakeRange(cursor, match.range.location - cursor)]];
    [text appendFormat:@"%@%lu%@", marker, (unsigned long)tags.count, marker];
    [tags addObject:[source substringWithRange:match.range]];
    cursor = NSMaxRange(match.range);
  }
  [text appendString:[source substringFromIndex:cursor]];

  NSString *result = text;
  for (NSArray<NSString *> *pair in @[@[@"\t", @" "], @[@"\\[n\\]", @""], @[@"[n]", @""],
                                      @[@"　", @" "], @[@"？", @"?"], @[@"！", @"!"],
                                      @[@"♥", @"♡"], @[@"●", @"○"], @[@"◯", @"○"],
                                      @[@"〇", @"○"]]) {
    result = [result stringByReplacingOccurrencesOfString:pair[0] withString:pair[1]];
  }
  result = ReplaceAll(result, @"[▼♀♂《》≪≫①②③④⑤⑥]", @"");
  result = ReplaceAll(result, @"[\\x{02d7}\\x{2010}-\\x{2012}\\x{2043}\\x{2212}]", @"-");
  result = ReplaceAll(result, @"[\\x{2015}\\x{2e3a}\\x{2e3b}]", @"—");
  result = ReplaceAll(result, @"[\\x{23af}\\x{23e4}\\x{2500}\\x{2501}]", @"");
  result = ReplaceAll(result, @"[\\x{ff5e}\\x{301C}]", @"ー");
  result = ReplaceAll(result, @"…{3,}", @"……");
  result = StripOuterBrackets(result);
  result = [result precomposedStringWithCompatibilityMapping];  // NFKC
  result = [result stringByReplacingOccurrencesOfString:@"..." withString:@"…"];
  result = [result stringByReplacingOccurrencesOfString:@".." withString:@"…"];
  for (NSUInteger index = 0; index < tags.count; ++index) {
    NSString *placeholder = [NSString stringWithFormat:@"%@%lu%@", marker, (unsigned long)index, marker];
    result = [result stringByReplacingOccurrencesOfString:placeholder withString:tags[index]];
  }
  // Python str.strip() removes Unicode whitespace.
  return [result stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
}

// Bracket flags of the duration predictor (duration_units.BRACKET_*).
constexpr int kBracketOpen = 1, kBracketCloseFirst = 2, kBracketInsideAfter = 4,
              kBracketSelfClosed = 8;

struct DurationLayout {
  std::vector<float> silent;  // (T)
  std::vector<float> scope;   // (T, T): row i sums the opening tags enclosing token i
  std::vector<float> pool;    // (T, T): row of a unit's first token averages its members
  std::vector<float> start;   // (T)
  int silentCount = 0, scopeLinks = 0, units = 0;
};

inline DurationLayout BuildDurationLayout(const std::vector<int64_t> &ids,
                                          const std::vector<int8_t> &bracketCodes,
                                          const std::vector<std::pair<int64_t, int64_t>> &scopePairs) {
  const int64_t n = static_cast<int64_t>(ids.size());
  DurationLayout layout;
  layout.silent.assign(n, 0.f);
  layout.scope.assign(n * n, 0.f);
  layout.pool.assign(n * n, 0.f);
  layout.start.assign(n, 0.f);
  if (n == 0) return layout;
  std::vector<bool> silent(n, false), member(n, false), start(n, false);

  if (!bracketCodes.empty()) {
    const int64_t last = static_cast<int64_t>(bracketCodes.size()) - 1;
    std::vector<int> code(n);
    for (int64_t i = 0; i < n; ++i) {
      code[i] = static_cast<uint8_t>(bracketCodes[std::clamp<int64_t>(ids[i], 0, last)]);
    }
    auto has = [&](int64_t i) { return code[i] != 0; };
    auto flag = [&](int64_t i, int bit) { return (code[i] & bit) != 0; };
    // Last bracket token at or before each position, and the first one strictly after.
    std::vector<int64_t> lastBracket(n), nextBracket(n), lastOpen(n);
    for (int64_t i = 0, seen = -1, open = -1; i < n; ++i) {
      if (has(i)) seen = i;
      if (flag(i, kBracketOpen)) open = i;
      lastBracket[i] = seen;
      lastOpen[i] = open;
    }
    for (int64_t i = n - 1, seen = n; i >= 0; --i) {
      nextBracket[i] = seen;
      if (has(i)) seen = i;
    }
    std::vector<bool> closedAtOpen(n, false);
    for (int64_t i = 0; i < n; ++i) {
      if (!flag(i, kBracketOpen)) continue;
      const bool nextCloses = nextBracket[i] < n && flag(nextBracket[i], kBracketCloseFirst);
      closedAtOpen[i] = flag(i, kBracketInsideAfter) ? nextCloses : flag(i, kBracketSelfClosed);
    }
    for (int64_t i = 0; i < n; ++i) {
      const bool insideBefore = i > 0 && lastBracket[i - 1] >= 0 &&
        flag(lastBracket[i - 1], kBracketInsideAfter);
      const bool unitClosed = lastOpen[i] >= 0 && closedAtOpen[lastOpen[i]];
      member[i] = (insideBefore || flag(i, kBracketOpen)) && unitClosed;
      start[i] = member[i] && flag(i, kBracketOpen);
      if (member[i]) silent[i] = true;
    }
  }

  for (const auto &pair : scopePairs) {
    std::vector<int64_t> depth(n);
    std::vector<bool> isOpen(n), isClose(n);
    int64_t raw = 0, runningMin = 0, levels = 0;
    for (int64_t i = 0; i < n; ++i) {
      isOpen[i] = ids[i] == pair.first;
      isClose[i] = ids[i] == pair.second;
      if (isOpen[i] || isClose[i]) silent[i] = true;
      raw += (isOpen[i] ? 1 : 0) - (isClose[i] ? 1 : 0);
      runningMin = i == 0 ? raw : std::min(runningMin, raw);
      depth[i] = raw - std::min<int64_t>(runningMin, 0);
      levels = std::max(levels, depth[i]);
    }
    std::vector<int64_t> source(n, -1);
    for (int64_t level = 1; level <= levels; ++level) {
      for (int64_t i = 0, lastAtLevel = -1; i < n; ++i) {
        if (isOpen[i] && depth[i] == level) lastAtLevel = i;
        const bool inside = depth[i] > 0 && !isOpen[i] && !isClose[i];
        if (inside && depth[i] == level && lastAtLevel >= 0) source[i] = lastAtLevel;
      }
    }
    for (int64_t i = 0; i < n; ++i) {
      if (source[i] >= 0) {
        layout.scope[i * n + source[i]] += 1.f;
        ++layout.scopeLinks;
      }
    }
  }

  // Units are numbered in order of their first token; a unit's row averages its members.
  {
    std::vector<std::vector<int64_t>> members(std::count(start.begin(), start.end(), true));
    for (int64_t i = 0, unit = -1; i < n; ++i) {
      if (start[i]) ++unit;
      if (member[i] && unit >= 0) members[unit].push_back(i);
    }
    for (size_t u = 0; u < members.size(); ++u) {
      const int64_t first = members[u].front();
      for (int64_t m : members[u]) layout.pool[first * n + m] = 1.f / members[u].size();
      layout.start[first] = 1.f;
    }
    layout.units = static_cast<int>(members.size());
  }
  for (int64_t i = 0; i < n; ++i) {
    layout.silent[i] = silent[i] ? 1.f : 0.f;
    layout.silentCount += silent[i] ? 1 : 0;
  }
  return layout;
}

// Integrated loudness (ITU-R BS.1770-4) of 48 kHz mono audio, as audiotools
// AudioSignal.loudness() computes it: K-weighting IIR filters, 400 ms blocks with 75%
// overlap (the end zero-padded to whole blocks), absolute -70 LUFS and relative -10 LU
// gates, and a floor of -70 LUFS. Signals shorter than 0.5 s are zero-padded first.
inline double IntegratedLoudness48k(const std::vector<float> &samples) {
  constexpr int rate = 48000;
  std::vector<double> data(samples.begin(), samples.end());
  if (data.size() < rate / 2) data.resize(rate / 2, 0.0);
  // pyloudnorm K-weighting at 48 kHz: high shelf, then high pass (passband gain 1).
  const double filters[2][2][3] = {
    {{1.5351828863637502, -2.691804030199196, 1.198426263333146},
     {1.0, -1.6906995865986896, 0.7325047060963897}},
    {{0.9950442970178917, -1.9900885940357833, 0.9950442970178917},
     {1.0, -1.990076284018423, 0.9901009040531438}}};
  for (const auto &filter : filters) {
    const double *b = filter[0], *a = filter[1];
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (double &value : data) {
      const double y = b[0] * value + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
      x2 = x1; x1 = value; y2 = y1; y1 = y;
      value = y;
    }
  }
  const size_t kernel = static_cast<size_t>(0.4 * rate), stride = kernel / 4;
  const size_t length = std::max(data.size(), kernel);
  const size_t frames = (length - kernel + stride - 1) / stride + 1;
  data.resize((frames - 1) * stride + kernel, 0.0);
  std::vector<double> z(frames), l(frames);
  for (size_t f = 0; f < frames; ++f) {
    double sum = 0;
    for (size_t i = f * stride; i < f * stride + kernel; ++i) sum += data[i] * data[i];
    z[f] = sum / kernel;
    l[f] = -0.691 + 10.0 * std::log10(z[f]);
  }
  auto gatedMean = [&](double threshold) {
    double sum = 0;
    size_t count = 0;
    for (size_t f = 0; f < frames; ++f) {
      if (l[f] > -70.0 && l[f] > threshold) { sum += z[f]; ++count; }
    }
    return count ? sum / count : 0.0;  // NaN (no block) becomes 0, as upstream
  };
  const double relative = -0.691 + 10.0 * std::log10(gatedMean(-70.0)) - 10.0;
  const double loudness = -0.691 + 10.0 * std::log10(gatedMean(relative));
  return std::isfinite(loudness) ? std::max(loudness, -70.0) : -70.0;
}

}  // namespace irodori_v5
