// SPDX-License-Identifier: GPL-3.0-or-later
#include "DynVOFrontend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dynvo {
namespace {
thread_local FrameScope* active_frame = nullptr;
}

FrameScope::FrameScope(const cv::Mat& mask, int minimum, int restart_minimum, FrameStats& stats)
    : mask_(mask), minimum_(minimum), restart_minimum_(restart_minimum),
      stats_(stats), previous_(active_frame) {
    active_frame = this;
}

FrameScope::~FrameScope() {
    active_frame = previous_;
}

void RecordRestart() {
    if (active_frame)
        ++active_frame->stats_.restarts;
}

void SelectFeatures(std::vector<cv::KeyPoint>& keys, cv::Mat& descriptors) {
    if (!active_frame)
        return;

    auto& frame = *active_frame;
    auto& stats = frame.stats_;
    stats.extracted = static_cast<int>(keys.size());
    stats.retained = stats.extracted;
    if (frame.mask_.empty())
        return;

    if (descriptors.rows != stats.extracted)
        throw std::runtime_error("ORB keypoint and descriptor counts differ");

    std::vector<int> selected;
    selected.reserve(keys.size());
    for (int i = 0; i < stats.extracted; ++i) {
        const auto point = keys[i].pt;
        if (std::isfinite(point.x) && std::isfinite(point.y)
            && point.x >= 0 && point.x < frame.mask_.cols
            && point.y >= 0 && point.y < frame.mask_.rows
            && frame.mask_.at<unsigned char>(static_cast<int>(point.y), static_cast<int>(point.x))) {
            selected.push_back(i);
        }
    }
    if (selected.size() == keys.size())
        return;
    const int minimum = stats.restarts ? frame.restart_minimum_ : frame.minimum_;
    if (static_cast<int>(selected.size()) < std::min(minimum, stats.extracted)) {
        stats.feature_fallback = true;
        return;
    }

    cv::Mat kept(static_cast<int>(selected.size()), descriptors.cols, descriptors.type());
    for (int j = 0; j < kept.rows; ++j) {
        const int i = selected[j];
        keys[j] = keys[i];
        descriptors.row(i).copyTo(kept.row(j));
    }
    keys.resize(selected.size());
    descriptors = kept;
    stats.retained = kept.rows;
}

}  // namespace dynvo
