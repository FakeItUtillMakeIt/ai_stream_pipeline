#pragma once

#include "ai_stream/core/detection_semantics.h"
#include "ai_stream/core/packet.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace ai_stream::rules {

// Indices point into this frame only. The original boxes and model names stay intact.
struct HumanTarget {
    int body;
    int head = -1; // head or helmet
    int clothes = -1;
    int belt = -1;
    int phone = -1;
    int smoking = -1;
};

struct HumanFrame {
    using Box = core::InferenceResultPacket::BBox;
    using Owners = std::unordered_map<int, int>; // child track -> body track
    std::vector<HumanTarget> people;

    static float intersection(const Box& a, const Box& b) {
        return std::max(0.f, std::min(a.x+a.w, b.x+b.w) - std::max(a.x, b.x)) *
               std::max(0.f, std::min(a.y+a.h, b.y+b.h) - std::max(a.y, b.y));
    }

    explicit HumanFrame(const std::vector<Box>& boxes, Owners* history = nullptr) {
        std::vector<int> heads, clothes, belts, phones, smoking;
        for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
            const auto& box = boxes[i];
            if (box.stale || box.w <= 0 || box.h <= 0) continue;
            const auto name = core::canonicalLabel(box.class_name);
            if (core::isHuman(name)) people.push_back({i});
            else if (core::isHead(name)) heads.push_back(i);
            else if (name == "work_clothes" || name.find("clothes") != std::string_view::npos)
                clothes.push_back(i);
            else if (name == "safety_belt") belts.push_back(i);
            else if (name == "phone") phones.push_back(i);
            else if (name == "smoking") smoking.push_back(i);
        }

        // A helmet also locates a head. Suppress duplicate observations of that
        // same physical head before matching, without cancelling a neighbour's head.
        std::stable_sort(heads.begin(), heads.end(), [&](int a, int b) {
            if (boxes[a].class_name != boxes[b].class_name)
                return boxes[a].class_name == "helmet";
            return boxes[a].confidence > boxes[b].confidence;
        });
        std::vector<int> unique;
        for (int i : heads) {
            const auto& a = boxes[i];
            if (std::none_of(unique.begin(), unique.end(), [&](int j) {
                const auto& b = boxes[j];
                return intersection(a,b) >= 0.7f * std::min(a.w*a.h, b.w*b.h);
            })) unique.push_back(i);
        }

        Owners current;
        struct Match { float score; size_t person; int child; };
        auto assign = [&](const std::vector<int>& candidates, int HumanTarget::*slot,
                          bool near_head, float min_overlap, float anchor) {
            if (candidates.empty()) return;
            std::vector<Match> matches;
            for (size_t n = 0; n < people.size(); ++n) {
                const auto& target = people[n];
                if (near_head && target.head < 0) continue;
                const auto& body = boxes[target.body];
                const auto& parent = near_head ? boxes[target.head] : body;
                for (int i : candidates) {
                    const auto& child = boxes[i];
                    const float cover = intersection(parent, child) / (child.w * child.h);
                    const float x = (child.x + child.w/2 - parent.x) / parent.w;
                    const float y = (child.y + child.h/2 - parent.y) / parent.h;
                    if (cover < min_overlap && !(x >= 0 && x <= 1 && y >= 0 && y <= 1)) continue;
                    const bool upright = body.class_name == "person";
                    if (slot == &HumanTarget::head && upright && y > 0.65f) continue;
                    const float dy = y - (upright ? anchor : 0.5f);
                    float score = cover + 0.15f * child.confidence - std::hypot(x-0.5f, dy);
                    if (history && child.track_id >= 0 && body.track_id >= 0) {
                        const auto it = history->find(child.track_id);
                        if (it != history->end() && it->second == body.track_id) score += 0.15f;
                    }
                    matches.push_back({score, n, i});
                }
            }
            std::stable_sort(matches.begin(), matches.end(),
                [](const Match& a, const Match& b) { return a.score > b.score; });
            std::vector<bool> used(boxes.size());
            for (const auto& m : matches) {
                auto& person = people[m.person];
                if (person.*slot >= 0 || used[m.child]) continue;
                person.*slot = m.child;
                used[m.child] = true;
                int child = boxes[m.child].track_id, body = boxes[person.body].track_id;
                if (history && child >= 0 && body >= 0) current[child] = body;
            }
        };
        assign(unique, &HumanTarget::head, false, 0.5f, 0.15f);
        assign(clothes, &HumanTarget::clothes, false, 0.5f, 0.5f);
        assign(belts, &HumanTarget::belt, false, 0.5f, 0.55f);
        assign(phones, &HumanTarget::phone, true, 0.25f, 0.5f);
        assign(smoking, &HumanTarget::smoking, true, 0.2f, 0.75f);
        if (history) history->swap(current);
    }
};

// Direct rule callers (including offline replay) may not have an AlertNode.
inline std::shared_ptr<const HumanFrame> humans(const core::InferenceResultPacket& packet) {
    if (packet.human_frame) return packet.human_frame;
    return std::make_shared<HumanFrame>(packet.detections);
}
} // namespace ai_stream::rules
