#include <gtest/gtest.h>
#include "rules/alert/alert_rule_factory.h"
#include "ai_stream/core/detection_semantics.h"

namespace {
using namespace ai_stream::rules;
using Packet = ai_stream::core::InferenceResultPacket;
using Box = Packet::BBox;
using Json = nlohmann::json;
using Status = AlertStatus;

Box box(std::string name, int id, float x = 20, float y = 20, float w = 100, float h = 160) {
    Box b(x, y, w, h, 0.95f, 0, name);
    b.track_id = id;
    return b;
}

AlertRulePtr makeRule(const std::string& type, Json cfg = Json::object()) {
    auto rule = AlertRuleFactory::instance().create(type);
    if (!rule) throw std::runtime_error(type);
    if (!cfg.contains("alert_duration_ms")) cfg["alert_duration_ms"] = 0;
    if (!rule->initialize(cfg)) throw std::runtime_error(type);
    return rule;
}

std::vector<AlertEvent> feed(const AlertRulePtr& rule, int64_t ms, std::vector<Box> boxes,
                             std::string action = "", bool unknown = false) {
    auto packet = std::make_shared<Packet>();
    packet->timestamp_ms = ms;
    packet->frame_id = ms/100;
    packet->detections = std::move(boxes);
    packet->human_unobserved = unknown;
    if (action == "child") packet->relations.push_back({3, 4, "child", "beside", "wall", .9f, ms});
    else if (!action.empty()) packet->action_results.push_back({3, action, .9f, ms});
    AlertResult result{};
    EXPECT_EQ(rule->process(packet, result), RuleStatus::RULE_STATUS_OK);
    return result.alert_events;
}

Json zone() {
    return Json::parse(R"({"rule_zones":[[[0,0],[300,0],[300,240],[0,240]]]})");
}

TEST(AlertSemantics, BodyStatesArePeopleAndLoiterContinuously) {
    auto dwell = makeRule("person_loitering", {{"loiter_duration_ms", 3000}});
    for (int t = 0; t <= 3000; t += 100) {
        auto person = box(t < 300 ? "person" : "sleeping", 1);
        EXPECT_EQ(feed(dwell, t, {person}).size(), t == 3000 ? 1u : 0u);
    }
    for (auto label : {"person", "down", "fall_down", "sleeping"}) {
        auto person = box(label, 1);
        EXPECT_EQ(feed(makeRule("person_intrusion"), 0, {person}).size(), 1u);
        auto group = makeRule("human_gathering", {{"gathering_thresh", {2}}});
        EXPECT_EQ(feed(group, 0, {person, box("person", 2, 170)}).size(), 1u);
    }
}

TEST(AlertSemantics, LoiteringCustomTargetUsesCanonicalAlias) {
    auto down_target = makeRule("person_loitering",
        {{"target_class", "down"}, {"loiter_duration_ms", 1000}});
    EXPECT_TRUE(feed(down_target, 0, {box("fall_down", 1)}).empty());
    EXPECT_EQ(feed(down_target, 1000, {box("fall_down", 1)}).size(), 1u);

    auto fall_down_target = makeRule("person_loitering",
        {{"target_class", "fall_down"}, {"loiter_duration_ms", 1000}});
    EXPECT_TRUE(feed(fall_down_target, 0, {box("down", 2)}).empty());
    EXPECT_EQ(feed(fall_down_target, 1000, {box("down", 2)}).size(), 1u);
}

TEST(AlertSemantics, ConfirmationDisappearanceAndReplacement) {
    auto rule = makeRule("person_intrusion", {{"max_disappear_count", 1}, {"alert_duration_ms", 100}});
    auto p = box("person", 1);
    EXPECT_TRUE(feed(rule, 0, {p}).empty());
    auto start = feed(rule, 100, {p});
    ASSERT_EQ(start.size(), 1u);
    EXPECT_EQ(start.front().status, Status::ALERT_STATUS_OCCUR);
    EXPECT_FALSE(start.front().alert_id.empty());
    EXPECT_EQ(feed(rule, 200, {p}).at(0).status, Status::ALERT_STATUS_LAST);
    auto end = feed(rule, 300, {});
    EXPECT_EQ(end.at(0).status, Status::ALERT_STATUS_END);
    EXPECT_EQ(end.at(0).alert_id, start.front().alert_id);
    EXPECT_TRUE(feed(rule, 400, {}).empty());

    auto instant = makeRule("person_intrusion");
    auto a = feed(instant, 0, {p});
    auto b = feed(instant, 100, {box("person", 2)});
    ASSERT_EQ(b.size(), 2u);
    EXPECT_EQ(b[0].status, Status::ALERT_STATUS_END);
    EXPECT_EQ(b[1].status, Status::ALERT_STATUS_OCCUR);
    EXPECT_NE(a.at(0).alert_id, b[1].alert_id);
}

TEST(AlertSemantics, InvalidConfigDoesNotBecomeGlobal) {
    EXPECT_THROW(makeRule("person_intrusion", Json::parse(R"({"rule_zones":[[[0,0],[10,10]]]})")), std::runtime_error);
    EXPECT_THROW(makeRule("human_gathering", {{"gathering_thresh", {0}}}), std::runtime_error);
}

TEST(AlertSemantics, FixedStationDistinguishesEmptySleepAndUnknown) {
    auto absence = makeRule("absence", zone());
    auto sleep = makeRule("sleep_on_duty", zone());
    for (int t = 0; t <= 3000; t += 100) {
        auto p = box(t == 0 ? "person" : "sleeping", 1);
        EXPECT_TRUE(feed(absence, t, {p}).empty());
        auto events = feed(sleep, t, {p});
        if (t == 2100) EXPECT_EQ(events.at(0).object_ids, std::vector<int>{1});
    }
    EXPECT_TRUE(feed(absence, 3500, {box("down", 1)}).empty());
    EXPECT_TRUE(feed(absence, 6000, {}, "", true).empty());
    EXPECT_TRUE(feed(absence, 9000, {}).empty());
    EXPECT_EQ(feed(absence, 11000, {}).size(), 1u);
}

TEST(AlertSemantics, LearnedStationSurvivesTrackExpiry) {
    auto rule = makeRule("absence", {{"absent_duration_ms", 12000}});
    for (int t = 0; t <= 5500; t += 100) feed(rule, t, {box("person", 1)});
    EXPECT_TRUE(feed(rule, 5600, {}).empty());
    EXPECT_EQ(feed(rule, 17600, {}).size(), 1u);
    rule->reset();
    EXPECT_TRUE(feed(rule, 18000, {}).empty());
    EXPECT_TRUE(feed(rule, 31000, {}).empty());
}

TEST(AlertSemantics, DownAliasesSleepAndTimeout) {
    for (auto label : {"fall_down","down"}) {
        auto down = box(label, 1);
        EXPECT_EQ(feed(makeRule("fall_down"), 0, {down}).size(), 1u);
        auto rule = makeRule("falling");
        feed(rule, 0, {box("person", 1)});
        feed(rule, 100, {down});
        EXPECT_EQ(feed(rule, 1100, {down}).size(), 1u);
        rule->reset();
        feed(rule, 0, {box("person", 1)});
        feed(rule, 100, {down});
        feed(rule, 200, {box("sleeping", 1)});
        EXPECT_TRUE(feed(rule, 1500, {down}).empty());
        feed(rule, 2000, {box("person", 1)});
        feed(rule, 10000, {down});
        EXPECT_TRUE(feed(rule, 12000, {down}).empty());
    }
}

TEST(AlertSemantics, UniqueOwnershipAndHelmetAsHead) {
    auto a = box("person", 1), b = box("person", 2, 70);
    auto h = box("head", 3, 30, 25, 40, 50), k = box("helmet", 4, 130, 25, 40, 50);
    auto phone = box("phone", 5, 140, 35, 10, 20);
    auto overlap = box("helmet", 6, 75, 25, 35, 50);
    auto shared = box("phone", 7, 85, 45, 10, 20);
    auto ids = feed(makeRule("phone_call"), 0, {a,b,overlap,shared}).at(0).object_ids;
    EXPECT_EQ(ids.size(), 1u);
    EXPECT_EQ(feed(makeRule("phone_call"), 0, {a,b,h,k,phone}).at(0).object_ids, std::vector<int>{2});
    EXPECT_EQ(feed(makeRule("missing_helmet"), 0, {a,b,h,k}).at(0).object_ids, std::vector<int>{1});
    EXPECT_TRUE(feed(makeRule("missing_helmet"), 0, {a,h,box("helmet", 4, 30,25,40,50)}).empty());
    EXPECT_TRUE(feed(makeRule("missing_helmet"), 0, {a}).empty());
    auto belt = box("safety_belt", 8, 80, 100, 30, 30);
    EXPECT_EQ(feed(makeRule("missing_safety_belt"), 0, {a,b,h,k,belt}).at(0).object_ids.size(), 1u);
    auto uniform = box("uniform", 9, 20, 65, 100, 90);
    EXPECT_TRUE(feed(makeRule("missing_work_clothes"), 0, {a,h,uniform}).empty());
    auto smoke = feed(makeRule("smoking"), 0, {a,b,h,k,box("smoking",10,40,45,10,20),
                                               box("smoking",11,140,45,10,20)});
    EXPECT_EQ(smoke.at(0).object_ids, (std::vector<int>{1,2}));
}

TEST(AlertSemantics, LocalActionsCannotUseBystanders) {
    auto cfg = zone();
    cfg["action_recongnition_mode"] = "model";
    auto people = std::vector<Box>{box("person",1),box("person",2,170),box("person",3,410)};
    for (auto type : {"climbing", "fighting"})
        EXPECT_TRUE(feed(makeRule(type, cfg), 0, people, type).empty());
    auto rising = makeRule("rising", cfg);
    for (int i = 0; i < 90; ++i)
        EXPECT_TRUE(feed(rising, i*100, {people[0],box("person",3,450,850-i*8)}).empty());
    EXPECT_EQ(rising->getType(), AlertType::RISING);
    auto child = makeRule("child_near_boundary", cfg);
    EXPECT_TRUE(feed(child, 0, {box("child",3,410),box("wall",4,510)}, "child").empty());
    EXPECT_EQ(feed(child, 100, {box("child",3),box("wall",4,120)}, "child").size(), 1u);
    cfg["geometric_fallback"] = true;
    EXPECT_EQ(feed(makeRule("child_near_boundary", cfg), 0, {box("child",3),box("wall",4,120)}).size(), 1u);
}
} // namespace

TEST(AlertSemantics, OutageDoesNotCountTowardAbsence) {
    auto rule = makeRule("absence", zone());
    EXPECT_TRUE(feed(rule, 0, {}).empty());
    EXPECT_TRUE(feed(rule, 500, {}, "", true).empty());
    EXPECT_TRUE(feed(rule, 12000, {}).empty());
    EXPECT_EQ(feed(rule, 13500, {}).size(), 1u);
}

TEST(AlertSemantics, LoiteringOutageDoesNotAdvanceDwellTime) {
    auto send = [](const AlertRulePtr& rule, int64_t ms,
                   std::vector<Box> boxes, bool failed = false) {
        auto packet = std::make_shared<Packet>();
        packet->timestamp_ms = ms;
        packet->detections = std::move(boxes);
        packet->inference_failed = failed;
        AlertResult result{};
        EXPECT_EQ(rule->process(packet, result), RuleStatus::RULE_STATUS_OK);
        return result.alert_events;
    };

    auto skipped = makeRule("person_loitering",
        {{"loiter_duration_ms", 1000}, {"leave_grace_ms", 3000}});
    EXPECT_TRUE(send(skipped, 0, {box("person", 1)}).empty());
    EXPECT_TRUE(send(skipped, 500, {}, true).empty());
    EXPECT_TRUE(send(skipped, 3000, {box("person", 1)}).empty());
    EXPECT_EQ(send(skipped, 3500, {box("person", 1)}).size(), 1u);

    auto expired = makeRule("person_loitering",
        {{"loiter_duration_ms", 1000}, {"leave_grace_ms", 3000}});
    EXPECT_TRUE(send(expired, 0, {box("person", 1)}).empty());
    EXPECT_TRUE(send(expired, 500, {}, true).empty());
    EXPECT_TRUE(send(expired, 4000, {box("person", 1)}).empty());
    EXPECT_TRUE(send(expired, 4500, {box("person", 1)}).empty());
    EXPECT_EQ(send(expired, 5000, {box("person", 1)}).size(), 1u);
}

TEST(AlertSemantics, FallingOutageDoesNotAdvanceConfirmation) {
    auto send = [](const AlertRulePtr& rule, int64_t ms,
                   std::vector<Box> boxes, bool failed = false,
                   bool unobserved = false) {
        auto packet = std::make_shared<Packet>();
        packet->timestamp_ms = ms;
        packet->detections = std::move(boxes);
        packet->inference_failed = failed;
        packet->human_unobserved = unobserved;
        AlertResult result{};
        EXPECT_EQ(rule->process(packet, result), RuleStatus::RULE_STATUS_OK);
        return result.alert_events;
    };

    auto recovered = makeRule("falling", {
        {"down_confirm_ms", 1000},
        {"track_timeout_ms", 5000},
        {"alert_duration_ms", 0},
    });
    EXPECT_TRUE(send(recovered, 0, {box("person", 4)}).empty());
    EXPECT_TRUE(send(recovered, 100, {box("down", 4)}).empty());
    EXPECT_TRUE(send(recovered, 200, {}, false, true).empty());
    EXPECT_TRUE(send(recovered, 5000, {box("down", 4)}).empty());
    auto alert = send(recovered, 5900, {box("down", 4)});
    ASSERT_EQ(alert.size(), 1u);
    EXPECT_EQ(alert.front().object_ids, std::vector<int>{4});

    auto timedOut = makeRule("falling", {
        {"down_confirm_ms", 1000},
        {"track_timeout_ms", 5000},
        {"alert_duration_ms", 0},
    });
    EXPECT_TRUE(send(timedOut, 0, {box("person", 4)}).empty());
    EXPECT_TRUE(send(timedOut, 100, {box("down", 4)}).empty());
    EXPECT_TRUE(send(timedOut, 200, {}, true).empty());
    EXPECT_TRUE(send(timedOut, 6000, {box("down", 4)}).empty());
    EXPECT_TRUE(send(timedOut, 7000, {box("down", 4)}).empty());
}
