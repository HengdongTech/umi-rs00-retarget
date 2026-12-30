// Offline exercise of the project's stock SkyeHand callbacks and GripperControl
// with the SDK fake PTY firmware. No device discovery or ROS initialization.
#include "skye_hand.hpp"
#include "fake_follower.hpp"
#include <fstream>
#include <sstream>
using namespace std::chrono_literals;
namespace sim = taccap_test;
namespace sdk = xense::taccap;
using Control = fsensors::GripperControl;
using Node = rclcpp::Node;
const std::string root = "/mock034";
const std::string stem = root + "/control/";

struct Side {
    // The two PTYs are created inside this process, never accepted from callers.
    sim::Pty pty;
    std::unique_ptr<sim::FakeFollower> fw;
    std::mutex mutex;
    std::optional<sdk::MotorStatusSample> latest;
    unsigned enables = 0, at_enable = 0;
    std::unique_ptr<sdk::FollowerGripper> device;
    std::unique_ptr<Control> ctl;
    std::unique_ptr<fsensors::SkyeHand> hand;
    Node::SharedPtr node;
    std::string id;

    Side(Node::SharedPtr n, std::string suffix) : node(n), id(suffix) {
        if (pty.master() < 0 || pty.slave_path().find("/dev/pts/") != 0)
            throw std::runtime_error("Must be a private PTY");
        fw = std::make_unique<sim::FakeFollower>(pty, 1, 3, 1);
        fw->set_model_rs00(true);
        fw->set_model_from_flash(true);
        fw->set_sn(id=="L" ? "TCGU01A28Z0001s" : "TCGU01A28Z0002s");
        fw->set_can_id(id=="L" ? 17 : 18);
        sdk::protocol::MotorSpec rs00{};
        std::strncpy(rs00.name, "RS00", sizeof(rs00.name));
        rs00.t_max_nm = 14.f;
        rs00.rated_torque_nm = 5.f;
        rs00.stall_cont_torque_nm = 3.6f;
        fw->set_motor_spec(rs00);
        fw->set_stored_envelope(sdk::detail::recommend_envelope(rs00));
        fw->set_reverse(id=="L");
        fw->set_status(id=="L" ? -1.3f : 1.3f, 0.f, 0.f);
        device = sim::open_follower(pty);
        device->motor().on_status([this](const sdk::MotorStatusSample& sample) {
            std::lock_guard<std::mutex> lock(mutex);
            latest = sample;
        });
        device->start_streaming(50);
        if (!sim::wait_for([this] {
            std::lock_guard<std::mutex> lock(mutex); return latest.has_value();
        }, 1s)) throw std::runtime_error("No PTY telemetry");
        // As in the package's test_gripper_control.cpp, fake firmware doesn't
        // implement MotorEnable. Simulate the enable bit until a wire disable.
        ctl = std::make_unique<Control>(*device, device->position_map(), [this] {
            std::lock_guard<std::mutex> lock(mutex);
            auto s = latest;
            if (s && enables && at_enable == fw->disable_count())
                s->status |= sdk::protocol::MotorStatusBit::Enabled;
            return s;
        }, [this] { ++enables; at_enable = fw->disable_count(); });
        hand = std::make_unique<fsensors::SkyeHand>(node, *ctl, root, id);
        hand->check();
    }
    void gate(bool value, int age = 0) {
        node->inject<std_msgs::msg::Bool>(stem+"enable"+id, value, age);
    }
    void trigger(float value, int age = 0, bool rogue = false) {
        node->inject<std_msgs::msg::Float32>(stem+"gripperValue"+id, value, age, rogue);
    }
    void send(double opening) {
        gate(true);
        trigger(static_cast<float>(1.0-opening));
        hand->check();
    }
    auto state() { return ctl->call(Control::Service::Request{}); }
    void stopped() {
        const auto s = state();
        EXPECT_TRUE(s.feedback_valid);
        EXPECT_FALSE(s.motor_enabled);
        EXPECT_EQ(s.controller, "none");
        EXPECT_EQ(s.state, "idle");
        EXPECT_GT(fw->disable_count(), at_enable);
        EXPECT_EQ(fw->config_writes(), 0u);
    }
};
struct Pair034 : testing::Test {
    Node::SharedPtr node = std::make_shared<Node>();
    Side left{node, "L"}, right{node, "R"};
    void arm() {
        left.send(.8);
        right.send(.3);
        for (auto* s : {&left,&right}) {
            ASSERT_EQ(s->enables, 1u);
            ASSERT_TRUE(s->state().motor_enabled);
            EXPECT_EQ(s->state().controller, "force_position");
            EXPECT_NEAR(s->state().target_opening, 1., 1.e-5); // first target discarded
        }
    }
    void stop() {
        for (auto* s : {&left,&right}) {
            s->gate(false);
            s->hand->check();
            s->stopped();
        }
    }
};

TEST_F(Pair034, StaleOrForeignInputNeverEnables) {
    left.gate(true); left.trigger(.3f, 0, true);
    right.gate(true, 500); right.trigger(.8f);
    left.hand->check(); right.hand->check();
    left.trigger(.4f, 500); left.hand->check();
    for (auto* s : {&left,&right}) {
        EXPECT_EQ(s->enables, 0u);
        EXPECT_EQ(s->fw->submit_count(), 0u);
        EXPECT_FALSE(s->state().motor_enabled);
    }
}
TEST_F(Pair034, TriggerToRecordedTargetsThenExplicitDisable) {
    std::ifstream input("../openings_034.csv");
    std::string line;
    while (std::getline(input,line) && line.rfind("131.56,",0)!=0) {}
    ASSERT_TRUE(input.good());
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    double t, l, r;
    ASSERT_TRUE(row >> t >> l >> r);
    ASSERT_NEAR(l, .9590381384, 1e-7);
    ASSERT_NEAR(r, .0661913455, 1e-7);
    arm();
    for (int i=0; i<5; ++i) {
        left.send(l); right.send(r);
        std::this_thread::sleep_for(20ms);
    }
    EXPECT_NEAR(left.state().target_opening, l, 1e-6);
    EXPECT_NEAR(right.state().target_opening, r, 1e-6);
    EXPECT_GT(left.fw->submit_count(), 0u);
    EXPECT_GT(right.fw->submit_count(), 0u);
    std::cout << "034 target @ " << t << "s, PTY controller L/R = "
              << left.state().target_opening << " " << right.state().target_opening << '\n';
    stop();
}
TEST_F(Pair034, GateLossOnLeftAndTargetLossOnRight) {
    arm();
    left.send(.95); right.send(.1);
    const auto start = std::chrono::steady_clock::now();
    for (int i=0; i<24; ++i) {
        std::this_thread::sleep_for(20ms);
        left.trigger(.05f); right.gate(true);
        left.hand->check(); right.hand->check();
        if (!left.state().motor_enabled && !right.state().motor_enabled) break;
    }
    const auto elapsed = std::chrono::steady_clock::now()-start;
    EXPECT_GE(elapsed, 290ms);
    left.stopped(); right.stopped();
    std::cout << "Missing gate/target to both PTY disables = "
              << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms\n";
}
TEST_F(Pair034, OutOfRangeOrNaNStopsActiveSession) {
    arm();
    left.trigger(1.1f); right.trigger(NAN);
    left.hand->check(); right.hand->check();
    left.stopped(); right.stopped();
}
TEST_F(Pair034, FaultedOrFrozenTelemetryStopsDespiteFreshInput) {
    arm();
    left.fw->set_status_word(sdk::protocol::MotorStatusBit::Fault);
    right.fw->freeze_stream(true);
    for (int i=0; i<26; ++i) {
        std::this_thread::sleep_for(20ms);
        left.send(.95); right.send(.5);
    }
    EXPECT_FALSE(right.state().feedback_valid);
    EXPECT_GT(right.fw->disable_count(), 0u);
    EXPECT_GT(left.fw->disable_count(), 0u);
    right.fw->freeze_stream(false);
    ASSERT_TRUE(sim::wait_for([&]{ return right.state().feedback_valid; },500ms));
    left.stopped(); right.stopped();
    EXPECT_EQ(left.enables,1u);
    EXPECT_EQ(right.enables,1u);
}
TEST_F(Pair034, DisabledReadbackRequiredBeforeSuccessfulStop) {
    arm();
    left.fw->set_status_word(sdk::protocol::MotorStatusBit::Enabled);
    left.gate(false);
    left.hand->check();
    EXPECT_EQ(left.state().state, "stop_unconfirmed");
    left.fw->set_status_word(0);
    right.gate(false);
    right.hand->check();
    std::this_thread::sleep_for(170ms);
    left.hand->check();
    left.stopped(); right.stopped();
}
