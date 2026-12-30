#pragma once
// Synchronous, in-memory callback dispatcher only. No ROS context or DDS.
#include <rmw/rmw.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <typeindex>
#include <vector>
#include <stdexcept>

extern "C" const char* rmw_get_implementation_identifier() { return "test_only_memory"; }
#define RCLCPP_ERROR_THROTTLE(...) do {} while (false)
#define RCLCPP_WARN_THROTTLE(...) do {} while (false)

namespace rclcpp {
using Gid = std::array<uint8_t, RMW_GID_STORAGE_SIZE>;
struct Endpoint {
    Gid id{};
    std::string node_name() const { return "test_only"; }
    std::string node_namespace() const { return "/mock034"; }
    Gid endpoint_gid() const { return id; }
};
struct MessageInfo {
    rmw_message_info_t data{};
    const rmw_message_info_t& get_rmw_message_info() const { return data; }
};
struct QoS {
    explicit QoS(int) {}
    QoS& best_effort() { return *this; }
};
template<class T> struct Subscription {
    using SharedPtr = std::shared_ptr<Subscription>;
};
struct Node {
    using SharedPtr = std::shared_ptr<Node>;
    using Dispatch = std::function<void(std::shared_ptr<const void>, const MessageInfo&)>;
    struct Topic { Endpoint owner; std::type_index type; Dispatch send; };
    std::map<std::string, Topic> topics;
    std::size_t count_publishers(const std::string& topic) const { return topics.count(topic); }
    std::vector<Endpoint> get_publishers_info_by_topic(const std::string& topic) const {
        return {topics.at(topic).owner};
    }
    template<class T, class Callback>
    auto create_subscription(const std::string& name, QoS, Callback callback) {
        Endpoint writer;
        writer.id[0] = static_cast<uint8_t>(topics.size() + 1);
        Topic t{writer, typeid(T), [callback](std::shared_ptr<const void> msg, const MessageInfo& meta){
            callback(std::static_pointer_cast<const T>(msg), meta);
        }};
        if (!topics.emplace(name, t).second) throw std::runtime_error("Duplicate topic");
        return std::make_shared<Subscription<T>>();
    }
    template<class T, class Value>
    void inject(const std::string& name, Value value,
                int age_ms = 0, bool wrong_writer = false) {
        const auto& t = topics.at(name);
        if (t.type != typeid(T)) throw std::runtime_error("Wrong message type");
        MessageInfo meta;
        std::copy(t.owner.id.begin(), t.owner.id.end(), meta.data.publisher_gid.data);
        if (wrong_writer) meta.data.publisher_gid.data[0] ^= 0xff;
        using namespace std::chrono;
        meta.data.source_timestamp = duration_cast<nanoseconds>(
            system_clock::now().time_since_epoch() - milliseconds(age_ms)).count();
        auto m = std::make_shared<T>();
        m->data = value;
        t.send(m, meta);
    }
};
}  // namespace rclcpp
