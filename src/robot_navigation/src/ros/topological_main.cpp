#include "robot_navigation/navigation/topological_navigation_node.hpp"

#include <memory>
#include <rclcpp/rclcpp.hpp>

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<
        robot_navigation::TopologicalNavigationNode
    >();

    rclcpp::spin(node);

    rclcpp::shutdown();

    return 0;
}
