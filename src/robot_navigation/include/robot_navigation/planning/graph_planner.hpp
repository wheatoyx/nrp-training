#pragma once

#include "robot_navigation/core/types.hpp"
#include "robot_navigation/mapping/topological_graph.hpp"

namespace robot_navigation
{

class GraphPlanner
{
public:
    bool findPath(
        const TopologicalGraph& graph,
        int start_node,
        int goal_node,
        PlannedPath& path
    ) const;

private:
    float calculateHeuristic(
        const Node& current,
        const Node& goal
    ) const;
};

}
