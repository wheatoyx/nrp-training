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
    
    bool calculateDistances(
		const TopologicalGraph& graph,
		int start_node,
		std::array<float, MAX_NODES>& output_distances
	) const
	
	int select_frontier(
		const TopologicalGraph& graph,
		int start_node
	) const;

private:

	bool dijkstra(
		const TopologicalGraph& graph,
		int start_node
	) const
	
    static constexpr float INF = std::numeric_limits<float>::infinity();
	mutable std::array<float, MAX_NODES> dist{};
	mutable std::array<int, MAX_NODES> prev{};
	mutable std::array<bool, MAX_NODES> visited{};
	mutable std::array<int, MAX_NODES> reversed_path{};
    mutable std::size_t reversed_count = 0;
};

}
