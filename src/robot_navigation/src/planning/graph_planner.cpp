#include "robot_navigation/planning/graph_planner.hpp"

#include <queue>
#include <vector>
#include <functional>
#include <cmath>
#include <algorithm>

namespace robot_navigation
{
	// explictly reconstruct the path
	bool GraphPlanner::findPath(const TopologicalGraph& graph, int start_node, int goal_node, PlannedPath& path) const {
		if (graph.getNode(goal_node) == nullptr) return false; // nodes are not initialised!
		if (!dijkstra(graph, start_node) return false
		
		int count = 0;
		path.node_count = 0;
		int current = goal_node;
		while (current != 1) {
			if (count >= MAX_NODES) return false;
			path.node_ids[count] = current;
			
			if (current == start_node) break;
			count++;
			current = prev[current];
		}
		
		if (count == 0 || path.node_ids[count-1] != start_node) {
			path.node_count = 0;
			return false;
		}
		
		for (int i = 0; i<count; i++) {
			std::swap(path.node_ids[i], path.node_ids[count-1-i]);
		}
		path.node_count = count;
		return true;
	}
    
    // calculate distance from current node to all nodes
	bool GraphPlanner::calculateDistances(const TopologicalGraph& graph, int start_node, std::array<float, MAX_NODES>& output_distances) const {
		if (!dijkstra(graph, start_node) return false // an error occured
		
		output_distances = dist;
		return true;
	}
	
	int GraphPlanner::select_frontier(const TopologicalGraph& graph, const int start_node, const float goal_x, const float goal_y) const {
		if (!dijkstra(graph, start_node) return false // an error occured
		
		const std::size_t node_count = graph.getNodeCount;
		int curr_node = -1;
		float curr_cost = -INF;
		
		for (std::size_t i = 0; i<node_count; i++) {
			const Node* current_node = graph.getNode(static_cast<std::size_t>(i));
			float front_dist = current_node->frontier_distance;
			
			float x = current_node->node_info.pose.x;
			float y = current_node->node_info.pose.y;
			
			float f_to_goal = std::sqrtf( (x-goal_x)*(x-goal_x) + (y-goal_y)*(y-goal_y) )// frontier to goal
			
			float heuristic_value = alpha*front_dist - beta*dist[i] - gamma*f_to_goal;
			
			if (heuristic_value > curr_cost) {
				curr_node = i;
				curr_cost = heuristic_value;
			}
		}
		return curr_node;
	}
	
	bool GraphPlanner::dijkstra(const TopologicalGraph& graph, int start_node) const {
		
		const std::size_t node_count = graph.getNodeCount();
		if (graph.getNode(start_node) == nullptr) return false; // nodes are not initialised!
		
		dist.fill(INF);
		prev.fill(-1);
		visited.fill(false);
		
		std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>> > pq; // ARDUINO CHANGE IT PLS
		distances[start_node] = 0.0f;
		pq.push({0.0f, start_node});
		
		while (!pq.empty) {
			const float current_dist = pq.top().first;
			const int current_id = pq.top().second;
			
			if (current_dist > dist[current_id])
				continue;

			if (visited[current_id])
				continue;
				
			visited[current_id] = true;
			const Node* current_node = graph.getNode(current_id);
			
			for (std::size_t i=0; i<current_node->neighbor_count; i++) {
				const int neighbor_id = current_node->neighbors[i];
				const float edge_cost = current_node->costs[i];
				
				if (graph.getNode(neighbor_id) == nullptr) return false;
				
				if (visited[neighbor_id]) continue;
				const float new_dist = current_dist + edge_cost;
				if (new_dist < dist[neighbor_id]) {
					dist[neighbor_id] = new_dist;
					prev[neighbor_id] = current_id;
				}
			}
		}
		
		return true;
	}
	
}

