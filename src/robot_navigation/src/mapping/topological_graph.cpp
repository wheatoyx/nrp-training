#include "robot_navigation/mapping/topological_graph.hpp"

namespace robot_navigation 
{
	int TopologicalGraph::addNode(const PlaceObservation& observation, float frontier_distance) {
		if (node_count >= MAX_NODES) return -1;
		
		int next_id = static_cast<int>(node_count);
		
		nodes[next_id].id = next_id;
		nodes[next_id].node_info.pose.x = observation.pose.x;
		nodes[next_id].node_info.pose.y = observation.pose.y;
		nodes[next_id].node_info.pose.yaw = observation.pose.yaw;
		nodes[next_id].node_info.type = observation.type;
		nodes[next_id].node_info.fingerprint = observation.fingerprint;
		nodes[next_id].frontier_distance = frontier_distance;
		node_count++;
		
		return next_id;
    }

    bool TopologicalGraph::addEdge(int from, int to, float cost) { // adds undirected edges between nodes
		if (from < 0 || static_cast<std::size_t>(from) >= node_count) return false;
		if (to < 0 || static_cast<std::size_t>(to) >= node_count) return false;
		if (nodes[from].neighbor_count >= MAX_NEIGHBORS || nodes[to].neighbor_count >= MAX_NEIGHBORS) return false; // if exceed max neighbour
		if (edge_count >= MAX_EDGES) return false;
		if (from == to) return false;
		
		std::size_t from_NC = nodes[from].neighbor_count;
		std::size_t to_NC = nodes[to].neighbor_count;
		
		nodes[from].neighbors[from_NC] = to; // rmb count is 1-indexed, but array is 0-indexed
		nodes[from].costs[from_NC] = cost;
		nodes[from].neighbor_count++;
		
		nodes[to].neighbors[to_NC] = from;
		nodes[to].costs[to_NC] = cost;
		nodes[to].neighbor_count++;
		
		edge_count++;
		return true;
    }

    Node* TopologicalGraph::getNode(int id) {
		if (id < 0 || static_cast<std::size_t>(id) >= node_count)
			return nullptr;

		return &nodes[id];
    }

    const Node* TopologicalGraph::getNode(int id) const { // const is for graph planner to prevent accidental modification
		if (id < 0 || static_cast<std::size_t>(id) >= node_count)
			return nullptr;

		return &nodes[id];
    }

    const float TopologicalGraph::getEdgeCost(int from, int to) const { // return the edge cost because my implementation was a bit stupid
		if (from < 0 || static_cast<std::size_t>(from) >= node_count) return -1.0f;
		if (to < 0 || static_cast<std::size_t>(to) >= node_count) return -1.0f;
		
		for (std::size_t i = 0; i < nodes[from].neighbor_count; i++) {
			if (nodes[from].neighbors[i] == to)
				return nodes[from].costs[i];
		}
		return -1.0f;
    }

    std::size_t TopologicalGraph::getNodeCount() const {
		return node_count;
    }

    std::size_t TopologicalGraph::getEdgeCount() const {
		return edge_count;
    }
    
    bool correctNodePose(int matched_node_id, Pose2D& new_node_pose) {
		nodes[matched_node_id].pose = new_node_pose;
	}
}
