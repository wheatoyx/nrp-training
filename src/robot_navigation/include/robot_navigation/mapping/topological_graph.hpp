#pragma once
#include "robot_navigation/core/types.hpp"

namespace robot_navigation
{

struct Node
{
    int id = -1;

    float x = 0.0f;
    float y = 0.0f;
    float yaw = 0.0f;
    
    PlaceType type = PlaceType::UNKNOWN;

    FFTFingerprint fingerprint{};

    std::array<int, MAX_NEIGHBORS> neighbors = [] {
		std::array<int, MAX_NEIGHBORS> arr{};
		arr.fill(-1);
		return arr;
	}();
    std::array<float, MAX_NEIGHBORS> costs{};

    std::size_t neighbor_count = 0;
    
    std::array<bool, 4> unexplored_directions{};
	std::size_t unexplored_count = 0;
};

class TopologicalGraph
{
public:
    int addNode(const PlaceObservation& observation);

    bool addEdge(
        int from,
        int to,
        float cost
    );

    Node* getNode(int id);

    const Node* getNode(int id) const;
    const float getEdgeCost(int from, int to) const;

    std::size_t getNodeCount() const;
    std::size_t getEdgeCount() const;

private:
    std::array<Node, MAX_NODES> nodes{};

    std::size_t node_count = 0;
    std::size_t edge_count = 0;
};

}
