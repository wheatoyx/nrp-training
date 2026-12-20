
#pragma once

#include "robot_navigation/core/types.hpp"

namespace robot_navigation
{

struct Node
{
    int id = -1;

    float x = 0.0f;
    float y = 0.0f;

    PlaceType type = PlaceType::UNKNOWN;

    FFTFingerprint fingerprint{};

    std::array<int, MAX_NEIGHBORS> neighbors{};

    std::size_t neighbor_count = 0;
};

struct Edge
{
    int from = -1;
    int to = -1;

    float cost = 0.0f;
};

class TopologicalGraph
{
public:
    bool addNode(const PlaceObservation& observation);

    bool addEdge(
        int from,
        int to,
        float cost
    );

    Node* getNode(int id);

    const Node* getNode(int id) const;

    const Edge* getEdge(std::size_t index) const;

    std::size_t getNodeCount() const;

    std::size_t getEdgeCount() const;

private:
    std::array<Node, MAX_NODES> nodes{};

    std::array<Edge, MAX_EDGES> edges{};

    std::size_t node_count = 0;

    std::size_t edge_count = 0;
};

}
