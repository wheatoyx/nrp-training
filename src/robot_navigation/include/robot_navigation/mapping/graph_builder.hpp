#pragma once

#include "robot_navigation/core/types.hpp"
#include "robot_navigation/mapping/topological_graph.hpp"

namespace robot_navigation
{

class GraphBuilder
{
public:
    int addPlace(
        TopologicalGraph& graph,
        const PlaceObservation& observation
    ) const;

    bool connectPlaces(
        TopologicalGraph& graph,
        int from,
        int to
    ) const;

};

}
