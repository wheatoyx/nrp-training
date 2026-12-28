#pragma once
#include "robot_navigation/core/types.hpp"

namespace robot_navigation
{
	
class DisjointSet
{
public:
    int find(int x);
    bool unite(int a, int b);

private:
    std::array<Node, MAX_NODES> parents{};
    std::array<Node, MAX_NODES> size{};
    mutable bool initialised = false;
    
    void initiate();
};

}
