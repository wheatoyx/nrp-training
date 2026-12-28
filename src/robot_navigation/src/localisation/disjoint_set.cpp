#pragma once
#include "robot_navigation/core/types.hpp"
#include <utility>

namespace robot_navigation
{
	
class DisjointSet
{
public:
    int find(int x) {
		if (!initialised) initiate();
		int root = x;
		while (root != par[root]) root = par[root];
		
		while (x != root) {
			int nxt = par[root];
			par[x] = root;
			x = par[nxt];
		}
	}
    
    bool unite(int a, int b) {
		if (!initialised) initiate();
		a = find(a);
		b = find(b);
		
		if (a == b) return false;
		if (sz[a] < sz[b]) swap(a, b); 
		sz[a] += sz[b];
		par[b] = a;
	}
	
	bool initiate() {
		if (initialised) return false;
		initialised = true;
		sz.fill(1);
		
		for (int i=0; i<MAX_NODES; i++) par[i] = i;
		return true;
	}

private:
    std::array<Node, MAX_NODES> par{};
    std::array<int, MAX_NODES> sz{};
    mutable bool initialised = false;
};

}
