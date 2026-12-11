#include<bits/stdc++.h>
#include "maze_generate.h"

using namespace std;

typedef long long ll;
typedef vector<ll> vll;
typedef pair<ll, ll> pll;
typedef vector<pll> vpll;
typedef tuple<ll, ll, ll> tll; // use auto[a, b, c]

typedef priority_queue<ll, vll, greater<ll>> min_heap;
typedef priority_queue<ll> max_heap;

typedef priority_queue<pll, vpll, greater<pll>> pmin_heap;
typedef priority_queue<pll> pmax_heap;

#define f first
#define s second
#define eb emplace_back
#define ef emplace_front
#define pb pop_back
#define pf pop_front

const bool dbg = false;
const ll INF = LLONG_MAX;
const ll MOD = 1e9 + 7;

template<typename... Args>
void debug_print(const char* names, const Args&... args) {
    cout << "[" << names << "] = ";
    ((cout << args << " "), ...);  // fold works here
    cout << '\n';
}
#define debug(...) if(dbg) debug_print(#__VA_ARGS__, __VA_ARGS__)

vpll directions = { {2,0}, {-2,0}, {0,2}, {0,-2} };
ll min_x, min_y;
ll max_x, max_y;

void dfs(vector<vll> &arr, vector<vll> &visited, pll curr_coord) { // y, x
	arr[curr_coord.f][curr_coord.s] = 0;
	visited[curr_coord.f][curr_coord.s] = 1;
	static random_device rd;
	static mt19937 g(rd());

    // 3. Shuffle the vector
    shuffle(directions.begin(), directions.end(), g);
	for (auto it : directions) {
		pll new_coord;
		new_coord.f = curr_coord.f+it.f;
		new_coord.s = curr_coord.s+it.s;
		
		if (new_coord.s > max_x || new_coord.s < min_x || new_coord.f > max_y || new_coord.f < min_y) {
			continue;
		}
		
		if (visited[new_coord.f][new_coord.s]) continue;
		
		ll y_change = (new_coord.f - curr_coord.f)/2;
		ll x_change = (new_coord.s - curr_coord.s)/2;
		arr[curr_coord.f+y_change][curr_coord.s+x_change] = 0;
		
		dfs(arr, visited, new_coord);
	}
	
	
	return;
}

ll find(ll x, vll &par) {
    if (x != par[x]) par[x] = find(par[x], par);
    return par[x];
} // path compression

void unite(ll a, ll b, vll &sz, vll &par) {
    a = find(a, par);
    b = find(b, par);
    if (sz[a] < sz[b]) swap(a, b); // ensures O(logn) time complexity
    sz[a] += sz[b];
    par[b] = a;
} // union by rank

ll convert_to_num(pll coord) { // y, x
	return coord.f*n+coord.s; // y*n + x
}

struct Edge {
	pll a;
	pll b;
	pll wall;
};

void kruskal(vector<vll> &arr, vll &par, vll &sz) { // next time if choosing origin js see whether to choose odd or even also
	
	static random_device rd;
	static mt19937 g(rd());
	
	vector<Edge> edges;
	for (ll y = 0; y <= max_y; y += 2) {
		for (ll x = 0; x <= max_x; x += 2) {
			if (x + 2 <= max_x) {
				edges.push_back({{y,x}, {y,x+2}, {y,x+1}});
			}
			if (y+2 <= max_y) edges.push_back({{y,x}, {y+2,x}, {y+1,x}});
		}
	}
	shuffle(edges.begin(), edges.end(), g);
	
	while (!edges.empty()) {
		ll last_ind = edges.size()-1;
		Edge curr_edge = edges[last_ind];
		ll first_cell_num = convert_to_num(curr_edge.a);
		ll second_cell_num = convert_to_num(curr_edge.b);
		
		edges.pb();
		
		if ( find(first_cell_num, par) == find(second_cell_num, par) ) continue;
		
		pll first_cell = curr_edge.a;
		pll second_cell = curr_edge.b;
		pll in_wall = curr_edge.wall;
		
		arr[first_cell.f][first_cell.s] = 0;
		arr[second_cell.f][second_cell.s] = 0;
		arr[in_wall.f][in_wall.s] = 0;
		unite(first_cell_num, second_cell_num, sz, par);
	}
	
	return;
}

void prims(vector<vll> &arr, pll origin_coord) {
	
	static random_device rd;
	static mt19937 g(rd());	
	
	vll visited(n*n, 0); // visited cells
	vector<Edge> frontier;
	
	ll node_num = convert_to_num(origin_coord);
	visited[node_num] = 1;
	
	for (pll it : directions) { // forgive me for this cancer implementation
		pll new_coord;
		new_coord.f = origin_coord.f+it.f;
		new_coord.s = origin_coord.s+it.s;
		
		if (new_coord.s > max_x || new_coord.s < min_x || new_coord.f > max_y || new_coord.f < min_y) {
			continue;
		}
		ll y_change = (new_coord.f - origin_coord.f)/2;
		ll x_change = (new_coord.s - origin_coord.s)/2;
		
		frontier.push_back({ {origin_coord.f, origin_coord.s}, {new_coord.f, new_coord.s}, {origin_coord.f + y_change, origin_coord.s + x_change} });
	}
	
	while (!frontier.empty()) {
		
		int idx = uniform_int_distribution<int>(0, frontier.size() - 1)(g);

		swap(frontier[idx], frontier.back());

		Edge curr_edge = frontier.back();
		frontier.pop_back();
		
		pll first_cell = curr_edge.a;
		pll second_cell = curr_edge.b;
		pll in_wall = curr_edge.wall;
		
		if (visited[convert_to_num(first_cell)] && visited[convert_to_num(second_cell)]) { // if both are already visited
			continue;
		}
		
		node_num = convert_to_num(second_cell);
		visited[node_num] = 1;
		
		arr[first_cell.f][first_cell.s] = 0;
		arr[second_cell.f][second_cell.s] = 0;
		arr[in_wall.f][in_wall.s] = 0;
		
		// make sure second cell is the possibly unvisited cell always
		for (pll it : directions) { // forgive me for this cancer implementation
			pll new_coord;
			new_coord.f = second_cell.f+it.f;
			new_coord.s = second_cell.s+it.s;
			
			if (new_coord.s > max_x || new_coord.s < min_x || new_coord.f > max_y || new_coord.f < min_y) {
				continue;
			}
			ll y_change = (new_coord.f - second_cell.f)/2;
			ll x_change = (new_coord.s - second_cell.s)/2;
			
			frontier.push_back({ {second_cell.f, second_cell.s}, {new_coord.f, new_coord.s}, {second_cell.f + y_change, second_cell.s + x_change} });
		}
	}
	
	return;
}

vector<vll> generate_layout(ll algo_method, bool print_maze) {
	vector<vll> arr(n, vll(n, 1));
	min_x = min_y = 0;
    max_x = n-1, max_y = n-1;
	
	if (algo_method == 1) {
		vector<vll> visited(n, vll(n,0));
		dfs(arr, visited, make_pair(0,0));
	}
	
	else if (algo_method == 2) {
		vll par(n*n);
		vll sz(n*n, 1);
		for (ll i=0; i<n*n; i++) par[i] = i;
		kruskal(arr, par, sz);
	}
	
	else if (algo_method == 3) {
		prims(arr, make_pair(0,0));
	}
	
	vector<vll> complete_grid(n+2, vll(n+2, 0));

	for (ll i=0; i<n+2; i++) {
		complete_grid[0][i] = 1;
	}
	
	if (print_maze) { // for debug purposes
		for (ll i=0; i<n+2; i++) cout << "██";
		for (ll i=0; i<n; i++) {
			cout << "\n";
			for (ll j=0; j<n; j++) {
				if (j==0LL) cout << "██";
				if (arr[i][j] == 1LL) cout << "██";
				else cout << "  ";
				if (j == n-1) cout << "██";
			}
		}
		cout << "\n";
		for (ll i=0; i<n+2; i++) cout << "██";
		cout << "\n";
	}
	
	for (ll i=0; i<n; i++) {
		for (ll j=0; j<n; j++) {
			
			if (j==0LL) complete_grid[i+1][j] = 1;
			if (j == n-1) complete_grid[i+1][n+1] = 1;
			
			if (arr[i][j] == 1LL) complete_grid[i+1][j+1] = 1;
		}
	}
	
	for (ll i=0; i<n+2; i++) {
		complete_grid[n+1][i] = 1;
	}
	return complete_grid;
}

