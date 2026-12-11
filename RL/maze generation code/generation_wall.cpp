#include<bits/stdc++.h>
#include "maze_generate.h"

#include <filesystem>

using namespace std;
namespace fs = filesystem;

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

string generate_wall(pair<double, double> start_coord, pair<double, double> end_coord, double t, double h, double w, ll wall_num) { // start block, end block, thickness of each block
	// w x w x h
	// x y z, where z is your height
	
	double x = (start_coord.first + end_coord.first) / 2.0;
	double y = (start_coord.second + end_coord.second) / 2.0;
	
	double dx = abs(end_coord.first - start_coord.first);
	double dy = abs(end_coord.second - start_coord.second);

	// Keep thickness t for single-cell walls (prevents zero-size degenerate boxes in Gazebo)
	double size_x = (dx == 0.0 && dy == 0.0) ? t : (dx >= dy ? dx : t);
	double size_y = (dx == 0.0 && dy == 0.0) ? t : (dx >= dy ? t : dy);
	string wall_desc =
		"        <visual name='visual_" + to_string(wall_num) + "'>\n"
		"          <pose>" + to_string(x) + " " + to_string(y) + " " + to_string(h / 2.0) + " 0 0 0</pose>\n"
		"          <geometry>\n"
		"            <box>\n"
		"              <size>" + to_string(size_x) + " " + to_string(size_y) + " " + to_string(h) + "</size>\n"
		"            </box>\n"
		"          </geometry>\n"
		"        </visual>\n"
		"        <collision name='collision_" + to_string(wall_num) + "'>\n"
		"          <pose>" + to_string(x) + " " + to_string(y) + " " + to_string(h / 2.0) + " 0 0 0</pose>\n"
		"          <laser_retro>0</laser_retro>\n"
		"          <geometry>\n"
		"            <box>\n"
		"              <size>" + to_string(size_x) + " " + to_string(size_y) + " " + to_string(h) + "</size>\n"
		"            </box>\n"
		"          </geometry>\n"
		"        </collision>\n\n";
		
	return wall_desc;
}


