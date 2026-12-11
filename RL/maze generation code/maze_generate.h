#pragma once
#include <vector>
#include <string>
#include <utility>

using ll = long long;
using vll = std::vector<ll>;
extern ll n;

std::vector<vll> generate_layout(ll algo_method, bool print_maze);
std::string generate_wall(std::pair<double, double> start_coord, std::pair<double, double> end_coord, double t, double h, double w, ll wall_num);