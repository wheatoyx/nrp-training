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

ll n;
ll worlds_generated = 0;
double height, thickness, width;

// NOTE: f and s are macros (first/second), so avoid them as variable names.

// ---------------------------------------------------------------------------
// Goal saving
// ---------------------------------------------------------------------------

// Append "world_num goal_x goal_y" to Generated World/goals.txt
void save_goal(ll world_num, double goal_x, double goal_y) {
    fs::create_directories("training_worlds");
    fs::path goal_file = fs::path("training_worlds") / "goals.txt";

    ofstream out(goal_file, ios::app);

    if (!out.is_open()) {
        cerr << "ERROR: Could not open goals.txt\n";
        return;
    }

    out << world_num << " "
        << goal_x << " "
        << goal_y << "\n";

    out.close();
}

// ---------------------------------------------------------------------------
// Waypoint saving
// ---------------------------------------------------------------------------

// Append ordered waypoint coordinates to training_worlds/waypoints.txt
void save_waypoints(
    ll world_num,
    const vector<pair<double, double>>& waypoints
) {
    fs::create_directories("training_worlds");

    fs::path waypoint_file =
        fs::path("training_worlds") / "waypoints.txt";

    ofstream out(waypoint_file, ios::app);

    if (!out.is_open()) {
        cerr << "ERROR: Could not open waypoints.txt\n";
        return;
    }

    out << fixed << setprecision(6);

    out << "world " << world_num
        << " waypoint_count " << waypoints.size() << "\n";

    for (ll i = 0; i < (ll)waypoints.size(); i++) {
        out << i + 1 << " "
            << waypoints[i].first << " "
            << waypoints[i].second << "\n";
    }

    out << "\n";
    out.close();
}

pair<double, double> choose_and_save_goal(
    const vector<vll>& grid,
    ll world_num
) {
    pll origin = {(n+1)/2, (n+1)/2};

    // Collect all empty cells
    vector<pll> empty_cells;

    for (ll i = 0; i < n+2; i++) {
        for (ll j = 0; j < n+2; j++) {
            if (grid[i][j] == 0) {
                empty_cells.eb(i, j);
            }
        }
    }

    if (empty_cells.empty()) {
        cerr << "ERROR: No empty cells available!\n";
        return origin;
    }

    // Randomly select an empty cell
    static random_device rd;
    static mt19937 gen(rd());

    uniform_int_distribution<ll> dist(
        0, empty_cells.size() - 1
    );

    pll goal = empty_cells[dist(gen)];

    // Convert to world coordinates (origin at maze centre)
    double goal_x = (goal.s - origin.f) * width;
    double goal_y = (goal.f - origin.s) * width;

    save_goal(world_num, goal_x, goal_y);

    cout << "Random goal selected: ("
         << goal_x << ", " << goal_y << ")\n";
    return {goal_x, goal_y};
}

// ---------------------------------------------------------------------------
// World file (SDF) writing
// ---------------------------------------------------------------------------

void generate_world_file(const string& wall_desc, ll world_num, const string& algo, double goal_x, double goal_y) {

    fs::path source = "Sample World.txt";
    fs::path folder = "training_worlds";
    fs::path output = folder / ("WORLD" + to_string(world_num) + "_" + algo + "_" + to_string(n) + ".sdf");

	// if folder non-existent, create
    fs::create_directories(folder);

    fs::copy_file(
        source,
        output,
        fs::copy_options::overwrite_existing
    );

    // read duplicated file
    ifstream file(output);
    string content(
        (istreambuf_iterator<char>(file)),
        istreambuf_iterator<char>()
    );
    file.close();

    // replace [INSERT TEXT]
    string placeholder = "[INSERT TEXT]";
    size_t pos = content.find(placeholder);

    if (pos != string::npos) {
        content.replace(
            pos,
            placeholder.length(),
            wall_desc
        );
    }
    // Generate separate visual-only goal model
	ostringstream goal_model;
	goal_model << fixed << setprecision(6);

	goal_model
		<< "\n    <model name='goal_marker'>\n"
		<< "      <static>true</static>\n"
		<< "      <pose>" << goal_x << " " << goal_y
		<< " 0 0 0 0</pose>\n"

		<< "      <link name='goal_link'>\n"
		<< "        <visual name='goal_visual'>\n"

		// Raise cylinder so its bottom sits on the ground
		<< "          <pose>0 0 0.010 0 0 0</pose>\n"

		<< "          <geometry>\n"
		<< "            <cylinder>\n"
		<< "              <radius>0.06</radius>\n"
		<< "              <length>0.020</length>\n"
		<< "            </cylinder>\n"
		<< "          </geometry>\n"

		<< "          <material>\n"
		<< "            <ambient>0 0 1 1</ambient>\n"
		<< "            <diffuse>0 0 1 1</diffuse>\n"
		<< "            <specular>0.2 0.2 0.5 1</specular>\n"
		<< "          </material>\n"

		<< "        </visual>\n"
		<< "      </link>\n"
		<< "    </model>\n";
	
	const string walls_start_tag = "<model name='walls'>";
	size_t walls_start = content.find(walls_start_tag);

	if (walls_start == string::npos) {
		cerr << "ERROR: Walls model not found!\n";
		return;
	}

	size_t walls_end = content.find("</model>", walls_start);

	if (walls_end == string::npos) {
		cerr << "ERROR: Walls closing tag not found!\n";
		return;
	}

	walls_end += string("</model>").length();

	content.insert(walls_end, goal_model.str());

    // write to modified file
    ofstream out(output);
    out << content;
    out.close();
}

// ---------------------------------------------------------------------------
// Shared: grid -> walls -> SDF -> goal.
// Uses globals n, width, height, thickness.
// If has_goal is true, (goal_x, goal_y) is saved; otherwise a random empty cell is chosen.
// ---------------------------------------------------------------------------
bool build_world(const vector<vll>& complete_grid, ll world_num, const string& algo,
                 bool has_goal, double goal_x, double goal_y) {

	vector<vll> visited_cells(n+2, vll(n+2, 0));
	stack<pair<pair<double, double>, pair<double, double>>> walls; // start_pos, end_pos

	// if can go right or down, go right.
	// traverse to find walls

	pll origin = {(n+1)/2, (n+1)/2};
	for (ll i=0; i<n+2; i++) {
			for (ll j=0; j<n+2; j++) {
				if (visited_cells[i][j] || complete_grid[i][j] == 0) continue; // y, x
				visited_cells[i][j] = 1;

				ll start_j = j;
				pair<double, double> start_pos = {(j-origin.f)*width, (i-origin.s)*width};
				pair<double, double> end_pos = start_pos;

				if (j+1 <= n+1 && complete_grid[i][j+1] == 1) {
					while (j+1 <= n+1 && complete_grid[i][j+1] == 1) { // keep going right
						j++;
						visited_cells[i][j] = 1;

						end_pos = {(j-origin.f)*width, (i-origin.s)*width};
					}

					if (start_j > 0 && visited_cells[i][start_j-1] && complete_grid[i][start_j-1] == 1) {
						start_pos.f -= width;
					}
				}

				else if (i < n+1 && complete_grid[i+1][j] == 1) {
					ll ind = i;
					while (ind+1 <= n+1 && complete_grid[ind+1][j] == 1) { // keep going below
						ind++;
						visited_cells[ind][j] = 1;

						end_pos = {(j-origin.f)*width, (ind-origin.s)*width};
					}

					if (i > 0 && visited_cells[i-1][j] && complete_grid[i-1][j] == 1) {
						start_pos.s -= width;
					}
				}
				walls.emplace(start_pos, end_pos);
			}
		}

	if (walls.empty()) {cout << "ERROR EMPTY WALLS\n"; return false;}

	string wall_sdf = "";
	ll wall_num = 1;
	while (!walls.empty()) {
		auto new_wall = walls.top();

		wall_sdf += generate_wall(new_wall.f, new_wall.s, thickness, height, width, wall_num);
		walls.pop();
		wall_num++;
	}

	// Select goal before generating the SDF
	if (has_goal) {

		save_goal(world_num, goal_x, goal_y);

		cout << "Goal from file: ("
			 << goal_x << ", " << goal_y << ")\n";

	}
	else {

		auto goal = choose_and_save_goal(
			complete_grid, world_num
		);

		goal_x = goal.first;
		goal_y = goal.second;
	}

	// Generate walls AND goal marker
	generate_world_file(
		wall_sdf,
		world_num,
		algo,
		goal_x,
		goal_y
	);

	return true;
}

// ---------------------------------------------------------------------------
// Original generation path (random / interactive)
// ---------------------------------------------------------------------------
void generate_world(bool randomise, ll world_num, ll mini, ll maxi) {
	worlds_generated++;
	ll algo_type;
	if (randomise) {
		random_device rd;
		mt19937 gen(rd());

		uniform_int_distribution<ll> algo_dist(1, 3);
		uniform_int_distribution<ll> dist(
			(mini - 5) / 4,
			(maxi - 5) / 4
		);

		n = 5 + 4 * dist(gen);
		algo_type = algo_dist(gen);
	}

	else {
		cout << "Enter n, for a n x n maze (only odd n, n>=3, middle of n must be ODD): ";
		cin >> n;

		ll centre = (n+2)/2;
		while (centre % 2 == 0 || n % 2 == 0) {
			cout << "\nInvalid n. Input again: ";
			cin >> n;
		}

		cout << "\nEnter a maze generation algorithm: (1. DFS 2. Kruskal 3. Prims): ";
		cin >> algo_type;
	}

	bool print_maze = true;
	if (worlds_generated > 3) print_maze = false;

	vector<vll> complete_grid(n+2, vll(n+2, 1));
	complete_grid = generate_layout(algo_type, print_maze);

	string algo;
	if (algo_type == 1) algo = "DFS";
	if (algo_type == 2) algo = "KRU";
	if (algo_type == 3) algo = "PRI";

	build_world(complete_grid, world_num, algo, false, 0, 0);
}

// ---------------------------------------------------------------------------
// Text-file path (layouts exported from the HTML grid editor)
//
// Expected format (lines starting with # are comments):
//   n 11
//   cell_size 0.5
//   goal_row 3 / goal_col 8 / goal_x 1.0 / goal_y -1.5   (goal_row -1 = no goal)
//   grid
//   1111111111111      <- n+2 rows of n+2 chars, 1 = wall, 0 = free
//   ...
// Sets global n on success.
// ---------------------------------------------------------------------------
bool load_layout(const fs::path& path, vector<vll>& grid, double& cell_size,
                 bool& has_goal, double& goal_x, double& goal_y, vector<pair<double, double>>& waypoints) {
	ifstream in(path);
	if (!in.is_open()) { cerr << "ERROR: could not open " << path << "\n"; return false; }
	
	ll file_n = -1, goal_row = -1;
	ll waypoint_count = 0;

	cell_size = -1;
	goal_x = goal_y = 0;
	has_goal = false;

	grid.clear();
	waypoints.clear();

	struct WaypointData {
		ll row = -1;
		ll col = -1;
		double x = 0;
		double y = 0;

		bool has_row = false;
		bool has_col = false;
		bool has_x = false;
		bool has_y = false;
	};

	map<ll, WaypointData> waypoint_data;

	string line;
	while (getline(in, line)) {
		// trim whitespace / carriage returns
		while (!line.empty() && isspace((unsigned char)line.back())) line.pop_back();
		size_t st = 0;
		while (st < line.size() && isspace((unsigned char)line[st])) st++;
		line = line.substr(st);

		if (line.empty() || line[0] == '#') continue;

		if (line.find_first_not_of("01") == string::npos) { // grid row
			vll row;
			for (char ch : line) row.eb(ch - '0');
			grid.eb(row);
		}
		else {
			istringstream ss(line);

			string key;
			ss >> key;

			if (key == "n") ss >> file_n;
			else if (key == "cell_size") ss >> cell_size;

			else if (key == "goal_row") ss >> goal_row;
			else if (key == "goal_x") ss >> goal_x;
			else if (key == "goal_y") ss >> goal_y;

			else if (key == "waypoint_count") {
				ss >> waypoint_count;
			}

			// Read individual waypoint fields
			else if (key.rfind("waypoint_", 0) == 0) {

				size_t second_underscore = key.find('_', 9);

				if (second_underscore == string::npos) continue;

				ll index = stoll(
					key.substr(9, second_underscore - 9)
				);

				string field = key.substr(second_underscore + 1);

				double value;
				if (!(ss >> value)) continue;

				WaypointData& wp = waypoint_data[index];

				if (field == "row") {
					wp.row = (ll)value;
					wp.has_row = true;
				}
				else if (field == "col") {
					wp.col = (ll)value;
					wp.has_col = true;
				}
				else if (field == "x") {
					wp.x = value;
					wp.has_x = true;
				}
				else if (field == "y") {
					wp.y = value;
					wp.has_y = true;
				}
			}
		}
	}

	if (file_n < 3 || file_n % 2 == 0) { cerr << "ERROR: " << path << ": invalid or missing n\n"; return false; }
	if ((ll)grid.size() != file_n + 2) { cerr << "ERROR: " << path << ": expected " << file_n + 2 << " grid rows, got " << grid.size() << "\n"; return false; }
	for (auto& row : grid) {
		if ((ll)row.size() != file_n + 2) { cerr << "ERROR: " << path << ": a grid row does not have " << file_n + 2 << " columns\n"; return false; }
	}
	
	// Validate waypoint count
	if (waypoint_count < 0) {
		cerr << "ERROR: Invalid waypoint count in "
			 << path << "\n";
		return false;
	}

	if ((ll)waypoint_data.size() != waypoint_count) {
		cerr << "ERROR: Waypoint count does not match waypoint data in "
			 << path << "\n";
		return false;
	}

	// Read waypoints in their original order
	for (ll i = 1; i <= waypoint_count; i++) {

		if (!waypoint_data.count(i)) {
			cerr << "ERROR: Missing waypoint " << i
				 << " in " << path << "\n";
			return false;
		}

		WaypointData& wp = waypoint_data[i];

		if (!wp.has_row || !wp.has_col ||
			!wp.has_x || !wp.has_y) {

			cerr << "ERROR: Incomplete waypoint " << i
				 << " in " << path << "\n";
			return false;
		}

		// Check grid boundaries
		if (wp.row < 0 || wp.col < 0 ||
			wp.row >= file_n + 2 ||
			wp.col >= file_n + 2) {

			cerr << "ERROR: Waypoint " << i
				 << " is outside the grid.\n";
			return false;
		}

		// Check that waypoint is on a free cell
		if (grid[wp.row][wp.col] == 1) {
			cerr << "ERROR: Waypoint " << i
				 << " is on a wall.\n";
			return false;
		}

		waypoints.eb(wp.x, wp.y);
	}

	n = file_n;
	has_goal = (goal_row >= 0);
	return true;
}

void print_grid(const vector<vll>& grid) {
	for (auto& row : grid) {
		for (ll v : row) cout << (v ? "##" : "  ");
		cout << "\n";
	}
}

void generate_from_files(ll start_world) {
	fs::path folder = "text_files";

	if (!fs::exists(folder) || !fs::is_directory(folder)) {
		cerr << "ERROR: folder '" << folder.string() << "' not found (expected next to this program).\n";
		return;
	}

	vector<fs::path> files;
	for (auto& entry : fs::directory_iterator(folder)) {
		if (entry.is_regular_file() && entry.path().extension() == ".txt") files.eb(entry.path());
	}
	sort(files.begin(), files.end());

	if (files.empty()) { cerr << "No .txt files found in '" << folder.string() << "'.\n"; return; }

	cout << "Found " << files.size() << " layout file(s).\n\n";

	double saved_width = width; // restore afterwards, in case a file overrides it
	ll world_num = start_world, success = 0;

	for (auto& path : files) {
		vector<vll> grid;
		double cell_size, goal_x, goal_y;
		bool has_goal;
		vector<pair<double, double>> waypoints;

		cout << "Loading " << path.filename().string() << " ... ";
		if (!load_layout(path, grid, cell_size, has_goal, goal_x, goal_y, waypoints)) continue;

		worlds_generated++;
		if (cell_size > 0) width = cell_size; // file's cell size wins; else keep the one entered at start
		else { width = saved_width; has_goal = false; } // goal coords can't be trusted without cell size

		// Validate goal: must be on a free cell
		if (has_goal) {
			ll gr = (ll)llround(goal_y / width) + (n+1)/2;
			ll gc = (ll)llround(goal_x / width) + (n+1)/2;
			if (gr < 0 || gc < 0 || gr >= n+2 || gc >= n+2 || grid[gr][gc] == 1) {
				cout << "(goal is on a wall / outside grid, picking a random goal) ";
				has_goal = false;
			}
		}

		cout << "n = " << n << ", cell = " << width << " m -> WORLD" << world_num << "\n";
		if (worlds_generated <= 3) print_grid(grid);

		if (build_world(grid, world_num, "TXT", has_goal, goal_x, goal_y)) {
			save_waypoints(world_num, waypoints);

			cout << "Saved " << waypoints.size()
				 << " waypoint(s).\n";
			world_num++;
			success++;
		}
		width = saved_width;
	}

	cout << "\nGenerated " << success << " / " << files.size() << " worlds from text files.\n";
}

int main() {

	cout << "\n\n--- MAZE GENERATION ALGORITHM ---\n\n";
	cout << "Description: Creates an (n+2)*(n+2) maze world, allows for random generation\n";
	cout << "Enter height of walls: ";
	cin >> height;
	cout << "\nEnter width of grid cells: ";
	cin >> width;
	cout << "\nEnter thickness of walls: ";
	cin >> thickness;

	cout << "\n\nMass Generate (1), create one world with finer controls (2), or generate from text_files folder (3)? (1/2/3): ";

	int choice;
	cin >> choice;

	if (choice == 1) {
		ll num;
		cout << "\nEnter number of worlds to generate: ";
		cin >> num;

		ll world_ind;
		cout << "Enter next world number:";
		cin >> world_ind;

		ll mini, maxi;

		cout << "Enter min_range of n: ";
		cin >> mini;
		cout << "Enter max_range of n: ";
		cin >> maxi;
		cout << "\n\n\n";
		for (ll i=0; i<num; i++) {
			generate_world(true, world_ind + i, mini, maxi);
			cout << "Worlds Generated: " << i+1 << "\n";
		}
		cout << "\n\nWorld Generation Successful!\n";
	}
	else if (choice == 2) generate_world(false, 1, 1, 1); // mini maxi here don't matter
	else if (choice == 3) {
		ll world_ind;
		cout << "\nEnter next world number: ";
		cin >> world_ind;
		cout << "\n\n";
		generate_from_files(world_ind);
		cout << "\n\nWorld Generation Successful!\n";
	}

	return 0;
}
