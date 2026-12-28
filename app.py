import json
import math
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import geopandas as gpd
import folium
from folium.plugins import LocateControl
from streamlit_folium import st_folium
import pandas as pd
import networkx as nx
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

# Optional package for reading browser GPS directly into Python
try:
    from streamlit_js_eval import get_geolocation
    HAS_JS_EVAL = True
except ImportError:
    HAS_JS_EVAL = False

# --- STEP 1: CONFIGURATION & RESPONSIVE STYLING ---
st.set_page_config(
    page_title="Chicago Pedway Navigator",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
        /* Maximize viewport space for map on desktop */
        .block-container {
            padding-top: 3.2rem;
            padding-bottom: 1rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        header[data-testid="stHeader"] {
        background: transparent;
        }
        
        h1 {
            font-size: 1.65rem !important;
            margin-top: 0 !important;
            margin-bottom: 0.4rem !important;
        }

        /* Compact Live Navigation Banner */
        .nav-banner {
            color: #ffffff;
            padding: 12px 16px;
            border-radius: 12px;
            margin-bottom: 10px;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.15);
        }
        .nav-banner-title {
            font-size: 1.18rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .nav-banner-sub {
            font-size: 0.88rem;
            opacity: 0.92;
            margin-top: 3px;
        }
        .nav-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
        }
        .nav-pill {
            background: rgba(255, 255, 255, 0.16);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* Compact right-side panel typography & cards */
        .panel-title {
            font-size: 1.02rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .step-card {
            padding: 7px 9px;
            border-radius: 8px;
            margin-bottom: 5px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            font-size: 0.84rem;
            line-height: 1.3;
        }
        .step-card-active {
            background: rgba(37, 99, 235, 0.14);
            border: 1.5px solid #3B82F6;
        }
        .step-card-done {
            opacity: 0.52;
            text-decoration: line-through;
        }
        .step-meta {
            font-size: 0.74rem;
            opacity: 0.78;
            margin-top: 2px;
        }
        .bridge-note {
            font-size: 0.76rem;
            background: rgba(245, 158, 11, 0.16);
            border-left: 3px solid #F59E0B;
            padding: 6px 8px;
            border-radius: 6px;
            margin: 6px 0 8px 0;
            line-height: 1.3;
        }

        /* Compact Legend Bar */
        .legend-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            font-size: 0.78rem;
            opacity: 0.85;
            margin-top: 4px;
        }

        /* Compact desktop buttons in right panel */
        div[data-testid="stHorizontalBlock"] div.stButton > button {
            padding: 0.3rem 0.5rem;
            font-size: 0.84rem;
        }

        /* Mobile optimizations */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 3.0rem;
                padding-bottom: 1.25rem;
                padding-left: 0.65rem;
                padding-right: 0.65rem;
            }
            h1 {
                font-size: 1.35rem !important;
            }
            .nav-banner {
                padding: 10px 12px;
            }
            .nav-banner-title {
                font-size: 1rem;
            }
            .nav-banner-sub {
                font-size: 0.82rem;
            }
            /* Larger mobile map while preserving smooth scrolling */
            iframe[title="streamlit_folium.st_folium"] {
                height: 60vh !important;
                min-height: 380px !important;
                max-height: 520px !important;
            }
            div.stButton > button {
                min-height: 44px;
                font-size: 0.92rem !important;
                border-radius: 10px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_coord(coord):
    """Ensure 2D (lon, lat) tuple rounded to 6 decimals (~0.1m) for clean graph snapping."""
    return (round(coord[0], 6), round(coord[1], 6))


def haversine_meters(c1, c2):
    """Calculate distance in meters between two (lon, lat) coordinates."""
    lon1, lat1 = c1
    lon2, lat2 = c2
    r = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def calculate_bearing(c1, c2):
    """Return initial compass bearing in degrees [0, 360) from c1 to c2 (lon, lat)."""
    lon1, lat1 = math.radians(c1[0]), math.radians(c1[1])
    lon2, lat2 = math.radians(c2[0]), math.radians(c2[1])
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def bearing_to_cardinal(bearing):
    dirs = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
    return dirs[int((bearing + 22.5) // 45) % 8]


def classify_turn(angle):
    """Map signed turn angle (-180..180) to (maneuver_text, icon)."""
    if abs(angle) < 30:
        return "Continue straight", "⬆️"
    elif 30 <= angle < 65:
        return "Bear right", "↗️"
    elif 65 <= angle < 125:
        return "Turn right", "➡️"
    elif 125 <= angle < 165:
        return "Make a sharp right", "↪️"
    elif -65 < angle <= -30:
        return "Bear left", "↖️"
    elif -125 < angle <= -65:
        return "Turn left", "⬅️"
    elif -165 < angle <= -125:
        return "Make a sharp left", "↩️"
    else:
        return "Make a U-turn", "🔄"


def speak_text(text, rate=1.0, trigger_id=0):
    """Use the browser's built-in Web Speech API to read turn instructions aloud."""
    if not text:
        return
    safe_text = json.dumps(text)
    components.html(
        f"""
        <script>
            (function() {{
                const trigger = {trigger_id};
                const synth = window.speechSynthesis || (window.parent && window.parent.speechSynthesis);
                if (!synth) return;
                synth.cancel();
                const msg = new SpeechSynthesisUtterance({safe_text});
                msg.lang = "en-US";
                msg.rate = {rate};
                msg.pitch = 1.0;
                synth.speak(msg);
            }})();
        </script>
        """,
        height=0,
        width=0,
    )


def extract_lines(geom):
    """Return a flat list of LineStrings from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    if geom.geom_type in ("MultiLineString", "GeometryCollection"):
        lines = []
        for g in geom.geoms:
            lines.extend(extract_lines(g))
        return lines
    return []


def bridge_disconnected_components(graph, connect_all=True, max_bridge_meters=None, local_bridge_m=60):
    """
    Connect disconnected graph components using Kruskal's MST on closest component pairs.
    When connect_all=True, every isolated Pedway island (e.g., Apparel Center across the river)
    is guaranteed to connect to the main network.
    """
    comp_list = [list(c) for c in nx.connected_components(graph)]
    initial_count = len(comp_list)
    if initial_count <= 1:
        return graph, initial_count, 0

    comp_arrays = [np.array(c, dtype=float) for c in comp_list]

    candidate_edges = []
    for i in range(initial_count):
        arr_i = comp_arrays[i]
        for j in range(i + 1, initial_count):
            arr_j = comp_arrays[j]
            diff = arr_i[:, None, :] - arr_j[None, :, :]
            diff[:, :, 0] *= 0.744  # Longitude scale factor at Chicago's latitude (~41.88° N)
            dist_sq = np.sum(diff ** 2, axis=2)
            min_flat = int(np.argmin(dist_sq))
            r, c = divmod(min_flat, arr_j.shape[0])
            u = comp_list[i][r]
            v = comp_list[j][c]
            d_meters = haversine_meters(u, v)
            candidate_edges.append((d_meters, i, j, u, v))

    candidate_edges.sort(key=lambda item: item[0])

    parent = list(range(initial_count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    bridges_added = 0
    for d_meters, i, j, u, v in candidate_edges:
        within_cap = connect_all or (max_bridge_meters is None) or (d_meters <= max_bridge_meters)
        if not within_cap:
            break

        ri, rj = find(i), find(j)
        if ri != rj or d_meters <= local_bridge_m:
            if not graph.has_edge(u, v):
                graph.add_edge(
                    u,
                    v,
                    weight=d_meters * 1.5,
                    distance=d_meters,
                    route="Surface Street Connection",
                    level="Surface",
                    is_bridge=True,
                )
                bridges_added += 1
            if ri != rj:
                parent[ri] = rj

    return graph, initial_count, bridges_added


def get_section_anchor_and_nodes(graph, geom_series):
    """Return (anchor_node, all_nodes) anchored at the midpoint of the section's longest line."""
    lines = []
    for geom in geom_series:
        lines.extend(extract_lines(geom))

    if not lines or len(graph.nodes) == 0:
        return None, []

    section_nodes = set()
    for line in lines:
        for c in line.coords:
            nc = normalize_coord(c)
            if nc in graph:
                section_nodes.add(nc)

    longest_line = max(lines, key=lambda l: l.length)
    mid_pt = longest_line.interpolate(0.5, normalized=True)
    mid_coord = (mid_pt.x, mid_pt.y)

    candidate_pool = list(section_nodes) if section_nodes else list(graph.nodes)
    anchor = min(candidate_pool, key=lambda n: haversine_meters(n, mid_coord))

    if not section_nodes:
        section_nodes.add(anchor)

    return anchor, list(section_nodes)


def find_route(graph, df, start_name, end_name, user_gps=None):
    """Find a reliable shortest path between waypoints (or live GPS) and destination."""
    if len(graph.nodes) == 0:
        return None, 0.0, 0.0

    if start_name == "📍 My Current GPS Location" and user_gps is not None:
        start_anchor = min(graph.nodes, key=lambda n: haversine_meters(n, user_gps))
        start_nodes = [start_anchor]
    else:
        start_anchor, start_nodes = get_section_anchor_and_nodes(
            graph, df[df["ped_route"] == start_name].geometry
        )

    end_anchor, end_nodes = get_section_anchor_and_nodes(
        graph, df[df["ped_route"] == end_name].geometry
    )

    if not start_nodes or not end_nodes:
        return None, 0.0, 0.0

    path = None

    if start_anchor and end_anchor and start_anchor != end_anchor:
        try:
            path = nx.shortest_path(graph, source=start_anchor, target=end_anchor, weight="weight")
        except nx.NetworkXNoPath:
            path = None

    if path is None:
        end_set = set(end_nodes)
        lengths, paths = nx.multi_source_dijkstra(graph, sources=start_nodes, weight="weight")
        best_end = None
        best_weight = float("inf")

        for e in end_set:
            if e in lengths and 0 < lengths[e] < best_weight:
                best_weight = lengths[e]
                best_end = e

        if best_end is None:
            for e in end_set:
                if e in lengths and lengths[e] < best_weight:
                    best_weight = lengths[e]
                    best_end = e

        if best_end is None:
            return None, 0.0, 0.0
        path = paths[best_end]

    total_dist = 0.0
    bridge_dist = 0.0
    for u, v in zip(path[:-1], path[1:]):
        edge = graph[u][v]
        d = edge.get("distance", haversine_meters(u, v))
        total_dist += d
        if edge.get("is_bridge", False):
            bridge_dist += d

    return path, total_dist, bridge_dist


def generate_turn_by_turn(graph, path, dest_name):
    """Convert a node path into grouped, human-readable turn-by-turn navigation steps."""
    if not path:
        return []

    if len(path) == 1:
        return [{
            "icon": "🏁",
            "maneuver": "Arrive",
            "instruction": f"You are already right next to {dest_name}",
            "route": dest_name,
            "level": "Indoor",
            "is_bridge": False,
            "distance_m": 0.0,
            "start_idx": 0,
            "end_idx": 0,
            "coord": path[0],
            "last_bearing": 0.0,
        }]

    edges = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        data = graph[u][v]
        edges.append({
            "idx": i,
            "u": u,
            "v": v,
            "dist": data.get("distance", haversine_meters(u, v)),
            "route": data.get("route", "Pedway"),
            "level": data.get("level", "Indoor"),
            "is_bridge": data.get("is_bridge", False),
            "bearing": calculate_bearing(u, v),
        })

    steps = []
    first = edges[0]
    cardinal = bearing_to_cardinal(first["bearing"])
    start_action = (
        f"Walk {cardinal} on surface connection"
        if first["is_bridge"]
        else f"Head {cardinal} along {first['route']}"
    )

    current = {
        "icon": "🚶" if first["is_bridge"] else "🧭",
        "maneuver": f"Head {cardinal}",
        "instruction": start_action,
        "route": first["route"],
        "level": first["level"],
        "is_bridge": first["is_bridge"],
        "distance_m": first["dist"],
        "start_idx": 0,
        "end_idx": 1,
        "coord": first["u"],
        "last_bearing": first["bearing"],
    }

    for i in range(1, len(edges)):
        e = edges[i]
        angle = (e["bearing"] - current["last_bearing"] + 540) % 360 - 180
        route_changed = e["route"] != current["route"]
        bridge_changed = e["is_bridge"] != current["is_bridge"]
        sharp_turn = abs(angle) >= 35 and current["distance_m"] >= 8.0

        if bridge_changed or route_changed or sharp_turn:
            steps.append(current)
            maneuver, icon = classify_turn(angle)

            if e["is_bridge"]:
                icon = "🚶"
                instruction = f"Exit to street level: {maneuver.lower()} and walk across surface gap"
            elif bridge_changed and not e["is_bridge"]:
                icon = "🚪"
                instruction = f"Re-enter Pedway: {maneuver.lower()} into {e['route']}"
            elif route_changed:
                instruction = f"{maneuver} onto {e['route']}"
            else:
                instruction = f"{maneuver} to stay on {e['route']}"

            current = {
                "icon": icon,
                "maneuver": maneuver,
                "instruction": instruction,
                "route": e["route"],
                "level": e["level"],
                "is_bridge": e["is_bridge"],
                "distance_m": e["dist"],
                "start_idx": i,
                "end_idx": i + 1,
                "coord": e["u"],
                "last_bearing": e["bearing"],
            }
        else:
            current["distance_m"] += e["dist"]
            current["end_idx"] = i + 1
            if e["dist"] >= 4.0:
                current["last_bearing"] = e["bearing"]

    steps.append(current)

    steps.append({
        "icon": "🏁",
        "maneuver": "Arrive",
        "instruction": f"Arrive at {dest_name}",
        "route": dest_name,
        "level": steps[-1]["level"],
        "is_bridge": False,
        "distance_m": 0.0,
        "start_idx": len(path) - 1,
        "end_idx": len(path) - 1,
        "coord": path[-1],
        "last_bearing": steps[-1]["last_bearing"],
    })

    return steps


def compute_live_guidance(user_coord, path, steps, graph):
    """Snap user_coord (lon, lat) to the active route and calculate live turn metrics."""
    if not path or not steps or user_coord is None:
        return None

    dists = [haversine_meters(user_coord, p) for p in path]
    nearest_idx = int(np.argmin(dists))
    snap_error_m = dists[nearest_idx]
    off_route = snap_error_m > 45.0

    active_step_idx = len(steps) - 1
    for idx, step in enumerate(steps):
        if step["start_idx"] <= nearest_idx < step["end_idx"]:
            active_step_idx = idx
            break

    current_step = steps[active_step_idx]
    next_step = steps[active_step_idx + 1] if active_step_idx + 1 < len(steps) else None

    dist_to_turn = 0.0
    for i in range(nearest_idx, min(current_step["end_idx"], len(path) - 1)):
        dist_to_turn += graph[path[i]][path[i + 1]].get("distance", haversine_meters(path[i], path[i + 1]))

    remaining_dist = 0.0
    for i in range(nearest_idx, len(path) - 1):
        remaining_dist += graph[path[i]][path[i + 1]].get("distance", haversine_meters(path[i], path[i + 1]))

    eta_minutes = max(1, round(remaining_dist / 78.0)) if remaining_dist > 10 else 0

    return {
        "nearest_idx": nearest_idx,
        "snap_error_m": snap_error_m,
        "off_route": off_route,
        "active_step_idx": active_step_idx,
        "current_step": current_step,
        "next_step": next_step,
        "dist_to_turn": dist_to_turn,
        "remaining_dist": remaining_dist,
        "eta_minutes": eta_minutes,
    }


def build_voice_prompt(guidance):
    """Build a natural spoken announcement from the current guidance state."""
    if not guidance:
        return ""
    curr = guidance["current_step"]
    nxt = guidance["next_step"]
    if guidance["off_route"]:
        return f"Off route. You are {int(round(guidance['snap_error_m']))} meters from the Pedway path."
    if nxt is None:
        return curr["instruction"]
    dist_m = int(round(guidance["dist_to_turn"] / 5.0) * 5)
    if dist_m <= 10:
        return f"{nxt['instruction']}."
    return f"{curr['instruction']}. In {dist_m} meters, {nxt['instruction']}."


# --- STEP 2: DATA LOADING & GRAPH BUILDING ---
@st.cache_data
def load_and_build_graph(allow_bridging=True, connect_all=True, max_bridge_m=1000):
    df = gpd.read_file("Pedway_Routes.geojson")

    if df.crs is not None and df.crs.to_epsg() != 4326:
        df = df.to_crs(epsg=4326)

    for col in df.columns:
        if "datetime" in str(df[col].dtype):
            df[col] = df[col].astype(str)

    def categorize_route(name):
        name_lower = str(name).lower()
        if any(word in name_lower for word in ["basement", "lower", "underground", "subway"]):
            return "Underground"
        elif any(word in name_lower for word in ["street", "ground", "plaza", "sidewalk"]):
            return "Surface"
        else:
            return "Indoor"

    df["ped_route"] = df["ped_route"].fillna("Unnamed Section").astype(str).str.strip()
    df.loc[df["ped_route"] == "", "ped_route"] = "Unnamed Section"
    df["level_category"] = df["ped_route"].apply(categorize_route)
    if "shape_len" in df.columns:
        df["shape_len"] = pd.to_numeric(df["shape_len"], errors="coerce")

    valid_df = df[df.geometry.notnull() & ~df.geometry.is_empty].reset_index(drop=True)
    geoms = list(valid_df.geometry)
    routes = list(valid_df["ped_route"])
    levels = list(valid_df["level_category"])

    tree = STRtree(geoms)
    geom_id_to_idx = {id(g): idx for idx, g in enumerate(geoms)}

    noded_network = unary_union(geoms)

    graph = nx.Graph()
    for line in extract_lines(noded_network):
        coords = [normalize_coord(c) for c in line.coords]
        for i in range(len(coords) - 1):
            u, v = coords[i], coords[i + 1]
            if u == v:
                continue
            mid = Point((u[0] + v[0]) / 2.0, (u[1] + v[1]) / 2.0)
            nearest = tree.nearest(mid)
            match_idx = int(nearest) if isinstance(nearest, (int, np.integer)) else geom_id_to_idx[id(nearest)]

            dist = haversine_meters(u, v)
            graph.add_edge(
                u,
                v,
                weight=dist,
                distance=dist,
                route=routes[match_idx],
                level=levels[match_idx],
                is_bridge=False,
            )

    initial_components = nx.number_connected_components(graph)
    bridges_added = 0
    if allow_bridging and initial_components > 1:
        graph, initial_components, bridges_added = bridge_disconnected_components(
            graph,
            connect_all=connect_all,
            max_bridge_meters=None if connect_all else max_bridge_m,
        )

    final_components = nx.number_connected_components(graph)
    return df, graph, initial_components, final_components, bridges_added


# --- STEP 3: SIDEBAR / UI ---
st.sidebar.title("🗺️ Pedway Navigator")

defaults = {
    "active_path": [],
    "active_steps": [],
    "active_dist": 0.0,
    "active_bridge_dist": 0.0,
    "active_from": None,
    "active_to": None,
    "route_id": 0,
    "user_gps": None,
    "sim_progress_idx": 0,
    "last_spoken_key": None,
    "voice_trigger_count": 0,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

with st.sidebar.expander("⚙️ Routing, Gaps & Voice", expanded=False):
    allow_bridging = st.checkbox(
        "Bridge disconnected pedway gaps",
        value=True,
        help="Connects disconnected GeoJSON clusters via street-level walking bridges.",
    )
    connect_all = st.checkbox(
        "Connect all islands (recommended)",
        value=True,
        disabled=not allow_bridging,
        help="Ensures distant islands like Apparel Center always route to the Loop.",
    )
    max_bridge_m = st.slider(
        "Max gap bridge distance (m):",
        min_value=50,
        max_value=2000,
        value=1000,
        step=50,
        disabled=(not allow_bridging) or connect_all,
    )
    voice_enabled = st.checkbox("🔊 Enable Voice Guidance", value=True)
    voice_rate = st.slider(
        "Voice Speed:", min_value=0.8, max_value=1.4, value=1.0, step=0.1, disabled=not voice_enabled
    )

try:
    df, G, initial_components, final_components, bridges_added = load_and_build_graph(
        allow_bridging=allow_bridging,
        connect_all=connect_all,
        max_bridge_m=max_bridge_m,
    )
except Exception as e:
    st.error(f"Critical Error Loading Data: {e}")
    st.stop()

# Waypoint Dropdowns
waypoint_options = sorted(df["ped_route"].unique().tolist())
start_options = (
    ["📍 My Current GPS Location"] + waypoint_options
    if st.session_state.user_gps is not None
    else waypoint_options
)

start_waypoint = st.sidebar.selectbox(
    "Starting From:",
    options=start_options,
    index=None,
    placeholder="Choose starting waypoint...",
)
dest_waypoint = st.sidebar.selectbox(
    "Traveling To:",
    options=waypoint_options,
    index=None,
    placeholder="Choose destination waypoint...",
)

col_nav, col_clear = st.sidebar.columns(2)
navigate_btn = col_nav.button("🚀 Navigate", type="primary", use_container_width=True)
clear_btn = col_clear.button("✖️ Clear", use_container_width=True)

st.sidebar.divider()

# GPS & Mode Selection
gps_mode = st.sidebar.radio(
    "Navigation Mode:",
    ["Manual Turn-by-Turn", "Live Browser GPS"],
    horizontal=True,
)

if gps_mode == "Live Browser GPS":
    if HAS_JS_EVAL:
        if st.sidebar.button("🔄 Refresh My GPS Location", use_container_width=True):
            st.session_state.gps_refresh_key = st.session_state.get("gps_refresh_key", 0) + 1
        loc = get_geolocation(component_key=f"gps_{st.session_state.get('gps_refresh_key', 0)}")
        if loc and "coords" in loc:
            lat = loc["coords"]["latitude"]
            lon = loc["coords"]["longitude"]
            acc = loc["coords"].get("accuracy", 0)
            st.session_state.user_gps = (lon, lat)
            st.sidebar.success(f"GPS Locked (±{acc:.0f} m)")
        else:
            st.sidebar.info("Allow browser location access to lock GPS.")
    else:
        st.sidebar.warning(
            "Install `streamlit-js-eval` (`pip install streamlit-js-eval`) to sync live GPS into Python. "
            "The blue GPS button on the map still works natively."
        )

# Map Filters
with st.sidebar.expander("🔍 Map & Pedway Section Filters", expanded=False):
    selected_sections = st.multiselect(
        "Select Specific Pedway Sections:",
        options=waypoint_options,
        default=[],
        placeholder="All sections shown by default",
    )
    view_mode = st.radio(
        "Level View Mode:",
        ["All Routes", "Underground Only", "Indoor Only", "Surface Only"],
    )

# --- STEP 4: THE NAVIGATION ENGINE ---
if clear_btn:
    st.session_state.active_path = []
    st.session_state.active_steps = []
    st.session_state.active_dist = 0.0
    st.session_state.active_bridge_dist = 0.0
    st.session_state.active_from = None
    st.session_state.active_to = None
    st.session_state.sim_progress_idx = 0
    st.session_state.last_spoken_key = None

if navigate_btn:
    if not start_waypoint or not dest_waypoint:
        st.sidebar.error("Please select both a starting point and a destination.")
    elif start_waypoint == dest_waypoint:
        st.sidebar.warning("Starting point and destination are the same.")
    else:
        path, total_dist, bridge_dist = find_route(
            G, df, start_waypoint, dest_waypoint, user_gps=st.session_state.user_gps
        )
        if path:
            st.session_state.active_path = path
            st.session_state.active_steps = generate_turn_by_turn(G, path, dest_waypoint)
            st.session_state.active_dist = total_dist
            st.session_state.active_bridge_dist = bridge_dist
            st.session_state.active_from = start_waypoint
            st.session_state.active_to = dest_waypoint
            st.session_state.sim_progress_idx = 0
            st.session_state.route_id += 1
            st.session_state.last_spoken_key = None
        else:
            st.session_state.active_path = []
            st.session_state.active_steps = []
            st.sidebar.error(
                "No path found with current gap settings. Enable 'Connect all islands' "
                "under Routing, Gaps & Voice."
            )

path_to_show = st.session_state.active_path
steps_to_show = st.session_state.active_steps

active_user_coord = None
if path_to_show:
    if gps_mode == "Live Browser GPS" and st.session_state.user_gps is not None:
        active_user_coord = st.session_state.user_gps
    else:
        idx = min(st.session_state.sim_progress_idx, len(path_to_show) - 1)
        active_user_coord = path_to_show[idx]

guidance = (
    compute_live_guidance(active_user_coord, path_to_show, steps_to_show, G)
    if path_to_show and active_user_coord
    else None
)

# --- STEP 5: FILTER DATA FOR MAP ---
filtered_df = df.copy()
if view_mode == "Surface Only":
    filtered_df = filtered_df[filtered_df["level_category"] == "Surface"]
elif view_mode == "Underground Only":
    filtered_df = filtered_df[filtered_df["level_category"] == "Underground"]
elif view_mode == "Indoor Only":
    filtered_df = filtered_df[filtered_df["level_category"] == "Indoor"]

if selected_sections:
    filtered_df = filtered_df[filtered_df["ped_route"].isin(selected_sections)]

# --- STEP 6: HEADER & LIVE NAVIGATION BANNER ---

manual_speak = False
if guidance:
    curr = guidance["current_step"]
    nxt = guidance["next_step"]
    banner_bg = "#B91C1C" if guidance["off_route"] else "#0F5132"

    if guidance["off_route"]:
        banner_title = f"⚠️ Off Route ({guidance['snap_error_m']:.0f} m from Pedway)"
        banner_sub = "Move closer to the highlighted path or tap Reroute."
    elif nxt:
        banner_title = f"{curr['icon']} In {guidance['dist_to_turn']:.0f} m: {nxt['instruction']}"
        banner_sub = f"Now: {curr['instruction']} ({curr['level']})"
    else:
        banner_title = f"🏁 {curr['instruction']}"
        banner_sub = "You have arrived at your destination."

    st.markdown(
        f"""
        <div class="nav-banner" style="background-color:{banner_bg};">
            <div class="nav-banner-title">{banner_title}</div>
            <div class="nav-banner-sub">{banner_sub}</div>
            <div class="nav-pills">
                <span class="nav-pill">⏱️ {guidance['eta_minutes']} min</span>
                <span class="nav-pill">📏 {guidance['remaining_dist']:.0f} m left</span>
                <span class="nav-pill">Step {guidance['active_step_idx'] + 1} / {len(steps_to_show)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if guidance["off_route"] and st.session_state.user_gps is not None:
        if st.button("🔄 Reroute from My Current GPS Location", use_container_width=True):
            new_path, total_d, bridge_d = find_route(
                G, df, "📍 My Current GPS Location", st.session_state.active_to, user_gps=st.session_state.user_gps
            )
            if new_path:
                st.session_state.active_path = new_path
                st.session_state.active_steps = generate_turn_by_turn(G, new_path, st.session_state.active_to)
                st.session_state.active_dist = total_d
                st.session_state.active_bridge_dist = bridge_d
                st.session_state.route_id += 1
                st.session_state.last_spoken_key = None
                st.rerun()

# --- STEP 7: LARGE MAP & COMPACT RIGHT PANEL ---
col1, col2 = st.columns([3.6, 1.0], gap="small")

with col1:
    default_lat, default_lon = 41.885, -87.625

    if active_user_coord and path_to_show:
        display_lat, display_lon = active_user_coord[1], active_user_coord[0]
        zoom_level = 17
    elif selected_sections and not filtered_df.empty:
        centroid = filtered_df.geometry.iloc[0].centroid
        display_lat, display_lon = centroid.y, centroid.x
        zoom_level = 17
    else:
        display_lat, display_lon = default_lat, default_lon
        zoom_level = 16

    m = folium.Map(location=[display_lat, display_lon], zoom_start=zoom_level, tiles="OpenStreetMap")
    LocateControl(auto_start=False, flyTo=True, keepCurrentZoomLevel=False).add_to(m)

    color_map = {
        "Underground": "#007AFF",
        "Indoor": "#28A745",
        "Surface": "#FFA500",
    }

    for _, row in filtered_df.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        line_color = color_map.get(row["level_category"], "#007AFF")
        line_weight = 6 if selected_sections else 4

        folium.GeoJson(
            row.geometry,
            tooltip=f"📍 {row['ped_route']} ({row['level_category']})",
            style_function=lambda x, c=line_color, w=line_weight: {
                "color": c,
                "weight": w,
                "opacity": 0.75,
            },
        ).add_to(m)

    if path_to_show:
        split_idx = guidance["nearest_idx"] if guidance else 0

        for idx in range(len(path_to_show) - 1):
            u, v = path_to_show[idx], path_to_show[idx + 1]
            is_bridge = G[u][v].get("is_bridge", False) if G.has_edge(u, v) else False
            already_walked = idx < split_idx

            if already_walked:
                color, weight, opacity, dash = "#94A3B8", 5, 0.7, None
            elif is_bridge:
                color, weight, opacity, dash = "#FF3B30", 6, 0.95, "8, 8"
            else:
                color, weight, opacity, dash = "#00E5FF", 8, 0.95, None

            folium.PolyLine(
                locations=[(u[1], u[0]), (v[1], v[0])],
                color=color,
                weight=weight,
                opacity=opacity,
                dash_array=dash,
            ).add_to(m)

        if guidance and guidance["next_step"]:
            nt = guidance["next_step"]["coord"]
            folium.CircleMarker(
                location=[nt[1], nt[0]],
                radius=7,
                color="#FFFFFF",
                weight=2,
                fill=True,
                fill_color="#F59E0B",
                fill_opacity=1.0,
                tooltip=f"Next Turn: {guidance['next_step']['instruction']}",
            ).add_to(m)

        folium.Marker(
            location=[path_to_show[0][1], path_to_show[0][0]],
            icon=folium.Icon(color="blue", icon="play", prefix="fa"),
            popup=f"Start: {st.session_state.active_from}",
        ).add_to(m)

        folium.Marker(
            location=[path_to_show[-1][1], path_to_show[-1][0]],
            icon=folium.Icon(color="green", icon="flag-checkered", prefix="fa"),
            popup=f"Destination: {st.session_state.active_to}",
        ).add_to(m)

    if active_user_coord:
        folium.CircleMarker(
            location=[active_user_coord[1], active_user_coord[0]],
            radius=10,
            color="#FFFFFF",
            weight=3,
            fill=True,
            fill_color="#2563EB",
            fill_opacity=1.0,
            tooltip="Your Position",
        ).add_to(m)

    st_folium(m, width="100%", height=760, key="map_final", returned_objects=[])

    st.markdown(
        """
        <div class="legend-bar">
            <span>🔵 Underground</span>
            <span>🟢 Indoor</span>
            <span>🟠 Surface</span>
            <span>🩵 Active Route</span>
            <span>🔺 Surface Gap</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown('<div class="panel-title">🧭 Directions</div>', unsafe_allow_html=True)

    if path_to_show and steps_to_show:
        cur_step_i = guidance["active_step_idx"] if guidance else 0
        st.progress((cur_step_i + 1) / len(steps_to_show))

        # Compact Prev / Next / Speak bar
        if gps_mode == "Manual Turn-by-Turn" and len(steps_to_show) > 1:
            if voice_enabled:
                c_prev, c_next, c_voice = st.columns([1, 1, 0.75], gap="small")
            else:
                c_prev, c_next = st.columns(2, gap="small")
                c_voice = None

            if c_prev.button("⬅️ Prev", use_container_width=True, disabled=cur_step_i <= 0):
                st.session_state.sim_progress_idx = steps_to_show[cur_step_i - 1]["start_idx"]
                st.rerun()

            if c_next.button(
                "Next ➡️",
                type="primary",
                use_container_width=True,
                disabled=cur_step_i >= len(steps_to_show) - 1,
            ):
                st.session_state.sim_progress_idx = steps_to_show[cur_step_i + 1]["start_idx"]
                st.rerun()

            if c_voice is not None:
                manual_speak = c_voice.button("🔊", help="Repeat voice instruction", use_container_width=True)
        elif voice_enabled:
            manual_speak = st.button("🔊 Speak", use_container_width=True)

        if st.session_state.active_bridge_dist > 0:
            st.markdown(
                f'<div class="bridge-note">⚠️ ~{st.session_state.active_bridge_dist:.0f} m surface walk (dashed red)</div>',
                unsafe_allow_html=True,
            )

        # Compact scrollable step cards aligned with taller map
        with st.container(height=560):
            for idx, step in enumerate(steps_to_show):
                is_active = idx == cur_step_i
                is_done = idx < cur_step_i
                dist_label = f"{step['distance_m']:.0f} m" if step["distance_m"] > 0 else "Arrival"
                card_class = (
                    "step-card step-card-active"
                    if is_active
                    else "step-card step-card-done"
                    if is_done
                    else "step-card"
                )
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div><b>{idx + 1}. {step['icon']} {step['instruction']}</b></div>
                        <div class="step-meta">{dist_label} · {step['level']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.caption(
            "Select **Starting From** and **Traveling To** in the sidebar and click **🚀 Navigate**."
        )

    st.caption(f"Graph: {initial_components}→{final_components} cluster ({bridges_added} bridges)")

# --- STEP 8: TRIGGER VOICE GUIDANCE ---
if guidance and voice_enabled:
    spoken_key = (st.session_state.route_id, guidance["active_step_idx"], guidance["off_route"])
    if manual_speak or spoken_key != st.session_state.last_spoken_key:
        st.session_state.last_spoken_key = spoken_key
        st.session_state.voice_trigger_count += 1
        speak_text(
            build_voice_prompt(guidance),
            rate=voice_rate,
            trigger_id=st.session_state.voice_trigger_count,
        )