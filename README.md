# Chicago Pedway Navigator

An Interactive Web Map for **Chicago Pedway System** based on OpenStreetMap with navigation system (GPS and manual mode) made using Python, Streamlit, GeoPandas, Folium, and NetworkX using official GeoJSON data from the Chicago Data Portal.

Hosted in Streamlit Community Cloud:
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pedwaynavigator.streamlit.app)

<table>
  <tr>
    <th align="center">Desktop View</th>
    <th align="center">Mobile View</th>
  </tr>
  <tr>
    <td align="center">
      <img src="screenshots/Screenshot Desktop.jpeg" width="550" alt="Desktop View" />
    </td>
    <td align="center">
      <img src="screenshots/Screenshot Mobile.png" width="220" alt="Mobile View" />
    </td>
  </tr>
</table>

## Features

- **Interactive Map with Color-Codes:** Distinguishes **Underground** (blue), **Indoor** (green), and **Surface** (orange) Pedway segments with hover tooltips.
- **Waypoint & Section Filtering:** Select starting and destination waypoints from dropdowns, or isolate specific Pedway sections and elevation levels on the map.
- **Full-Network Routing:** Automatically connects isolated Pedway islands (such as Apparel Center across the Chicago River) to the main Loop network, showing total walking distance and ETA.
- **Turn-by-Turn Navigation:** Generates human-readable compass and turn instructions, highlights the next turn waypoint, and dims already-walked segments.
- **Dual GPS & Underground Modes:**
  - **Live Browser GPS:** Tracks your live position with off-route detection and one-tap rerouting from your current location.
  - **Manual Turn-by-Turn:** Step through turns with **Prev / Next** controls when satellite GPS loses signal underground.
- **Voice Guidance:** Speaks turn-by-turn directions aloud using the browser's built-in Web Speech API with adjustable speech speed.
- **Mobile & Desktop Ready:** Wide map with a compact directions panel on desktop; stacked, touch-friendly layout on mobile.

## How It Works (Technical Breakdown)

Raw municipal GeoJSON line data isn't immediately routable out of the box. This app processes `Pedway_Routes.geojson` into a connected navigation graph on startup:

1. **Intersection Noding & Metadata Preservation:** Uses Shapely's `unary_union` to split intersecting and touching `LineString` geometries at shared vertices, then maps route names and level categories back onto every edge via an `STRtree` spatial index.
2. **Distance-Weighted Graph:** Edges are weighted by real-world Haversine distance (in meters) rather than vertex count, and waypoint routes anchor to section midpoints so adjacent sections produce complete turn-by-turn paths.
3. **Automatic Gap Bridging:** Runs Kruskal's Minimum Spanning Tree across disconnected graph components to bridge physical gaps and isolated islands. Surface bridges carry a slight routing penalty (`1.5×`) so the engine prefers staying inside the Pedway, and are rendered as **dashed red lines**.
4. **Maneuver Generation:** Computes compass bearings and turn angles across consecutive edges, filtering minor geometry jitter to group straight corridors into clean navigation steps.

## Tech Stack

- **App Framework:** [Streamlit](https://streamlit.io/)
- **Geospatial & Mapping:** GeoPandas, Shapely, Folium, `streamlit-folium`
- **Graph & Routing:** NetworkX, NumPy, Pandas
- **GPS & Audio:** `streamlit-js-eval` (optional browser geolocation bridge), Folium `LocateControl`, Web Speech API

## Instructions for local use

### 1. Clone the repository
```bash
git clone https://github.com/ijo-ghithuber27/Pedway_Navigator.git
cd Pedway_Navigator
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

> **GPS Note:** Browsers require a secure context (`HTTPS` or `localhost`) to share live geolocation. Live Browser GPS works automatically when running locally or when deployed to Streamlit Community Cloud.

## Project Structure

```text
Pedway_Navigator/
├── app.py                   # Main Streamlit application & routing engine
├── Pedway_Routes.geojson    # Chicago Pedway spatial dataset
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## Source

- **Data Source:** [Chicago Data Portal](https://data.cityofchicago.org/) (`Pedway_Routes.geojson`).
  
## Limitations
- **Underground GPS:** Smartphone GPS cannot maintain a satellite lock underground; use **Manual Turn-by-Turn** mode while below street level.
- **Surface Bridges:** Dashed red connections between disconnected Pedway clusters represent straight-line walking estimates rather than sidewalk-snapped street routing.

## Contributions from AI and Acknowledgements

Built with collaborative assistance from:
- **Gemini-Neon** — Graph noding, gap-bridging algorithm, turn-by-turn engine, voice guidance, and responsive UI
- **Qwen3** — Local prototyping and development assistance
- **Gemma4** — Local prototyping and development assistance
