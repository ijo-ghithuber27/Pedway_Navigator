import geopandas as gpd
import folium

path_to_file = "Pedway_Routes.geojson"
df = gpd.read_file(path_to_file)

for col in df.columns:
    if 'datetime' in str(df[col].dtype):
        df[col] = df[col].astype(str)

# 3. Create the base map
first_geometry = df.geometry.iloc[0]
lat = first_geometry.centroid.y
lon = first_geometry.centroid.x
m = folium.Map(location=[lat, lon], zoom_start=16, tiles='OpenStreetMap')

# 4. THE MANUAL LOOP (The "No-Fail" Method)
# Instead of letting Folium handle the whole file, we loop through every row 
# and add it one by one. This is slower but much more reliable.
print("Building map manually... please wait...")

for index, row in df.iterrows():
    # Create a tiny individual GeoJSON for just this single row/line
    # This bypasses the 'properties' dictionary issues
    geo_data = row.geometry
    
    # Create a popup with the name
    # We use 'row['ped_route']' because your scan showed it is a column
    popup_text = f"Route: {row['ped_route']}"
    
    # Create the map element
    folium.GeoJson(
        geo_data,
        tooltip=popup_text
    ).add_to(m)

# 5. Save and Print
output_file = "pedway_map_test.html"
m.save(output_file)

print(f"SUCCESS! Open '{output_file}' in your web browser.")