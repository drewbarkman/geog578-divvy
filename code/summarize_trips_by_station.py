import re
import pandas as pd
import geopandas as gpd

# read all files in
divvy_stations = gpd.read_file('../data/divvy_stations.shp')
divvy_trips = pd.read_csv('../data/large_files/DivvyTripsSummer22.csv')
overpass = gpd.read_file('../data/overpass_query.geojson')

# convert divvytrip start/end from str to timestamp
divvy_trips['started_at'] = pd.to_datetime(divvy_trips['started_at'], format = "mixed")
divvy_trips['ended_at'] = pd.to_datetime(divvy_trips['ended_at'], format = "mixed")

# filter out trips without a start/end station
station_info_present = (~divvy_trips['start_station_name'].isna()) & (~divvy_trips['end_station_name'].isna())
divvy_trips = divvy_trips[station_info_present]

# filter out rides too short or too long
divvy_trips['ride_length_timestamp'] = divvy_trips['ended_at'] - divvy_trips['started_at']
divvy_trips['ride_length_minutes'] = divvy_trips['ride_length_timestamp'].dt.total_seconds()/60

lower = divvy_trips['ride_length_minutes'].quantile(.025)
upper = divvy_trips['ride_length_minutes'].quantile(.975)

time_filter = (divvy_trips['ride_length_minutes'] >= lower) & (divvy_trips['ride_length_minutes'] <= upper)
divvy_trips_clean = divvy_trips[time_filter]

# normalize station names for better join
def norm(s):
    s = s.lower().replace("&", " and ")
    s = re.sub(r"\(.*?\)|\*", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())

# words ignored in the loose pass: directionals, street types, filler
DROP = {"n", "s", "e", "w", "ave", "av", "st", "rd", "blvd", "dr", "pl", "ct",
        "ter", "pkwy", "and", "public", "rack", "city", "of", "chicago", 
        "vaccination", "site", "truman", "college"}

def loose(s):
    return " ".join(t for t in norm(s).split() if t not in DROP)

divvy_trips_clean['start_station_loose'] = divvy_trips_clean['start_station_name'].dropna().apply(loose)
divvy_trips_clean['end_station_loose'] = divvy_trips_clean['end_station_name'].dropna().apply(loose)

start_ride_count = divvy_trips_clean['start_station_loose'].value_counts() 
end_ride_count = divvy_trips_clean['end_station_loose'].value_counts() 
total_counts = start_ride_count.add(end_ride_count, fill_value=0)
count_days = divvy_trips_clean['started_at'].dt.date.drop_duplicates().count()
ridership_by_day = total_counts.sort_values(ascending=False) / count_days

# find percent members
divvy_trips_clean['is_member'] = (divvy_trips['member_casual'] == 'member')

member_count_start = (
    divvy_trips_clean
    .groupby('start_station_loose')['is_member']
    .sum()
    # .mul(100)
    .rename('member_count_in')
)

member_count_end = (
    divvy_trips_clean
    .groupby('end_station_loose')['is_member']
    .sum()
    # .mul(100)
    .rename('member_count_out')
)

total_members = member_count_start.add(member_count_end, fill_value=0)
percent_members = (total_members / total_counts) * 100


ride_length_in = (
    divvy_trips_clean
    .groupby('start_station_loose')['ride_length_timestamp']
    .sum()
    .rename('ride_length')
)

ride_length_out = (
    divvy_trips_clean
    .groupby('end_station_loose')['ride_length_timestamp']
    .sum()
    .rename('ride_length')
)

total_ride_time = (ride_length_in.add(ride_length_out, fill_value=pd.Timedelta(0)))
average_ride_time =  total_ride_time / total_counts
average_ride_time_min = average_ride_time.dt.total_seconds()/60


df = pd.concat([ridership_by_day, percent_members, average_ride_time_min], axis=1)
df = df.reset_index().rename({
    'start_station_loose': 'station',
    'count': 'ridership_by_day',
    0: 'percent_members',
    1: 'average_ride_time_min'}, axis = 1)

overpass_simple = overpass[['name', 'geometry']]
overpass_simple = overpass_simple.rename({'name': 'station_na'}, axis = 1)
divvy_stations = divvy_stations.to_crs('EPSG:4326')
divvy_plus_overpass = pd.concat([divvy_stations, overpass_simple])

divvy_plus_overpass = divvy_plus_overpass.reset_index(drop=True)
divvy_plus_overpass['station_loose'] = divvy_plus_overpass['station_na'].dropna().apply(loose)

filter = (divvy_plus_overpass['station_na'].str.endswith('1') | divvy_plus_overpass['station_na'].str.endswith('2'))
divvy_plus_overpass.loc[filter, 'station_loose'] = divvy_plus_overpass[filter]['station_loose'].str[0:-2]

exact = divvy_plus_overpass.merge(
    df,
    left_on='station_loose',
    right_on='station',
    how='inner'
)

export = exact.sort_values(['station_loose', 'id', 'station_na']).drop_duplicates('station_loose', keep = 'first')
export.to_file('../data/divvy_stations_with_info_120326.geojson', driver = 'geojson')