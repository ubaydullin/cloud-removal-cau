import { useEffect, useMemo, useState } from 'react';
import { MapContainer, Marker, Polygon, Rectangle, ScaleControl, TileLayer, ZoomControl, useMap, useMapEvents } from 'react-leaflet';
import L from 'leaflet';
import uzbekistan from '../../assets/uzbekistan.json'; // Natural Earth 1:10m, public domain
import type { LocationPoint } from '../../types';
import './MapView.css';

const selectedPointIcon = L.divIcon({
  className: 'map-view__marker-shell',
  html: '<span class="map-view__marker"><i></i></span>',
  iconSize: [34, 34],
  iconAnchor: [17, 17],
});

const PATCH_SIDE_METERS = 2560; // 256 px at 10 m

const BORDER = uzbekistan as [number, number][][];
const COUNTRY_BOUNDS = L.latLngBounds(BORDER.flat());
const WORLD: [number, number][] = [[-90, -180], [-90, 180], [90, 180], [90, -180]];
const PATCH_ZOOM = 13;
const CITY_ZOOM = 12;
const FLIGHT = { duration: 0.9, easeLinearity: 0.2 };
// Drawn well beyond the view, so the dimmed neighbours never end at an edge while dragging.
const WIDE_RENDERER = L.svg({ padding: 1 });
const CITIES: [string, number, number][] = [
  ['Tashkent', 41.311, 69.28], ['Samarkand', 39.654, 66.975], ['Bukhara', 39.775, 64.43], ['Khorezm', 41.65, 60.45],
  ['Karshi', 38.86, 65.79], ['Termez', 37.3, 67.22], ['Fergana', 40.45, 70.95], ['Namangan', 41.02, 71.55],
];
// The control panel floats over the left side of the map on wide screens.
const panelWidth = () => (window.innerWidth > 1000 ? 420 : 0);

const toPoint = ({ lat, lng }: L.LatLng): LocationPoint => ({ lon: Number(lng.toFixed(6)), lat: Number(lat.toFixed(6)) });

interface ClickHandlerProps {
  onPick: (point: LocationPoint) => void;
}

function ClickHandler({ onPick }: ClickHandlerProps) {
  useMapEvents({
    click(e) {
      onPick(toPoint(e.latlng));
    },
  });
  return null;
}

// Bring the point into view, close enough to see the patch.
function FollowPoint({ point }: { point: LocationPoint | null }) {
  const map = useMap();
  useEffect(() => {
    if (!point) return;
    if (map.getZoom() < PATCH_ZOOM - 2) map.flyTo([point.lat, point.lon], PATCH_ZOOM, FLIGHT);
    else if (!map.getBounds().contains([point.lat, point.lon])) map.flyTo([point.lat, point.lon], map.getZoom(), FLIGHT);
  }, [map, point]);
  return null;
}

interface MapViewProps {
  point: LocationPoint | null;
  onPick: (point: LocationPoint) => void;
}

export function MapView({ point, onPick }: MapViewProps) {
  const [map, setMap] = useState<L.Map | null>(null);
  const dragHandlers = useMemo(
    () => ({ dragend: (e: L.DragEndEvent) => onPick(toPoint((e.target as L.Marker).getLatLng())) }),
    [onPick],
  );

  return (
    <div className="map-view">
      <MapContainer
        ref={setMap}
        {...(point ? { center: [point.lat, point.lon] as [number, number], zoom: PATCH_ZOOM } : { bounds: COUNTRY_BOUNDS, boundsOptions: { paddingTopLeft: [panelWidth(), 0] as [number, number] } })}
        className="map-view__container"
        zoomControl={false}
        minZoom={4}
        wheelPxPerZoomLevel={80}
        wheelDebounceTime={20}
      >
        <TileLayer
          attribution="Tiles &copy; Esri"
          url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
          maxZoom={19}
          keepBuffer={5}
        />
        <TileLayer
          attribution="Labels &copy; Esri"
          url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
          maxZoom={19}
          keepBuffer={5}
        />
        {/* world with the country cut out: dims the neighbours and draws the border */}
        <Polygon
          positions={[WORLD, ...BORDER]}
          renderer={WIDE_RENDERER}
          interactive={false}
          pathOptions={{ color: '#3fd6c0', weight: 2.5, fillColor: '#04121c', fillOpacity: 0.55 }}
        />
        <ZoomControl position="topright" />
        <ScaleControl position="bottomleft" imperial={false} />
        <ClickHandler onPick={onPick} />
        <FollowPoint point={point} />
        {point && (
          <>
            <Marker position={[point.lat, point.lon]} icon={selectedPointIcon} draggable autoPan eventHandlers={dragHandlers} />
            <Rectangle
              interactive={false}
              bounds={L.latLng(point.lat, point.lon).toBounds(PATCH_SIDE_METERS)}
              pathOptions={{
                color: '#3fd6c0',
                weight: 1.5,
                fillColor: '#3fd6c0',
                fillOpacity: 0.08,
              }}
            />
          </>
        )}
      </MapContainer>

      <nav className="map-view__places" aria-label="Go to a place">
        <button
          type="button"
          onClick={() => map?.flyToBounds(COUNTRY_BOUNDS, { ...FLIGHT, paddingTopLeft: [panelWidth(), 0] })}
        >
          All Uzbekistan
        </button>
        {CITIES.map(([name, lat, lon]) => (
          <button key={name} type="button" onClick={() => map?.flyTo([lat, lon], CITY_ZOOM, FLIGHT)}>{name}</button>
        ))}
      </nav>

      {!point && (
        <div className="map-view__hint">
          <span className="map-view__hint-dot" />
          Click a place in Uzbekistan to select the centre of the analysis patch
        </div>
      )}
    </div>
  );
}
