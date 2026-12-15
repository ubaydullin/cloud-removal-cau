import { useCallback, useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Polygon, Rectangle, useMap, useMapEvents } from 'react-leaflet';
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
// The control panel floats over the left side of the map on wide screens.
const panelWidth = () => (window.innerWidth > 1000 ? 420 : 0);

interface ClickHandlerProps {
  onPick: (point: LocationPoint) => void;
}

function ClickHandler({ onPick }: ClickHandlerProps) {
  useMapEvents({
    click(e) {
      onPick({ lon: Number(e.latlng.lng.toFixed(6)), lat: Number(e.latlng.lat.toFixed(6)) });
    },
  });
  return null;
}

// Bring the point into view, close enough to see the patch.
function FollowPoint({ point }: { point: LocationPoint | null }) {
  const map = useMap();
  useEffect(() => {
    if (!point) return;
    if (map.getZoom() < PATCH_ZOOM - 2) map.setView([point.lat, point.lon], PATCH_ZOOM);
    else if (!map.getBounds().contains([point.lat, point.lon])) map.setView([point.lat, point.lon]);
  }, [map, point]);
  return null;
}

interface MapViewProps {
  point: LocationPoint | null;
  onPick: (point: LocationPoint) => void;
}

export function MapView({ point, onPick }: MapViewProps) {
  const handlePick = useCallback((p: LocationPoint) => onPick(p), [onPick]);

  return (
    <div className="map-view">
      <MapContainer
        {...(point ? { center: [point.lat, point.lon] as [number, number], zoom: PATCH_ZOOM } : { bounds: COUNTRY_BOUNDS, boundsOptions: { paddingTopLeft: [panelWidth(), 0] as [number, number] } })}
        className="map-view__container"
        zoomControl={false}
      >
        <TileLayer
          attribution="Tiles &copy; Esri"
          url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
          maxZoom={19}
        />
        <TileLayer
          attribution="Labels &copy; Esri"
          url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
          maxZoom={19}
        />
        {/* world with the country cut out: dims the neighbours and draws the border */}
        <Polygon
          positions={[WORLD, ...BORDER]}
          interactive={false}
          pathOptions={{ color: '#3fd6c0', weight: 2.5, fillColor: '#04121c', fillOpacity: 0.55 }}
        />
        <ClickHandler onPick={handlePick} />
        <FollowPoint point={point} />
        {point && (
          <>
            <Marker position={[point.lat, point.lon]} icon={selectedPointIcon} />
            <Rectangle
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

      {!point && (
        <div className="map-view__hint">
          <span className="map-view__hint-dot" />
          Click a place in Uzbekistan to select the centre of the analysis patch
        </div>
      )}
    </div>
  );
}
