import { useCallback, useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Rectangle, useMap, useMapEvents } from 'react-leaflet';
import type { LatLngExpression } from 'leaflet';
import L from 'leaflet';
import type { LocationPoint } from '../../types';
import './MapView.css';

const selectedPointIcon = L.divIcon({
  className: 'map-view__marker-shell',
  html: '<span class="map-view__marker"><i></i></span>',
  iconSize: [34, 34],
  iconAnchor: [17, 17],
});

const PATCH_SIDE_METERS = 2560; // 256 px at 10 m

const TASHKENT_CENTER: LatLngExpression = [41.3111, 69.2797];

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

// Typed coordinates may be anywhere: bring the point into view.
function FollowPoint({ point }: { point: LocationPoint | null }) {
  const map = useMap();
  useEffect(() => {
    if (point && !map.getBounds().contains([point.lat, point.lon])) map.setView([point.lat, point.lon]);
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
        center={point ? [point.lat, point.lon] : TASHKENT_CENTER}
        zoom={13}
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
          Click the map to select the centre of the analysis patch
        </div>
      )}
    </div>
  );
}
