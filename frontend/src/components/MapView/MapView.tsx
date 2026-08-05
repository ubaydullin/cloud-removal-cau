import { useCallback } from 'react';
import { MapContainer, TileLayer, Marker, Circle, useMapEvents } from 'react-leaflet';
import type { LatLngExpression } from 'leaflet';
import L from 'leaflet';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';
import type { LocationPoint } from '../../types';
import './MapView.css';

// Leaflet + Vite bundling uchun standart marker ikonkasini qo'lda ulash
const defaultIcon = L.icon({
  iconUrl: markerIcon,
  iconRetinaUrl: markerIcon2x,
  shadowUrl: markerShadow,
  iconSize: [25, 41],
  iconAnchor: [12, 41],
});

// Backend tomonda AOI nuqta atrofida 640m buffer olinadi (services/gee_service.py -> _get_region)
const AOI_RADIUS_METERS = 640;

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
        {point && (
          <>
            <Marker position={[point.lat, point.lon]} icon={defaultIcon} />
            <Circle
              center={[point.lat, point.lon]}
              radius={AOI_RADIUS_METERS}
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
          Tahlil qilinadigan hududni tanlash uchun xaritaga bosing
        </div>
      )}
    </div>
  );
}
