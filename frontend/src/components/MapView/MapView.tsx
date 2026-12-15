import { useEffect, useRef, useState } from 'react';
import * as maplibregl from 'maplibre-gl';
import type { GeoJSONSource, LngLatBoundsLike, StyleSpecification } from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import 'maplibre-gl/dist/maplibre-gl.css';
import uzbekistan from '../../assets/uzbekistan.json'; // Natural Earth 1:10m, public domain
import type { LocationPoint } from '../../types';
import './MapView.css';

maplibregl.setWorkerUrl(workerUrl);

const PATCH_SIDE_METERS = 2560; // 256 px at 10 m
const PATCH_ZOOM = 12.2;
const CITY_ZOOM = 11;
const FLIGHT_MS = 1100;

const RINGS = (uzbekistan as [number, number][][]).map((ring) => ring.map(([lat, lon]) => [lon, lat]));
const ENCLAVE = RINGS[2]; // foreign territory inside the country
const COUNTRY = RINGS.filter((ring) => ring !== ENCLAVE);
const WORLD = [[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]];
const COUNTRY_BOUNDS: LngLatBoundsLike = [
  [Math.min(...COUNTRY.flat().map((c) => c[0])), Math.min(...COUNTRY.flat().map((c) => c[1]))],
  [Math.max(...COUNTRY.flat().map((c) => c[0])), Math.max(...COUNTRY.flat().map((c) => c[1]))],
];

const CITIES: [string, number, number][] = [
  ['Tashkent', 41.311, 69.28], ['Samarkand', 39.654, 66.975], ['Bukhara', 39.775, 64.43], ['Khorezm', 41.65, 60.45],
  ['Karshi', 38.86, 65.79], ['Termez', 37.3, 67.22], ['Fergana', 40.45, 70.95], ['Namangan', 41.02, 71.55],
];

const esri = (service: string) => ({
  type: 'raster' as const,
  tiles: [`https://server.arcgisonline.com/ArcGIS/rest/services/${service}/MapServer/tile/{z}/{y}/{x}`],
  tileSize: 256,
  maxzoom: 18,
  attribution: 'Tiles &copy; Esri',
});

const polygon = (...coordinates: number[][][]) =>
  ({ type: 'Feature' as const, properties: {}, geometry: { type: 'Polygon' as const, coordinates } });

const STYLE: StyleSpecification = {
  version: 8,
  sources: {
    imagery: esri('World_Imagery'),
    labels: esri('Reference/World_Boundaries_and_Places'),
    // The world with the country cut out: dims the neighbours.
    outside: { type: 'geojson', data: { type: 'FeatureCollection', features: [polygon(WORLD, ...COUNTRY), polygon(ENCLAVE)] } },
    border: { type: 'geojson', data: { type: 'Feature', properties: {}, geometry: { type: 'MultiLineString', coordinates: RINGS } } },
    patch: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
  },
  layers: [
    { id: 'background', type: 'background', paint: { 'background-color': '#0b1012' } },
    {
      id: 'imagery', type: 'raster', source: 'imagery',
      paint: { 'raster-saturation': -0.25, 'raster-brightness-max': 0.85, 'raster-contrast': 0.08, 'raster-fade-duration': 150 },
    },
    { id: 'outside', type: 'fill', source: 'outside', paint: { 'fill-color': '#04121c', 'fill-opacity': 0.55, 'fill-antialias': false } },
    { id: 'labels', type: 'raster', source: 'labels', paint: { 'raster-opacity': 0.8, 'raster-fade-duration': 150 } },
    { id: 'border', type: 'line', source: 'border', paint: { 'line-color': '#3fd6c0', 'line-width': 2.5 } },
    { id: 'patch-fill', type: 'fill', source: 'patch', paint: { 'fill-color': '#3fd6c0', 'fill-opacity': 0.08 } },
    { id: 'patch-line', type: 'line', source: 'patch', paint: { 'line-color': '#3fd6c0', 'line-width': 1.5 } },
  ],
};

// The control panel floats over the left side of the map on wide screens.
const panelPadding = () => (window.innerWidth > 1000 ? { left: 420, top: 30, right: 30, bottom: 110 } : 20);
const panelOffset = (): [number, number] => (window.innerWidth > 1000 ? [200, 0] : [0, 0]);

function patchSquare({ lon, lat }: LocationPoint) {
  const dLat = PATCH_SIDE_METERS / 2 / 111_320;
  const dLon = dLat / Math.cos((lat * Math.PI) / 180);
  return polygon([
    [lon - dLon, lat - dLat], [lon + dLon, lat - dLat], [lon + dLon, lat + dLat], [lon - dLon, lat + dLat], [lon - dLon, lat - dLat],
  ]);
}

// A wheel zoom that is still easing out would cancel the flight: end it first.
function settle(map: maplibregl.Map) {
  map.scrollZoom.disable();
  map.scrollZoom.enable();
  return map.stop();
}

const toPoint = ({ lng, lat }: maplibregl.LngLat): LocationPoint => ({ lon: Number(lng.toFixed(6)), lat: Number(lat.toFixed(6)) });

interface MapViewProps {
  point: LocationPoint | null;
  onPick: (point: LocationPoint) => void;
}

export function MapView({ point, onPick }: MapViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markerRef = useRef<maplibregl.Marker | null>(null);
  const onPickRef = useRef(onPick);
  const firstPointRef = useRef(point);
  const [failed, setFailed] = useState(false);

  useEffect(() => { onPickRef.current = onPick; }, [onPick]);

  useEffect(() => {
    const start = firstPointRef.current;
    let map: maplibregl.Map;
    try {
      map = new maplibregl.Map({
        container: containerRef.current!,
        style: STYLE,
        ...(start
          ? { center: [start.lon, start.lat] as [number, number], zoom: PATCH_ZOOM }
          : { bounds: COUNTRY_BOUNDS, fitBoundsOptions: { padding: panelPadding() } }),
        minZoom: 3,
        maxZoom: 18,
        maxPitch: 0,
        dragRotate: false,
        pitchWithRotate: false,
        renderWorldCopies: false,
        attributionControl: { compact: true },
      });
    } catch {
      setFailed(true); // no WebGL: coordinates can still be typed
      return;
    }
    map.touchZoomRotate.disableRotation();
    map.keyboard.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
    map.addControl(new maplibregl.ScaleControl(), 'bottom-left');
    map.on('click', (e) => onPickRef.current(toPoint(e.lngLat)));
    mapRef.current = map;
    return () => {
      markerRef.current = null;
      mapRef.current = null;
      map.remove();
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !point) return;
    const at: [number, number] = [point.lon, point.lat];
    if (!markerRef.current) {
      const element = document.createElement('div');
      element.className = 'map-view__marker';
      element.append(document.createElement('i'));
      const marker = new maplibregl.Marker({ element, draggable: true }).setLngLat(at).addTo(map);
      marker.on('dragend', () => onPickRef.current(toPoint(marker.getLngLat())));
      markerRef.current = marker;
    }
    markerRef.current.setLngLat(at);

    const drawPatch = () => map.getSource<GeoJSONSource>('patch')?.setData(patchSquare(point));
    if (map.getSource('patch')) drawPatch();
    else map.once('styledata', drawPatch);

    // Bring the point into view, close enough to see the patch.
    if (map.getZoom() < PATCH_ZOOM - 2) settle(map).flyTo({ center: at, zoom: PATCH_ZOOM, offset: panelOffset(), duration: FLIGHT_MS });
    else if (!map.getBounds().contains(at)) settle(map).flyTo({ center: at, offset: panelOffset(), duration: FLIGHT_MS });
  }, [point]);

  return (
    <div className="map-view">
      <div ref={containerRef} className="map-view__container" />

      <nav className="map-view__places" aria-label="Go to a place">
        <button type="button" onClick={() => mapRef.current && settle(mapRef.current).fitBounds(COUNTRY_BOUNDS, { padding: panelPadding(), duration: FLIGHT_MS })}>
          All Uzbekistan
        </button>
        {CITIES.map(([name, lat, lon]) => (
          <button
            key={name}
            type="button"
            onClick={() => mapRef.current && settle(mapRef.current).flyTo({ center: [lon, lat], zoom: CITY_ZOOM, offset: panelOffset(), duration: FLIGHT_MS })}
          >
            {name}
          </button>
        ))}
      </nav>

      {!point && (
        <div className="map-view__hint">
          <span className="map-view__hint-dot" />
          {failed ? 'The map needs WebGL. Enter the coordinates instead.' : 'Click a place in Uzbekistan to select the centre of the analysis patch'}
        </div>
      )}
    </div>
  );
}
