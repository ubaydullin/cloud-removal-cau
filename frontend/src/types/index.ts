// Backend (FastAPI) bilan bir xil shaklda — schemas/requests.py ga mos

export interface LocationPoint {
  lon: number;
  lat: number;
}

export interface SearchParams extends LocationPoint {
  start_date: string; // YYYY-MM-DD
  end_date: string;   // YYYY-MM-DD
}

export interface CandidateImage {
  date: string;
  cloud_percent: number;
  image_id: string;
  thumbnail_url: string | null;
}

export interface SearchResponse {
  status: string;
  candidates: CandidateImage[];
}

export interface AnalyzeMetadata {
  s2_date: string;
  s1_date: string;
  s1_days_gap: number;
  s1_orbit_pass: string;
  s1_platform: string;
  s1_full_roi_coverage: boolean;
  cloud_percent: number;
  reference_date: string;
  reference_cloud_percent: number;
  cloud_probability_threshold: number;
  location: LocationPoint;
}

export interface AnalyzeResponse {
  status: string;
  cloudy_img: string;   // base64 PNG (data yo'q — prefiksiz)
  cleaned_img: string;  // base64 PNG
  sar_img: string;      // base64 PNG (Sentinel-1 VV/VH)
  ground_truth_img: string; // base64 PNG (low-cloud S2 reference)
  metadata: AnalyzeMetadata;
}

export type CloudSeverity = 'low' | 'medium' | 'high';

export function cloudSeverity(percent: number): CloudSeverity {
  if (percent < 20) return 'low';
  if (percent < 60) return 'medium';
  return 'high';
}
