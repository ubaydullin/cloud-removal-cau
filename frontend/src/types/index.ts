export interface LocationPoint {
  lon: number;
  lat: number;
}

export interface SearchParams extends LocationPoint {
  start_date: string;
  end_date: string;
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

export interface VegetationReport {
  mean_ndvi: number;
  dense: number;
  moderate: number;
  sparse: number;
  bare: number;
  declined: number | null;
}

export interface WaterReport {
  new: number;
  usual: number;
}

export interface AnalyzeMetadata {
  vegetation: VegetationReport | null;
  water: WaterReport | null;
  s2_date: string;
  prior_date: string | null;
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
  // Base64 PNG values without a data-URL prefix.
  cloudy_img: string;
  cleaned_img: string;
  sar_img: string;
  ground_truth_img: string;
  prior_img: string | null;
  vegetation_img: string | null;
  water_img: string | null;
  metadata: AnalyzeMetadata;
}

export interface UploadDiagnostics {
  vegetation: VegetationReport | null;
  water?: null;
  input_mode: 'combined' | 'separate';
  b10_zero_inserted: boolean;
  warnings: string[];
  model_input_shape: number[];
  [key: string]: unknown;
}

export interface UploadAnalyzeResponse {
  status: string;
  cloudy_img: string;
  cleaned_img: string;
  sar_img: string;
  ground_truth_img: null;
  prior_img: string | null;
  vegetation_img: string | null;
  water_img?: null;
  metadata: UploadDiagnostics;
}

export type AnalysisResult = AnalyzeResponse | UploadAnalyzeResponse;

export interface BackendStatus {
  gee_ready: boolean;
  model_mode: 'neural' | 'demo_baseline';
  weights_path: string;
  weights_found: boolean;
}

export interface NdviPoint {
  date: string;
  ndvi: number | null;
  cloud_percent: number;
  source: string;
  s1_date?: string;
  error?: string;
}

export interface NdviSeriesResponse {
  status: string;
  model_mode: string;
  points: NdviPoint[];
}

export type CloudSeverity = 'low' | 'medium' | 'high';

export function cloudSeverity(percent: number): CloudSeverity {
  if (percent < 20) return 'low';
  if (percent < 60) return 'medium';
  return 'high';
}

export interface UploadFiles {
  combined?: File;
  sar?: File;
  s2?: File;
  prior?: File;
}
