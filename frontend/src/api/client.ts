import axios from 'axios';
import type { SearchParams, SearchResponse, AnalyzeResponse, UploadAnalyzeResponse, UploadFiles, BackendStatus, NdviSeriesResponse } from '../types';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const client = axios.create({
  baseURL: BASE_URL,
  timeout: 180_000, // GEE requests and inference can be slow.
  headers: { 'Content-Type': 'application/json' },
});

export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function toApiError(err: unknown): ApiError {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (detail) return new ApiError(detail, err.response?.status);
    if (err.code === 'ECONNABORTED') {
      return new ApiError('Request timed out — the server did not respond. Please try again.');
    }
    if (!err.response) {
      return new ApiError('Unable to connect to the backend server. Verify that it is running.');
    }
    return new ApiError(err.message, err.response.status);
  }
  return new ApiError('An unexpected error occurred.');
}

// Identical requests share one promise, so work started early (a picked point, a selected card)
// is simply picked up by the button click. Failures are forgotten and can be retried.
const shared = new Map<string, Promise<unknown>>();

function once<T>(name: string, params: SearchParams, request: () => Promise<T>): Promise<T> {
  const key = name + JSON.stringify(params);
  const known = shared.get(key);
  if (known) return known as Promise<T>;
  const promise = request();
  shared.set(key, promise);
  promise.catch(() => shared.delete(key));
  if (shared.size > 12) shared.delete(shared.keys().next().value!); // results hold several MB of images
  return promise;
}

export const searchCloudyImages = (params: SearchParams) => once('search', params, () => requestSearch(params));
export const analyzeImage = (params: SearchParams) => once('analyze', params, () => requestAnalysis(params));

async function requestSearch(params: SearchParams): Promise<SearchResponse> {
  try {
    const { data } = await client.post<SearchResponse>('/api/search', params);
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}

async function requestAnalysis(params: SearchParams): Promise<AnalyzeResponse> {
  try {
    const { data } = await client.post<AnalyzeResponse>('/api/analyze', params);
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function analyzeUpload(files: UploadFiles): Promise<UploadAnalyzeResponse> {
  const form = new FormData();
  if (files.combined) form.append('combined_file', files.combined);
  if (files.sar) form.append('sar_file', files.sar);
  if (files.s2) form.append('s2_file', files.s2);
  if (files.prior) form.append('prior_file', files.prior);
  try {
    // Do not set Content-Type manually; Axios adds the multipart boundary.
    const { data } = await client.post<UploadAnalyzeResponse>('/api/analyze-upload', form, {
      headers: { 'Content-Type': undefined },
    });
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function getBackendStatus(): Promise<BackendStatus> {
  try {
    const { data } = await client.get<BackendStatus>('/api/status');
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function fetchNdviSeries(params: SearchParams): Promise<NdviSeriesResponse> {
  try {
    const { data } = await client.post<NdviSeriesResponse>('/api/ndvi-series', params, {
      timeout: 600_000, // reconstruction of up to 4 cloudy dates is slow.
    });
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}
