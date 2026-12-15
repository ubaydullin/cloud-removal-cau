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

export async function searchCloudyImages(params: SearchParams): Promise<SearchResponse> {
  try {
    const { data } = await client.post<SearchResponse>('/api/search', params);
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}

export async function analyzeImage(params: SearchParams, signal?: AbortSignal): Promise<AnalyzeResponse> {
  try {
    const { data } = await client.post<AnalyzeResponse>('/api/analyze', params, { signal });
    return data;
  } catch (err) {
    if (axios.isAxiosError(err) && err.code === 'ERR_CANCELED') {
      throw new ApiError('Cancelled', 499);
    }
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
