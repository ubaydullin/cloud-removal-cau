import axios from 'axios';
import type { SearchParams, SearchResponse, AnalyzeResponse } from '../types';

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

export async function analyzeImage(params: SearchParams): Promise<AnalyzeResponse> {
  try {
    const { data } = await client.post<AnalyzeResponse>('/api/analyze', params);
    return data;
  } catch (err) {
    throw toApiError(err);
  }
}
