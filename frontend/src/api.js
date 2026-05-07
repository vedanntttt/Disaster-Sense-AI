import axios from "axios";

const API_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

const api = axios.create({
  baseURL: API_URL,
  timeout: 30000,
});

export const predict = (text) => api.post("/predict", { text });
export const getStats = () => api.get("/dashboard/stats");
export const getFeed = (limit = 50) => api.get(`/dashboard/feed?limit=${limit}`);
export const getAlerts = (limit = 20) => api.get(`/dashboard/alerts?limit=${limit}`);
export const getDistribution = () => api.get("/dashboard/distribution");
export const getLocations = (limit = 100) => api.get(`/dashboard/locations?limit=${limit}`);
export const getResearchMetrics = () => api.get("/research/metrics");
export const getHealth = () => api.get("/health");
export const getBatchFeed = (limit = 200) => api.get(`/batch-predict?limit=${limit}`, { timeout: 120000 });
export const getActiveModel = () => api.get("/model");
export const setActiveModel = (model) => api.post("/model", { model });
export const startPipeline = () => api.post("/admin/pipeline/start");
export const stopPipeline = () => api.post("/admin/pipeline/stop");
export const getPipelineStatus = () => api.get("/admin/pipeline/status");

export default api;
