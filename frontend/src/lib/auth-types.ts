export interface CurrentUser {
  id: string;
  email: string;
  full_name: string | null;
  role: "admin" | "member";
}

export interface LoginResult {
  access_token: string;
  expires_at: string;
  user: CurrentUser;
}

export interface HealthStatus {
  status: "ok" | "degraded";
  database: boolean;
  redis: boolean;
  worker: boolean;
  gpu_worker: boolean;
}
