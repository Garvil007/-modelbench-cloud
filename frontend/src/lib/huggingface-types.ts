export interface HFModelSummary {
  hf_model_id: string;
  name: string;
  author: string | null;
  architecture: string | null;
  task: string | null;
  license: string | null;
  downloads: number | null;
  likes: number | null;
  tags: string[];
  is_gated: boolean;
  is_private: boolean;
  parameters_billion: number | null;
  parameters_estimated: boolean;
  model_url: string;
  last_modified: string | null;
}

export interface HFModelDetail extends HFModelSummary {
  model_formats: string[];
  quantization_formats: string[];
  estimated_memory_gb: number | null;
  sibling_files: string[];
  card_summary: string | null;
}

export interface HFSearchResult {
  items: HFModelSummary[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface RegisteredModel {
  id: string;
  name: string;
  provider: string;
  family: string | null;
  parameters_billion: number | null;
  context_length: number | null;
  description: string | null;
  source: "manual" | "huggingface";
  hf_model_id: string | null;
  author: string | null;
  architecture: string | null;
  task: string | null;
  license: string | null;
  downloads: number | null;
  tags: string[] | null;
  model_format: string | null;
  quantization_formats: string[] | null;
  selected_quantization: string | null;
  model_url: string | null;
  estimated_memory_gb: number | null;
  created_at: string;
  updated_at: string;
}
