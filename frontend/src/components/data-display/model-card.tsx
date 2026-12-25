import { Boxes } from "lucide-react";

export interface ModelCardData {
  id: string;
  name: string;
  architecture: string;
  paramsBillion: number;
  license: string;
}

export function ModelCard({ model }: { model: ModelCardData }) {
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4 transition-colors hover:border-foreground/15">
      <div className="flex items-center gap-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-accent">
          <Boxes className="h-4 w-4 text-accent-foreground" />
        </div>
        <div className="flex flex-col">
          <span className="text-sm font-medium">{model.name}</span>
          <span className="text-xs text-muted-foreground">{model.architecture}</span>
        </div>
      </div>
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <span>{model.paramsBillion}B params</span>
        <span>·</span>
        <span>{model.license}</span>
      </div>
    </div>
  );
}
