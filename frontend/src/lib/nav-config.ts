import {
  LayoutDashboard,
  Boxes,
  FlaskConical,
  ListChecks,
  LineChart,
  Cpu,
  Sparkles,
  Layers,
  GitCompare,
  FileText,
  Settings,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  title: string;
  href: string;
  icon: LucideIcon;
}

export const NAV_ITEMS: NavItem[] = [
  { title: "Overview", href: "/", icon: LayoutDashboard },
  { title: "Model Registry", href: "/models", icon: Boxes },
  { title: "Benchmark Lab", href: "/benchmarks", icon: FlaskConical },
  { title: "Jobs", href: "/jobs", icon: ListChecks },
  { title: "Analytics", href: "/analytics", icon: LineChart },
  { title: "GPU Monitoring", href: "/gpu", icon: Cpu },
  { title: "Quality Evaluation", href: "/quality", icon: Sparkles },
  { title: "Quantization", href: "/quantization", icon: Layers },
  { title: "Inference Engines", href: "/engines", icon: GitCompare },
  { title: "Reports", href: "/reports", icon: FileText },
  { title: "Settings", href: "/settings", icon: Settings },
];
