import {
  LayoutDashboard,
  Boxes,
  FlaskConical,
  LineChart,
  Cpu,
  Sparkles,
  FileText,
  Settings,
  Terminal,
  Gauge,
  Layers,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  title: string;
  href: string;
  icon: LucideIcon;
  description: string;
}

export const NAV_ITEMS: NavItem[] = [
  {
    title: "Overview",
    href: "/",
    icon: LayoutDashboard,
    description: "Your benchmarking activity at a glance",
  },
  {
    title: "Model Registry",
    href: "/models",
    icon: Boxes,
    description: "Models available to benchmark",
  },
  {
    title: "Benchmark Lab",
    href: "/benchmarks",
    icon: FlaskConical,
    description: "Configure and run benchmark jobs",
  },
  {
    title: "Playground",
    href: "/playground",
    icon: Terminal,
    description: "Try prompts against a registered model and engine",
  },
  {
    title: "Load Testing",
    href: "/load-testing",
    icon: Gauge,
    description: "Compare throughput and latency across concurrency levels",
  },
  {
    title: "Quantization",
    href: "/quantization",
    icon: Layers,
    description: "Compare precision and quantization configs for a model",
  },
  {
    title: "Performance",
    href: "/performance",
    icon: LineChart,
    description: "Latency, throughput, and memory trends",
  },
  {
    title: "GPU Monitor",
    href: "/gpu",
    icon: Cpu,
    description: "Live hardware utilization during jobs",
  },
  {
    title: "Quality Evaluation",
    href: "/quality",
    icon: Sparkles,
    description: "Response quality scoring across models",
  },
  {
    title: "Reports",
    href: "/reports",
    icon: FileText,
    description: "Generated benchmark reports",
  },
  {
    title: "Settings",
    href: "/settings",
    icon: Settings,
    description: "Account and workspace preferences",
  },
];

/** Also true on the pages below an item, such as one model's page. */
export function isActiveItem(item: NavItem, pathname: string): boolean {
  if (item.href === "/") return pathname === "/";
  return pathname === item.href || pathname.startsWith(`${item.href}/`);
}

export function getNavItem(href: string): NavItem | undefined {
  return NAV_ITEMS.find((item) => isActiveItem(item, href));
}
