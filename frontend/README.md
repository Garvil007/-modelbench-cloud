# ModelBench Cloud frontend

Next.js (App Router), TypeScript, Tailwind CSS, shadcn/ui and Recharts. It only talks to
the ModelBench API.

```bash
npm ci
cp .env.example .env.local
npm run dev          # http://localhost:3000, needs a running API
```

| Command | Purpose |
|---|---|
| `npm run lint`, `npx tsc --noEmit` | Static checks |
| `npm test` | Unit and component tests |
| `npm run build` | Production build; needs `NEXT_PUBLIC_API_URL` |
| `npm run test:e2e`, `npm run test:smoke` | Browser tests against a running stack |

| Folder | Content |
|---|---|
| `src/app/(dashboard)` | One folder per page |
| `src/components` | Components by feature; `ui` has the shadcn primitives |
| `src/hooks` | Loading, polling and shared data |
| `src/lib` | API client, types and formatting |

Setup of the whole project: [docs/installation.md](../docs/installation.md).
