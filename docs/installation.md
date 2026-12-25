# Installation

## Prerequisites

- Node.js 20+ and npm
- Python 3.12+
- Docker + Docker Compose

## Option A — Docker Compose (recommended, api + worker + postgres + redis)

```bash
git clone <repo-url> modelbench-cloud
cd modelbench-cloud
cp backend/.env.example backend/.env
cp workers/.env.example workers/.env
docker compose up --build
```

Verify:

- API health: `curl http://localhost:8000/api/v1/health`
- API docs: http://localhost:8000/docs

Run frontend separately (see Option B) — it is never part of the Docker
Compose stack, matching the "frontend independently runnable" requirement.

## Option B — Frontend (always run independently)

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open http://localhost:3000.

## Option C — Backend/workers without Docker

Backend:

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Requires a running Postgres + Redis reachable at the URLs in `backend/.env`
(point at `localhost` if you only started those two via
`docker compose up postgres redis`).

Worker:

```bash
cd workers
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
celery -A app.celery_app worker --loglevel=info
```

## Verifying the foundation

1. `docker compose up --build` — postgres and redis report healthy.
2. `curl http://localhost:8000/api/v1/health` → `"success": true`, `"status": "ok"`.
3. `cd frontend && npm run dev` → http://localhost:3000 renders the sidebar
   shell and Overview page.
4. `cd backend && venv\Scripts\python -m pytest` → passes.
5. `cd workers && venv\Scripts\python -m pytest` → passes.
