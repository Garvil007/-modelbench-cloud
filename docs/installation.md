# Local setup

## Option A - everything in Docker

Needs Docker with Compose 2.24 or newer.

```bash
docker compose up --build
```

This starts PostgreSQL, Redis, the API, a CPU worker and the frontend, and
applies the migrations. The first build downloads about 1 GB. Then create an
account; the command asks for a password of at least 12 characters:

```bash
docker compose exec api python -m app.cli create-user --email you@example.com --role admin
```

- Site: http://localhost:3000
- API documentation: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health

Optional settings go into `.env` (see `.env.example`), `backend/.env` and
`workers/.env`. If a port is taken, change it in `.env`.

With an NVIDIA GPU, add the GPU worker. Its requirements are listed in
[deployment](deployment.md#4-gpu-worker-optional).

```bash
docker compose --profile gpu up --build
```

## Option B - services in Docker, code on your machine

Best for development. Needs Node.js 22.12 or newer and Python 3.12.

```bash
docker compose up -d postgres redis
```

**API**

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
alembic upgrade head
python -m app.cli create-user --email you@example.com --role admin
uvicorn app.main:app --reload
```

**Worker**

```bash
cd workers
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r requirements-transformers.txt   # only for the local Transformers engine
cp .env.example .env
celery -A app.celery_app worker --loglevel=info --concurrency=1   # Windows: add --pool=solo
```

**Frontend**

```bash
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

## Tests

The backend and worker tests need PostgreSQL and Redis, and they write to the
database. Use a separate one:

```bash
docker run -d --name modelbench-test-db -p 127.0.0.1:25432:5432 -e POSTGRES_USER=modelbench -e POSTGRES_PASSWORD=modelbench postgres:16-alpine
```

| Tests | Folder | Command |
|---|---|---|
| Frontend unit | `frontend` | `npm test` |
| Backend unit, API and database | `backend` | `python -m pytest` |
| Worker and benchmark metrics | `workers` | `python -m pytest` |
| End to end | `frontend` | `npm run test:e2e` |

Set `DATABASE_URL` to the test database, and run `alembic upgrade head` once,
before the backend and worker tests.

The end-to-end tests drive a running site with a real browser. Start option A,
create an account, install the browser once with
`npx playwright install chromium-headless-shell`, and set `E2E_EMAIL` and
`E2E_PASSWORD`. For other ports, also set `E2E_BASE_URL` and `E2E_API_URL`. One
test creates a model and runs a real benchmark; `npm run test:smoke` leaves it out.

Something does not work? See [troubleshooting](troubleshooting.md).
