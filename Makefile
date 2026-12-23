.PHONY: help build up down logs test test-unit test-integration migrate clean create-admin

help:
	@echo "VietCMS Moderation Service - Development Commands"
	@echo ""
	@echo "make build       - Build Docker images"
	@echo "make up          - Start all services"
	@echo "make down        - Stop all services"
	@echo "make logs        - View logs"
	@echo "make migrate     - Run database migrations"
	@echo "make test        - Run unit and integration tests"
	@echo "make clean       - Clean up volumes and images"
	@echo "make create-admin - Create default admin user"

build:
	docker-compose build

up:
	docker-compose up -d
	@echo "Services started. Run 'make logs' to view logs."

down:
	docker-compose down

logs:
	docker-compose logs -f

migrate:
	docker-compose exec moderation-api alembic upgrade head

test: test-unit test-integration

test-unit:
	cd services/moderation-api && python -m pytest
	cd services/webhook-dispatcher && python -m pytest
	cd services/moderation-worker && python -m pytest
	cd client-sdk/python && python -m pytest

test-integration:
	docker compose -p vietcms-test -f docker-compose.test.yml up -d --wait
	python -m pytest tests/integration
	docker compose -p vietcms-test -f docker-compose.test.yml down

clean:
	docker-compose down -v
	docker system prune -f

create-admin:
	@echo "Creating default admin user..."
	docker-compose exec postgres psql -U vietcms -d vietcms_moderation -f /scripts/create-admin.sql
	@echo "Admin user created! Login: admin@vietcms.com / admin123"

setup-demo:
	@echo "Setting up demo client..."
	powershell -ExecutionPolicy Bypass -File ./scripts/setup-demo-client.ps1

